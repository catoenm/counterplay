"""CPU-only scripted collector checks; no model, provider, or historical run."""
from copy import deepcopy
import json
import math
import random
import unittest
from unittest.mock import patch

from selfplay.arena.orderbook_v2 import OrderBookEnvV2
from selfplay.orderbook_throughput_v1.rollouts import (
    SEED_RANGES, _scenario_fingerprint, _seal, collect_cohort, cohort_specs,
    digest, verify_cohort,
)


def binding(version=0):
    return {"checkpoint_id": "base" if version == 0 else f"cycle{version}",
            "version": version, "adapter_sha256": str(version) * 64,
            "base_identity": {"model": "scripted-test-only"}}


class ScriptedPolicy:
    def __init__(self, *, sampled=False, reverse_results=False):
        self.sampled, self.reverse_results = sampled, reverse_results
        self.calls = []

    def choose_many(self, requests, checkpoint):
        self.calls.append((deepcopy(requests), deepcopy(checkpoint)))
        rows = []
        for request in requests:
            actions = request["actions"]
            if self.sampled:
                pick = random.Random(request["sample_seed"]).randrange(len(actions))
                probabilities = [-math.log(len(actions))] * len(actions)
            else:
                pick = next(index for index, action in enumerate(actions) if action["type"] == "hold")
                probabilities = [-1000.0] * len(actions)
                probabilities[pick] = 0.0
            rows.append({**deepcopy(request), "checkpoint": deepcopy(checkpoint),
                         "policy_version": checkpoint["version"],
                         "actor_snapshot_sha256": checkpoint["adapter_sha256"],
                         "thinking": False, "action_index": pick,
                         "action": deepcopy(actions[pick]), "old_log_probs": probabilities,
                         "old_log_prob": probabilities[pick], "scripted_test_only": True})
        return list(reversed(rows)) if self.reverse_results else rows


class ThroughputRolloutTests(unittest.TestCase):
    def setUp(self):
        self.specs = cohort_specs(1, max_rounds=2, background_count=4)
        self.binding = binding()

    def collect(self, **options):
        return collect_cohort(self.specs, ScriptedPolicy(sampled=True), self.binding, **options)

    def test_cross_game_batches_are_real_callback_lists(self):
        policy = ScriptedPolicy()
        cohort = collect_cohort(self.specs, policy, self.binding, max_batch_size=2)
        self.assertEqual(len(policy.calls), 8)
        for requests, checkpoint in policy.calls:
            self.assertEqual(len(requests), 2)
            self.assertEqual(len({request["episode_id"] for request in requests}), 2)
            self.assertEqual(checkpoint, self.binding)
        counters = cohort["collection_counters"]
        self.assertEqual(counters["policy_calls"], 8)
        self.assertEqual(counters["cross_game_batches"], 8)
        self.assertEqual(counters["decisions"], 16)
        self.assertEqual(counters["environment_steps"], 8)
        self.assertEqual((counters["learner_decisions"], counters["opponent_decisions"]), (8, 8))
        report = verify_cohort(cohort)
        self.assertEqual(report["episodes"], 4)
        self.assertFalse(report["neural_execution_verified"])

    def test_per_game_sample_streams_ignore_batch_limit_and_game_order(self):
        original_rng_state = random.getstate()
        scalar = self.collect(max_batch_size=1)
        reverse = [spec["episode_id"] for spec in reversed(self.specs)]
        for limit in (2, 3, 5, 32):
            with self.subTest(limit=limit):
                batched = self.collect(max_batch_size=limit, game_order=reverse)
                self.assertEqual(scalar["episodes"], batched["episodes"])
                self.assertEqual(scalar["specs"], batched["specs"])
                self.assertLess(batched["collection_counters"]["policy_calls"], 16)
        self.assertEqual(random.getstate(), original_rng_state)

    def test_scripted_games_also_ignore_input_and_result_ordering(self):
        ordinary = collect_cohort(self.specs, ScriptedPolicy(), self.binding)
        reordered = collect_cohort(list(reversed(self.specs)),
                                   ScriptedPolicy(reverse_results=True), self.binding, max_batch_size=3)
        self.assertEqual({e["episode_id"]: e for e in ordinary["episodes"]},
                         {e["episode_id"]: e for e in reordered["episodes"]})

    def test_distinct_snapshots_are_grouped_without_mixing_bindings(self):
        policy = ScriptedPolicy(sampled=True)
        current, historical = binding(2), binding(1)
        cohort = collect_cohort(self.specs, policy.choose_many, current, historical, max_batch_size=16)
        self.assertEqual(len(policy.calls), 4)
        self.assertTrue(all(len(requests) == 4 for requests, _ in policy.calls))
        seat_for = {spec["episode_id"]: spec["learner_seats"][0] for spec in self.specs}
        for requests, checkpoint in policy.calls:
            for request in requests:
                learner = request["player"] == seat_for[request["episode_id"]]
                self.assertEqual(checkpoint, current if learner else historical)
        for episode in cohort["episodes"]:
            seat = episode["learner_seats"][0]
            for row in episode["transitions"]:
                self.assertEqual(row["player"], seat)
                self.assertEqual(row["terminal_return"], episode["returns"][seat])
            for row in episode["opponent_transitions"]:
                self.assertEqual(row["player"], 1-seat)

    def test_player_views_preserve_simultaneous_start_state_and_hidden_information(self):
        cohort = self.collect(max_batch_size=1)
        for episode in cohort["episodes"]:
            for event in episode["events"]:
                left, right = event["requests"]
                self.assertEqual(left["turn"], right["turn"])
                self.assertEqual(left["observation"]["book"], right["observation"]["book"])
                self.assertEqual(left["observation"]["recent_trades"], right["observation"]["recent_trades"])
                for player, request in enumerate(event["requests"]):
                    observation = request["observation"]
                    self.assertEqual(observation["private_signal"], episode["initial_state"]["private_signals"][player])
                    for forbidden in ("initial_state", "final_state", "terminal_value", "private_signals", "schedule", "opponent_action"):
                        self.assertNotIn(forbidden, request)
                        self.assertNotIn(forbidden, observation)
                    self.assertEqual(event["draws"][player]["action"],
                                     request["actions"][event["draws"][player]["action_index"]])

    def test_missing_duplicate_mismatched_and_modified_results_fail_without_retry(self):
        def missing(rows):
            return rows[:-1]
        def duplicate(rows):
            rows[-1] = deepcopy(rows[0]); return rows
        def wrong_identity(rows):
            rows[0]["episode_id"] = "unknown"; return rows
        def changed_view(rows):
            rows[0]["observation"]["private_signal"] += 1; return rows
        def wrong_action(rows):
            rows[0]["action"] = {"type": "not-legal"}; return rows
        def wrong_binding(rows):
            rows[0]["checkpoint"] = binding(1); return rows
        def malformed_vector(rows):
            rows[0]["old_log_probs"][0] = float("nan"); return rows
        for mutate in (missing, duplicate, wrong_identity, changed_view, wrong_action,
                       wrong_binding, malformed_vector):
            with self.subTest(mutation=mutate.__name__):
                policy = ScriptedPolicy()
                def callback(requests, checkpoint):
                    return mutate(policy.choose_many(requests, checkpoint))
                with self.assertRaises(ValueError):
                    collect_cohort(self.specs, callback, self.binding, max_batch_size=8)
                self.assertEqual(len(policy.calls), 1)

    def test_callback_cannot_mutate_the_callers_specs_or_binding(self):
        specs, checkpoint = deepcopy(self.specs), deepcopy(self.binding)
        policy = ScriptedPolicy()
        def callback(requests, binding_arg):
            rows = policy.choose_many(requests, binding_arg)
            requests[0]["observation"]["private_signal"] = -999
            binding_arg["base_identity"]["model"] = "mutated"
            return rows
        collect_cohort(specs, callback, checkpoint)
        self.assertEqual(specs, self.specs)
        self.assertEqual(checkpoint, self.binding)

    def test_unequal_game_lengths_only_schedule_ready_games(self):
        short = cohort_specs(1, max_rounds=1, background_count=4)
        long = cohort_specs(2, max_rounds=3, background_count=4)
        policy = ScriptedPolicy()
        cohort = collect_cohort(short + long, policy, self.binding, max_batch_size=64)
        self.assertEqual([len(requests) for requests, _ in policy.calls], [16, 8, 8])
        self.assertEqual([len(episode["events"]) for episode in cohort["episodes"]], [1] * 4 + [3] * 4)

    def test_persisted_full_trajectory_replays_and_tampering_is_rejected(self):
        cohort = self.collect()
        persisted = json.loads(json.dumps(cohort, allow_nan=False))
        report = verify_cohort(persisted, digest(cohort["seal"]))
        self.assertEqual(report["learner_actions"], 8)
        for mutate in (
            lambda value: value["episodes"][0]["events"][0]["after"].update(terminal_value=-1),
            lambda value: value["episodes"][0]["transitions"][0].update(terminal_return=0.123),
            lambda value: value["collection_batches"].reverse(),
            lambda value: value["collection_counters"].update(policy_calls=100),
        ):
            bad = deepcopy(cohort); mutate(bad); bad["seal"] = _seal(bad)
            with self.assertRaises(ValueError):
                verify_cohort(bad)
        with self.assertRaises(ValueError):
            verify_cohort(cohort, "f" * 64)

    def test_invalid_schedules_and_duplicate_causal_scenarios_fail_before_callback(self):
        duplicate = deepcopy(self.specs)
        duplicate[1] = deepcopy(duplicate[0]); duplicate[1]["episode_id"] = "renamed"
        policy = ScriptedPolicy()
        for specs, options in ((duplicate, {}), (self.specs, {"max_batch_size": 0}),
                               (self.specs, {"game_order": [self.specs[0]["episode_id"]] * 4})):
            with self.assertRaises(ValueError):
                collect_cohort(specs, policy, self.binding, **options)
        self.assertEqual(policy.calls, [])
        def same_causal_scenario(seed, **options):
            env = OrderBookEnvV2(SEED_RANGES["train"][0], **options)
            env.seed = seed
            return env
        with patch("selfplay.orderbook_throughput_v1.rollouts.OrderBookEnvV2", side_effect=same_causal_scenario):
            specs = cohort_specs(1, max_rounds=1)
            self.assertEqual(len({spec["scenario_sha256"] for spec in specs}), 1)
            with self.assertRaises(ValueError):
                collect_cohort(specs, policy, self.binding)
        self.assertEqual(policy.calls, [])

    def test_seed_blocks_support_one_thousand_cohorts_without_overlap(self):
        last = cohort_specs(1000, episodes=4, max_rounds=1)
        prior = cohort_specs(999, episodes=4, max_rounds=1)
        evaluation = cohort_specs(1000, episodes=4, split="eval", max_rounds=1)
        self.assertTrue({spec["seed"] for spec in last}.isdisjoint(spec["seed"] for spec in prior + evaluation))
        self.assertTrue({spec["scenario_sha256"] for spec in last}.isdisjoint(spec["scenario_sha256"] for spec in prior + evaluation))
        self.assertLess(last[-1]["seed"], SEED_RANGES["train"][1])

    def test_fingerprint_is_causal_and_split_does_not_bypass_binding_validation(self):
        env = OrderBookEnvV2(SEED_RANGES["train"][0], max_rounds=1)
        fingerprint = _scenario_fingerprint(env)
        env.seed += 1; env.regime = "eval"
        self.assertEqual(_scenario_fingerprint(env), fingerprint)
        env.signal_noise += 1
        self.assertNotEqual(_scenario_fingerprint(env), fingerprint)
        bad = deepcopy(self.specs); bad[0]["seed"] = SEED_RANGES["eval"][0]
        with self.assertRaises(ValueError):
            collect_cohort(bad, ScriptedPolicy(), self.binding)
        wrong = deepcopy(self.binding); wrong["adapter_sha256"] = "f" * 64
        with self.assertRaises(ValueError):
            collect_cohort(self.specs, ScriptedPolicy(), self.binding, wrong)


if __name__ == "__main__":
    unittest.main()
