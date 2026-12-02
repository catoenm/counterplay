from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from selfplay.arena_mixed_scalar.cuda_policy import cohort_rows
from selfplay.arena.orderbook_v2 import OrderBookEnvV2
from selfplay.orderbook_rollouts import (
    SEED_RANGES, collect_cohort, cohort_specs, digest, learner_episodes, verify_cohort,
    _scenario_fingerprint,
)


def binding(version):
    return {"checkpoint_id": "base" if version == 0 else f"cycle{version}",
            "version": version, "adapter_sha256": str(version % 10) * 64,
            "base_identity": {"model": "test-double"}}


class FakePolicy:
    """Deterministic raw categorical records; never presented as neural evidence."""
    def __init__(self, kind="trade"):
        self.kind = kind
        self.requests = []

    def choose(self, requests, checkpoint):
        result = []
        for request in requests:
            self.requests.append(deepcopy(request))
            actions = request["actions"]
            pick = next((i for i, a in enumerate(actions) if a["type"] == "limit"), 0)
            if self.kind == "hold":
                pick = next(i for i, a in enumerate(actions) if a["type"] == "hold")
            logps = [-1000.0] * len(actions); logps[pick] = 0.0
            result.append({**deepcopy(request), "action_index": pick,
                           "action": deepcopy(actions[pick]), "old_log_probs": logps,
                           "old_log_prob": 0.0, "checkpoint": deepcopy(checkpoint),
                           "policy_version": checkpoint["version"],
                           "actor_snapshot_sha256": checkpoint["adapter_sha256"],
                           "thinking": False, "test_double": True})
        return result


class OrderbookRolloutTests(unittest.TestCase):
    def setUp(self):
        self.specs = cohort_specs(1, max_rounds=2, background_count=4)
        self.current, self.old = binding(3), binding(1)
        self.learner, self.opponent = FakePolicy(), FakePolicy("hold")
        self.cohort = collect_cohort(self.specs, self.learner, self.current, self.opponent, self.old)

    def test_fresh_schedule_and_role_isolation(self):
        report = verify_cohort(self.cohort)
        self.assertEqual((report["episodes"], report["learner_actions"], report["opponent_actions"]), (4, 8, 8))
        later = cohort_specs(2, max_rounds=2, background_count=4)
        self.assertTrue({s["seed"] for s in self.specs}.isdisjoint(s["seed"] for s in later))
        self.assertTrue({s["seed"] for s in self.specs}.isdisjoint(s["seed"] for s in cohort_specs(1, split="eval")))
        for request in self.learner.requests + self.opponent.requests:
            self.assertEqual(request["observation"]["role_count"], 2)
            self.assertNotIn("initial_state", request)
            self.assertNotIn("terminal_value", request["observation"])
            self.assertNotIn("private_signals", request["observation"])
            self.assertNotIn("schedule", request["observation"])

    def test_own_return_and_only_learner_rows(self):
        episodes = learner_episodes(self.cohort, digest(self.cohort["seal"]))
        rows = cohort_rows(episodes, {"market": 1.0})
        for e in episodes:
            seat = e["learner_seats"][0]
            self.assertEqual(e["returns"][1-seat], 0.0)
            for row in e["transitions"]:
                self.assertEqual(row["player"], seat)
                self.assertEqual(row["terminal_return"], e["returns"][seat])
                self.assertEqual(row["checkpoint"], self.current)
        self.assertEqual(len(rows), 8)
        self.assertTrue(any(e["returns"][0] + e["returns"][1] != 0 for e in episodes))

    def test_role_contamination_rejected(self):
        bad = deepcopy(self.cohort)
        bad["episodes"][0]["transitions"].append(bad["episodes"][0]["opponent_transitions"][0])
        bad["seal"]["episodes_sha256"] = digest(bad["episodes"])
        with self.assertRaises(ValueError): verify_cohort(bad)

    def test_stale_learner_binding_rejected_at_collection(self):
        def stale(requests, checkpoint):
            return FakePolicy().choose(requests, self.old)
        with self.assertRaises(ValueError):
            collect_cohort(self.specs, stale, self.current, self.opponent, self.old)

    def test_replay_tampering_even_with_resealed_hash_rejected(self):
        for mutate in (
            lambda e: e["events"][0]["requests"][0]["observation"].update(private_signal=999),
            lambda e: e["events"][0]["after"].update(terminal_value=999),
            lambda e: e["returns"].__setitem__(0, 0.75),
            lambda e: e["transitions"][0].update(old_log_probs=[0.0]),
        ):
            bad = deepcopy(self.cohort); mutate(bad["episodes"][0])
            bad["seal"]["episodes_sha256"] = digest(bad["episodes"])
            with self.assertRaises(ValueError): verify_cohort(bad)

    def test_duplicate_family_rejected_before_policy_calls(self):
        bad = deepcopy(self.specs); bad[1] = deepcopy(bad[0]); bad[1]["episode_id"] = "renamed-duplicate"
        policy = FakePolicy()
        with self.assertRaises(ValueError):
            collect_cohort(bad, policy, self.current, policy, self.old)
        self.assertEqual(policy.requests, [])

    def test_different_seed_labels_cannot_hide_duplicate_causal_scenarios(self):
        def same_scenario(seed, **options):
            env = OrderBookEnvV2(SEED_RANGES["train"][0], **options)
            env.seed = seed  # Only the noncausal seed label differs.
            return env
        policy = FakePolicy()
        with patch("selfplay.orderbook_rollouts.OrderBookEnvV2", side_effect=same_scenario):
            specs = cohort_specs(1, max_rounds=1)
            self.assertEqual(len({s["scenario_sha256"] for s in specs}), 1)
            self.assertEqual(len({s["initial_state_sha256"] for s in specs}), 4)
            with self.assertRaises(ValueError):
                collect_cohort(specs, policy, self.current, policy, self.old)
        self.assertEqual(policy.requests, [])

    def test_scenario_fingerprint_ignores_seed_and_equivalent_regime_labels(self):
        env = OrderBookEnvV2(SEED_RANGES["train"][0], max_rounds=1)
        fingerprint, full = _scenario_fingerprint(env), digest(env.snapshot())
        env.seed += 1
        env.regime = "eval"
        self.assertEqual(_scenario_fingerprint(env), fingerprint)
        self.assertNotEqual(digest(env.snapshot()), full)
        env.signal_noise += 1
        self.assertNotEqual(_scenario_fingerprint(env), fingerprint)

    def test_persisted_cohort_with_two_digit_account_ids_replays_exactly(self):
        cohort = collect_cohort(cohort_specs(2, max_rounds=2, background_count=12),
                                self.learner, self.current, self.opponent, self.old)
        expected = digest(cohort["seal"])
        persisted = json.loads(json.dumps(cohort, allow_nan=False))
        report = verify_cohort(persisted, expected)
        self.assertEqual(report["episodes"], 4)
        self.assertEqual(report["seal_sha256"], expected)

    def test_external_seal_and_split_enforced(self):
        with self.assertRaises(ValueError): learner_episodes(self.cohort, "f" * 64)
        bad = deepcopy(self.specs); bad[0]["seed"] = SEED_RANGES["eval"][0]
        with self.assertRaises(ValueError):
            collect_cohort(bad, self.learner, self.current, self.opponent, self.old)

    def test_eval_cannot_become_training_and_same_version_must_match(self):
        evaluation = collect_cohort(cohort_specs(1, split="eval", max_rounds=1),
                                    self.learner, self.current, self.opponent, self.old)
        with self.assertRaises(ValueError):
            learner_episodes(evaluation, digest(evaluation["seal"]))
        other = deepcopy(self.current); other["adapter_sha256"] = "f" * 64
        with self.assertRaises(ValueError):
            collect_cohort(self.specs, self.learner, self.current, self.opponent, other)


if __name__ == "__main__":
    unittest.main()
