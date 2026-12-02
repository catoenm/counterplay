"""New CPU/scripted-policy collection tests; no model or provider runtime."""
from copy import deepcopy
import hashlib
import json
import math
import random
import unittest
from unittest.mock import patch

from selfplay.orderbook_selfplay_v4 import experiment as e
from selfplay.orderbook_selfplay_v4 import schedule as s


def binding(version=0):
    return {"checkpoint_id": "base" if version == 0 else f"cycle{version}", "version": version,
            "adapter_sha256": format(version, "064x"), "base_identity": {"model": "scripted-test-only"}}


class ScriptedPolicy:
    def __init__(self, reverse=False):
        self.calls, self.reverse = [], reverse

    def choose(self, requests, checkpoint):
        self.calls.append(deepcopy(requests))
        rows = []
        for request in requests:
            values = [-math.log(len(request["actions"]))] * len(request["actions"])
            pick = random.Random(request["sample_seed"]).randrange(len(values))
            rows.append({**deepcopy(request), "checkpoint": deepcopy(checkpoint),
                         "policy_version": checkpoint["version"], "actor_snapshot_sha256": checkpoint["adapter_sha256"],
                         "thinking": False, "action_index": pick, "action": deepcopy(request["actions"][pick]),
                         "old_log_probs": values, "old_log_prob": values[pick]})
        return rows[::-1] if self.reverse else rows


class MemoryJournal:
    def __init__(self): self.saved = {}; self.admissions = 0
    def admit(self): self.admissions += 1
    def write(self, path, value):
        if path in self.saved: raise ValueError("Immutable path already exists")
        self.saved[path] = deepcopy(value)
    def intent(self, path, kind, value):
        item = {"kind": kind, **value}; self.write(path, item); return e.digest(item)


class ExperimentTests(unittest.TestCase):
    def train(self, policy=None, **options):
        return e.collect_training_cohort(s.training_specs(1), policy or ScriptedPolicy(), binding(),
                                         allow_test_doubles=True, **options)

    def evaluate(self, **options):
        return e.collect_evaluation_panel(s.evaluation_specs("calibration"), ScriptedPolicy(), binding(),
                                          panel="calibration", allow_test_doubles=True, **options)

    def test_both_seats_learn_their_own_terminal_return_with_real_cross_game_batches(self):
        policy = ScriptedPolicy()
        cohort = self.train(policy)
        self.assertEqual(cohort["collection_counters"]["learner_decisions"], 256)
        self.assertEqual(len(policy.calls), 32)
        self.assertTrue(all(len(rows) == 8 and len({r["episode_id"] for r in rows}) == 8 for rows in policy.calls))
        self.assertEqual(cohort["opponent_binding"], cohort["behavior_binding"])
        for episode in cohort["episodes"]:
            self.assertEqual(episode["learner_seats"], [0, 1])
            self.assertEqual([(r["turn"], r["player"]) for r in episode["transitions"]], [(t,p) for t in range(8) for p in (0,1)])
            for row in episode["transitions"]:
                self.assertEqual(row["terminal_return"], episode["returns"][row["player"]])
                profit = episode["pnl"][row["player"]]
                self.assertEqual(row["terminal_return"], profit/(128+abs(profit)))
            self.assertEqual([sum(p.values()) for p in episode["diagnostics"]["pnl_by_counterparty"]], episode["pnl"])
        report = e.verify_training_cohort(cohort)
        self.assertFalse(report["native_categorical_sampling_reexecuted"])
        self.assertEqual(cohort["evidence"], "scripted_test_double")

    def test_batch_limit_game_order_and_return_order_preserve_sample_streams(self):
        scalar = self.train(max_batch_size=1)
        reverse = [spec["episode_id"] for spec in reversed(s.training_specs(1))]
        batched = self.train(ScriptedPolicy(reverse=True), max_batch_size=13, game_order=reverse)
        self.assertEqual(scalar["episodes"], batched["episodes"])

    def test_evaluation_routes_only_one_neural_player_and_replays_fixed_bots(self):
        panel = self.evaluate(max_batch_size=8)
        self.assertEqual(panel["collection_counters"]["candidate_decisions"], 128)
        self.assertEqual(panel["collection_counters"]["scripted_bot_decisions"], 128)
        self.assertEqual(panel["collection_counters"]["policy_calls"], 16)
        for episode in panel["episodes"]:
            self.assertEqual(len(episode["native_rows"]), 8)
            self.assertTrue(all(r["player"] == episode["learner_seat"] for r in episode["native_rows"]))
        persisted = json.loads(json.dumps(panel))
        self.assertTrue(e.verify_evaluation_panel(persisted, e.digest(panel["seal"]))["passed"])

    def test_simultaneous_public_views_never_contain_opponent_private_or_future_state(self):
        cohort = self.train()
        for episode in cohort["episodes"]:
            for event in episode["events"]:
                left, right = event["requests"]
                self.assertEqual(left["observation"]["book"], right["observation"]["book"])
                for p, request in enumerate(event["requests"]):
                    self.assertEqual(request["observation"]["private_signal"], episode["initial_state"]["private_signals"][p])
                    for key in ("terminal_value", "private_signals", "schedule", "opponent_action", "returns", "terminal_return"):
                        self.assertNotIn(key, request); self.assertNotIn(key, request["observation"])

    def test_fixed_schedule_and_final_gate_fail_before_policy_call(self):
        policy = ScriptedPolicy()
        for version, completed in ((0, 0), (256, 255), (16, 256)):
            with self.assertRaises(ValueError):
                e.collect_evaluation_panel(s.evaluation_specs("final"), policy, binding(version), panel="final",
                    completed_training_updates=completed, allow_test_doubles=True)
        with self.assertRaises(ValueError):
            e.collect_training_cohort(s.training_specs(2), policy, binding(), allow_test_doubles=True)
        with self.assertRaises(ValueError):
            e.collect_evaluation_panel(s.evaluation_specs("development")[:-1], policy, binding(), allow_test_doubles=True)
        self.assertEqual(policy.calls, [])

    def test_missing_duplicate_modified_response_is_preserved_before_failure_without_retry(self):
        def missing(rows): return rows[:-1]
        def duplicate(rows): rows[-1] = deepcopy(rows[0]); return rows
        def modified(rows): rows[0]["observation"]["private_signal"] += 1; return rows
        for mutate in (missing, duplicate, modified):
            with self.subTest(mutation=mutate.__name__):
                journal, policy = MemoryJournal(), ScriptedPolicy()
                def callback(requests, checkpoint): return mutate(policy.choose(requests, checkpoint))
                with self.assertRaises(ValueError): self.train(callback, journal=journal)
                self.assertEqual(len(policy.calls), 1)
                self.assertIn("training/batches/00000-raw.json", journal.saved)
                self.assertNotIn("training/collection.json", journal.saved)

    def test_native_collection_requires_full_saved_provenance_and_durability(self):
        policy = ScriptedPolicy()
        with self.assertRaises(ValueError): e.collect_training_cohort(s.training_specs(1), policy, binding())
        self.assertEqual(len(policy.calls), 0)
        with self.assertRaisesRegex(ValueError, "Native prompt/token"):
            e.collect_training_cohort(s.training_specs(1), policy, binding(), journal=MemoryJournal())
        self.assertEqual(len(policy.calls), 1)

    def test_replay_rejects_tampering_even_with_recomputed_local_seal(self):
        cohort = self.train()
        for mutate in (lambda c: c["episodes"][0]["transitions"][0].update(terminal_return=.9),
                       lambda c: c["episodes"][0]["events"][0]["requests"][0]["observation"].update(private_signal=-99),
                       lambda c: c["collection_batches"][0]["decisions"].reverse(),
                       lambda c: c["episodes"][0]["pnl"].__setitem__(0, 100000)):
            changed = deepcopy(cohort); mutate(changed); changed["seal"] = e._seal(changed)
            with self.assertRaises(ValueError): e.verify_training_cohort(changed)

    def test_fixed_cluster_bootstrap_is_deterministic_and_uses_cluster_count(self):
        original = random.getstate()
        report = e.paired_cluster_estimate([-1., 1., 2., -2.])
        self.assertEqual(report, e.paired_cluster_estimate([-1., 1., 2., -2.]))
        self.assertEqual(report["mean_difference"], 0.)
        self.assertEqual(report["scenario_clusters"], 4)
        self.assertEqual(report["bootstrap_replicates"], 20000)
        self.assertEqual(original, random.getstate())
        self.assertEqual(e.paired_cluster_estimate([2.] * 64)["interval_95"], [2., 2.])

    def test_native_plan_membership_binds_all_prepared_rows_in_callback_order(self):
        spec = s.training_specs(1)[0]
        requests = [e._request(s.environment(spec), spec, p) for p in (0, 1)]
        rows = ScriptedPolicy().choose(requests, binding())
        prepared = []
        for index, request in enumerate(requests):
            fields = {key: "f" * 64 for key in e.PREPARED_KEYS}
            fields.update(prompt="public fixture", rendered_prompt="public fixture", input_ids=[index, 2],
                          input_ids_sha256=e.digest([index, 2]), menu_sha256=e.digest(request["actions"]),
                          prompt_sha256=hashlib.sha256(b"public fixture").hexdigest(),
                          base_identity=binding()["base_identity"])
            prepared.append({**request, **fields})
            rows[index].update(fields, action_label="fixture", action_token_id=42, score_report_sha256="b"*64)
        plan = {"batch_index": 0, "start": 0, "active_count": 2, "physical_batch_size": 8, "token_width": 1170,
                "contract_sha256": "f"*64, "request_sha256s": [e.digest(r) for r in prepared], "input_lengths": [2,2]}
        plan["plan_sha256"] = e.digest(plan)
        for index, row in enumerate(rows): row.update(execution_batch=deepcopy(plan), batch_row_index=index)
        e._native_batch(rows, requests, binding(), False)
        changed = deepcopy(rows); changed[0]["execution_batch"]["request_sha256s"].reverse()
        changed[0]["execution_batch"]["plan_sha256"] = e.digest({k:v for k,v in changed[0]["execution_batch"].items() if k != "plan_sha256"})
        with self.assertRaises(ValueError): e._native_batch(changed, requests, binding(), False)

    def test_partial_final_uses_latest_stopped_checkpoint_and_truthful_claims(self):
        from selfplay.orderbook_selfplay_v4.admission import stopping_receipt
        stop = stopping_receipt(completed=7, checked_unix=1000, training_cutoff_unix=1010,
            hard_deadline_unix=5000, next_cycle_reserve_seconds=20, evaluation_reserve_seconds=1000)
        base = e.collect_evaluation_panel(s.evaluation_specs("final"), ScriptedPolicy(), binding(),
            panel="final", completed_training_updates=7, stopping_receipt=stop, allow_test_doubles=True)
        latest = e.collect_evaluation_panel(s.evaluation_specs("final"), ScriptedPolicy(), binding(7),
            panel="final", completed_training_updates=7, stopping_receipt=stop, allow_test_doubles=True)
        report = e.compare_panels(base, latest, allow_test_doubles=True)
        self.assertEqual(report["reached_updates"], 7)
        self.assertFalse(report["fixed_256_update_endpoint_complete"])
        self.assertFalse(report["checkpoint_selection"])
        self.assertEqual(report["paired_scenario_cluster_estimate"]["scenario_clusters"], 32)
        self.assertEqual(report["paired_scenario_cluster_estimate"]["mean_difference"], 0)
        policy = ScriptedPolicy()
        with self.assertRaises(ValueError):
            e.collect_evaluation_panel(s.evaluation_specs("final"), policy, binding(6), panel="final",
                completed_training_updates=7, stopping_receipt=stop, allow_test_doubles=True)
        self.assertEqual(policy.calls, [])

    def test_stopping_receipt_cannot_claim_target_early_or_select_a_winner(self):
        from selfplay.orderbook_selfplay_v4.admission import stopping_receipt
        stop = stopping_receipt(completed=7, checked_unix=1000, training_cutoff_unix=1010,
            hard_deadline_unix=5000, next_cycle_reserve_seconds=20, evaluation_reserve_seconds=1000)
        for field, value in (("reason", "target_reached"), ("checkpoint_selection", True),
                             ("training_may_resume", True), ("latest_checkpoint_version", 6),
                             ("checked_unix", 900), ("hard_deadline_unix", 3000)):
            changed = deepcopy(stop); changed[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                e.validate_stopping_receipt(changed, 7)


if __name__ == "__main__":
    unittest.main()
