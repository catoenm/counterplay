"""CPU protocol tests only. Scripted draws below are not learning results."""
from copy import deepcopy
import json
import random
import unittest

from selfplay.orderbook_rollouts import cohort_specs, digest
from selfplay.orderbook_screen import bot_action
from selfplay.orderbook_pilot_v2.analysis import analyze_evaluations, paired_estimate
from selfplay.orderbook_pilot_v2.experiment import collect_eval_games, verify_eval_games
from selfplay.orderbook_pilot_v2.schedule import (
    ENVIRONMENT_OPTIONS, calibration_specs, pilot_schedule, training_round, validate_schedule,
)


def binding(version):
    return {"checkpoint_id": "base" if version == 0 else f"cycle{version}",
            "version": version, "adapter_sha256": str(version) * 64,
            "base_identity": {"model": "test-double-only"}}


class MemoryJournal:
    def __init__(self):
        self.records = {}

    def admit(self):
        pass

    def write(self, path, value):
        if path in self.records:
            raise FileExistsError(path)
        self.records[path] = deepcopy(value)
        return digest(value)

    def intent(self, path, kind, payload):
        return self.write(path, {"kind": kind, **payload})


class ScriptedTestPolicy:
    def __init__(self, name="hold"):
        self.name = name
        self.requests = []

    def __call__(self, requests, checkpoint):
        self.requests.extend(deepcopy(requests))
        rows = []
        for request in requests:
            action = bot_action(self.name, {"observation": request["observation"],
                                          "legal_actions": request["actions"]},
                                random.Random(request["sample_seed"]))
            index = request["actions"].index(action)
            vector = [-1000.0] * len(request["actions"]); vector[index] = 0.0
            rows.append({**deepcopy(request), "action_index": index, "action": deepcopy(action),
                         "old_log_probs": vector, "old_log_prob": 0.0,
                         "checkpoint": deepcopy(checkpoint), "policy_version": checkpoint["version"],
                         "actor_snapshot_sha256": checkpoint["adapter_sha256"],
                         "thinking": False, "test_double": True})
        return rows


class OrderbookPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schedule = pilot_schedule()
        cls.journal = MemoryJournal()
        cls.actor = ScriptedTestPolicy("signal")
        cls.records = collect_eval_games(cls.actor, binding(0), cls.schedule["evaluation_specs"],
                                         cls.journal, "validation/v0")

    def test_fixed_training_and_validation_schedule(self):
        info = validate_schedule(self.schedule)
        self.assertEqual(info["training_games"], 64)
        self.assertEqual(info["evaluation_games"], 256)
        self.assertEqual([s["opponent_version"] for s in self.schedule["training"]], [0, 1, 0, 2])
        for index in (1, 2, 3, 4):
            stage = training_round(self.schedule, index)
            self.assertEqual(stage["learner_version"], index - 1)
            self.assertEqual(stage["optimizer_steps"], 1)
            self.assertEqual(sum(s["learner_seats"] == [0] for s in stage["specs"]), 8)
        changed = deepcopy(self.schedule); changed["training"][3]["optimizer_steps"] = 0
        with self.assertRaises(ValueError): validate_schedule(changed)
        train = {s["scenario_family_id"] for r in self.schedule["training"] for s in r["specs"]}
        validation = {s["scenario_family_id"] for s in self.schedule["evaluation_specs"]}
        self.assertEqual((len(train), len(validation), len(train & validation)), (64, 16, 0))

    def test_complete_paired_panel_replays_after_json_persistence(self):
        stored = json.loads(json.dumps(self.records))
        result = verify_eval_games(stored, binding(0), self.schedule["evaluation_specs"], digest(self.records))
        self.assertEqual((result["episodes"], result["candidate_decisions"], result["scenario_count"]), (64, 512, 16))
        self.assertEqual(len(self.actor.requests), 512)
        for request in self.actor.requests:
            self.assertNotIn("private_signals", request["observation"])
            self.assertNotIn("terminal_value", request["observation"])
            self.assertNotIn("schedule", request["observation"])
        for record in stored:
            seat = record["learner_seat"]
            self.assertEqual(record["pnl"], record["final_state"]["metrics"]["absolute_pnl"][seat])
            self.assertEqual(record["reward"], record["returns"][seat])
            self.assertTrue(all(r["player"] == seat for r in record["native_rows"]))

    def test_all_scenario_blocks_are_fresh_and_starting_panel_is_matched(self):
        old = [s for index in (1, 2, 3, 4)
               for s in cohort_specs(index, episodes=16, **ENVIRONMENT_OPTIONS)]
        old += cohort_specs(1, episodes=16, split='eval', **ENVIRONMENT_OPTIONS)
        old += cohort_specs(1, episodes=4, split='calibration', **ENVIRONMENT_OPTIONS)
        new = [s for stage in self.schedule['training'] for s in stage['specs']]
        new += self.schedule['evaluation_specs'] + self.schedule['calibration_specs']
        self.assertFalse({s['seed'] for s in old} & {s['seed'] for s in new})
        self.assertFalse({s['scenario_sha256'] for s in old} & {s['scenario_sha256'] for s in new})
        self.assertEqual(self.schedule['calibration_specs'], calibration_specs())
        self.assertEqual(self.schedule['starting_checkpoint_version'], 0)
        self.assertEqual(self.schedule['endpoint_checkpoint_version'], 4)
        self.assertEqual(self.schedule['evaluation_versions'], [0, 1, 2, 4])
        grouped = {}
        for spec in self.schedule['evaluation_specs']:
            grouped.setdefault(spec['scenario_family_id'], set()).add(
                (spec['opponent'], spec['learner_seats'][0]))
            self.assertTrue(spec['episode_id'].startswith('orderbook-pilot-v2-validation-'))
        self.assertEqual(len(grouped), 16)
        self.assertTrue(all(v == {('random', 0), ('random', 1), ('signal', 0), ('signal', 1)}
                            for v in grouped.values()))

    def test_raw_actor_response_is_durable_before_malformed_draw_rejected(self):
        journal, calls = MemoryJournal(), []
        def broken(requests, checkpoint):
            calls.append(deepcopy(requests))
            return [{"malformed_native_evidence": "must survive"}]
        with self.assertRaises(ValueError):
            collect_eval_games(broken, binding(0), self.schedule["evaluation_specs"], journal, "bad/v0")
        self.assertEqual(len(calls), 1)
        self.assertEqual(journal.records["bad/v0/games/000/turn-00-raw.json"]["rows"],
                         [{"malformed_native_evidence": "must survive"}])
        self.assertNotIn("bad/v0/seal.json", journal.records)

    def test_replay_detects_state_draw_and_summary_tampering(self):
        for mutate in (
            lambda r: r.update(pnl=999),
            lambda r: r["events"][0]["bot_action"].update(type="invented"),
            lambda r: r["events"][0]["requests"][0]["observation"].update(private_signal=999),
            lambda r: r["native_rows"][0].update(terminal_return=1),
        ):
            records = deepcopy(self.records); mutate(records[0])
            with self.assertRaises(ValueError):
                verify_eval_games(records, binding(0), self.schedule["evaluation_specs"])
        with self.assertRaises(ValueError):
            verify_eval_games(self.records[:-1], binding(0), self.schedule["evaluation_specs"])

    def test_paired_uncertainty_uses_scenario_differences(self):
        baseline = {str(i): i * 100 for i in range(16)}
        changed = {k: v + 3 for k, v in baseline.items()}
        result = paired_estimate(changed, baseline)
        self.assertEqual(result["scenario_count"], 16)
        self.assertEqual(result["mean_change"], 3)
        self.assertEqual(result["percentile_bootstrap_95_interval"], [3, 3])
        self.assertEqual(result["paired_standard_error"], 0)
        with self.assertRaises(ValueError): paired_estimate(changed, {"different": 1})

    def test_analysis_requires_full_endpoints_and_rejects_test_double_evidence(self):
        with self.assertRaises(ValueError): analyze_evaluations({0: self.records}, self.schedule)
        # The only purpose of these equivalent synthetic checkpoints is to test
        # analysis plumbing. Every row retains its explicit test-double marker.
        evaluations = {}
        for version in (0, 1, 2, 4):
            records = deepcopy(self.records)
            for record in records:
                record["checkpoint_binding"] = binding(version)
                record["policy_version"] = version
                for event in record["events"]:
                    event["candidate_draw"].update(checkpoint=binding(version), policy_version=version,
                                                   actor_snapshot_sha256=binding(version)["adapter_sha256"])
                # Preserve native rows independently rather than relying on
                # deepcopy's shared-reference behavior.
                record["native_rows"] = [deepcopy(e["candidate_draw"]) for e in record["events"]]
            evaluations[version] = records
        with self.assertRaises(ValueError): analyze_evaluations(evaluations, self.schedule)
        report = analyze_evaluations(evaluations, self.schedule, allow_test_doubles=True,
                                     expected_records_sha256={v: digest(r) for v, r in evaluations.items()})
        self.assertEqual(report["evidence_kind"], "test_double_validation_only")
        self.assertEqual(report["uncertainty"]["independent_clusters"], 16)
        self.assertEqual(report["comparisons"]["v4_minus_v1"]["raw_profit"]["mean_change"], 0)
        self.assertEqual(report["primary_comparisons"], ["v4_minus_v0", "v4_minus_v1"])
        self.assertEqual(report['comparisons']['v4_minus_v0']['raw_profit']['mean_change'], 0)
        self.assertEqual(report['starting_checkpoint_comparison']['baseline_version'], 0)
        self.assertEqual(report['starting_checkpoint_comparison']['endpoint_version'], 4)


if __name__ == "__main__":
    unittest.main()
