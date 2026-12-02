"""Only new schedule generation and synthetic prior-input fixtures; no old audit."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from selfplay.orderbook_selfplay_v4 import schedule as s


class ScheduleTests(unittest.TestCase):
    def test_fixed_workload_and_fresh_disjoint_full_scenarios(self):
        schedule = s.selfplay_schedule()
        checked = s.validate_schedule(schedule)
        self.assertEqual(checked["retained_optimizer_steps"], 256)
        self.assertEqual(checked["training_games"], 4096)
        self.assertEqual(checked["training_learner_decisions"], 65536)
        self.assertEqual(schedule["development_versions"], [0, 16, 64, 128, 256])
        self.assertEqual(schedule["final_versions"], [0, "latest_at_stopping_rule"])
        self.assertEqual((len(schedule["development_specs"]), len(schedule["final_specs"])), (16, 128))
        self.assertEqual(checked["scenario_counts"], {"train": 4096, "calibration": 16,
            "evaluation_calibration": 4, "development": 4, "final": 32})
        self.assertFalse(schedule["fixed_endpoint"]["checkpoint_selection"])
        self.assertFalse(schedule["fixed_endpoint"]["performance_based_stopping"])
        self.assertEqual(len(set(schedule["replay_episode_ids"])), 2)
        self.assertTrue(set(schedule["replay_episode_ids"]) <= {r["episode_id"] for r in schedule["final_specs"]})

    def test_one_prescribed_profile_and_one_distinct_eval_calibration(self):
        training = [s.calibration_specs(i) for i in (1,)]
        evaluation = [s.evaluation_specs("calibration", i) for i in (1,)]
        self.assertTrue(all(len(rows) == 16 for rows in training + evaluation))
        self.assertEqual(len({r["scenario_sha256"] for rows in training for r in rows}), 16)
        self.assertEqual(len({r["scenario_sha256"] for rows in evaluation for r in rows}), 4)
        self.assertFalse({r["scenario_sha256"] for rows in training for r in rows} &
                         {r["scenario_sha256"] for rows in evaluation for r in rows})
        for specs in training:
            self.assertEqual(s.validate_training_specs(specs)["split"], "calibration")
        for specs in evaluation:
            s.validate_evaluation_specs(specs, "calibration")

    def test_mutation_shortening_or_split_relabeling_rejected(self):
        schedule = s.selfplay_schedule(); schedule["training"].pop()
        with self.assertRaises(ValueError): s.validate_schedule(schedule)
        specs = s.training_specs(1); specs[0]["split"] = "calibration"
        with self.assertRaises(ValueError): s.validate_training_specs(specs)
        for value in (0, 257, True):
            with self.assertRaises(ValueError): s.training_specs(value)
        with self.assertRaises(ValueError): s.calibration_specs(2)
        with self.assertRaises(ValueError): s.evaluation_specs("final", 2)
        with self.assertRaises(ValueError): s.validate_evaluation_specs(s.evaluation_specs("final")[:-1], "final")

    def test_returns_are_defensive_copies(self):
        original = s.training_specs(1)
        copied = s.training_specs(1); copied[0]["configuration"]["max_rounds"] = 1
        self.assertEqual(original, s.training_specs(1))

    def prior_fixture(self, root, fingerprint="f" * 64):
        for name in s.PRIOR_RUNS:
            run = root / "runs" / name
            (run / "inputs").mkdir(parents=True)
            raw = json.dumps({"specs": [{"scenario_sha256": fingerprint}]}).encode()
            (run / "inputs/schedule.json").write_bytes(raw)
            (run / "manifest.json").write_text(json.dumps({"inputs": {"inputs/schedule.json": hashlib.sha256(raw).hexdigest()}}))
        path = root / "runs/orderbook-neural-pilot-gpu-v1/admission/calibration/cohort.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"specs": [{"scenario_sha256": fingerprint}]}))

    def test_preparation_binds_prior_bytes_and_rejects_causal_overlap(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); self.prior_fixture(root)
            schedule, evidence = s.prepare_schedule(root)
            self.assertEqual(evidence["schedule_sha256"], s.digest(schedule))
            self.assertEqual(len(evidence["prior_input_sha256"]), 9)
            self.assertFalse(evidence["old_rollout_regeneration"])
            self.assertEqual(evidence["old_audit_reruns"], 0)
            path = root / "runs" / s.PRIOR_RUNS[0] / "inputs/schedule.json"
            path.write_text("{}")
            with self.assertRaises(ValueError): s.prepare_schedule(root)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.prior_fixture(root, s.training_specs(1)[0]["causal_state_sha256"])
            with self.assertRaises(ValueError): s.prepare_schedule(root)


if __name__ == "__main__":
    unittest.main()
