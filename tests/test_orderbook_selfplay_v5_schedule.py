"""Only new schedule generation and synthetic prior-input fixtures; no old audit."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from selfplay.orderbook_selfplay_v5 import schedule as s
from selfplay.orderbook_selfplay_v5.model import MODEL


class ScheduleTests(unittest.TestCase):
    def test_fixed_workload_and_fresh_disjoint_full_scenarios(self):
        schedule = s.selfplay_schedule()
        checked = s.validate_schedule(schedule)
        self.assertEqual(checked["retained_optimizer_steps"], 256)
        self.assertEqual(schedule["model"], MODEL)
        self.assertEqual(checked["training_decisions_per_update"], 1024)
        self.assertEqual(checked["training_games_per_update"], 2)
        self.assertEqual(checked["terminal_trajectories_per_update"], 8)
        self.assertTrue(all(stage["specs"][0]["learner_seats"] == [0,1,2,3] for stage in schedule["training"]))
        self.assertTrue(all(stage["specs"][0]["configuration"]["max_rounds"] == 128 for stage in schedule["training"]))
        self.assertEqual(checked["training_games"], 512)
        self.assertEqual(checked["training_learner_decisions"], 262144)
        self.assertEqual(checked["rounds_per_game"], 128)
        self.assertEqual(checked["calibration_native_decisions"], 1024)
        self.assertEqual(checked["evaluation_calibration_native_decisions"], 2048)
        self.assertEqual(checked["maximum_development_native_decisions"], 20480)
        self.assertEqual(checked["final_native_decisions"], 32768)
        self.assertEqual(schedule["development_versions"], [0, 16, 64, 128, 256])
        self.assertEqual(schedule["final_versions"], [0, "latest_at_stopping_rule"])
        self.assertEqual((len(schedule["development_specs"]), len(schedule["final_specs"])), (32, 128))
        self.assertEqual(checked["scenario_counts"], {"train": 512, "calibration": 2,
            "evaluation_calibration": 2, "development": 4, "final": 16})
        self.assertFalse(schedule["fixed_endpoint"]["checkpoint_selection"])
        self.assertFalse(schedule["fixed_endpoint"]["performance_based_stopping"])
        self.assertEqual(len(set(schedule["replay_episode_ids"])), 2)
        self.assertTrue(set(schedule["replay_episode_ids"]) <= {r["episode_id"] for r in schedule["final_specs"]})

    def test_one_prescribed_profile_and_one_distinct_eval_calibration(self):
        training = [s.calibration_specs(i) for i in (1,)]
        evaluation = [s.evaluation_specs("calibration", i) for i in (1,)]
        self.assertTrue(all(len(rows) == 2 for rows in training))
        self.assertTrue(all(len(rows) == 16 for rows in evaluation))
        self.assertEqual(len({r["scenario_sha256"] for rows in training for r in rows}), 2)
        self.assertEqual(len({r["scenario_sha256"] for rows in evaluation for r in rows}), 2)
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
        specs = [spec for index in range(1, 5) for spec in s.training_specs(index)]
        with self.assertRaises(ValueError): s.validate_training_specs(specs)
        for value in (0, 257, True):
            with self.assertRaises(ValueError): s.training_specs(value)
        with self.assertRaises(ValueError): s.calibration_specs(2)
        with self.assertRaises(ValueError): s.evaluation_specs("final", 2)
        with self.assertRaises(ValueError): s.validate_evaluation_specs(s.evaluation_specs("final")[:-1], "final")
        for horizon in (64,256):
            specs=s.training_specs(1)
            specs[0]["configuration"]["max_rounds"]=horizon
            with self.subTest(horizon=horizon),self.assertRaises(ValueError):
                s.validate_training_specs(specs)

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
            self.assertEqual(len(evidence["prior_input_sha256"]), 11)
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
