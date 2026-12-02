"""Fresh CPU dataset/semantic diagnostic tests; no neural learning is claimed."""
from copy import deepcopy
import json
import unittest

from selfplay.orderbook_learning_v1.diagnostics import (
    SEED_RANGES, build_dataset, compare_permutation, digest, menu_permutation,
    quoted_edge, score_vector, signal_target, validate_dataset, validate_disjoint,
)


class OrderbookLearningDiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = build_dataset([160_000_000, 160_000_001], split="sft_train", max_rounds=3)

    def test_fresh_deterministic_dataset_and_json_round_trip(self):
        again = build_dataset([160_000_001, 160_000_000], split="sft_train", max_rounds=3)
        self.assertEqual(self.dataset, again)
        restored = json.loads(json.dumps(self.dataset))
        result = validate_dataset(restored)
        self.assertEqual((result["scenario_count"], result["decision_count"]), (2, 12))
        self.assertEqual(restored["manifest"]["model_calls"], 0)
        self.assertFalse(result["model_execution_performed"])

    def test_policy_requests_exclude_teacher_and_hidden_evidence(self):
        for row in self.dataset["rows"]:
            request = row["request"]
            self.assertEqual(set(request), {"episode_id", "environment", "scenario_family_id",
                                           "turn", "player", "observation", "actions",
                                           "menu_seed", "sample_seed"})
            self.assertEqual(request["environment"], "market")
            self.assertEqual(request["observation"]["player"], request["player"])
            for name in ("terminal_value", "private_signals", "schedule", "target_action", "returns"):
                self.assertNotIn(name, request["observation"])
                self.assertNotIn(name, request)
            self.assertEqual(row["target_action"], request["actions"][row["target_index"]])
        self.assertIn("initial_state", self.dataset["evidence"][0])
        self.assertIn("final_state", self.dataset["evidence"][0])

    def test_disjoint_splits_and_seed_ownership(self):
        datasets = [build_dataset([interval[0]], split=split, max_rounds=1)
                    for split, interval in SEED_RANGES.items()]
        report = validate_disjoint(datasets)
        self.assertEqual(report["scenario_count"], 6)
        self.assertEqual(report["seed_count"], 6)
        with self.assertRaises(ValueError):
            build_dataset([160_000_000], split="validation")
        with self.assertRaises(ValueError):
            build_dataset([160_000_000, 160_000_000], split="sft_train")
        with self.assertRaises(ValueError):
            build_dataset([121_000_000], split="sft_train")
        with self.assertRaises(ValueError):
            validate_disjoint([datasets[0], datasets[0]])

    def test_teacher_target_is_semantic_across_permutations(self):
        for row in self.dataset["rows"]:
            request = row["request"]
            target_positions = set()
            for index in range(4):
                variant = menu_permutation(request, index)
                transformed = variant["request"]
                self.assertEqual(signal_target(transformed), row["target_action"])
                self.assertEqual(transformed["observation"], request["observation"])
                self.assertEqual(transformed["sample_seed"], request["sample_seed"])
                target_positions.add(transformed["actions"].index(row["target_action"]))
            self.assertEqual(len(target_positions), min(4, len(request["actions"])))

    def test_comparison_aligns_semantics_and_exposes_label_preference(self):
        request = self.dataset["rows"][0]["request"]
        variant = menu_permutation(request, 1)
        width = len(request["actions"])
        original = [0.] * width; original[0] = 1.
        semantic = [original[i] for i in variant["permuted_to_reference"]]
        invariant = compare_permutation(request, original, variant, semantic)
        self.assertEqual(invariant["total_variation"], 0.)
        self.assertEqual(invariant["semantic_probabilities_in_reference_order"], original)
        label_fixed = compare_permutation(request, original, variant, original)
        self.assertEqual(label_fixed["total_variation"], 1.)
        changed = deepcopy(variant)
        changed["request"]["observation"]["private_signal"] += 1
        with self.assertRaises(ValueError):
            compare_permutation(request, original, changed, semantic)
        changed = deepcopy(variant); changed["permuted_to_reference"][0] = changed["permuted_to_reference"][1]
        with self.assertRaises(ValueError):
            compare_permutation(request, original, changed, semantic)

    def test_probability_metrics_are_normalized_and_economically_labeled(self):
        row = self.dataset["rows"][0]
        width = len(row["request"]["actions"])
        probabilities = [0.] * width; probabilities[row["target_index"]] = 1.
        metrics = score_vector(row, probabilities)
        self.assertEqual(metrics["teacher_probability"], 1.)
        self.assertTrue(metrics["teacher_is_probability_maximizer"])
        self.assertEqual(metrics["entropy"], 0.)
        self.assertIn("not realized profit", metrics["edge_caveat"])
        self.assertIsNone(quoted_edge(row["request"], {"type": "hold"}))
        for bad in ([1.] * width, [float("nan")] * width, [-1.] + [0.] * (width - 1), [1.]):
            with self.assertRaises(ValueError):
                score_vector(row, bad)

    def test_hidden_observation_fields_and_target_changes_are_rejected(self):
        changed = deepcopy(self.dataset)
        changed["rows"][0]["request"]["observation"]["terminal_value"] = 100
        with self.assertRaises(ValueError):
            signal_target(changed["rows"][0]["request"])
        changed = deepcopy(self.dataset)
        changed["rows"][0]["target_index"] = -1
        changed["manifest"]["rows_sha256"] = digest(changed["rows"])
        with self.assertRaises(ValueError):
            validate_dataset(changed)


if __name__ == "__main__":
    unittest.main()
