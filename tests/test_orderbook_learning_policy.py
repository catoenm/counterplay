"""CPU contract tests using tiny synthetic tensors; no pretrained model or GPU.

These tests establish arithmetic and lifecycle behavior only, not neural
learnability, economic performance, native CUDA correctness, or cloud readiness.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from selfplay.orderbook_learning_v1 import policy
if torch is not None:
    from tests.test_arena_mixed_cuda_policy import fixture as old_fixture, request
else:
    def request(episode="e", seed=10, extra=""):
        return {"observation": {"state": extra or "public"}, "actions": [{"move": i} for i in range(3)],
                "environment": "market", "episode_id": episode, "sample_seed": seed}


def fixture(role="learner", **overrides):
    obj = old_fixture(role)
    obj.__class__ = policy.OrderbookLearningPolicy
    obj.config = policy.default_config(model_index_sha256="a"*64,
                                       tokenizer_files_sha256="b"*64, **overrides)
    obj.optimizer = torch.optim.Adam(obj.parameters.values(), lr=obj.config["learning_rate"])
    obj._initialize_identity()
    obj._supervised_attempted_versions = set()
    return obj


def examples(count=4, split="sft_train"):
    return [{"example_id": f"example-{i}", "split": split,
             "request": request(episode=f"fresh-{i}", seed=100+i, extra="fresh observation "*(i%3+1)),
             "target_action": {"move": i%3}} for i in range(count)]


class PureLearningPolicyTests(unittest.TestCase):
    def test_new_config_and_unchanged_numerical_contract(self):
        cfg = policy.default_config()
        self.assertEqual(cfg["study"], policy.STUDY)
        self.assertEqual(cfg["likelihood_tolerance"], .002)
        for key, value in (("study", None), ("learning_arm", "old_selfplay"),
                           ("environment_weights", {"maze": 1.0}), ("likelihood_tolerance", .003)):
            bad = deepcopy(cfg); bad[key] = value
            with self.assertRaises(ValueError):
                policy.validate_config(bad)

    def test_target_is_semantic_and_validation_data_cannot_train(self):
        data = examples(1)
        data[0]["request"]["actions"].reverse()
        self.assertEqual(policy.supervised_targets(data), [2])
        data[0]["target_index"] = 0
        with self.assertRaisesRegex(ValueError, "index differs"):
            policy.supervised_targets(data)
        for split in ("validation", "test", "diagnostic", "calibration", "economics"):
            with self.subTest(split=split), self.assertRaises(ValueError):
                policy.supervised_targets(examples(1, split))
        for bad in ([*examples(1), *examples(1)], []):
            with self.assertRaises(ValueError): policy.supervised_targets(bad)
        data = examples(1); data[0]["request"]["terminal_value"] = 105
        with self.assertRaisesRegex(ValueError, "hidden terminal"):
            policy.supervised_targets(data)

    def test_probability_change_math_uses_full_legal_distribution(self):
        result = policy.probability_change([[math.log(.25), math.log(.75)]],
                                           [[math.log(.5), math.log(.5)]], [0])
        self.assertAlmostEqual(result["mean_total_variation"], .25)
        self.assertAlmostEqual(result["mean_target_probability_before"], .25)
        self.assertAlmostEqual(result["mean_target_probability_after"], .5)
        self.assertLess(result["mean_cross_entropy_after"], result["mean_cross_entropy_before"])
        for vector in ([float("nan"), 0], [0, 0], [10000, 0], []):
            with self.assertRaises(ValueError): policy.validate_vector(vector, len(vector))


@unittest.skipUnless(torch is not None, "Tiny CPU tensor lifecycle tests require torch; no neural evidence")
class LearningPolicyTests(unittest.TestCase):
    def setUp(self):
        self.cuda_rng = [torch.get_rng_state().clone()]
        self.patches = [patch.object(torch.cuda, "get_rng_state_all",
                                    side_effect=lambda: [x.clone() for x in self.cuda_rng]),
                        patch.object(torch.cuda, "set_rng_state_all",
                                     side_effect=lambda x: self.cuda_rng.__setitem__(slice(None),
                                                                                  [y.clone() for y in x]))]
        for p in self.patches:
            p.start(); self.addCleanup(p.stop)
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)

    def bound(self, **kwargs):
        obj = fixture(**kwargs)
        obj.save_checkpoint(Path(self.temp.name)/f"base-{id(obj)}", version=0)
        return obj

    def gate(self, obj, data):
        return obj.score_likelihood_gate(obj.score_requests([e["request"] for e in data], obj.binding))

    def test_scores_have_full_vectors_no_samples_and_preserve_state(self):
        obj = self.bound(); before = obj._state_identity()
        with patch.object(obj, "choose", side_effect=AssertionError("Scoring must not sample")):
            score = obj.score_requests([e["request"] for e in examples()], obj.binding)
        self.assertEqual(obj._state_identity(), before)
        self.assertEqual(score["sampled_actions"], 0)
        self.assertEqual(score["work_counts"], {"forward_requests": 4, "backward_requests": 0})
        self.assertTrue(all(len(r["log_probs"]) == 3 for r in score["rows"]))
        gate = obj.score_likelihood_gate(score)
        self.assertTrue(gate["passed"]); self.assertEqual(len(gate["records"]), 8)
        self.assertEqual(gate["tolerance"], .002)
        self.assertEqual(obj._state_identity(), before)

    def test_gate_rejects_changed_provenance_and_failed_vector(self):
        obj = self.bound(); data = examples()
        score = obj.score_requests([e["request"] for e in data], obj.binding)
        bad = deepcopy(score); bad["rows"][0]["request"]["input_ids"] = [999]
        with self.assertRaises(ValueError): obj.score_likelihood_gate(bad)
        bad = deepcopy(score); bad["rows"][0]["log_probs"] = [math.log(.8), math.log(.1), math.log(.1)]
        rejected = obj.score_likelihood_gate(bad)
        self.assertFalse(rejected["passed"])
        with self.assertRaisesRegex(ValueError, "full-vector score gate"):
            obj.supervised_step(data, obj.binding, rejected)
        self.assertEqual(obj._optimizer_identity()["step"], 0)

    def test_invalid_score_vector_survives_as_unrepaired_failure_evidence(self):
        obj = self.bound(); source = deepcopy(obj.binding)
        malformed = torch.tensor([[float("nan"), float("inf"), -float("inf")]])
        with patch.object(obj, "log_probs", return_value=malformed):
            with self.assertRaisesRegex(ValueError, "Finite normalized"):
                obj.score_requests([examples(1)[0]["request"]], source)
        failure = json.loads(json.dumps(obj.last_failure, allow_nan=False))
        self.assertEqual(failure["raw_log_probs"], [{"nonfinite_float": "nan"},
                                                   {"nonfinite_float": "inf"},
                                                   {"nonfinite_float": "-inf"}])
        self.assertEqual(failure["binding"], source)
        self.assertEqual(obj._optimizer_identity()["step"], 0)

    def test_stale_gate_cannot_train_after_state_changes(self):
        obj = self.bound(); data = examples(); gate = self.gate(obj, data)
        gate = json.loads(json.dumps(gate, allow_nan=False))
        self.assertEqual(obj._supervised_gate(data, gate)[1], [0, 1, 2, 0])
        gate["state_after"]["supervised_attempted_versions"] = [1]
        gate["state_before"] = deepcopy(gate["state_after"])
        with self.assertRaisesRegex(ValueError, "full-vector score gate"):
            obj.supervised_step(data, obj.binding, gate)
        self.assertEqual(obj._optimizer_identity()["step"], 0)

    def test_training_and_post_step_nan_preserve_nested_numerical_evidence(self):
        for fail_call, expected_step, context in ((1, 0, "supervised_train"),
                                                  (3, 1, "no_grad_scoring")):
            with self.subTest(context=context):
                obj = self.bound(); data = examples(4); gate = self.gate(obj, data)
                source = deepcopy(obj.binding); original = obj.log_probs; calls = []

                def observed(batch):
                    calls.append(len(batch)); actual = original(batch)
                    if len(calls) == fail_call:
                        actual = actual.clone(); actual[0, 0] = float("nan")
                    return actual

                with patch.object(obj, "log_probs", side_effect=observed):
                    with self.assertRaisesRegex(ValueError, "Finite normalized"):
                        obj.supervised_step(data, source, gate)
                failure = json.loads(json.dumps(obj.last_failure, allow_nan=False))
                raw = failure["numerical_failure"]
                self.assertEqual(raw["context"], context)
                self.assertEqual(raw["raw_log_probs"][0], {"nonfinite_float": "nan"})
                self.assertEqual(len(raw["raw_log_probs"]), 3)
                self.assertEqual(obj._optimizer_identity()["step"], expected_step)
                self.assertEqual(failure["optimizer_step_attempted"], expected_step == 1)
                self.assertEqual(failure["optimizer_steps"], None if expected_step else 0)
                self.assertTrue(obj.poisoned)
                with self.assertRaises(ValueError): obj.supervised_step(data, source, gate)

    def test_one_supervised_step_publishes_new_bound_checkpoint(self):
        obj = self.bound(learning_rate=.001); data = examples(4)
        # One repeated teacher gives a known local CE direction in this tiny fixture.
        for e in data: e["target_action"] = {"move": 0}
        source = deepcopy(obj.binding); gate = self.gate(obj, data)
        before_rng = torch.get_rng_state().clone()
        report = obj.supervised_step(data, source, gate)
        self.assertEqual(report["optimizer_steps"], 1)
        self.assertEqual((report["adam_step_before"], report["adam_step_after"]), (0, 1))
        self.assertGreater(report["parameter_delta_l2"], 0)
        self.assertLess(report["probability_change"]["mean_cross_entropy_after"],
                        report["probability_change"]["mean_cross_entropy_before"])
        self.assertEqual(report["work_counts"], {"forward_requests": 8, "backward_requests": 4})
        self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))
        self.assertIsNone(obj.binding); self.assertEqual(obj.pending_version, 1)
        with self.assertRaises(ValueError): obj.score_requests([data[0]["request"]], source)
        folder = Path(self.temp.name)/"cycle1"
        state = obj.save_checkpoint(folder, version=1)
        self.assertEqual(state["step"], 1); self.assertEqual(obj.binding["version"], 1)
        actor = fixture(role="actor", learning_rate=.001)
        actor.load_checkpoint(folder, state["files"])
        self.assertEqual(actor.binding, obj.binding)
        with self.assertRaises(ValueError): obj.supervised_step(data, source, gate)

    def test_actor_or_rl_arm_cannot_apply_supervised_update(self):
        for kwargs in ({"role": "actor"}, {"learning_arm": "fixed_opponent_rl"}):
            obj = self.bound(**kwargs)
            with self.assertRaisesRegex(ValueError, "supervised-control learner"):
                obj.supervised_step(examples(), obj.binding, {})
        obj = self.bound()
        with self.assertRaisesRegex(ValueError, "cannot consume"):
            obj.train_cohort([], obj.binding, {})

    def test_post_step_failure_is_poisoned_and_cannot_be_retried(self):
        obj = self.bound(); data = examples(); gate = self.gate(obj, data)
        source = deepcopy(obj.binding)
        with patch.object(obj, "_score_prepared", side_effect=RuntimeError("Synthetic post-step fault")):
            with self.assertRaises(RuntimeError): obj.supervised_step(data, source, gate)
        self.assertTrue(obj.poisoned); self.assertEqual(obj._optimizer_identity()["step"], 1)
        self.assertIsNone(obj.last_failure["optimizer_steps"])
        with self.assertRaises(ValueError): obj.supervised_step(data, source, gate)
        with self.assertRaises(ValueError): obj.save_checkpoint(Path(self.temp.name)/"bad", version=1)

    def test_calibration_profile_restores_every_model_state_and_consumes_attempt(self):
        obj = self.bound(); data = examples(32, "calibration"); gate = self.gate(obj, data)
        before = obj._state_identity()
        report = obj.supervised_profile(data, obj.binding, gate, Path(self.temp.name)/"temporary-profile")
        self.assertTrue(report["passed"]); self.assertTrue(report["state_restored"])
        self.assertEqual(report["temporary_optimizer_steps"], 1)
        self.assertEqual(report["retained_optimizer_steps"], 0)
        self.assertEqual(report["temporary_checkpoint"]["optimizer_step"], 1)
        self.assertEqual(obj._state_identity(), before)
        self.assertEqual(obj._supervised_attempted_versions, set())
        with self.assertRaisesRegex(ValueError, "One fresh-base"):
            obj.supervised_profile(data, obj.binding, gate)
        training = examples(4); result = obj.supervised_step(training, obj.binding, self.gate(obj, training))
        self.assertEqual(result["adam_step_after"], 1)

    def test_profile_failure_restores_but_poisoned_attempt_stays_spent(self):
        obj = self.bound(); data = examples(32, "calibration"); gate = self.gate(obj, data)
        before = obj._state_identity()
        with patch.object(obj, "_score_prepared", side_effect=RuntimeError("Synthetic profile post-step fault")):
            report = obj.supervised_profile(data, obj.binding, gate)
        self.assertFalse(report["passed"]); self.assertTrue(report["state_restored"])
        self.assertEqual(obj._state_identity(), before); self.assertTrue(obj.poisoned)
        with self.assertRaises(ValueError): obj.supervised_profile(data, obj.binding, gate)


if __name__ == "__main__":
    unittest.main()
