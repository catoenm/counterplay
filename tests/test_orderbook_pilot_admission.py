from copy import deepcopy
from pathlib import Path
import random
import unittest

from selfplay.arena.orderbook_v2 import OrderBookEnvV2
from selfplay.arena_mixed_scalar.cuda_policy import action_prompt
from selfplay.orderbook_pilot.admission import build_context_bound, timing_gate


TOKENIZER = Path(__file__).resolve().parents[1] / "runs/arena-mixed-preflight-v1/tokenizer"


class AdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.bound = build_context_bound(TOKENIZER)
        cls.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True, trust_remote_code=False)

    def inputs(self):
        maximum = self.bound["maximum_input_tokens"]
        profile = {"passed": True, "state_restored": True, "state_before": {"adam": 0},
            "state_after": {"adam": 0}, "retained_optimizer_steps": 0,
            "temporary_optimizer_steps": 1, "decisions": 32, "input_tokens": [maximum]*32,
            "elapsed_seconds": 40., "gate_elapsed_seconds": 10., "checkpoint_seconds": 7.,
            "temporary_update": {"optimizer_steps": 1, "transitions": 32, "parameter_delta_l2": .01},
            "temporary_checkpoint": {"optimizer_step": 1}}
        samples = [{"elapsed_seconds": .1, "input_tokens": maximum} for _ in range(64)]
        budget = {"aggregate_started_at": "2026-11-11T12:00:00Z", "checked_at": "2026-11-11T12:10:00Z",
            "hard_stop": "2026-11-11T17:00:00Z", "gpu_hourly_rate": 5.29,
            "guard_hourly_rate": .14, "storage_hourly_rate": .025297619047619048,
            "admission_spent_usd": 1., "max_checkpoint_load_seconds": 1.}
        return profile, samples, deepcopy(self.bound), budget

    def test_complete_grammar_bound_and_real_views(self):
        maximum = self.bound["maximum_input_tokens"]
        self.assertLessEqual(self.bound["envelope_actual_tokens_descriptive_only"], maximum)
        self.assertLess(maximum, self.bound["conservative_byte_word_bound"])
        self.assertGreater(self.bound["grammar_envelopes_checked"], 10000)
        rng = random.Random(17)
        for seed in range(120_000_000, 120_000_008):
            env = OrderBookEnvV2(seed)
            while not env.done:
                actions = {}
                for player in (0, 1):
                    view = env.observation(player); view["role_count"] = 2
                    menu = env.legal_actions(player); rng.shuffle(menu)
                    prompt = action_prompt(view, menu, list("ABCDEFGHIJKLMN"))
                    rendered = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                        tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    ids = self.tokenizer.encode(rendered, add_special_tokens=False)
                    self.assertIsInstance(ids, list)
                    self.assertTrue(all(type(token) is int for token in ids))
                    self.assertLessEqual(len(ids), maximum)
                    actions[player] = rng.choice(menu)
                env.step(actions)

    def test_full_work_and_margin_are_charged(self):
        result = timing_gate(*self.inputs())
        self.assertTrue(result["passed"])
        expected = 1.5 * (3072*.1 + 512*50/32 + 900 + 50)
        self.assertAlmostEqual(result["main_seconds_with_margin"], expected)
        self.assertEqual(result["required_remaining_seconds"], expected + 1800)

    def test_quadratic_bound_not_empirical_max(self):
        args = list(self.inputs())
        args[0]["input_tokens"] = [self.bound["maximum_input_tokens"]//2]*32
        args[1] = [{"elapsed_seconds": .1, "input_tokens": self.bound["maximum_input_tokens"]//2} for _ in range(64)]
        larger = timing_gate(*args)
        baseline = timing_gate(*self.inputs())
        self.assertGreater(larger["sample_decision_seconds"], 4*baseline["sample_decision_seconds"] - .001)
        self.assertGreater(larger["learner_decision_seconds"], baseline["learner_decision_seconds"]*3.99)

    def test_missing_rows_and_unrestored_probe_rejected(self):
        for field, value in [("input_tokens", [12]), ("temporary_optimizer_steps", 0),
                             ("state_after", {"adam": 1}), ("retained_optimizer_steps", 1)]:
            args = list(self.inputs()); args[0][field] = value
            with self.assertRaises(ValueError): timing_gate(*args)
        args = list(self.inputs()); args[1].pop()
        with self.assertRaises(ValueError): timing_gate(*args)

    def test_context_overflow_and_nonfinite_timing_rejected(self):
        args = list(self.inputs()); args[1][0]["input_tokens"] += 1
        with self.assertRaises(ValueError): timing_gate(*args)
        for value in (float("nan"), float("inf"), -1, 0):
            args = list(self.inputs()); args[1][0]["elapsed_seconds"] = value
            with self.assertRaises(ValueError): timing_gate(*args)

    def test_caps_and_immutable_deadline(self):
        args = list(self.inputs()); args[1][0]["elapsed_seconds"] = 20
        result = timing_gate(*args)
        self.assertFalse(result["passed"])
        self.assertIn("main_dollar_cap", result["failure_reasons"])
        self.assertIn("immutable_aggregate_deadline", result["failure_reasons"])
        args = list(self.inputs()); args[3]["hard_stop"] = "2026-11-11T17:00:01Z"
        with self.assertRaises(ValueError): timing_gate(*args)
        args = list(self.inputs()); args[3]["admission_spent_usd"] = 6.01
        self.assertIn("admission_dollar_cap", timing_gate(*args)["failure_reasons"])


if __name__ == "__main__":
    unittest.main()
