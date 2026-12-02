import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import gamekit_thinking_results as results
from selfplay.gamekit import engine, named
from selfplay.gamekit.run import point_name


class Tokenizer:
    def apply_chat_template(self, *args, **kwargs):
        return "prompt"

    def __call__(self, *args, **kwargs):
        return {"input_ids": [12, 34]}

    def decode(self, *args, **kwargs):
        return ""


class ThinkingResponseLengths(unittest.TestCase):
    def test_context_cutoffs_only_affect_comparisons_that_include_them(self):
        labels = results.LABELS
        contexts = {label: 10000 for label in labels}
        contexts["original"] = 5000
        outcomes = {label: {mode: {g: {"truncated": float((label, mode) == ("original", "on"))}
                                   for g in results.TARGETS} for mode in results.MODES} for label in labels}
        original = ("original", *labels[2:])
        warm = ("warm", *labels[2:])
        self.assertTrue(results.unequal_context_truncation(contexts, outcomes, original, "on"))
        self.assertFalse(results.unequal_context_truncation(contexts, outcomes, original, "off"))
        self.assertFalse(results.unequal_context_truncation(contexts, outcomes, warm, "on"))

        cut = {"resolved": False, "replicated_pattern": "joint_gain", "unequal_context_truncation": True}
        gain = {"resolved": True, "replicated_pattern": "joint_gain"}
        split = {"resolved": True, "replicated_pattern": "poker_up_dice_down"}
        def decision(off, on):
            return results.continuation_decision({"off": {"warm": off}, "on": {"warm": on}})
        self.assertEqual(decision(gain, cut), "joint_gain_in_a_mode")
        self.assertEqual(decision(cut, split), "focused_training_indicated")
        self.assertEqual(decision(cut, cut), "inconclusive_unequal_context_truncation")

    def test_paired_checkpoints_may_have_different_runtime_windows(self):
        receipts = {"warm": {"max_tokens": None, "context": 4000},
                    "final": {"max_tokens": None, "context": 8000}}
        self.assertEqual(results.length_policy(receipts, legacy=False), ({"warm": 4000, "final": 8000}, None))
        historical = {"warm": {"max_tokens": 2048, "context": 3072}}
        self.assertEqual(results.length_policy(historical, legacy=True), ({"warm": 3072}, 2048))
        with self.assertRaises(ValueError):
            results.length_policy(historical, legacy=False)

    def test_context_exhaustion_uses_the_space_after_the_prompt(self):
        table = named.GAMES["kuhn"]()
        tokenizer = Tokenizer()
        context = 3000
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "on").mkdir()
            for count in (context - 2, 2048):
                token_ids = [1] * count
                with gzip.open(folder / "on" / "kuhn.jsonl.gz", "wt") as stream:
                    for i, point in enumerate(engine.infosets(table.game)):
                        reply = {"seed": 8120000 + i * 100, "finish_reason": "length", "finished": False,
                                 "token_ids": token_ids, "tokens": count, "text": "", "action": None,
                                 "status": "truncated", "output_token_ids_sha256": results.id_digest(token_ids)}
                        prompt = table.show(point, "brief")
                        signature, length = results.prompt_signature(tokenizer, prompt, "on")
                        row = {"point": point_name(table.game, point), "prompt": prompt, "prompt_tokens": length,
                               "prompt_ids_sha256": signature, "replies": [reply]}
                        stream.write(json.dumps(row) + "\n")
                args = (folder, table, 1, "on", 0, tokenizer, 0, {}, context, None)
                if count == context - 2:
                    _, stats = results.load_actions(*args)
                    self.assertEqual(stats["truncated"], 1)
                    self.assertEqual(stats["mean_output_tokens"], count)
                else:
                    with self.assertRaisesRegex(ValueError, "before exhausting"):
                        results.load_actions(*args)
