import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import gamekit_thinking_eval as worker


class ThinkingEvaluation(unittest.TestCase):
    def test_normal_answer_can_arrive_beyond_the_old_cap(self):
        table, _ = worker.panel()[0]
        point = worker.engine.infosets(table.game)[0]
        prompt = [1] * 1200
        response = [2] * 3000 + [3]
        tokenizer = Mock(eos_token_id=3, return_value={"input_ids": prompt})
        tokenizer.apply_chat_template.return_value = "<|im_start|>assistant\n<think>\n"
        tokenizer.decode.return_value = "my reasoning</think>\nAction: CALL"
        completion = SimpleNamespace(token_ids=response, finish_reason="stop", stop_reason=None)
        llm = Mock(model_config=SimpleNamespace(max_model_len=8192))
        llm.generate.return_value = [SimpleNamespace(prompt_token_ids=prompt, outputs=[completion])]

        with tempfile.TemporaryDirectory() as tmp, patch.object(worker.engine, "infosets", return_value=[point]), \
                patch.dict(sys.modules, {"vllm": SimpleNamespace(SamplingParams=SimpleNamespace)}):
            folder = Path(tmp)
            stats = worker.evaluate_game(llm, tokenizer, 0, table, 1, True, folder)
            with gzip.open(folder / stats["file"], "rt") as stream:
                reply = json.loads(next(stream))["replies"][0]

        sampling, = llm.generate.call_args.kwargs["sampling_params"]
        self.assertIsNone(sampling.max_tokens)
        self.assertEqual(sampling.stop_token_ids, [tokenizer.eos_token_id])
        self.assertEqual(reply["status"], "valid")
        self.assertEqual(reply["tokens"], 3001)
        self.assertEqual(reply["token_ids"], response)

    def test_prompt_must_leave_space_for_an_answer(self):
        tokenizer = Mock(return_value={"input_ids": [1, 2, 3]})
        tokenizer.apply_chat_template.return_value = "<|im_start|>assistant\n<think>\n"
        self.assertEqual(worker.prompt_ids(tokenizer, "move?", True, 4), [1, 2, 3])
        with self.assertRaisesRegex(ValueError, "leaves no space"):
            worker.prompt_ids(tokenizer, "move?", True, 3)
