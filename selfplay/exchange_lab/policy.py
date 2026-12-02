"""A language model that plays the exchange game by writing its orders as text.

The model reads the prompt for a turn and writes lines such as ``BUY 300 @ 2497
IOC`` until it emits the end-of-turn token. Learning is by the likelihood of an
answer: the model is trained to make a given answer's tokens more (or, with a
negative weight, less) likely after the prompt.

Model loading, adapters and checkpoints are shared with the order-book lab.
"""
from __future__ import annotations

import random
from typing import Any

import torch
import torch.nn.functional as F

from selfplay.exchange.text import render
from selfplay.orderbook_lab.config import PromptConfig
from selfplay.orderbook_lab.policy import LabelPolicy, load_checkpoint, save_checkpoint  # noqa: F401  (re-exported)

from .config import ModelConfig


class TextPolicy(LabelPolicy):
    def __init__(self, cfg: ModelConfig, seed: int = 0):
        super().__init__(cfg, PromptConfig(), seed)
        end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        stops = [t for t in (end, self.tokenizer.eos_token_id) if isinstance(t, int) and t >= 0]
        if not stops:
            raise ValueError("This tokenizer has no end-of-turn token")
        self.end_id = stops[0]                                  # written at the end of every training answer
        self.stop_ids = torch.tensor(sorted(set(stops)), device=self.device)

    # ----- text to tokens -----
    def encode(self, observation: dict[str, Any], last: list[dict[str, Any]] | None = None) -> list[int]:
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": render(observation, last)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) > self.cfg.max_prompt_tokens:
            raise ValueError(f"Prompt has {len(ids)} tokens; model.max_prompt_tokens is {self.cfg.max_prompt_tokens}")
        return ids

    def encode_answer(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False) + [self.end_id]

    def _left_pad(self, rows: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        """Left padding keeps every row's last token in the last column."""
        width = max(len(ids) for ids in rows)
        input_ids = torch.full((len(rows), width), self.pad_id, dtype=torch.long, device=self.device)
        mask = torch.zeros_like(input_ids)
        for row, ids in enumerate(rows):
            input_ids[row, width - len(ids):] = torch.tensor(ids, device=self.device)
            mask[row, width - len(ids):] = 1
        return input_ids, mask

    def _next_token_log_probs(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(self.head(hidden).float(), dim=-1)

    # ----- writing -----
    @torch.no_grad()
    def write(self, items: list[dict[str, Any]], rngs: list[random.Random], greedy: bool = False):
        """Write an answer for each item. Returns [(text, log-probability of that text), ...].

        Sampling draws one number per token from the item's own random stream, so
        an item's answer does not depend on which other items share its batch.
        """
        prompts = [self.encode(item["observation"], item.get("last")) for item in items]
        results: list[tuple[str, float] | None] = [None] * len(items)
        limit = self.cfg.max_new_tokens
        for group in self.batches([len(p) + limit for p in prompts], self.cfg.infer_batch_tokens):
            input_ids, mask = self._left_pad([prompts[i] for i in group])
            out = self.model.base_model(input_ids=input_ids, attention_mask=mask, use_cache=True)
            past, hidden = out.past_key_values, out.last_hidden_state[:, -1]
            rows = len(group)
            done = torch.zeros(rows, dtype=torch.bool, device=self.device)
            total = torch.zeros(rows, dtype=torch.float32, device=self.device)
            written: list[list[int]] = [[] for _ in group]
            for _ in range(limit):
                logp = self._next_token_log_probs(hidden)
                if greedy:
                    choice = logp.argmax(-1)
                else:
                    draws = torch.tensor([0.5 if done[row] else rngs[index].random() for row, index in enumerate(group)],
                                         dtype=logp.dtype, device=self.device)
                    choice = torch.searchsorted(logp.exp().cumsum(-1), draws[:, None])[:, 0].clamp(max=logp.shape[-1] - 1)
                total += torch.where(done, torch.zeros_like(total), logp.gather(1, choice[:, None])[:, 0])
                stopping = torch.isin(choice, self.stop_ids)
                for row in range(rows):
                    if not done[row] and not stopping[row]:
                        written[row].append(int(choice[row]))
                done |= stopping
                if bool(done.all()):
                    break
                mask = torch.cat([mask, torch.ones(rows, 1, dtype=mask.dtype, device=self.device)], dim=1)
                out = self.model.base_model(input_ids=choice[:, None], attention_mask=mask, past_key_values=past, use_cache=True)
                past, hidden = out.past_key_values, out.last_hidden_state[:, -1]
            for row, index in enumerate(group):
                results[index] = (self.tokenizer.decode(written[row], skip_special_tokens=True), float(total[row]))
        return results

    def writer(self, greedy: bool = False):
        return lambda items, rngs: self.write(items, rngs, greedy)

    # ----- learning -----
    def answer_log_probs(self, prompts: list[list[int]], answers: list[list[int]]) -> list[torch.Tensor]:
        """Log-probability of each answer token given the prompt and the answer so far, one tensor per row."""
        input_ids, mask = self._left_pad([p + a for p, a in zip(prompts, answers)])
        hidden = self.model.base_model(input_ids=input_ids, attention_mask=mask).last_hidden_state
        width = input_ids.shape[1]
        rows, positions, targets = [], [], []
        for row, answer in enumerate(answers):       # the token at column c is predicted from column c - 1
            rows += [row] * len(answer)
            positions += range(width - len(answer) - 1, width - 1)
            targets += answer
        logp = self._next_token_log_probs(hidden[rows, positions])
        chosen = logp[torch.arange(len(targets), device=self.device), torch.tensor(targets, device=self.device)]
        return list(chosen.split([len(answer) for answer in answers]))

    def gradient_step(self, examples: list[dict[str, Any]], optimizer: torch.optim.Optimizer, *,
                      grad_clip: float = 1.0) -> dict[str, float]:
        """One optimizer step on ``sum(-weight * log p(answer)) / answer tokens``.

        Each example is {"observation", "last", "text", "weight"}. Weight 1 with a
        teacher's answer is ordinary supervised learning.
        """
        prompts = [self.encode(e["observation"], e.get("last")) for e in examples]
        answers = [self.encode_answer(e["text"]) for e in examples]
        answer_tokens = sum(len(a) for a in answers)
        stats = {"loss": 0.0, "answer_nll": 0.0, "answer_logp": 0.0}
        optimizer.zero_grad(set_to_none=True)
        for group in self.batches([len(prompts[i]) + len(answers[i]) for i in range(len(examples))],
                                  self.cfg.train_batch_tokens):
            token_logps = self.answer_log_probs([prompts[i] for i in group], [answers[i] for i in group])
            sums = torch.stack([lp.sum() for lp in token_logps])
            weight = torch.tensor([float(examples[i].get("weight", 1.0)) for i in group], device=self.device)
            loss = -(weight * sums).sum() / answer_tokens
            loss.backward()                           # gradients accumulate across groups; one step at the end
            stats["loss"] += loss.item()
            stats["answer_nll"] += -sums.sum().item() / answer_tokens
            stats["answer_logp"] += sums.sum().item() / len(examples)
        params = list(self.trainable().values())
        stats["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(params, grad_clip))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        stats["tokens"] = float(sum(len(p) for p in prompts) + answer_tokens)
        stats["answer_tokens"] = float(answer_tokens)
        return stats
