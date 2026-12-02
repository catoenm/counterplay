"""Asking a model for answers during a training run: one interface over the trainer's engine and a plain model.

A sampler is ``sample(prompts, thinking=..., max_tokens=..., temperature=..., seed=...)`` and returns, per
prompt, ``{"text", "tokens", "finished"}``. ``text`` is the whole reply, reasoning included; ``finished`` is
false when the reply ran out of room. Leave ``seed`` as None when the same prompt is asked several times for
different samples: a fixed seed would give every copy the same reply.
"""
from __future__ import annotations

from typing import Any


def _prompt_ids(tokenizer: Any, prompts: list[str], thinking: bool) -> list[list[int]]:
    texts = [tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=thinking) for prompt in prompts]
    return [tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts]


def engine_sampler(trainer: Any, tokenizer: Any):
    """Answers from the inference engine a GRPO trainer keeps beside the model (vLLM, in the same process).
    The engine is first given the trainer's current weights, exactly as the trainer does before it samples."""
    def sample(prompts: list[str], *, thinking: bool, max_tokens: int, temperature: float = 0.0,
               seed: int | None = None) -> list[dict[str, Any]]:
        from vllm import SamplingParams
        if not prompts:
            return []
        if trainer.state.global_step != trainer._last_loaded_step:
            trainer.vllm_generation.sync_weights()
            trainer._last_loaded_step = trainer.state.global_step
        params = SamplingParams(n=1, temperature=temperature, top_p=1.0, max_tokens=max_tokens,
                                stop_token_ids=[tokenizer.eos_token_id],      # the end of a turn, also when it is not the engine's own
                                **({} if seed is None else {"seed": seed}))
        outputs = trainer.vllm_generation.llm.generate([{"prompt_token_ids": ids} for ids in _prompt_ids(tokenizer, prompts, thinking)],
                                                       sampling_params=params, use_tqdm=False)
        replies = []
        for output in outputs:
            first = output.outputs[0]
            ids = [i for i in first.token_ids if i != tokenizer.eos_token_id]
            replies.append({"text": tokenizer.decode(ids, skip_special_tokens=False), "tokens": len(first.token_ids),
                            "finished": first.finish_reason == "stop"})
        return replies
    return sample


def model_sampler(model: Any, tokenizer: Any, batch: int = 16):
    """Answers from a model held in memory with plain generation: for tests and for runs without the engine."""
    def sample(prompts: list[str], *, thinking: bool, max_tokens: int, temperature: float = 0.0,
               seed: int | None = None) -> list[dict[str, Any]]:
        import torch
        device = next(model.parameters()).device
        side, was_training = tokenizer.padding_side, model.training
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.eval()
        replies = []
        try:
            if seed is not None:
                torch.manual_seed(seed)
            all_ids = _prompt_ids(tokenizer, prompts, thinking)
            for start in range(0, len(all_ids), batch):
                chunk = all_ids[start:start + batch]
                width = max(len(ids) for ids in chunk)
                input_ids = torch.tensor([[tokenizer.pad_token_id] * (width - len(ids)) + ids for ids in chunk], device=device)
                mask = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids in chunk], device=device)
                with torch.no_grad():
                    out = model.generate(input_ids=input_ids, attention_mask=mask, max_new_tokens=max_tokens,
                                         do_sample=temperature > 0, temperature=temperature if temperature > 0 else None,
                                         pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
                for row in out[:, width:]:
                    ids = row.tolist()
                    ended = tokenizer.eos_token_id in ids
                    ids = ids[:ids.index(tokenizer.eos_token_id)] if ended else [i for i in ids if i != tokenizer.pad_token_id]
                    replies.append({"text": tokenizer.decode(ids, skip_special_tokens=False), "tokens": len(ids) + int(ended),
                                    "finished": ended})
        finally:
            tokenizer.padding_side = side
            model.train(was_training)
        return replies
    return sample
