"""A language model that picks one legal action by scoring single-token labels.

The model reads the prompt once; the logits of the label tokens (A, B, C, ...)
at the final position, restricted to the legal actions, are the policy. Nothing
is generated, so one decision costs one forward pass.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path
import random
from typing import Any, Iterator

import torch
from torch import nn
import torch.nn.functional as F

from .config import ModelConfig, PromptConfig
from .prompt import LABELS, render

TOY_TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank update kept in float32."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        update = F.linear(F.linear(x.to(self.lora_a.dtype), self.lora_a), self.lora_b) * self.scale
        return out + update.to(out.dtype)


def add_lora(model: nn.Module, cfg: ModelConfig) -> int:
    """Wrap the targeted linear layers in the last ``lora_layers`` blocks. Returns how many were wrapped."""
    blocks = list(model.base_model.layers)
    wrapped = 0
    for block in blocks[-cfg.lora_layers:] if cfg.lora_layers else blocks:
        for name, module in list(block.named_modules()):
            if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in cfg.lora_targets:
                parent = block.get_submodule(name.rsplit(".", 1)[0]) if "." in name else block
                setattr(parent, name.rsplit(".", 1)[-1], LoRALinear(module, cfg.lora_rank, cfg.lora_alpha))
                wrapped += 1
    if not wrapped:
        raise ValueError(f"No linear layers named {cfg.lora_targets} were found to adapt")
    return wrapped


def _toy(seed: int):
    """A tiny random Qwen3-shaped model with a byte-level tokenizer; needs no download."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    vocab = {"<pad>": 0, "<|im_start|>": 1, "<|im_end|>": 2}
    for symbol in sorted(pre_tokenizers.ByteLevel.alphabet()):
        vocab[symbol] = len(vocab)
    raw = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token=None))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>",
                                        additional_special_tokens=["<|im_start|>", "<|im_end|>"])
    tokenizer.chat_template = TOY_TEMPLATE
    torch.manual_seed(seed)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(vocab), hidden_size=48, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=12, max_position_embeddings=8192,
        tie_word_embeddings=True, pad_token_id=0))
    return tokenizer, model


def _load(cfg: ModelConfig, device: str, dtype: torch.dtype, seed: int):
    if cfg.name == "toy":
        tokenizer, model = _toy(seed)
        return tokenizer, model.to(device=device, dtype=dtype)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    extra = {"revision": cfg.revision} if cfg.revision else {}
    tokenizer = AutoTokenizer.from_pretrained(cfg.name, **extra)
    model = AutoModelForCausalLM.from_pretrained(cfg.name, dtype=dtype, **extra)
    return tokenizer, model.to(device)


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class LabelPolicy:
    def __init__(self, cfg: ModelConfig, prompt: PromptConfig, seed: int = 0):
        self.cfg, self.prompt = cfg, prompt
        self.device = pick_device(cfg.device)
        dtype = {"auto": torch.bfloat16 if self.device == "cuda" else torch.float32,
                 "bfloat16": torch.bfloat16, "float32": torch.float32}[cfg.dtype]
        self.tokenizer, self.model = _load(cfg, self.device, dtype, seed)
        self.model.eval()   # no dropout: playing and learning see the same probabilities
        if cfg.trainable == "lora":
            self.model.requires_grad_(False)
            torch.manual_seed(seed)
            add_lora(self.model, cfg)
        self.head = self.model.get_output_embeddings()
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        ids = [self.tokenizer.encode(label, add_special_tokens=False) for label in LABELS]
        if any(len(i) != 1 for i in ids) or len({i[0] for i in ids}) != len(LABELS):
            raise ValueError("Every action label must be a distinct single token for this tokenizer")
        self.label_ids = torch.tensor([i[0] for i in ids], device=self.device)

    # ----- parameters -----
    def trainable(self) -> dict[str, nn.Parameter]:
        return {name: p for name, p in self.model.named_parameters() if p.requires_grad}

    def state(self) -> dict[str, torch.Tensor]:
        return {name: p.detach().cpu().clone() for name, p in self.trainable().items()}

    def load_state(self, state: dict[str, torch.Tensor]) -> None:
        params = self.trainable()
        if set(state) != set(params):
            raise ValueError("Checkpoint parameters do not match this model configuration")
        with torch.no_grad():
            for name, p in params.items():
                p.copy_(state[name].to(device=p.device, dtype=p.dtype))

    @contextmanager
    def using(self, state: dict[str, torch.Tensor]) -> Iterator[None]:
        """Temporarily play with another set of trainable weights (a past snapshot)."""
        current = self.state()
        self.load_state(state)
        try:
            yield
        finally:
            self.load_state(current)

    # ----- scoring -----
    def encode(self, observation: dict[str, Any], actions: list[dict[str, Any]]) -> list[int]:
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": render(observation, actions, self.prompt.detail)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) > self.cfg.max_prompt_tokens:
            raise ValueError(f"Prompt has {len(ids)} tokens; model.max_prompt_tokens is {self.cfg.max_prompt_tokens}")
        return ids

    def batches(self, lengths: list[int], budget: int) -> list[list[int]]:
        """Group similar-length prompts so each padded batch stays within a token budget."""
        order, groups, current = sorted(range(len(lengths)), key=lengths.__getitem__), [], []
        for index in order:
            if current and lengths[index] * (len(current) + 1) > budget:
                groups.append(current); current = []
            current.append(index)
        return groups + [current] if current else groups

    def log_probs(self, token_ids: list[list[int]], counts: list[int]) -> torch.Tensor:
        """Log-probabilities over each row's legal actions, shape [rows, 14]; illegal slots are -inf."""
        width = max(len(ids) for ids in token_ids)
        input_ids = torch.full((len(token_ids), width), self.pad_id, dtype=torch.long, device=self.device)
        mask = torch.zeros_like(input_ids)
        for row, ids in enumerate(token_ids):   # left padding keeps every prompt's last token at the end
            input_ids[row, width - len(ids):] = torch.tensor(ids, device=self.device)
            mask[row, width - len(ids):] = 1
        hidden = self.model.base_model(input_ids=input_ids, attention_mask=mask).last_hidden_state[:, -1]
        logits = F.linear(hidden.float(), self.head.weight[self.label_ids].float())
        if self.head.bias is not None:
            logits = logits + self.head.bias[self.label_ids].float()
        legal = torch.arange(len(LABELS), device=self.device)[None, :] < torch.tensor(counts, device=self.device)[:, None]
        return F.log_softmax(logits.masked_fill(~legal, float("-inf")), dim=-1)

    @torch.no_grad()
    def act(self, items: list[dict[str, Any]], rngs: list[random.Random], greedy: bool = False):
        """Choose an action for each item. Returns [(choice, log-probability), ...]."""
        token_ids = [self.encode(item["observation"], item["actions"]) for item in items]
        counts = [len(item["actions"]) for item in items]
        results: list[tuple[int, float] | None] = [None] * len(items)
        for group in self.batches([len(ids) for ids in token_ids], self.cfg.infer_batch_tokens):
            logp = self.log_probs([token_ids[i] for i in group], [counts[i] for i in group]).cpu()
            for row, index in enumerate(group):
                probabilities = logp[row, :counts[index]].exp().tolist()
                choice = (max(range(counts[index]), key=probabilities.__getitem__) if greedy
                          else rngs[index].choices(range(counts[index]), weights=probabilities)[0])
                results[index] = (choice, float(logp[row, choice]))
        return results

    def actor(self, greedy: bool = False):
        return lambda items, rngs: self.act(items, rngs, greedy)

    # ----- learning -----
    def gradient_step(self, examples: list[dict[str, Any]], optimizer: torch.optim.Optimizer, *,
                      entropy_coef: float = 0.0, grad_clip: float = 1.0) -> dict[str, float]:
        """One optimizer step on ``mean(-weight * log p(choice)) - entropy_coef * mean(entropy)``.

        Each example is {"observation", "actions", "choice", "weight"}. Weight 1 with
        the teacher's choice is cross-entropy; an advantage as weight is REINFORCE.
        """
        token_ids = [self.encode(e["observation"], e["actions"]) for e in examples]
        counts = [len(e["actions"]) for e in examples]
        total, stats = len(examples), {"loss": 0.0, "entropy": 0.0, "chosen_logp": 0.0, "argmax_match": 0.0}
        optimizer.zero_grad(set_to_none=True)
        for group in self.batches([len(ids) for ids in token_ids], self.cfg.train_batch_tokens):
            logp = self.log_probs([token_ids[i] for i in group], [counts[i] for i in group])
            choice = torch.tensor([examples[i]["choice"] for i in group], device=self.device)
            weight = torch.tensor([float(examples[i]["weight"]) for i in group], device=self.device)
            chosen = logp.gather(1, choice[:, None])[:, 0]
            entropy = -(logp.exp() * logp.masked_fill(logp.isinf(), 0.0)).sum(-1)
            loss = (-(weight * chosen).sum() - entropy_coef * entropy.sum()) / total
            loss.backward()   # gradients accumulate across groups; one step at the end
            stats["loss"] += loss.item()
            stats["entropy"] += entropy.sum().item() / total
            stats["chosen_logp"] += chosen.sum().item() / total
            stats["argmax_match"] += (logp.argmax(-1) == choice).sum().item() / total
        params = list(self.trainable().values())
        stats["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(params, grad_clip))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        stats["tokens"] = float(sum(len(ids) for ids in token_ids))
        return stats


def save_checkpoint(folder: Path, policy: LabelPolicy, optimizer: torch.optim.Optimizer | None,
                    extra: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / "state.pt.tmp"
    torch.save({"trainable": policy.state(), "optimizer": optimizer.state_dict() if optimizer else None,
                "extra": extra}, temporary)
    temporary.replace(folder / "state.pt")   # a crash never leaves a half-written checkpoint


def load_checkpoint(folder: Path, policy: LabelPolicy, optimizer: torch.optim.Optimizer | None = None) -> dict[str, Any]:
    saved = torch.load(Path(folder) / "state.pt", map_location="cpu", weights_only=False)
    policy.load_state(saved["trainable"])
    if optimizer is not None and saved["optimizer"] is not None:
        optimizer.load_state_dict(saved["optimizer"])
    return saved["extra"]
