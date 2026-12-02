"""A model's whole strategy for a betting game, read from its next-token probabilities. Needs torch.

At each decision point the prompt asks for one word, and the word's first letter names the action. So the
probability that the model's first token starts with F, C or R (or B, for BET) is the probability of each
action: no sampling, and one forward pass covers many decision points.
"""
from __future__ import annotations

from typing import Any

from . import game
from .game import Rules
from .solve import Strategy
from .text import LETTERS, render


def action_token_ids(tokenizer: Any) -> dict[str, list[int]]:
    """Token ids by the action their first letter names."""
    ids: dict[str, list[int]] = {action: [] for action in set(LETTERS.values())}
    for token_id in range(len(tokenizer)):
        text = tokenizer.decode([token_id]).strip().strip("\"'*`.").upper()
        action = LETTERS.get(text[:1]) if text[:1].isalpha() else None
        if action:
            ids[action].append(token_id)
    return ids


def prompt_text(tokenizer: Any, rules: Rules, infoset: game.Infoset, thinking: bool = False) -> str:
    return tokenizer.apply_chat_template([{"role": "user", "content": render(rules, infoset)}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=thinking)


def policy_table(model: Any, tokenizer: Any, rules: Rules, *, ids: dict[str, list[int]] | None = None,
                 batch: int = 48) -> tuple[Strategy, dict[str, float]]:
    """The model's strategy at every decision point, and how much of its probability named a legal action.

    Probability on anything else (another word, an action not open at that point) is dropped and the rest is
    rescaled; a point where nothing legal has any weight falls back to equal chances. The second result
    reports the mean share that was legal and the lowest, so a model that does not answer in the format shows.
    """
    import torch

    ids = ids or action_token_ids(tokenizer)
    infosets = list(game.infosets(rules))
    device = next(model.parameters()).device
    side, was_training = tokenizer.padding_side, model.training
    tokenizer.padding_side = "left"                      # so that the last position is every prompt's last token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    strategy: Strategy = {}
    legal_share = []
    try:
        with torch.no_grad():
            for start in range(0, len(infosets), batch):
                chunk = infosets[start:start + batch]
                encoded = tokenizer([prompt_text(tokenizer, rules, i) for i in chunk], return_tensors="pt", padding=True,
                                    add_special_tokens=False).to(device)
                logits = model(**encoded).logits[:, -1, :].float()
                probabilities = torch.softmax(logits, dim=-1)
                for row, infoset in zip(probabilities, chunk):
                    options = game.legal(rules, infoset[3])
                    mass = {action: float(row[ids[action]].sum()) for action in options}
                    total = sum(mass.values())
                    legal_share.append(total)
                    strategy[infoset] = ({a: m / total for a, m in mass.items()} if total > 1e-9
                                         else {a: 1 / len(options) for a in options})
    finally:
        tokenizer.padding_side = side
        model.train(was_training)
    return strategy, {"legal_share": sum(legal_share) / len(legal_share), "lowest_legal_share": min(legal_share)}
