"""The reward the trainer asks for: each sampled answer, scored by replaying its situation. No torch here."""
from __future__ import annotations

from typing import Any, Callable

from selfplay.exchange_lab import decisions

from .config import Config


def dataset_rows(cfg: Config, seed: int) -> list[dict[str, Any]]:
    """One row per situation: the chat prompt the model sees, and the situation itself for the reward."""
    import random
    situations = decisions.collect(
        cfg.market, decisions.training_seeds(seed, cfg.situations.games), cfg.situations.lineup,
        per_game=cfg.situations.per_game, rng=random.Random(decisions.derive_seed("grpo-situations", seed)),
        rotate_seats=cfg.situations.rotate_seats)
    return [{"prompt": [{"role": "user", "content": situation.prompt()}], "situation": situation.to_json()}
            for situation in situations]


def situation_rows(situations: list[decisions.Situation]) -> list[dict[str, Any]]:
    """Training rows for situations collected elsewhere (the model's own games, in self-play)."""
    return [{"prompt": [{"role": "user", "content": situation.prompt()}], "situation": situation.to_json()}
            for situation in situations]


def make_reward(cfg: Config, players: Any = None, seed: int = 0) -> Callable[..., list[float]]:
    """A reward function in the shape TRL's GRPO trainer calls: ``replay(completions=..., situation=..., **extras)``.

    ``completions`` holds one answer per sample, as text or as a one-message chat;
    ``situation`` holds each sample's situation as JSON. Answers to the same
    situation are scored together, on the same futures. Returns dollars.

    With ``players`` (an actor, see ``game.play_games``) the replays are self-play:
    that model writes every seat's turns after the answer, in place of scripted
    strategies, and only the game's real future is replayed.
    """
    horizon = None if cfg.reward.horizon < 0 else cfg.reward.horizon
    calls = [0]

    def replay(completions: list[Any], situation: list[str], log_metric: Callable[[str, float], None] | None = None,
               **_: Any) -> list[float]:
        texts = [c[-1]["content"] if isinstance(c, list) else str(c) for c in completions]
        groups: dict[str, list[int]] = {}
        for index, key in enumerate(situation):
            groups.setdefault(key, []).append(index)
        rewards = [0.0] * len(texts)
        lines = refused = unreadable = unfinished = silent = 0
        live = None
        if players is not None:
            calls[0] += 1
            live = decisions.score_with_players(
                [(decisions.Situation.from_json(key), [texts[i] for i in indexes]) for key, indexes in groups.items()],
                players, reward=cfg.reward.kind, horizon=max(0, cfg.reward.horizon), reasoning_expected=cfg.model.thinking,
                seed=decisions.derive_seed("selfplay-reward", seed, calls[0]))
        for number, (key, indexes) in enumerate(groups.items()):
            scored = live[number] if live is not None else decisions.score(
                decisions.Situation.from_json(key), [texts[i] for i in indexes],
                continuation=cfg.reward.continuation, reward=cfg.reward.kind, horizon=horizon,
                futures=cfg.reward.futures, reasoning_expected=cfg.model.thinking,
                redraw_round=cfg.reward.redraw_round)
            for index, result in zip(indexes, scored):
                rewards[index] = float(result["reward"]) - cfg.reward.unreadable_cost * result["unreadable"]
                lines += result["lines"]; refused += result["refused"]; unreadable += result["unreadable"]
                unfinished += bool(result["unfinished"]); silent += result["lines"] == 0
        if callable(log_metric) and texts:
            log_metric("answers/lines", lines / len(texts))
            log_metric("answers/silent_share", silent / len(texts))
            log_metric("answers/unfinished_share", unfinished / len(texts))
            log_metric("answers/refused_line_share", refused / max(1, lines))
            log_metric("answers/unreadable_line_share", unreadable / max(1, lines))
        return rewards

    return replay
