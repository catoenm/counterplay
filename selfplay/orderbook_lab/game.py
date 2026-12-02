"""Play batches of four-seat order-book games and score them.

Games advance in lockstep so every model-controlled seat in every game is
decided in one batched call per round. Scripted seats never touch the model.
Everything is derived from integer seeds, so the same seeds and the same policy
probabilities reproduce the same games.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import random
from statistics import mean
from typing import Any, Callable

from selfplay.arena.orderbook_v3 import OrderBookEnvV3
from selfplay.orderbook_screen import bot_action

from .config import BOTS, Config

DEV_SEED_START = 800_000_000      # fixed panels: identical for every run and seed
FINAL_SEED_START = 810_000_000
TRAIN_SEED_START = 1_000_000_000  # training scenarios are drawn from [1e9, 2e9)

# An actor decides a batch of seats: (items, rngs) -> [(choice index, log-probability or None), ...]
# where each item is {"observation": ..., "actions": [...]} in displayed menu order.
Actor = Callable[[list[dict[str, Any]], list[random.Random]], list[tuple[int, float | None]]]


def derive_seed(*parts: Any) -> int:
    raw = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(raw[:8], "big")


def train_seed(run_seed: int, update: int, game: int) -> int:
    return TRAIN_SEED_START + derive_seed("train", run_seed, update, game) % 1_000_000_000


@dataclass
class Decision:
    game: int
    seat: int
    round: int
    controller: str
    observation: dict[str, Any]
    actions: list[dict[str, Any]]      # displayed menu order
    choice: int
    logp: float | None                 # log-probability under the acting policy; None for scripted seats
    teacher: int | None = None         # index of the teacher's action, when a teacher is requested


@dataclass
class Game:
    seed: int
    lineup: list[str]
    profit: list[int]                              # per seat, excess over holding the endowment
    round_profit: list[list[int]]                  # per seat, per round: profit of that round's fills
    by_counterparty: list[dict[str, int]]          # per seat: profit against background / strategic traders
    filled_units: list[int]
    decisions: list[Decision] = field(default_factory=list)


def _menu(env: OrderBookEnvV3, seat: int, shuffled: bool, seed: int) -> list[dict[str, Any]]:
    actions = deepcopy(env.legal_actions(seat))
    if shuffled:
        random.Random(derive_seed("menu", seed, seat, env.turn)).shuffle(actions)
    return actions


def play_games(cfg: Config, seeds: list[int], lineups: list[list[str]], actors: dict[str, Actor], *,
               sample_seed: int = 0, record: str = "model", teacher: str | None = None) -> list[Game]:
    """Play one game per seed. ``lineups[i]`` names the controller of each seat.

    Controllers are scripted bot names or keys of ``actors``. ``record`` chooses
    which seats' decisions are kept: "model" (actor-controlled seats) or "all".
    """
    if len(seeds) != len(lineups):
        raise ValueError("One lineup per game seed is required")
    env_kwargs = dict(max_rounds=cfg.env.max_rounds, background_count=cfg.env.background_count,
                      regime=cfg.env.regime)
    envs = [OrderBookEnvV3(seed, **env_kwargs) for seed in seeds]
    shuffled = cfg.prompt.menu == "shuffled"
    # Each seat keeps its own random stream, so one seat's draws never depend on another's.
    rngs = [[random.Random(derive_seed("seat", sample_seed, seed, seat)) for seat in range(4)] for seed in seeds]
    games = [Game(seed, list(lineup), [0] * 4, [[0] * cfg.env.max_rounds for _ in range(4)],
                  [{"background": 0, "strategic": 0} for _ in range(4)], [0] * 4)
             for seed, lineup in zip(seeds, lineups)]
    for round_index in range(cfg.env.max_rounds):
        chosen: list[dict[int, dict[str, Any]]] = [{} for _ in envs]
        pending: dict[str, list[tuple[int, int, dict[str, Any]]]] = defaultdict(list)
        for g, env in enumerate(envs):
            for seat in range(4):
                controller = lineups[g][seat]
                item = {"observation": deepcopy(env.observation(seat)),
                        "actions": _menu(env, seat, shuffled, seeds[g])}
                if controller in BOTS:
                    action = bot_action(controller, {"observation": item["observation"],
                                                     "legal_actions": item["actions"]}, rngs[g][seat])
                    chosen[g][seat] = action
                    if record == "all":
                        games[g].decisions.append(Decision(g, seat, round_index, controller, item["observation"],
                                                           item["actions"], item["actions"].index(action), None))
                elif controller in actors:
                    pending[controller].append((g, seat, item))
                else:
                    raise ValueError(f"No actor for controller {controller!r}")
        for controller, batch in pending.items():
            results = actors[controller]([item for _, _, item in batch], [rngs[g][seat] for g, seat, _ in batch])
            for (g, seat, item), (choice, logp) in zip(batch, results, strict=True):
                chosen[g][seat] = item["actions"][choice]
                games[g].decisions.append(Decision(g, seat, round_index, controller, item["observation"],
                                                   item["actions"], choice, logp))
        for g, env in enumerate(envs):
            before = len(env._trades)
            env.step(chosen[g])
            # Mark each fill at the settlement value. This uses hidden state only
            # after the decision, to compute rewards; it is never a policy input.
            for trade in env._trades[before:]:
                for seat, sign in ((trade["buyer"], 1), (trade["seller"], -1)):
                    if seat not in env.strategic_ids:
                        continue
                    other = trade["seller"] if sign == 1 else trade["buyer"]
                    edge = (sign * (env._terminal_value - trade["price"]) - env.fee) * trade["quantity"]
                    games[g].round_profit[seat][round_index] += edge
                    games[g].by_counterparty[seat]["strategic" if other in env.strategic_ids else "background"] += edge
    for game, env in zip(games, envs):
        metrics = env.metrics()
        game.profit = list(metrics["absolute_pnl"])
        game.filled_units = list(metrics["filled_units"])
        if [sum(rounds) for rounds in game.round_profit] != game.profit:
            raise AssertionError("Per-round fill accounting disagrees with settlement profit")
        game.decisions.sort(key=lambda d: (d.seat, d.round))
        if teacher:
            for d in game.decisions:
                action = bot_action(teacher, {"observation": d.observation, "legal_actions": d.actions},
                                    random.Random(0))
                d.teacher = d.actions.index(action)
    return games


def rotate(lineup: list[str], shift: int) -> list[str]:
    shift %= len(lineup)
    return lineup[-shift:] + lineup[:-shift] if shift else list(lineup)


def panel_seeds(panel: str, families: int) -> list[int]:
    start = {"dev": DEV_SEED_START, "final": FINAL_SEED_START}[panel]
    return [start + i for i in range(families)]


def evaluate(cfg: Config, candidate: str, actors: dict[str, Actor], panel: str) -> dict[str, Any]:
    """One candidate seat against three copies of each fixed opponent, on a fixed panel.

    ``candidate`` is a bot name or an actor key. Sampling seeds depend only on
    the scenario, so two checkpoints evaluated here are paired game by game.
    """
    families = panel_seeds(panel, cfg.eval.dev_families if panel == "dev" else cfg.eval.final_families)
    seeds, lineups, keys = [], [], []
    for family in families:
        for opponent in cfg.eval.opponents:
            for seat in cfg.eval.candidate_seats:
                lineup = [opponent] * 4
                lineup[seat] = candidate
                seeds.append(family); lineups.append(lineup); keys.append((family, opponent, seat))
    games = play_games(cfg, seeds, lineups, actors, sample_seed=derive_seed("eval", panel),
                       record="all" if candidate in BOTS else "model", teacher=cfg.train.teacher)
    by_family, by_opponent = defaultdict(list), defaultdict(list)
    counterparty = {"background": 0, "strategic": 0}
    kinds, agree, decisions, fills = defaultdict(int), 0, 0, 0
    for game, (family, opponent, seat) in zip(games, keys):
        by_family[family].append(game.profit[seat])
        by_opponent[opponent].append(game.profit[seat])
        fills += game.filled_units[seat]
        for key in counterparty:
            counterparty[key] += game.by_counterparty[seat][key]
        for d in game.decisions:
            if d.seat != seat:
                continue
            action = d.actions[d.choice]
            kinds[action["type"] if action["type"] != "limit" else action["side"]] += 1
            agree += d.choice == d.teacher
            decisions += 1
    count = len(games)
    return {"panel": panel, "candidate": candidate, "games": count, "decisions": decisions,
            "mean_profit": mean(g.profit[s] for g, (_, _, s) in zip(games, keys)),
            "mean_profit_by_opponent": {k: mean(v) for k, v in by_opponent.items()},
            "mean_profit_by_counterparty": {k: v / count for k, v in counterparty.items()},
            "positive_profit_fraction": sum(g.profit[s] > 0 for g, (_, _, s) in zip(games, keys)) / count,
            "mean_filled_units": fills / count,
            "action_share": {k: kinds[k] / max(1, decisions) for k in ("hold", "cancel", "buy", "sell")},
            "teacher_agreement": agree / max(1, decisions),
            "family_mean_profit": {str(k): mean(v) for k, v in by_family.items()}}


def paired_difference(base: dict[str, Any], final: dict[str, Any], replicates: int, seed: int = 0) -> dict[str, Any]:
    """Final minus base mean profit, with a bootstrap over scenario families."""
    a, b = base["family_mean_profit"], final["family_mean_profit"]
    if set(a) != set(b):
        raise ValueError("Both evaluations must cover the same scenario families")
    differences = [b[k] - a[k] for k in sorted(a)]
    rng, n = random.Random(seed), len(differences)
    draws = sorted(mean(rng.choices(differences, k=n)) for _ in range(replicates)) if replicates else []
    interval = [draws[int(0.025 * (replicates - 1))], draws[int(0.975 * (replicates - 1))]] if draws else None
    return {"mean_difference": mean(differences), "interval_95": interval, "families": n,
            "note": "Interval resamples scenario families for this one training run; it does not cover "
                    "run-to-run (seed) variation."}
