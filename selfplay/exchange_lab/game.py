"""Playing the exchange game with scripted seats and model seats, and scoring a candidate.

A seat is controlled by a scripted strategy (a name from
``selfplay.exchange.traders.STRATEGIES``) or by an actor: a function that reads
turns and writes order text. Model turns that are due at the same moment in
different games are handed to the actor together, so one batch serves many games.
No torch is needed here.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import random
from statistics import mean
from typing import Any, Callable

from selfplay.exchange.market import DOLLAR, Market
from selfplay.exchange.text import parse, to_text
from selfplay.exchange.traders import STRATEGIES
from selfplay.orderbook_lab.game import derive_seed, paired_difference, rotate  # noqa: F401  (re-exported)

from .config import Config

DEV_SEED_START = 900_000_000       # fixed panels: identical for every run and seed
FINAL_SEED_START = 910_000_000
TRAIN_SEED_START = 2_000_000_000   # training games are drawn from [2e9, 3e9)
PARTS = ("maker_edge", "taker_edge", "fees", "drift")

# An actor gets [{"observation", "last"}, ...] and one random stream per item, and returns
# [(text, log-probability or None), ...]. "last" is what the seat sent on its previous turn.
Actor = Callable[[list[dict[str, Any]], list[random.Random]], list[tuple[str, float | None]]]


def train_seed(run_seed: int, update: int, game: int) -> int:
    return TRAIN_SEED_START + derive_seed("exchange-train", run_seed, update, game) % 1_000_000_000


@dataclass
class Decision:
    game: int
    seat: int
    round: int
    controller: str
    observation: dict[str, Any]
    last: list[dict[str, Any]] | None      # the seat's previous instructions, for the prompt
    text: str                              # what was written this turn
    logp: float | None                     # log-probability under the acting model; None for scripted seats
    instructions: list[dict[str, Any]]
    results: list[dict[str, Any]]
    teacher: str | None = None             # what the teacher would have written, when one is requested


@dataclass
class Game:
    seed: int
    lineup: list[str]
    profit: list[float]                    # dollars per seat
    parts: list[dict[str, float]]          # per seat: profit split into resting, taking, fees and drift
    decisions: list[Decision] = field(default_factory=list)


def play_games(cfg: Config, seeds: list[int], lineups: list[list[str]], actors: dict[str, Actor], *,
               sample_seed: int = 0, record: str = "model", teacher: str | None = None) -> list[Game]:
    """Play one game per seed. ``lineups[i]`` names the controller of each seat.

    ``record`` chooses which seats' turns are kept: "model" (actor seats) or "all".
    """
    if len(seeds) != len(lineups):
        raise ValueError("One lineup per game seed is required")
    seats = cfg.market.agents
    for lineup in lineups:
        missing = [c for c in lineup if c not in STRATEGIES and c not in actors]
        if len(lineup) != seats or missing:
            raise ValueError(f"A lineup needs {seats} controllers that are strategies or actors; got {lineup}")
    markets = [Market(seed, cfg.market) for seed in seeds]
    rngs = [[random.Random(derive_seed("exchange-seat", sample_seed, seed, seat)) for seat in range(seats)] for seed in seeds]
    last: list[list[list[dict[str, Any]] | None]] = [[None] * seats for _ in seeds]
    games = [Game(seed, list(lineup), [0.0] * seats, [{} for _ in range(seats)]) for seed, lineup in zip(seeds, lineups)]

    def carry_out(g: int, seat: int, controller: str, observation: dict[str, Any], text: str, logp: float | None,
                  instructions: list[dict[str, Any]], keep: bool) -> None:
        turn = markets[g].round
        results = markets[g].act(seat, instructions)
        if keep:
            games[g].decisions.append(Decision(g, seat, turn, controller, observation, last[g][seat], text, logp,
                                               instructions, results))
        last[g][seat] = instructions

    while True:
        waiting: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for g, market in enumerate(markets):
            while not market.done:                       # scripted seats act until a model seat is due
                seat = market.to_act()
                controller = lineups[g][seat]
                if controller not in STRATEGIES:
                    waiting[controller].append((g, seat))
                    break
                observation = market.observation(seat)
                instructions = STRATEGIES[controller](observation)
                carry_out(g, seat, controller, observation, to_text(instructions), None, instructions, record == "all")
        if not waiting:
            break
        for controller, batch in waiting.items():
            items = [{"observation": markets[g].observation(seat), "last": last[g][seat]} for g, seat in batch]
            written = actors[controller](items, [rngs[g][seat] for g, seat in batch])
            for (g, seat), item, (text, logp) in zip(batch, items, written, strict=True):
                carry_out(g, seat, controller, item["observation"], text, logp, parse(text), True)
    for game, market in zip(games, markets):
        game.profit = [market.profit(seat) / DOLLAR for seat in range(seats)]
        game.parts = [{part: mils / DOLLAR for part, mils in market.breakdown(seat).items()} for seat in range(seats)]
        game.decisions.sort(key=lambda d: (d.seat, d.round))
        if teacher:
            for d in game.decisions:
                d.teacher = to_text(STRATEGIES[teacher](d.observation))
    return games


def panel_seeds(panel: str, families: int) -> list[int]:
    start = {"dev": DEV_SEED_START, "final": FINAL_SEED_START}[panel]
    return [start + i for i in range(families)]


def evaluate(cfg: Config, candidate: str, actors: dict[str, Actor], panel: str) -> dict[str, Any]:
    """One candidate seat against three copies of each fixed opponent, on a fixed panel.

    ``candidate`` is a strategy name or an actor key. Games and random streams
    depend only on the panel, so two checkpoints scored here are paired game by game.
    """
    families = panel_seeds(panel, cfg.eval.dev_families if panel == "dev" else cfg.eval.final_families)
    seeds, lineups, keys = [], [], []
    for family in families:
        for opponent in cfg.eval.opponents:
            for seat in cfg.eval.candidate_seats:
                lineup = [opponent] * cfg.market.agents
                lineup[seat] = candidate
                seeds.append(family); lineups.append(lineup); keys.append((family, opponent, seat))
    games = play_games(cfg, seeds, lineups, actors, sample_seed=derive_seed("exchange-eval", panel),
                       record="all" if candidate in STRATEGIES else "model", teacher=cfg.train.teacher)
    by_family, by_opponent, trading_by_family = defaultdict(list), defaultdict(list), defaultdict(list)
    parts = dict.fromkeys(PARTS, 0.0)
    turns = lines = refused = unreadable = silent = agree = cut = 0
    for game, (family, opponent, seat) in zip(games, keys):
        by_family[family].append(game.profit[seat])
        by_opponent[opponent].append(game.profit[seat])
        trading_by_family[family].append(game.profit[seat] - game.parts[seat]["drift"])
        for part in PARTS:
            parts[part] += game.parts[seat][part]
        for d in game.decisions:
            if d.seat != seat:
                continue
            turns += 1
            lines += len(d.instructions)
            silent += not d.instructions
            refused += sum(r.get("status") == "rejected" for r in d.results)
            unreadable += sum(i.get("type") == "unreadable" for i in d.instructions)
            agree += d.text.strip() == d.teacher
            cut += len(d.instructions) > cfg.market.max_instructions
    count = len(games)
    profits = [g.profit[s] for g, (_, _, s) in zip(games, keys)]
    return {"panel": panel, "candidate": candidate, "games": count, "turns": turns,
            "mean_profit": mean(profits),
            "mean_profit_by_opponent": {k: mean(v) for k, v in by_opponent.items()},
            "mean_parts": {part: value / count for part, value in parts.items()},
            "mean_trading_profit": mean(profits) - parts["drift"] / count,     # profit without the luck of later value moves
            "positive_profit_fraction": sum(p > 0 for p in profits) / count,
            "lines_per_turn": lines / max(1, turns),
            "silent_turn_share": silent / max(1, turns),
            "refused_line_share": refused / max(1, lines),
            "unreadable_line_share": unreadable / max(1, lines),
            "over_long_turn_share": cut / max(1, turns),
            "teacher_agreement": agree / max(1, turns),
            "family_mean_profit": {str(k): mean(v) for k, v in by_family.items()},
            "family_mean_trading_profit": {str(k): mean(v) for k, v in trading_by_family.items()}}
