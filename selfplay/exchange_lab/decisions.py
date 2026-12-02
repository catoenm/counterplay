"""Single decisions as a training unit: a situation, several answers, each scored by replay.

Learning from whole games failed in the order-book lab because one sampled action
was credited with everything that happened afterwards, in a game unlike any other
in its batch. Here the unit is one decision instead:

1. A **situation** is the exact point of a game where one seat is about to act.
   It is stored as the game's seed, settings and every instruction sent so far,
   which is enough to rebuild that point exactly (the game draws all its luck
   from the seed).
2. Any number of **answers** to it can be scored by replaying the game from that
   point: the seat sends the answer, then a scripted strategy plays the seat to
   the end, and every other seat is played by a scripted strategy too.
3. Answers to the same situation face the same book, the same future news and the
   same other traders, so their scores differ only through what the answer
   caused. A trainer that compares several answers to one situation (GRPO) can
   use the scores as they are.

The score is the seat's profit from trading after the decision: price advantage
captured on its fills plus rebates minus fees. What the value later does to the
shares held is left out, since it averages to nothing and is the largest source
of noise (``reward = "profit"`` puts it back).

No torch is needed here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import random
import re
from typing import Any

from selfplay.exchange.market import DOLLAR, Market, MarketConfig
from selfplay.exchange.text import parse, render, to_text
from selfplay.exchange.traders import STRATEGIES

from .game import derive_seed, rotate

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def orders_text(answer: str, reasoning_expected: bool = False) -> str:
    """The part of a model's answer that holds its orders: everything after its reasoning.

    Reasoning is written between ``<think>`` and ``</think>``. An answer that is
    still inside its reasoning when it ends has no orders. Some chat templates
    open the reasoning themselves, so the answer starts inside it without a
    ``<think>``; with ``reasoning_expected`` an answer that never closes its
    reasoning is treated as unfinished too.
    """
    if reasoning_expected and "</think>" not in answer:
        return ""
    text = _THINK.sub("", answer)
    if "<think>" in text:
        return ""
    return text.split("</think>")[-1].strip()


@dataclass
class Situation:
    seed: int
    market: dict[str, Any]                 # MarketConfig settings
    lineup: list[str]                      # the scripted stand-in for each seat in replays
    seat: int                              # the seat about to act
    round: int
    history: list[list[Any]]               # [agent, instructions] for every turn so far, in order

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @staticmethod
    def from_json(text: str) -> "Situation":
        return Situation(**json.loads(text))

    def config(self) -> MarketConfig:
        tuples = {f.name for f in fields(MarketConfig) if isinstance(getattr(MarketConfig(), f.name), tuple)}
        return MarketConfig(**{k: tuple(v) if k in tuples else v for k, v in self.market.items()})

    def rebuild(self) -> tuple[Market, list[dict[str, Any]] | None]:
        """The game at this point, and what the seat sent on its previous turn (for the prompt)."""
        market, last = Market(self.seed, self.config()), None
        for agent, instructions in self.history:
            market.act(agent, instructions)
            if agent == self.seat:
                last = instructions
        if market.done or market.to_act() != self.seat or market.round != self.round:
            raise ValueError("The recorded history does not lead to this situation")
        return market, last

    def prompt(self) -> str:
        market, last = self.rebuild()
        return render(market.observation(self.seat), last)


def collect(cfg: MarketConfig, seeds: list[int], lineup: list[str], *, per_game: int, rng: random.Random,
            rotate_seats: bool = True, focus: str | None = None) -> list[Situation]:
    """Situations met in games between scripted strategies.

    ``per_game`` turns are drawn at random from each game. ``focus`` restricts
    them to seats played by that strategy; by default any seat's turn can be drawn.
    """
    situations: list[Situation] = []
    settings = json.loads(json.dumps(asdict(cfg)))
    for index, seed in enumerate(seeds):
        seats = rotate(lineup, index if rotate_seats else 0)
        market = Market(seed, cfg)
        turns: list[tuple[int, int, int]] = []           # (history length, seat, round) at each turn
        history: list[list[Any]] = []
        while not market.done:
            seat = market.to_act()
            if focus is None or seats[seat] == focus:
                turns.append((len(history), seat, market.round))
            instructions = STRATEGIES[seats[seat]](market.observation(seat))
            market.act(seat, instructions)
            history.append([seat, instructions])
        for length, seat, turn in sorted(rng.sample(turns, min(per_game, len(turns)))):
            situations.append(Situation(seed, settings, list(seats), seat, turn, history[:length]))
    return situations


def collect_selfplay(cfg: MarketConfig, seeds: list[int], actor: Any, *, per_game: int, rng: random.Random,
                     sample_seed: int = 0) -> list[Situation]:
    """Situations met in games where ``actor`` (see ``game.play_games``) plays every agent seat: self-play.

    ``per_game`` turns are drawn at random from each game. A situation's history
    holds what the model sent, so it rebuilds without the model.
    """
    from . import config as lab_config, game
    seats = cfg.agents
    lab = lab_config.Config(market=cfg)
    played = game.play_games(lab, seeds, [["self"] * seats for _ in seeds], {"self": actor}, sample_seed=sample_seed)
    settings = json.loads(json.dumps(asdict(cfg)))
    situations: list[Situation] = []
    for seed, record in zip(seeds, played):
        waiting = {seat: [d for d in record.decisions if d.seat == seat] for seat in range(seats)}   # each in round order
        market, history, turns = Market(seed, cfg), [], []
        while not market.done:                             # put the turns back in the order they were played
            seat = market.to_act()
            decision = waiting[seat].pop(0)
            if decision.round != market.round:
                raise ValueError("The recorded turns do not replay in order")
            turns.append((len(history), seat, market.round))
            market.act(seat, decision.instructions)
            history.append([seat, decision.instructions])
        for length, seat, turn in sorted(rng.sample(turns, min(per_game, len(turns)))):
            situations.append(Situation(seed, settings, ["self"] * seats, seat, turn, history[:length]))
    return situations


def score(situation: Situation, answers: list[str], *, continuation: str = "both", reward: str = "trading",
          horizon: int | None = None, futures: int = 1, reasoning_expected: bool = False,
          redraw_round: bool = False, include_real: bool = True) -> list[dict[str, Any]]:
    """Score each answer to one situation by replaying the game from it.

    After the answer, the seat is played by ``continuation`` and every other seat
    by its stand-in from the situation's lineup, for ``horizon`` more rounds or
    to the end of the game. With ``futures`` above 1 the replay is repeated over
    that many alternative futures (the same ones for every answer) and the
    rewards are averaged; the first is the future the real game had, unless
    ``include_real`` is off. With ``redraw_round`` the alternative futures also
    redraw the scripted traders' turns that follow in the current round. Returns,
    per answer: ``reward`` in dollars (the seat's gain after the decision, by
    trading or in full), and what became of its lines.
    """
    if reward not in ("trading", "profit"):
        raise ValueError('reward must be "trading" or "profit"')
    if futures < 1:
        raise ValueError("futures must be at least 1")
    base, _ = situation.rebuild()
    stop = base.cfg.rounds if horizon is None else min(base.cfg.rounds, situation.round + 1 + horizon)
    starts = []
    for future in range(futures) if include_real else range(1, futures + 1):
        start = base.clone()
        if future:
            start.resample_future(future, rest_of_round=redraw_round)
        starts.append((start, _worth(start, situation.seat, reward, stop)))
    results = []
    for answer in answers:
        orders = orders_text(answer, reasoning_expected)
        instructions = parse(orders)
        total, outcomes = 0, []
        for start, before in starts:
            market = start.clone()
            outcomes = market.act(situation.seat, instructions)      # the same in every future: the book is the present
            while not market.done and market.round < stop:
                seat = market.to_act()
                strategy = continuation if seat == situation.seat else situation.lineup[seat]
                market.act(seat, STRATEGIES[strategy](market.observation(seat)))
            total += _worth(market, situation.seat, reward, stop) - before
        results.append({
            "reward": total / futures / DOLLAR,
            "lines": len(instructions),
            "refused": sum(o.get("status") == "rejected" for o in outcomes),
            "unreadable": sum(i.get("type") == "unreadable" for i in instructions),
            "thought": "<think>" in answer or "</think>" in answer,
            "unfinished": "<think>" in _THINK.sub("", answer) or (reasoning_expected and "</think>" not in answer),
        })
    return results


def score_with_players(jobs: list[tuple[Situation, list[str]]], actor: Any, *, reward: str = "trading", horizon: int = 1,
                       reasoning_expected: bool = False, seed: int = 0) -> list[list[dict[str, Any]]]:
    """Score answers by replays in which a model, not a script, plays every seat: the self-play form of ``score``.

    ``jobs`` pairs each situation with the answers to it. After an answer, every
    agent turn up to the end of the horizon is written by ``actor`` (see
    ``game.play_games``): the other seats' turns and the answering seat's own
    later ones. The scripted background traders stay part of the game. Turns due
    at the same moment in different replays go to the actor together, so one
    call serves all of them. Only the future the game really had is replayed:
    every replayed turn is a model call, and averaging over redrawn futures
    bought little even when it was free. Returns, per job, what ``score``
    returns per answer.
    """
    if reward not in ("trading", "profit"):
        raise ValueError('reward must be "trading" or "profit"')
    replays = []                # one per answer: its game, where it stops, and what each seat sent last
    for job, (situation, answers) in enumerate(jobs):
        base, _ = situation.rebuild()
        stop = min(base.cfg.rounds, situation.round + 1 + horizon)
        before = _worth(base, situation.seat, reward, stop)
        sent: dict[int, Any] = {}
        for agent, instructions in situation.history:
            sent[agent] = instructions
        for index, answer in enumerate(answers):
            market, instructions = base.clone(), parse(orders_text(answer, reasoning_expected))
            outcomes = market.act(situation.seat, instructions)
            replays.append({"job": job, "index": index, "market": market, "stop": stop, "before": before,
                            "seat": situation.seat, "sent": {**sent, situation.seat: instructions}, "turns": 0,
                            "result": {"lines": len(instructions),
                                       "refused": sum(o.get("status") == "rejected" for o in outcomes),
                                       "unreadable": sum(i.get("type") == "unreadable" for i in instructions),
                                       "thought": "<think>" in answer or "</think>" in answer,
                                       "unfinished": "<think>" in _THINK.sub("", answer)
                                       or (reasoning_expected and "</think>" not in answer)}})
    while True:
        due = [r for r in replays if not r["market"].done and r["market"].round < r["stop"]]
        if not due:
            break
        seats = [r["market"].to_act() for r in due]
        items = [{"observation": r["market"].observation(seat), "last": r["sent"].get(seat)} for r, seat in zip(due, seats)]
        rngs = [random.Random(derive_seed("exchange-replay", seed, r["job"], r["index"], r["turns"])) for r in due]
        for r, seat, (text, _) in zip(due, seats, actor(items, rngs), strict=True):
            instructions = parse(text)
            r["market"].act(seat, instructions)
            r["sent"][seat] = instructions
            r["turns"] += 1
    results: list[list[dict[str, Any]]] = [[] for _ in jobs]
    for r in replays:
        gained = _worth(r["market"], r["seat"], reward, r["stop"]) - r["before"]
        results[r["job"]].append({"reward": gained / DOLLAR, "model_turns": r["turns"], **r["result"]})
    return results


def _worth(market: Market, seat: int, reward: str, stop: int) -> int:
    """The seat's gain so far in mils: by trading only, or in full with its position marked at the value."""
    if reward == "trading":
        parts = market.breakdown(seat)
        return parts["maker_edge"] + parts["taker_edge"] + parts["fees"]
    value = market.settlement if market.done else market.values[min(stop, market.cfg.rounds) - 1]
    return market.profit(seat, value)


def teacher_answer(situation: Situation, strategy: str = "both") -> str:
    """What a scripted strategy would write in this situation."""
    market, _ = situation.rebuild()
    return to_text(STRATEGIES[strategy](market.observation(situation.seat)))


def training_seeds(run_seed: int, count: int, start: int = 0) -> list[int]:
    """Game seeds for collecting situations, disjoint from the evaluation panels."""
    return [3_000_000_000 + derive_seed("exchange-decisions", run_seed, start + i) % 1_000_000_000 for i in range(count)]
