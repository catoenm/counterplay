"""Exact answers about strategies in a game put together from the kit's parts. No sampling anywhere.

The same four questions as ``selfplay/poker/solve.py``, for any game the engine can walk. A strategy maps each
decision point (``engine.Infoset``) to probabilities over the actions legal there.

    value(game, a, b)              what strategy ``a`` wins a game in seat 0 against ``b`` in seat 1
    exploitability(game, s)        what the best possible opponent wins a game from ``s``, averaged over seats
    action_values(game, s, rival)  for every decision point, what each action is worth there to a player who
                                   then follows ``s``, against ``rival``: the exact score for training
    solve(game)                    a near-unexploitable strategy, by counterfactual regret minimization
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from typing import Callable

from . import engine
from .engine import Deal, History, Infoset, START
from .spec import Game

Strategy = dict[Infoset, dict[str, float]]
_payoff = lru_cache(maxsize=None)(engine.payoff)


def uniform(game: Game) -> Strategy:
    out = {}
    for point in engine.infosets(game):
        options = engine.legal(game, point[3])
        out[point] = {action: 1 / len(options) for action in options}
    return out


def pure(game: Game, choose: Callable[[tuple[str, ...]], str]) -> Strategy:
    """The strategy that plays ``choose(legal actions)`` everywhere, whatever it holds: a habit."""
    return {point: {choose(engine.legal(game, point[3])): 1.0} for point in engine.infosets(game)}


def _walk(game: Game, deal: Deal, history: History, act: Callable[[Infoset], dict[str, float]]) -> float:
    """Player 0's expected winnings from this point when both seats choose by ``act``."""
    if engine.finished(game, history):
        return _payoff(game, history, deal)
    point = engine.infoset(game, deal, history)
    return sum(p * _walk(game, deal, engine.step(game, history, action), act) for action, p in act(point).items() if p)


def value(game: Game, first: Strategy, second: Strategy) -> float:
    """Expected winnings per game of ``first`` in seat 0 against ``second`` in seat 1."""
    return sum(chance * _walk(game, deal, START, lambda i: (first if i[0] == 0 else second)[i]) for deal, chance in engine.deals(game))


def edge(game: Game, mine: Strategy, theirs: Strategy) -> float:
    """What ``mine`` wins a game from ``theirs``, averaged over the two seats."""
    return (value(game, mine, theirs) - value(game, theirs, mine)) / 2


def action_values(game: Game, own: Strategy, rival: Strategy) -> dict[Infoset, dict[str, float]]:
    """For each decision point of either seat: the expected winnings of the player to act for each legal
    action, given what it knows there, if it follows ``own`` afterwards and the other seat plays ``rival``.
    A decision point the rival's play never reaches has no entry."""
    totals: dict[Infoset, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    weight: dict[Infoset, float] = defaultdict(float)
    for seat in (0, 1):
        policy = lambda i: (own if i[0] == seat else rival)[i]   # noqa: E731

        def visit(deal: Deal, history: History, reach: float) -> None:
            """``reach``: chance times the rival's probability of playing to here (the player's own choices excluded)."""
            if engine.finished(game, history) or reach == 0:
                return
            point = engine.infoset(game, deal, history)
            for action in engine.legal(game, history):
                after = engine.step(game, history, action)
                if point[0] == seat:
                    worth = _walk(game, deal, after, policy)
                    totals[point][action] += reach * (worth if seat == 0 else -worth)
                    visit(deal, after, reach)
                else:
                    visit(deal, after, reach * policy(point).get(action, 0.0))
            if point[0] == seat:
                weight[point] += reach

        for deal, chance in engine.deals(game):
            visit(deal, START, chance)
    return {point: {action: total / weight[point] for action, total in actions.items()}
            for point, actions in totals.items() if weight[point] > 0}


def _fits(deal: Deal, point: Infoset) -> bool:
    return deal[point[0]] == point[1] and deal[2][:len(point[2])] == point[2]


def _rival_reach(game: Game, deal: Deal, target: History, strategy: Strategy, seat: int) -> float:
    """The probability that the other seat's own choices lead to ``target`` (the player's choices taken as given)."""
    reach, history = 1.0, START
    for action in (action for actions in target for action in actions):
        if engine.to_act(history) != seat:
            reach *= strategy[engine.infoset(game, deal, history)].get(action, 0.0)
            if reach == 0:
                return 0.0
        history = engine.step(game, history, action)
    return reach


def best_response_value(game: Game, strategy: Strategy, seat: int) -> float:
    """What a player in ``seat`` wins per game against ``strategy`` when it plays the best possible reply."""
    order = sorted((i for i in engine.infosets(game) if i[0] == seat), key=lambda i: -sum(len(r) for r in i[3]))
    reply: dict[Infoset, str] = {}

    def policy(point: Infoset) -> dict[str, float]:
        return {reply[point]: 1.0} if point[0] == seat else strategy[point]

    # Later decisions first: a decision point's best action depends only on replies already fixed below it.
    for point in order:
        reaches = [(deal, chance * _rival_reach(game, deal, point[3], strategy, seat))
                   for deal, chance in engine.deals(game) if _fits(deal, point)]
        best, best_worth = None, None
        for action in engine.legal(game, point[3]):
            after = engine.step(game, point[3], action)
            worth = 0.0
            for deal, reach in reaches:
                if reach:
                    result = _walk(game, deal, after, policy)
                    worth += reach * (result if seat == 0 else -result)
            if best_worth is None or worth > best_worth:
                best, best_worth = action, worth
        reply[point] = best
    total = sum(chance * _walk(game, deal, START, policy) for deal, chance in engine.deals(game))
    return total if seat == 0 else -total


def exploitability(game: Game, strategy: Strategy) -> float:
    """What the best possible opponent wins per game from ``strategy``, averaged over the two seats."""
    return (best_response_value(game, strategy, 0) + best_response_value(game, strategy, 1)) / 2


def solve(game: Game, iterations: int = 1000) -> Strategy:
    """A near-unexploitable strategy: the average strategy of counterfactual regret minimization (CFR+ style
    regret floor, alternating updates). ``exploitability`` says how near."""
    points = engine.infosets(game)
    regret: dict[Infoset, dict[str, float]] = {i: {a: 0.0 for a in engine.legal(game, i[3])} for i in points}
    average: dict[Infoset, dict[str, float]] = {i: {a: 0.0 for a in engine.legal(game, i[3])} for i in points}

    def current(point: Infoset) -> dict[str, float]:
        positive = {a: max(r, 0.0) for a, r in regret[point].items()}
        total = sum(positive.values())
        return {a: (p / total if total else 1 / len(positive)) for a, p in positive.items()}

    def cfr(deal: Deal, history: History, reach: tuple[float, float], chance: float, updating: int, weight: float) -> float:
        if engine.finished(game, history):
            worth = _payoff(game, history, deal)
            return worth if updating == 0 else -worth
        point = engine.infoset(game, deal, history)
        player = point[0]
        policy = current(point)
        worths, node = {}, 0.0
        for action, p in policy.items():
            onward = (reach[0] * p, reach[1]) if player == 0 else (reach[0], reach[1] * p)
            worths[action] = cfr(deal, engine.step(game, history, action), onward, chance, updating, weight)
            node += p * worths[action]
        if player == updating:
            other = reach[1 - player] * chance
            for action in policy:
                regret[point][action] = max(regret[point][action] + other * (worths[action] - node), 0.0)
        else:
            for action, p in policy.items():
                average[point][action] += weight * reach[player] * p
        return node

    for iteration in range(1, iterations + 1):
        for updating in (0, 1):
            for deal, chance in engine.deals(game):
                cfr(deal, START, (1.0, 1.0), chance, updating, float(iteration))
    out = {}
    for point, sums in average.items():
        total = sum(sums.values())
        out[point] = {a: (s / total if total else 1 / len(sums)) for a, s in sums.items()}
    return out
