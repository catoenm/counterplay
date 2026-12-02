"""Exact answers about strategies in a small betting game. No sampling anywhere.

A strategy maps each decision point (``game.Infoset``) to probabilities over the actions legal there.

    value(rules, a, b)             what strategy ``a`` wins a hand in seat 0 against ``b`` in seat 1
    exploitability(rules, s)       what the best possible opponent wins a hand from ``s``, averaged over seats
                                   (0 for an unexploitable strategy)
    action_values(rules, s, rival) for every decision point, what each action is worth there to a player
                                   who then follows ``s``, against ``rival``: the exact score for training
    solve(rules)                   a near-unexploitable strategy, by counterfactual regret minimization
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable

from . import game
from .game import History, Infoset, Rules

Strategy = dict[Infoset, dict[str, float]]


def uniform(rules: Rules) -> Strategy:
    out = {}
    for infoset in game.infosets(rules):
        options = game.legal(rules, infoset[3])
        out[infoset] = {action: 1 / len(options) for action in options}
    return out


def _walk(rules: Rules, cards: tuple[int, int], public: int | None, history: History,
          act: Callable[[Infoset], dict[str, float]]) -> float:
    """Player 0's expected winnings from this point when both seats choose by ``act``."""
    if game.finished(rules, history):
        return game.payoff(rules, history, cards, public)
    player = game.to_act(history)
    infoset = (player, cards[player], public if game.needs_public_card(rules, history) else None, history)
    return sum(p * _walk(rules, cards, public, game.step(rules, history, action), act)
               for action, p in act(infoset).items() if p)


def value(rules: Rules, first: Strategy, second: Strategy) -> float:
    """Expected winnings per hand of ``first`` in seat 0 against ``second`` in seat 1."""
    return sum(chance * _walk(rules, cards, public, ((),), lambda i: (first if i[0] == 0 else second)[i])
               for cards, public, chance in game.deals(rules))


def action_values(rules: Rules, own: Strategy, rival: Strategy) -> dict[Infoset, dict[str, float]]:
    """For each decision point of either seat: the expected winnings of the player to act for each legal
    action, given what it knows there, if it follows ``own`` afterwards and the other seat plays ``rival``."""
    totals: dict[Infoset, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    weight: dict[Infoset, float] = defaultdict(float)
    for seat in (0, 1):
        policy = lambda i: (own if i[0] == seat else rival)[i]   # noqa: E731

        def visit(cards, public, history: History, reach: float) -> None:
            """``reach``: chance times the rival's probability of playing to here (the player's own choices excluded)."""
            if game.finished(rules, history) or reach == 0:
                return
            player = game.to_act(history)
            infoset = (player, cards[player], public if game.needs_public_card(rules, history) else None, history)
            for action in game.legal(rules, history):
                after = game.step(rules, history, action)
                if player == seat:
                    worth = _walk(rules, cards, public, after, policy)
                    totals[infoset][action] += reach * (worth if seat == 0 else -worth)
                    visit(cards, public, after, reach)
                else:
                    visit(cards, public, after, reach * policy(infoset).get(action, 0.0))
            if player == seat:
                weight[infoset] += reach

        for cards, public, chance in game.deals(rules):
            visit(cards, public, ((),), chance)
    return {infoset: {action: total / weight[infoset] for action, total in actions.items()}
            for infoset, actions in totals.items() if weight[infoset] > 0}


def best_response_value(rules: Rules, strategy: Strategy, seat: int) -> float:
    """What a player in ``seat`` wins per hand against ``strategy`` when it plays the best possible reply."""
    order = sorted({i for i in game.infosets(rules) if i[0] == seat}, key=lambda i: -sum(len(r) for r in i[3]))
    reply: dict[Infoset, str] = {}

    def policy(infoset: Infoset) -> dict[str, float]:
        return {reply[infoset]: 1.0} if infoset[0] == seat else strategy[infoset]

    # Later decisions first: a decision point's best action depends only on replies already fixed below it.
    for infoset in order:
        best, best_worth = None, None
        for action in game.legal(rules, infoset[3]):
            worth = 0.0
            for cards, public, chance in game.deals(rules):
                if cards[seat] != infoset[1] or (infoset[2] is not None and public != infoset[2]):
                    continue
                if infoset[2] is None and game.needs_public_card(rules, infoset[3]):
                    continue
                reach = chance * _rival_reach(rules, cards, public, infoset[3], strategy, seat)
                if reach:
                    result = _walk(rules, cards, public, game.step(rules, infoset[3], action), policy)
                    worth += reach * (result if seat == 0 else -result)
            if best_worth is None or worth > best_worth:
                best, best_worth = action, worth
        reply[infoset] = best
    total = sum(chance * _walk(rules, cards, public, ((),), policy) for cards, public, chance in game.deals(rules))
    return total if seat == 0 else -total


def _rival_reach(rules: Rules, cards, public, target: History, strategy: Strategy, seat: int) -> float:
    """The probability that the other seat's own choices lead to ``target`` (the player's choices taken as given)."""
    reach, history = 1.0, ((),)
    flat = [action for actions in target for action in actions]
    for action in flat:
        player = game.to_act(history)
        if player != seat:
            infoset = (player, cards[player], public if game.needs_public_card(rules, history) else None, history)
            reach *= strategy[infoset].get(action, 0.0)
            if reach == 0:
                return 0.0
        history = game.step(rules, history, action)
    return reach


def exploitability(rules: Rules, strategy: Strategy) -> float:
    """What the best possible opponent wins per hand from ``strategy``, averaged over the two seats."""
    return (best_response_value(rules, strategy, 0) + best_response_value(rules, strategy, 1)) / 2


def solve(rules: Rules, iterations: int = 2000) -> Strategy:
    """A near-unexploitable strategy: the average strategy of counterfactual regret minimization (CFR+ style
    regret floor, alternating updates). ``exploitability`` says how near."""
    regret: dict[Infoset, dict[str, float]] = {i: {a: 0.0 for a in game.legal(rules, i[3])} for i in game.infosets(rules)}
    average: dict[Infoset, dict[str, float]] = {i: {a: 0.0 for a in game.legal(rules, i[3])} for i in game.infosets(rules)}

    def current(infoset: Infoset) -> dict[str, float]:
        positive = {a: max(r, 0.0) for a, r in regret[infoset].items()}
        total = sum(positive.values())
        return {a: (p / total if total else 1 / len(positive)) for a, p in positive.items()}

    def cfr(cards, public, history: History, reach: tuple[float, float], chance: float, updating: int, weight: float) -> float:
        if game.finished(rules, history):
            worth = game.payoff(rules, history, cards, public)
            return worth if updating == 0 else -worth
        player = game.to_act(history)
        infoset = (player, cards[player], public if game.needs_public_card(rules, history) else None, history)
        policy = current(infoset)
        worths, node = {}, 0.0
        for action, p in policy.items():
            onward = (reach[0] * p, reach[1]) if player == 0 else (reach[0], reach[1] * p)
            worths[action] = cfr(cards, public, game.step(rules, history, action), onward, chance, updating, weight)
            node += p * worths[action]
        if player == updating:
            other = reach[1 - player] * chance
            for action in policy:
                regret[infoset][action] = max(regret[infoset][action] + other * (worths[action] - node), 0.0)
        else:
            for action, p in policy.items():
                average[infoset][action] += weight * reach[player] * p
        return node

    for iteration in range(1, iterations + 1):
        for updating in (0, 1):
            for cards, public, chance in game.deals(rules):
                cfr(cards, public, ((),), (1.0, 1.0), chance, updating, float(iteration))
    out = {}
    for infoset, sums in average.items():
        total = sum(sums.values())
        out[infoset] = {a: (s / total if total else 1 / len(sums)) for a, s in sums.items()}
    return out
