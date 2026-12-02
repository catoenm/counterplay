"""Scripted strategies for an agent's seat in the exchange game.

Each is a function from an agent's observation to a list of instructions. They
use nothing an agent is not shown, so they serve as baselines, as opponents and
as teachers. None of them is meant to be the best possible trader: they are the
simple styles a learner should be able to match and then beat.

- ``idle``   does nothing and earns nothing.
- ``taker``  trades at once against any resting order priced better than its
             estimate of the value by a margin. It pays the taker fee.
- ``maker``  keeps a buy and a sell order resting around its estimate and earns
             the spread and the rebate when others trade with it.
- ``tight``  is a maker that quotes one tick from its estimate instead of two:
             first in line for other traders' orders, with less room for error.
- ``sniper`` is a taker that only acts on large mispricings, the kind news leaves.
- ``both``   takes like the taker, then quotes like the maker.
"""
from __future__ import annotations

import math
from typing import Any, Callable

Strategy = Callable[[dict[str, Any]], list[dict[str, Any]]]


def estimate(observation: dict[str, Any], weight: float = 0.5) -> float:
    """The value, estimated from the agent's recent signals.

    A running average that restarts when a signal lands further from it than
    signal noise alone could put it, which is what news looks like.
    """
    noise = observation["rules"]["signal_noise_ticks"]
    history = observation["signal_history"]
    value = float(history[0])
    for signal in history[1:]:
        if abs(signal - value) > 2 * noise:
            value = float(signal)
        else:
            value += weight * (signal - value)
    return value


def _room(observation: dict[str, Any]) -> tuple[int, int]:
    """Shares the agent may still buy and sell within its position limit."""
    account, limit = observation["account"], observation["rules"]["position_limit"]
    return (limit - account["position"] - account["open_buy"],
            limit + account["position"] - account["open_sell"])


def _takes(observation: dict[str, Any], value: float, margin: float, most: int) -> list[dict[str, Any]]:
    """Immediate-or-cancel orders against every visible resting order priced better than value by the margin."""
    book, instructions = observation["book"], []
    can_buy, can_sell = _room(observation)
    limit = math.floor(value - margin)
    shares = sum(level["quantity"] for level in book["asks"] if level["price"] <= limit)
    if shares and can_buy > 0:
        instructions.append({"type": "limit", "side": "buy", "price": limit,
                             "quantity": min(shares, can_buy, most), "tif": "ioc"})
    limit = math.ceil(value + margin)
    shares = sum(level["quantity"] for level in book["bids"] if level["price"] >= limit)
    if shares and can_sell > 0:
        instructions.append({"type": "limit", "side": "sell", "price": limit,
                             "quantity": min(shares, can_sell, most), "tif": "ioc"})
    return instructions


def _quotes(observation: dict[str, Any], value: float, half_spread: float, size: int, levels: int,
            skew: int, already_buying: int = 0, already_selling: int = 0) -> list[dict[str, Any]]:
    """Cancel everything and rest fresh buy and sell orders around the value, leaning against inventory."""
    account, limit = observation["account"], observation["rules"]["position_limit"]
    center = value - account["position"] / skew
    can_buy = limit - account["position"] - already_buying          # after the cancel, nothing else is open
    can_sell = limit + account["position"] - already_selling
    instructions: list[dict[str, Any]] = [{"type": "cancel_all"}]
    for level in range(levels):
        bid, ask = math.floor(center - half_spread) - level, math.ceil(center + half_spread) + level
        buy, sell = min(size, can_buy), min(size, can_sell)
        if buy > 0:
            instructions.append({"type": "limit", "side": "buy", "price": bid, "quantity": buy, "tif": "post_only"})
            can_buy -= buy
        if sell > 0:
            instructions.append({"type": "limit", "side": "sell", "price": ask, "quantity": sell, "tif": "post_only"})
            can_sell -= sell
    return instructions


def idle(observation: dict[str, Any]) -> list[dict[str, Any]]:
    return []


def taker(margin: float = 1.0, most: int = 5_000) -> Strategy:
    def act(observation: dict[str, Any]) -> list[dict[str, Any]]:
        return _takes(observation, estimate(observation), margin, most)
    return act


def maker(half_spread: float = 2.0, size: int = 300, levels: int = 2, skew: int = 800) -> Strategy:
    def act(observation: dict[str, Any]) -> list[dict[str, Any]]:
        return _quotes(observation, estimate(observation), half_spread, size, levels, skew)
    return act


def both(margin: float = 1.0, half_spread: float = 2.0, size: int = 300, levels: int = 2, skew: int = 800,
         most: int = 5_000) -> Strategy:
    def act(observation: dict[str, Any]) -> list[dict[str, Any]]:
        value = estimate(observation)
        account = observation["account"]
        # The cancel comes first, so the takes are sized as if no order were open.
        clear = dict(observation, account=dict(account, open_buy=0, open_sell=0))
        takes = _takes(clear, value, margin, most)
        buying = sum(i["quantity"] for i in takes if i["side"] == "buy")
        selling = sum(i["quantity"] for i in takes if i["side"] == "sell")
        quotes = _quotes(observation, value, half_spread, size, levels, skew, buying, selling)
        return [quotes[0], *takes, *quotes[1:]]
    return act


STRATEGIES: dict[str, Strategy] = {
    "idle": idle,
    "taker": taker(),
    "sniper": taker(margin=3.0),
    "maker": maker(),
    "tight": maker(half_spread=1.0),
    "both": both(),
}


def play(market, strategies: list[Strategy]) -> None:
    """Play a game to the end with one strategy per agent seat."""
    while not market.done:
        agent = market.to_act()
        market.act(agent, strategies[agent](market.observation(agent)))
