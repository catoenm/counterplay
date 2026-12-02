"""A separately versioned order book with two strategic traders and blind flow.

Background order *intentions* and event priority are fixed before play, using an
RNG independent of settlement and private signals. Execution remains endogenous:
an order may fill differently or be capped by its owner's unreserved resources.
No account is replenished. The matching engine is inherited unchanged from the
earlier market; its old reward and background process are not used here.
"""

from __future__ import annotations

import copy
import hashlib
import random
from dataclasses import asdict
from fractions import Fraction
from typing import Any

from .market import MarketEnv, _Account


def _rng(seed: int, purpose: str) -> random.Random:
    raw = hashlib.sha256(f"orderbook-v2:{seed}:{purpose}".encode()).digest()
    return random.Random(int.from_bytes(raw, "big"))


def _integer(value: int, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


class OrderBookEnvV2(MarketEnv):
    """Integer exchange; observations expose only the player's available view.

    All actors' choices for a round are intentions against its starting state.
    Background traders do not choose from, or observe, that state. Their fixed
    intentions are processed alongside the two legal strategic actions in a
    pre-sampled order. Background quotes expire after ``background_ttl`` rounds;
    strategic quotes persist until filled, canceled, or terminal settlement.
    """

    name = "orderbook_v2"
    PUBLIC_ANCHOR = 100
    REWARD_SCALE = 128

    def __init__(self, seed: int, regime: str = "train", max_rounds: int = 8,
                 background_count: int = 8, background_ttl: int = 2,
                 background_cash: int = 2400, background_inventory: int = 24,
                 fee: int | None = None):
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        if regime not in {"train", "eval", "ood"}:
            raise ValueError("regime must be train, eval, or ood")
        self.seed, self.regime = seed, regime
        self.max_rounds = _integer(max_rounds, "max_rounds", 1, 64)
        self.background_count = _integer(background_count, "background_count", 2, 64)
        if background_count % 2:
            raise ValueError("background_count must be even")
        self.background_ttl = _integer(background_ttl, "background_ttl", 1, 2)
        self.background_cash = _integer(background_cash, "background_cash", 0, 10**9)
        self.background_inventory = _integer(background_inventory, "background_inventory", 0, 10**6)
        self.fee = _integer((1 if regime == "ood" else 0) if fee is None else fee,
                            "fee", 0, 10)
        self.signal_noise = 6 if regime == "ood" else 3
        self.value_spread = 20 if regime == "ood" else 10
        self.turn, self.done = 0, False
        self.background_ids = tuple(range(2, 2 + background_count))
        self._terminal_value = self.PUBLIC_ANCHOR + _rng(seed, "settlement").randint(
            -self.value_spread, self.value_spread)
        self._signals = [self._terminal_value + _rng(seed, f"signal-{p}").randint(
            -self.signal_noise, self.signal_noise) for p in (0, 1)]

        flow = _rng(seed, "blind-flow")
        sides = ["buy"] * (background_count // 2) + ["sell"] * (background_count // 2)
        flow.shuffle(sides)
        self._initial_background_orders = [
            {"owner": owner, "side": side,
             "price": self.PUBLIC_ANCHOR + (flow.randint(-5, -1) if side == "buy"
                                             else flow.randint(1, 5)),
             "quantity": flow.choice((1, 2))}
            for owner, side in zip(self.background_ids, sides)]
        self._schedule = []
        for _ in range(self.max_rounds):
            orders = [{"owner": owner, "side": flow.choice(("buy", "sell")),
                       "price": self.PUBLIC_ANCHOR + flow.randint(-10, 10),
                       "quantity": flow.choice((1, 2))} for owner in self.background_ids]
            priority = [0, 1, *self.background_ids]
            flow.shuffle(priority)
            self._schedule.append({"priority": priority, "orders": orders})

        self._accounts = {p: _Account(self.INITIAL_CASH, self.INITIAL_INVENTORY)
                          for p in (0, 1)}
        self._accounts.update({p: _Account(background_cash, background_inventory)
                               for p in self.background_ids})
        self._initial_accounts = {p: asdict(a) for p, a in self._accounts.items()}
        self._initial_cash = sum(a.cash for a in self._accounts.values())
        self._initial_inventory = sum(a.inventory for a in self._accounts.values())
        self._orders = []
        self._next_order_id = 1
        self._trades, self._rounds = [], []
        self._fees_collected = 0
        self._fees_by_owner = {p: 0 for p in self._accounts}
        self._submitted_units = {0: 0, 1: 0}
        self._filled_units = {0: 0, 1: 0}
        self._canceled_units = {0: 0, 1: 0}
        self._background_expiry = {}
        self._background_events = []
        for intent in self._initial_background_orders:
            self._background_submit(intent, phase="initial")
        self._assert_invariants()

    def configuration(self) -> dict[str, Any]:
        return {"version": 2, "regime": self.regime, "max_rounds": self.max_rounds,
                "background_count": self.background_count, "background_ttl": self.background_ttl,
                "background_cash": self.background_cash,
                "background_inventory": self.background_inventory, "fee": self.fee,
                "signal_noise": self.signal_noise, "value_spread": self.value_spread,
                "public_anchor": self.PUBLIC_ANCHOR, "reward_scale": self.REWARD_SCALE}

    def _background_submit(self, intent: dict[str, Any], *, phase: str) -> None:
        owner, side, price = intent["owner"], intent["side"], intent["price"]
        cash, inventory = self._available(owner)
        capacity = cash // (price + self.fee) if side == "buy" else inventory
        accepted = min(intent["quantity"], capacity)
        event = {"phase": phase, "round": self.turn, "intent": dict(intent),
                 "accepted_quantity": accepted,
                 "outcome": "accepted" if accepted == intent["quantity"] else
                            ("capped" if accepted else "skipped_insufficient_resources")}
        if accepted:
            identifier = self._submit(owner, side, price, accepted)
            event["order_id"] = identifier
            if any(o.order_id == identifier for o in self._orders):
                self._background_expiry[identifier] = self.turn + self.background_ttl
        self._background_events.append(event)

    def _expire_background(self) -> list[int]:
        expired = []
        for order in list(self._orders):
            deadline = self._background_expiry.get(order.order_id)
            if deadline is not None and deadline <= self.turn:
                self._cancel(order.owner, order.order_id)
                expired.append(order.order_id)
        live = {o.order_id for o in self._orders}
        self._background_expiry = {i: t for i, t in self._background_expiry.items() if i in live}
        return expired

    def observation(self, player: int) -> dict[str, Any]:
        self._check_player(player)
        cash_reserved, inventory_reserved = self._reserved(player)
        account = self._accounts[player]
        return {"game": self.name, "player": player, "round": self.turn,
                "rounds_remaining": self.max_rounds - self.turn,
                "rules": {
                    "objective": "Maximize your own terminal excess wealth relative to holding your initial endowment.",
                    "terminal_reward": "Your excess wealth p earns p/(128+abs(p)); the other player's score is independent.",
                    "settlement": "Inventory settles at a hidden exogenous value; trades cannot change it.",
                    "signal": f"Your fixed private signal is terminal value plus uniform integer noise +/-{self.signal_noise}.",
                    "value_prior": [self.PUBLIC_ANCHOR - self.value_spread,
                                    self.PUBLIC_ANCHOR + self.value_spread],
                    "execution": "Persistent limit orders, price-time priority, resting price. Simultaneous choices have pre-sampled random priority. No borrowing or self-trades.",
                    "background": f"{self.background_count} blind traders have fixed order intentions independent of settlement, signals, and player actions; their quotes expire after {self.background_ttl} rounds. Their resources are finite.",
                    "public_price_anchor": self.PUBLIC_ANCHOR,
                    "fee_per_unit_per_side": self.fee},
                "private_signal": self._signals[player],
                "account": {"cash": account.cash, "inventory": account.inventory,
                            "reserved_cash": cash_reserved, "reserved_inventory": inventory_reserved},
                "book": {"bids": self._book("buy"), "asks": self._book("sell")},
                "own_orders": [{"id": o.order_id, "side": o.side, "price": o.price,
                                "quantity": o.quantity} for o in self._orders if o.owner == player],
                "recent_trades": [{k: t[k] for k in ("round", "price", "quantity")}
                                  for t in self._trades[-4:]]}

    def legal_actions(self, player: int) -> list[dict[str, Any]]:
        self._check_player(player)
        if self.done:
            return []
        result = [{"type": "hold"}]
        if any(o.owner == player for o in self._orders):
            result.append({"type": "cancel"})
        bids, asks = self._book("buy"), self._book("sell")
        prices = sorted({bids[0]["price"] if bids else self.PUBLIC_ANCHOR - 2,
                         self.PUBLIC_ANCHOR,
                         asks[0]["price"] if asks else self.PUBLIC_ANCHOR + 2})
        cash, inventory = self._available(player)
        for side in ("buy", "sell"):
            for price in prices:
                for quantity in (1, 2):
                    if ((side == "buy" and (price + self.fee) * quantity <= cash)
                            or (side == "sell" and quantity <= inventory)):
                        result.append({"type": "limit", "side": side,
                                       "price": price, "quantity": quantity})
        return result

    def step(self, actions: dict[int, dict[str, Any]]) -> None:
        if self.done:
            raise ValueError("episode is already terminal")
        if not isinstance(actions, dict) or set(actions) != {0, 1} or any(type(k) is not int for k in actions):
            raise ValueError("both simultaneous actions are required")
        for player in (0, 1):
            action = actions[player]
            if (not isinstance(action, dict) or action not in self.legal_actions(player)
                    or any(type(action[k]) is not int for k in ("price", "quantity") if k in action)):
                raise ValueError(f"illegal action for player {player}")
        event = self._schedule[self.turn]
        intentions = {item["owner"]: item for item in event["orders"]}
        before_trades, before_background = len(self._trades), len(self._background_events)
        for owner in event["priority"]:
            if owner in intentions:
                self._background_submit(intentions[owner], phase="round")
            else:
                action = actions[owner]
                if action["type"] == "cancel":
                    self._cancel(owner)
                elif action["type"] == "limit":
                    self._submit(owner, action["side"], action["price"], action["quantity"])
        record = {"round": self.turn, "actions": copy.deepcopy(actions),
                  "event_priority": list(event["priority"]),
                  "background_events": copy.deepcopy(self._background_events[before_background:]),
                  "trades": copy.deepcopy(self._trades[before_trades:])}
        self.turn += 1
        self.done = self.turn >= self.max_rounds
        if self.done:
            for owner in self._accounts:
                self._cancel(owner)
            self._background_expiry.clear()
            record["expired_background_order_ids"] = []
        else:
            record["expired_background_order_ids"] = self._expire_background()
        self._rounds.append(record)
        self._assert_invariants()

    def returns(self) -> list[float]:
        if not self.done:
            raise ValueError("returns are only available after settlement")
        return [float(Fraction(self._pnl(p), self.REWARD_SCALE + abs(self._pnl(p))))
                for p in (0, 1)]

    def _account_pnl(self, owner: int) -> int:
        initial, account = self._initial_accounts[owner], self._accounts[owner]
        return account.cash - initial["cash"] + (account.inventory - initial["inventory"]) * self._terminal_value

    def metrics(self) -> dict[str, Any]:
        pnl = [self._pnl(p) for p in (0, 1)] if self.done else None
        contracts = {"strategic_to_strategic": 0, "strategic_to_background": 0,
                     "background_to_background": 0}
        for trade in self._trades:
            strategic = int(trade["buyer"] in (0, 1)) + int(trade["seller"] in (0, 1))
            category = ("strategic_to_strategic" if strategic == 2 else
                        "strategic_to_background" if strategic == 1 else "background_to_background")
            contracts[category] += trade["quantity"]
        return {"game": self.name, "regime": self.regime, "rounds": self.turn,
                "terminal": self.done, "terminal_value": self._terminal_value if self.done else None,
                "absolute_pnl": pnl,
                "excess_wealth_return": [p / 1000 for p in pnl] if pnl is not None else None,
                "relative_pnl": [pnl[0] - pnl[1], pnl[1] - pnl[0]] if pnl is not None else None,
                "returns": self.returns() if self.done else None,
                "reward_formula": "p/(128+abs(p)) independently for each strategic player; p is own excess terminal wealth",
                "cash": [self._accounts[p].cash for p in (0, 1)],
                "inventory": [self._accounts[p].inventory for p in (0, 1)],
                "fees": [self._fees_by_owner[p] for p in (0, 1)],
                "filled_units": [self._filled_units[p] for p in (0, 1)],
                "submitted_units": [self._submitted_units[p] for p in (0, 1)],
                "canceled_units": [self._canceled_units[p] for p in (0, 1)],
                "trade_count": len(self._trades), "contract_units": contracts,
                "volume_convention": "Each contract counted once; strategic-to-strategic contracts fill two strategic participants.",
                "exchange_fees": self._fees_collected,
                "background_count": self.background_count,
                "background_outcomes": [{"owner": p, "cash": self._accounts[p].cash,
                    "inventory": self._accounts[p].inventory, "fees": self._fees_by_owner[p],
                    "absolute_pnl": self._account_pnl(p) if self.done else None}
                    for p in self.background_ids],
                "conservation": {"initial_cash": self._initial_cash,
                    "cash_plus_fees": sum(a.cash for a in self._accounts.values()) + self._fees_collected,
                    "initial_inventory": self._initial_inventory,
                    "inventory": sum(a.inventory for a in self._accounts.values()),
                    "all_account_pnl_plus_fees": (sum(self._account_pnl(p) for p in self._accounts)
                                                    + self._fees_collected) if self.done else None}}

    def snapshot(self) -> dict[str, Any]:
        """Omniscient evidence only; never include this object in policy input."""
        return {"game": self.name, "seed": self.seed, "configuration": self.configuration(),
                "turn": self.turn, "done": self.done, "max_rounds": self.max_rounds,
                "terminal_value": self._terminal_value, "private_signals": list(self._signals),
                "accounts": {p: asdict(a) for p, a in self._accounts.items()},
                "initial_accounts": copy.deepcopy(self._initial_accounts),
                "orders": [asdict(o) for o in self._orders],
                "trades": copy.deepcopy(self._trades), "rounds": copy.deepcopy(self._rounds),
                "initial_background_orders": copy.deepcopy(self._initial_background_orders),
                "schedule": copy.deepcopy(self._schedule),
                "background_events": copy.deepcopy(self._background_events),
                "background_expiry": dict(self._background_expiry), "metrics": self.metrics()}
