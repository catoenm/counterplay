"""Four strategic traders and heterogeneous, finite-resource background demand.

Only ``observation`` is policy-visible. Background plans use a common beginning-
of-round public view plus each trader's own persistent private state. Event
priority is sampled before play. The matching engine is inherited unchanged;
private goals can cap execution quantities but cannot reprice an already chosen
intention using later information. Full snapshots are omniscient replay evidence.
"""
from __future__ import annotations

import copy
import hashlib
import math
import random
from dataclasses import asdict
from fractions import Fraction
from typing import Any

from .market import MarketEnv, _Account


def _rng(seed: int, purpose: str) -> random.Random:
    raw = hashlib.sha256(f"orderbook-v3:{seed}:{purpose}".encode()).digest()
    return random.Random(int.from_bytes(raw, "big"))


def _integer(value: int, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


class OrderBookEnvV3(MarketEnv):
    """An identified public exchange with four private strategic decision makers."""

    name = "orderbook_v3"
    PUBLIC_ANCHOR = 100
    REWARD_SCALE = 128
    STRATEGIC_COUNT = 4
    BACKGROUND_POLICY_VERSION = 2
    PUBLIC_MEMORY_VERSION = 1
    STRATEGIES = ("dca_buyer", "patient_buyer", "urgent_seller", "momentum_trader",
                  "value_trader", "inventory_market_maker")

    def __init__(self, seed: int, regime: str = "train", max_rounds: int = 128,
                 background_count: int = 12, background_cash: int = 2400,
                 background_inventory: int = 24, fee: int | None = None,
                 history_rounds: int = 4, recent_trade_limit: int = 32):
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        if regime not in {"train", "eval", "ood"}:
            raise ValueError("regime must be train, eval, or ood")
        self.seed, self.regime = seed, regime
        self.max_rounds = _integer(max_rounds, "max_rounds", 1, 256)
        self.background_count = _integer(background_count, "background_count", 6, 60)
        if self.background_count % len(self.STRATEGIES):
            raise ValueError("background_count must be a multiple of six")
        self.background_cash = _integer(background_cash, "background_cash", 0, 10**9)
        self.background_inventory = _integer(background_inventory, "background_inventory", 0, 10**6)
        self.history_rounds = _integer(history_rounds, "history_rounds", 1, 16)
        self.recent_trade_limit = _integer(recent_trade_limit, "recent_trade_limit", 1, 128)
        self.fee = _integer((1 if regime == "ood" else 0) if fee is None else fee, "fee", 0, 10)
        self.signal_noise = 6 if regime == "ood" else 3
        self.background_signal_noise = 10 if regime == "ood" else 6
        self.value_spread = 20 if regime == "ood" else 10
        self.turn, self.done = 0, False
        self.strategic_ids = tuple(range(self.STRATEGIC_COUNT))
        self.background_ids = tuple(range(self.STRATEGIC_COUNT, self.STRATEGIC_COUNT+self.background_count))
        self._terminal_value = self.PUBLIC_ANCHOR + _rng(seed, "settlement").randint(-self.value_spread, self.value_spread)
        self._signals = [self._terminal_value + _rng(seed, f"signal-{p}").randint(-self.signal_noise, self.signal_noise)
                         for p in self.strategic_ids]
        self._accounts = {p: _Account(self.INITIAL_CASH, self.INITIAL_INVENTORY) for p in self.strategic_ids}
        self._accounts.update({p: _Account(background_cash, background_inventory) for p in self.background_ids})
        self._initial_accounts = {p: asdict(a) for p, a in self._accounts.items()}
        self._initial_cash = sum(a.cash for a in self._accounts.values())
        self._initial_inventory = sum(a.inventory for a in self._accounts.values())
        names = [f"T{i:02d}" for i in range(len(self._accounts))]
        _rng(seed, "pseudonyms").shuffle(names)
        self._pseudonyms = dict(zip(self._accounts, names, strict=True))
        kinds = list(self.STRATEGIES) * (self.background_count // len(self.STRATEGIES))
        _rng(seed, "strategy-assignment").shuffle(kinds)
        self._background_profiles = {owner: self._profile(owner, kind) for owner, kind in zip(self.background_ids, kinds, strict=True)}
        self._schedule = []
        priority_rng = _rng(seed, "event-priority")
        for _ in range(self.max_rounds):
            priority = list(self._accounts)
            priority_rng.shuffle(priority)
            self._schedule.append({"priority": priority})
        self._orders, self._trades, self._rounds, self._activity = [], [], [], []
        self._next_order_id = 1
        self._fees_collected = 0
        self._fees_by_owner = {p: 0 for p in self._accounts}
        self._submitted_units = {p: 0 for p in self._accounts}
        self._filled_units = {p: 0 for p in self._accounts}
        self._canceled_units = {p: 0 for p in self._accounts}
        self._submitted_by_side = {p: {"buy": 0, "sell": 0} for p in self._accounts}
        self._bought_units = {p: 0 for p in self._accounts}
        self._sold_units = {p: 0 for p in self._accounts}
        self._gross_buy_spending = {p: 0 for p in self._accounts}
        self._initial_background_orders = []
        # Initial two-sided depth does not reveal a hidden valuation: all maker
        # quotes bracket the public anchor, so initialization never trades.
        for owner in self.background_ids:
            profile = self._background_profiles[owner]
            if profile["strategy"] != "inventory_market_maker":
                continue
            for side, direction in (("buy", -1), ("sell", 1)):
                price = self.PUBLIC_ANCHOR + direction * (profile["spread"] + self.fee)
                cash, inventory = self._available(owner)
                quantity = min(profile["quote_size"], cash // (price+self.fee) if side == "buy" else inventory)
                if quantity:
                    identifier = self._submit(owner, side, price, quantity)
                    self._initial_background_orders.append({"owner": owner, "side": side,
                        "price": price, "quantity": quantity, "order_id": identifier})
        self._assert_invariants()

    def _profile(self, owner: int, kind: str) -> dict[str, Any]:
        rng = _rng(self.seed, f"profile-{owner}")
        profile = {"strategy": kind, "belief": self._terminal_value + rng.randint(
            -self.background_signal_noise, self.background_signal_noise)}
        if kind == "dca_buyer":
            interval = rng.choice((1, 2, 3))
            phase = rng.randrange(min(interval, self.max_rounds))
            installments = len(range(phase, self.max_rounds, interval))
            budget = self.background_cash * rng.randint(45, 80) // 100
            profile.update(interval=interval, phase=phase, cash_budget=budget,
                           installment_count=installments)
        elif kind == "patient_buyer":
            budget = self.background_cash * rng.randint(40, 75) // 100
            profile.update(cash_budget=budget, margin=rng.randint(2, 5), lot_size=rng.randint(1, 3))
        elif kind == "urgent_seller":
            sell_target = self.background_inventory * rng.randint(30, 65) // 100
            profile.update(target_inventory=self.background_inventory-sell_target,
                           deadline=rng.randint(max(1, self.max_rounds//2), self.max_rounds),
                           initial_markup=rng.randint(1, 4))
        elif kind == "momentum_trader":
            band = rng.randint(4, 8)
            profile.update(trend_threshold=rng.randint(1, 3), lot_size=rng.randint(1, 2),
                           inventory_floor=max(0, self.background_inventory-band),
                           inventory_ceiling=self.background_inventory+band)
        elif kind == "value_trader":
            profile.update(margin=rng.randint(1, 3), lot_size=rng.randint(1, 3))
        else:
            profile.update(inventory_target=max(0, self.background_inventory+rng.randint(-3, 3)),
                           spread=rng.randint(1, 2), skew_scale=rng.randint(2, 4), quote_size=rng.randint(1, 2))
        return profile

    def configuration(self) -> dict[str, Any]:
        return {"version": 3, "strategic_count": self.STRATEGIC_COUNT, "regime": self.regime,
                "max_rounds": self.max_rounds, "background_count": self.background_count,
                "background_cash": self.background_cash, "background_inventory": self.background_inventory,
                "fee": self.fee, "history_rounds": self.history_rounds,
                "recent_trade_limit": self.recent_trade_limit, "signal_noise": self.signal_noise,
                "background_signal_noise": self.background_signal_noise, "value_spread": self.value_spread,
                "public_anchor": self.PUBLIC_ANCHOR, "reward_scale": self.REWARD_SCALE,
                "background_policy_version": self.BACKGROUND_POLICY_VERSION,
                "public_memory_version": self.PUBLIC_MEMORY_VERSION}

    def active_players(self) -> list[int]:
        return [] if self.done else list(self.strategic_ids)

    def _check_player(self, player: int) -> None:
        if type(player) is not int or player not in self.strategic_ids:
            raise ValueError("player must be one of 0, 1, 2, 3")

    def _submit(self, owner: int, side: str, price: int, quantity: int) -> int:
        start = len(self._trades)
        identifier = super()._submit(owner, side, price, quantity)
        self._submitted_by_side[owner][side] += quantity
        for trade in self._trades[start:]:
            quantity = trade["quantity"]
            self._bought_units[trade["buyer"]] += quantity
            self._sold_units[trade["seller"]] += quantity
            self._gross_buy_spending[trade["buyer"]] += (trade["price"]+self.fee)*quantity
        return identifier

    def _public_view(self) -> dict[str, Any]:
        first = max(0, self.turn-self.history_rounds)
        trades = [t for t in self._trades if first <= t["round"] < self.turn][-self.recent_trade_limit:]
        activity = []
        fields = ("buy_submitted", "sell_submitted", "canceled", "bought", "sold")
        for owner in self._accounts:
            totals = {key: 0 for key in fields}
            for record in self._activity:
                if first <= record["round"] < self.turn:
                    for key in fields:
                        totals[key] += record["owners"][owner][key]
            if any(totals.values()):
                activity.append({"trader": self._pseudonyms[owner], "first_round": first,
                                 "last_round": self.turn-1, **totals})
        # Internal account insertion order groups strategic IDs first. Public
        # row order must not undo the randomized pseudonym assignment.
        activity.sort(key=lambda row: row["trader"])
        return {"round": self.turn, "book": {"bids": self._book("buy"), "asks": self._book("sell")},
                "public_orders": [{"id": o.order_id, "trader": self._pseudonyms[o.owner],
                    "side": o.side, "price": o.price, "quantity": o.quantity} for o in self._orders],
                "public_trades": [{"round": t["round"], "price": t["price"], "quantity": t["quantity"],
                    "buyer": self._pseudonyms[t["buyer"]], "seller": self._pseudonyms[t["seller"]]} for t in trades],
                "public_activity": activity, "public_memory": self._public_memory()}

    def _public_memory(self) -> list[dict[str, Any]]:
        """Bounded, causal statistics of completed-round public exchange events.

        The row count depends on participants, not episode length. No private
        account, objective, strategy or future event is consulted. Submitted
        quantities count accepted order submissions (including later canceled
        orders); submission cadence counts rounds rather than individual orders.
        Initial pre-round quotes are visible in the book but are outside these
        completed-round totals. Gap moments preserve mean/variability without an
        unbounded transcript. They are descriptive memory, not inferred motives.
        """
        fields = ("buy_submitted", "sell_submitted", "canceled", "bought", "sold")
        rows = {owner: {"trader": name, **dict.fromkeys(fields, 0),
                      "submission_rounds": 0, "last_submission_round": -1,
                      "submission_gap_sum": 0, "submission_gap_squared_sum": 0,
                      "last_trade_round": -1, "buy_notional": 0, "sell_notional": 0}
                for owner, name in self._pseudonyms.items()}
        for record in self._activity:
            turn = record["round"]
            if not 0 <= turn < self.turn:
                continue
            for owner, activity in record["owners"].items():
                row = rows[owner]
                for key in fields:
                    row[key] += activity[key]
                if activity["buy_submitted"] or activity["sell_submitted"]:
                    previous = row["last_submission_round"]
                    if previous >= 0:
                        gap = turn-previous
                        row["submission_gap_sum"] += gap
                        row["submission_gap_squared_sum"] += gap*gap
                    row["submission_rounds"] += 1
                    row["last_submission_round"] = turn
        for trade in self._trades:
            if not 0 <= trade["round"] < self.turn:
                continue
            for owner, key in ((trade["buyer"], "buy_notional"), (trade["seller"], "sell_notional")):
                rows[owner][key] += trade["price"]*trade["quantity"]
                rows[owner]["last_trade_round"] = trade["round"]
        return sorted((row for row in rows.values() if any(row[key] for key in fields)),
                      key=lambda row: row["trader"])

    def observation(self, player: int) -> dict[str, Any]:
        self._check_player(player)
        public = self._public_view()
        cash_reserved, inventory_reserved = self._reserved(player)
        account = self._accounts[player]
        return {"game": self.name, "player": player, "role_count": self.STRATEGIC_COUNT,
                "round": self.turn, "rounds_remaining": self.max_rounds-self.turn,
                "rules": {
                    "objective": "Maximize your own terminal excess wealth relative to holding your initial endowment.",
                    "terminal_reward": "Your excess wealth p earns p/(128+abs(p)); every player's score is independent.",
                    "settlement": "Inventory settles at a hidden exogenous value; trades cannot change it.",
                    "signal": f"Your fixed private signal is terminal value plus uniform integer noise +/-{self.signal_noise}.",
                    "value_prior": [self.PUBLIC_ANCHOR-self.value_spread, self.PUBLIC_ANCHOR+self.value_spread],
                    "execution": "Persistent limit orders, price-time priority, resting price. All choices use the same beginning-of-round information, with pre-sampled random priority. No borrowing or self-trades. Cancel removes all your resting orders.",
                    "background": f"{self.background_count} other finite-resource participants have persistent private objectives. Pseudonyms mix all participants and stay fixed only within this episode; they do not label strategies. Public activity covers the last {self.history_rounds} completed rounds; the identified trade tape contains at most {self.recent_trade_limit} trades from that window. Public memory summarizes all completed rounds, excluding initial pre-round quotes. Private goals and accounts are not public.",
                    "public_price_anchor": self.PUBLIC_ANCHOR, "fee_per_unit_per_side": self.fee},
                "private_signal": self._signals[player], "self_pseudonym": self._pseudonyms[player],
                "account": {"cash": account.cash, "inventory": account.inventory,
                            "reserved_cash": cash_reserved, "reserved_inventory": inventory_reserved},
                "book": public["book"],
                "own_orders": [{"id": o.order_id, "side": o.side, "price": o.price,
                                "quantity": o.quantity} for o in self._orders if o.owner == player],
                "recent_trades": [{k: t[k] for k in ("round", "price", "quantity")} for t in public["public_trades"][-4:]],
                "public_orders": public["public_orders"], "public_trades": public["public_trades"],
                "public_activity": public["public_activity"], "public_memory": public["public_memory"]}

    def legal_actions(self, player: int) -> list[dict[str, Any]]:
        self._check_player(player)
        if self.done:
            return []
        result = [{"type": "hold"}]
        if any(o.owner == player for o in self._orders):
            result.append({"type": "cancel"})
        bids, asks = self._book("buy"), self._book("sell")
        prices = sorted({bids[0]["price"] if bids else self.PUBLIC_ANCHOR-2,
                         self.PUBLIC_ANCHOR, asks[0]["price"] if asks else self.PUBLIC_ANCHOR+2})
        cash, inventory = self._available(player)
        for side in ("buy", "sell"):
            for price in prices:
                for quantity in (1, 2):
                    if ((side == "buy" and (price+self.fee)*quantity <= cash)
                            or (side == "sell" and quantity <= inventory)):
                        result.append({"type": "limit", "side": side, "price": price, "quantity": quantity})
        return result

    def _background_private(self, owner: int) -> dict[str, Any]:
        return {"profile": copy.deepcopy(self._background_profiles[owner]),
                "account": asdict(self._accounts[owner]),
                "gross_buy_spending": self._gross_buy_spending[owner]}

    def _background_plan(self, owner: int, public: dict[str, Any], private: dict[str, Any]) -> dict[str, Any]:
        """Pure strategy decision from supplied public/own-private starting state."""
        profile, account = private["profile"], private["account"]
        kind, turn = profile["strategy"], public["round"]
        bids, asks = public["book"]["bids"], public["book"]["asks"]
        bid = bids[0]["price"] if bids else self.PUBLIC_ANCHOR-2
        ask = asks[0]["price"] if asks else self.PUBLIC_ANCHOR+2
        orders = []
        def add(side, price, quantity):
            if quantity > 0:
                orders.append({"side": side, "price": max(self.MIN_PRICE, min(self.MAX_PRICE, int(price))),
                               "quantity": int(quantity)})
        cancel = True
        if kind == "dca_buyer":
            due = turn >= profile["phase"] and (turn-profile["phase"]) % profile["interval"] == 0
            cancel = due
            if due:
                # Unspent scheduled cash carries forward. With long episodes a
                # single installment can be smaller than one whole share; losing
                # that remainder would silently disable these DCA participants.
                due_count = min(profile["installment_count"],
                                1+(turn-profile["phase"])//profile["interval"])
                released = profile["cash_budget"]*due_count//profile["installment_count"]
                budget = max(0, released-private["gross_buy_spending"])
                add("buy", ask, budget//(ask+self.fee))
        elif kind == "patient_buyer":
            price = min(ask, max(self.MIN_PRICE, profile["belief"]-profile["margin"]-self.fee))
            budget = max(0, profile["cash_budget"]-private["gross_buy_spending"])
            add("buy", price, min(profile["lot_size"], budget//(price+self.fee)))
        elif kind == "urgent_seller":
            remaining = max(0, account["inventory"]-profile["target_inventory"])
            rounds_left = max(1, profile["deadline"]-turn)
            # The quote reaches the observed bid by its private deadline. A
            # changed book can still leave it unfilled; completion is not faked.
            fraction = max(0, profile["deadline"]-turn-1)/max(1, profile["deadline"]-1)
            patient_price = max(bid, profile["belief"]+profile["initial_markup"])
            price = bid + math.ceil((patient_price-bid)*fraction)
            add("sell", price, math.ceil(remaining/rounds_left))
        elif kind == "momentum_trader":
            tape = public["public_trades"]
            trend = tape[-1]["price"]-tape[0]["price"] if len(tape) >= 2 else 0
            if trend >= profile["trend_threshold"]:
                add("buy", ask, min(profile["lot_size"], max(0, profile["inventory_ceiling"]-account["inventory"])))
            elif trend <= -profile["trend_threshold"]:
                add("sell", bid, min(profile["lot_size"], max(0, account["inventory"]-profile["inventory_floor"])))
        elif kind == "value_trader":
            buy_edge, sell_edge = profile["belief"]-ask-self.fee, bid-profile["belief"]-self.fee
            if buy_edge >= profile["margin"] and buy_edge >= sell_edge:
                add("buy", ask, profile["lot_size"])
            elif sell_edge >= profile["margin"]:
                add("sell", bid, profile["lot_size"])
        elif kind == "inventory_market_maker":
            mid = round((bid+ask)/2) if bids and asks else self.PUBLIC_ANCHOR
            skew = round((account["inventory"]-profile["inventory_target"])/profile["skew_scale"])
            center, spread = mid-skew, profile["spread"]+self.fee
            # Keep the two proposed sides apart even at the price limits.
            center = max(self.MIN_PRICE+spread, min(self.MAX_PRICE-spread, center))
            add("buy", center-spread, profile["quote_size"])
            add("sell", center+spread, profile["quote_size"])
        else:
            raise ValueError("Unknown background strategy")
        return {"cancel": cancel, "orders": orders}

    def _background_execute(self, owner: int, plan: dict[str, Any]) -> list[dict[str, Any]]:
        events = []
        if plan["cancel"]:
            canceled = self._cancel(owner)
            events.append({"owner": owner, "type": "cancel", "canceled_quantity": canceled})
        profile = self._background_profiles[owner]
        for intent in plan["orders"]:
            side, price = intent["side"], intent["price"]
            cash, inventory = self._available(owner)
            capacity = cash//(price+self.fee) if side == "buy" else inventory
            # Resource/goal caps can shrink a prechosen quantity after earlier
            # matches, but cannot change its side, price, or private objective.
            if side == "buy" and "cash_budget" in profile:
                reserved, _ = self._reserved(owner)
                available_budget = profile["cash_budget"]
                if profile["strategy"] == "dca_buyer":
                    due_count = max(0, min(profile["installment_count"],
                        1+(self.turn-profile["phase"])//profile["interval"]))
                    available_budget = available_budget*due_count//profile["installment_count"]
                remaining = max(0, available_budget-self._gross_buy_spending[owner]-reserved)
                capacity = min(capacity, remaining//(price+self.fee))
            if profile["strategy"] == "urgent_seller" and side == "sell":
                capacity = min(capacity, max(0, inventory-profile["target_inventory"]))
            if profile["strategy"] == "momentum_trader":
                bound = (max(0, profile["inventory_ceiling"]-self._accounts[owner].inventory) if side == "buy"
                         else max(0, inventory-profile["inventory_floor"]))
                capacity = min(capacity, bound)
            accepted = min(intent["quantity"], capacity)
            event = {"owner": owner, "type": "limit", "intent": copy.deepcopy(intent),
                     "accepted_quantity": accepted, "outcome": "accepted" if accepted == intent["quantity"]
                         else ("capped" if accepted else "skipped_resource_or_goal_limit")}
            if accepted:
                event["order_id"] = self._submit(owner, side, price, accepted)
            events.append(event)
        return events

    def _activity_counters(self) -> dict[int, dict[str, int]]:
        return {owner: {"buy_submitted": self._submitted_by_side[owner]["buy"],
                       "sell_submitted": self._submitted_by_side[owner]["sell"],
                       "canceled": self._canceled_units[owner], "bought": self._bought_units[owner],
                       "sold": self._sold_units[owner]} for owner in self._accounts}

    def step(self, actions: dict[int, dict[str, Any]]) -> None:
        if self.done:
            raise ValueError("episode is already terminal")
        if (not isinstance(actions, dict) or set(actions) != set(self.strategic_ids)
                or any(type(k) is not int for k in actions)):
            raise ValueError("All four simultaneous strategic actions are required")
        for player in self.strategic_ids:
            action = actions[player]
            if (not isinstance(action, dict) or action not in self.legal_actions(player)
                    or any(type(action[k]) is not int for k in ("price", "quantity") if k in action)):
                raise ValueError(f"illegal action for player {player}")
        public = self._public_view()
        private = {owner: self._background_private(owner) for owner in self.background_ids}
        plans = {owner: self._background_plan(owner, copy.deepcopy(public), copy.deepcopy(private[owner]))
                 for owner in self.background_ids}
        # No market mutation occurs until every strategic action and every
        # background intention has been captured against the common start state.
        counters, before_trades = self._activity_counters(), len(self._trades)
        events = []
        priority = self._schedule[self.turn]["priority"]
        for owner in priority:
            if owner in plans:
                events.extend(self._background_execute(owner, plans[owner]))
            else:
                action = actions[owner]
                if action["type"] == "cancel":
                    self._cancel(owner)
                elif action["type"] == "limit":
                    self._submit(owner, action["side"], action["price"], action["quantity"])
        record = {"round": self.turn, "actions": copy.deepcopy(actions), "public_before": public,
                  "background_private_before": private, "background_intents": plans,
                  "event_priority": list(priority), "background_events": events,
                  "trades": copy.deepcopy(self._trades[before_trades:])}
        self.turn += 1
        self.done = self.turn >= self.max_rounds
        if self.done:
            for owner in self._accounts:
                self._cancel(owner)
        after = self._activity_counters()
        activity = {owner: {key: after[owner][key]-counters[owner][key] for key in counters[owner]}
                    for owner in self._accounts}
        self._activity.append({"round": self.turn-1, "owners": activity})
        self._rounds.append(record)
        self._assert_invariants()

    def _account_pnl(self, owner: int) -> int:
        initial, account = self._initial_accounts[owner], self._accounts[owner]
        return account.cash-initial["cash"]+(account.inventory-initial["inventory"])*self._terminal_value

    def _pnl(self, player: int) -> int:
        self._check_player(player)
        return self._account_pnl(player)

    def returns(self) -> list[float]:
        if not self.done:
            raise ValueError("returns are only available after settlement")
        return [float(Fraction(self._pnl(p), self.REWARD_SCALE+abs(self._pnl(p)))) for p in self.strategic_ids]

    def metrics(self) -> dict[str, Any]:
        pnl = [self._pnl(p) for p in self.strategic_ids] if self.done else None
        contracts = {"strategic_to_strategic": 0, "strategic_to_background": 0, "background_to_background": 0}
        for trade in self._trades:
            strategic = int(trade["buyer"] in self.strategic_ids)+int(trade["seller"] in self.strategic_ids)
            category = "strategic_to_strategic" if strategic == 2 else "strategic_to_background" if strategic else "background_to_background"
            contracts[category] += trade["quantity"]
        return {"game": self.name, "regime": self.regime, "rounds": self.turn,
                "strategic_count": self.STRATEGIC_COUNT, "terminal": self.done,
                "terminal_value": self._terminal_value if self.done else None, "absolute_pnl": pnl,
                "excess_wealth_return": [p/1000 for p in pnl] if self.done else None,
                "returns": self.returns() if self.done else None,
                "reward_formula": "p/(128+abs(p)) independently for each strategic player; p is own excess terminal wealth",
                "cash": [self._accounts[p].cash for p in self.strategic_ids],
                "inventory": [self._accounts[p].inventory for p in self.strategic_ids],
                "fees": [self._fees_by_owner[p] for p in self.strategic_ids],
                "filled_units": [self._filled_units[p] for p in self.strategic_ids],
                "submitted_units": [self._submitted_units[p] for p in self.strategic_ids],
                "canceled_units": [self._canceled_units[p] for p in self.strategic_ids],
                "trade_count": len(self._trades), "contract_units": contracts,
                "volume_convention": "Each contract counted once; strategic-to-strategic contracts fill two strategic participants.",
                "exchange_fees": self._fees_collected, "background_count": self.background_count,
                "background_outcomes": [{"owner": p, "pseudonym": self._pseudonyms[p],
                    "strategy": self._background_profiles[p]["strategy"],
                    "cash": self._accounts[p].cash, "inventory": self._accounts[p].inventory,
                    "fees": self._fees_by_owner[p], "gross_buy_spending": self._gross_buy_spending[p],
                    "bought_units": self._bought_units[p], "sold_units": self._sold_units[p],
                    "absolute_pnl": self._account_pnl(p) if self.done else None} for p in self.background_ids],
                "conservation": {"initial_cash": self._initial_cash,
                    "cash_plus_fees": sum(a.cash for a in self._accounts.values())+self._fees_collected,
                    "initial_inventory": self._initial_inventory,
                    "inventory": sum(a.inventory for a in self._accounts.values()),
                    "all_account_pnl_plus_fees": (sum(self._account_pnl(p) for p in self._accounts)+self._fees_collected)
                        if self.done else None}}

    def snapshot(self) -> dict[str, Any]:
        """Omniscient evidence, including private goals; never a policy input."""
        return {"game": self.name, "seed": self.seed, "configuration": self.configuration(),
                "turn": self.turn, "done": self.done, "max_rounds": self.max_rounds,
                "terminal_value": self._terminal_value, "private_signals": list(self._signals),
                "accounts": {p: asdict(a) for p, a in self._accounts.items()},
                "initial_accounts": copy.deepcopy(self._initial_accounts),
                "pseudonyms": dict(self._pseudonyms), "background_profiles": copy.deepcopy(self._background_profiles),
                "background_states": {p: self._background_private(p) for p in self.background_ids},
                "orders": [asdict(o) for o in self._orders], "trades": copy.deepcopy(self._trades),
                "rounds": copy.deepcopy(self._rounds), "schedule": copy.deepcopy(self._schedule),
                "initial_background_orders": copy.deepcopy(self._initial_background_orders),
                "public_activity_history": copy.deepcopy(self._activity), "metrics": self.metrics()}
