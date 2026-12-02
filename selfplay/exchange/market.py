"""The exchange game: agents and scripted traders around one order book.

One stock trades for ``rounds`` rounds. Its fundamental value moves a little
most rounds and sometimes jumps (news). Nobody sees it. Each agent gets a fresh
noisy private signal of it every round, and at the end every position is settled
at the final value, so profit is what was bought below it or sold above it, plus
rebates, minus fees.

Agents take turns. On its turn an agent sees the book as it stands and sends any
number of instructions (up to a cap), which the exchange carries out at once and
in order:

    {"type": "limit", "side": "buy" | "sell", "price": ticks, "quantity": shares,
     "tif": "gtc" | "ioc" | "fok" | "post_only"}        # tif defaults to "gtc"
    {"type": "cancel", "id": order_id}
    {"type": "cancel_all"}

Because nobody acts between an agent's look at the book and its orders, an order
never meets a market that has moved. Who goes first among the agents rotates by
one seat every round, and each agent is told its place. Nothing is decided by a
draw between agents. (``turns = "simultaneous"`` is the older model, played with
``step``: every agent chooses from the book as it stands when the first of them
is due, and they then act in the same rotating order.)

Scripted background traders make the market worth trading in:

- market makers quote both sides around their own estimate of the value, which
  lags the truth, so their quotes go stale after news;
- noise traders arrive at random and trade for reasons unrelated to value: they
  are who pays a patient trader the spread;
- an informed trader knows the value almost exactly and picks off mispriced
  orders, a little at a time;
- in some games an institution works a large buy or sell order through the
  session, pushing the price away from the value.

Everything random is drawn up front from the seed and indexed by round and
trader, so replaying a game with one decision changed alters only what that
decision causes. ``Market.clone()`` gives an independent copy for such replays.

Prices are whole ticks ($0.01); money is whole mils ($0.0001). See ``book.py``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import math
import random
from typing import Any

from .book import BUY, MILS, SELL, SIDE_NAMES, SIDES, TIFS, Book

DOLLAR = 10_000                    # mils


@dataclass(frozen=True)
class MarketConfig:
    rounds: int = 64
    agents: int = 4
    turns: str = "sequential"          # "sequential": each agent sees the book left by those before it. "simultaneous"
    reference_price: int = 2_500       # ticks: the stock starts near $25.00
    # --- the value nobody sees ---
    step_probability: float = 0.5      # chance per round that the value moves one tick
    jump_probability: float = 0.04     # chance per round of news
    jump_min: int = 3                  # news moves the value by this many ticks at least
    jump_max: int = 9
    # --- agents ---
    agent_cash: int = 1_000_000 * DOLLAR
    position_limit: int = 5_000        # shares long or short, open orders included
    signal_noise: int = 3              # an agent's signal is the value plus or minus up to this many ticks
    max_instructions: int = 16         # per turn
    # --- exchange ---
    taker_fee: int = 30                # mils per share ($0.0030)
    maker_rebate: int = 20             # mils per share ($0.0020)
    # --- market makers ---
    makers: int = 3
    maker_lags: tuple[int, ...] = (1, 2, 3)        # rounds by which each maker's estimate trails the value
    maker_noise: int = 1               # ticks of error in a maker's estimate
    maker_half_spread: int = 3         # ticks from its estimate to its best quote: room for an agent to quote inside
    maker_levels: int = 3
    maker_level_gap: int = 1           # ticks between its quote levels
    maker_size: int = 200              # shares per level
    maker_refresh: float = 0.8         # chance per round that a maker requotes
    maker_skew: int = 250              # shares of inventory that shift its quotes by one tick: trades move its prices
    # --- noise traders ---
    noise_rate: float = 4.0            # arrivals per round, on average
    noise_size: int = 150              # typical shares per order
    noise_market_share: float = 0.7    # share of arrivals that trade at once; the rest rest near the touch
    noise_reach: int = 3               # ticks a noise trader will pay beyond the touch
    noise_life: int = 6                # rounds a resting noise order stays
    # --- informed trader ---
    informed: int = 1
    informed_activity: float = 0.5     # chance per round that it acts
    informed_edge: int = 2             # ticks of mispricing it needs
    informed_size: int = 200           # shares per action at most
    # --- institution ---
    institution_probability: float = 0.5
    institution_shares: int = 6_000
    institution_reach: int = 2         # ticks it will pay beyond the touch
    # --- what an agent is shown ---
    book_levels: int = 8
    tape_length: int = 12
    history_length: int = 8            # rounds of its own signals and of closing quotes

    def __post_init__(self) -> None:
        if self.turns not in ("sequential", "simultaneous"):
            raise ValueError('turns must be "sequential" or "simultaneous"')
        if self.rounds < 1 or self.agents < 1:
            raise ValueError("A game needs at least one round and one agent")
        if len(self.maker_lags) < self.makers:
            raise ValueError("maker_lags needs one entry per maker")
        if self.agent_cash < self.position_limit * 4 * self.reference_price * MILS:
            raise ValueError("agent_cash must comfortably cover the position limit")


def _rng(seed: int, purpose: str) -> random.Random:
    raw = hashlib.sha256(f"exchange:{seed}:{purpose}".encode()).digest()
    return random.Random(int.from_bytes(raw[:8], "big"))


class Market:
    def __init__(self, seed: int, config: MarketConfig | None = None):
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        self.seed, self.cfg = seed, config or MarketConfig()
        self._salt: int | None = None                  # set by resample_future: which alternative future this is
        cfg = self.cfg
        self.book = Book(taker_fee=cfg.taker_fee, maker_rebate=cfg.maker_rebate,
                         min_price=max(1, cfg.reference_price // 2), max_price=cfg.reference_price * 2)
        # ----- who is in the market -----
        self.agent_ids = tuple(range(cfg.agents))
        next_id = cfg.agents
        self.maker_ids = tuple(range(next_id, next_id + cfg.makers)); next_id += cfg.makers
        self.informed_ids = tuple(range(next_id, next_id + cfg.informed)); next_id += cfg.informed
        self.institution_id = next_id; next_id += 1
        self.noise_ids = tuple(range(next_id, next_id + 8))           # several accounts, so noise can trade with noise
        for agent in self.agent_ids:
            self.book.open_account(agent, cfg.agent_cash, limit=cfg.position_limit)
        deep = 10**15
        for owner in (*self.maker_ids, *self.informed_ids, self.institution_id, *self.noise_ids):
            self.book.open_account(owner, deep)
        # ----- everything random, drawn up front -----
        rng = _rng(seed, "value")
        value, self.values, self.news = cfg.reference_price + rng.randint(-20, 20), [], []
        for _ in range(cfg.rounds):
            step = rng.choice((-1, 1)) if rng.random() < cfg.step_probability else 0
            jump = rng.choice((-1, 1)) * rng.randint(cfg.jump_min, cfg.jump_max) if rng.random() < cfg.jump_probability else 0
            value += step + jump
            self.values.append(value)
            self.news.append(jump)
        self.settlement = self.values[-1]
        self.signals = [[self.values[t] + _rng(seed, f"signal-{a}-{t}").randint(-cfg.signal_noise, cfg.signal_noise)
                         for t in range(cfg.rounds)] for a in self.agent_ids]
        rng = _rng(seed, "institution")
        self.institution = None
        if rng.random() < cfg.institution_probability:
            start = rng.randrange(0, max(1, cfg.rounds // 2))
            self.institution = {"side": rng.choice((BUY, SELL)), "start": start,
                                "end": min(cfg.rounds, start + rng.randint(cfg.rounds // 4, cfg.rounds // 2)),
                                "shares": cfg.institution_shares * rng.randint(50, 150) // 100, "done": 0}
        self.schedule = [self._plan_round(t) for t in range(cfg.rounds)]
        # ----- state -----
        self.round, self.done = 0, False
        self._slot = 0                                 # next entry of this round's schedule
        self._expiry: dict[int, list[tuple[int, int]]] = {}       # round -> resting noise orders to remove
        self._seen_fills = {agent: 0 for agent in self.agent_ids}  # fills each agent has been shown
        self._last_results: dict[int, list[dict[str, Any]]] = {agent: [] for agent in self.agent_ids}
        self.history: list[dict[str, Any]] = []        # one line per finished round: closing quotes and volume
        self._round_volume = 0
        self.fill_rounds: list[int] = []               # round of each fill, parallel to book.fills
        self.log: list[dict[str, Any]] = []            # every agent turn: round, agent, instructions, results
        self._advance()

    # ----- the plan of a round -----
    def _plan_round(self, t: int) -> list[dict[str, Any]]:
        """Who acts in round ``t`` and in what order. Agents keep a rotating order among themselves."""
        cfg, rng = self.cfg, _rng(self.seed, f"round-{t}" if self._salt is None else f"round-{t}-future-{self._salt}")
        events: list[dict[str, Any]] = []
        for index, maker in enumerate(self.maker_ids):
            if t == 0 or rng.random() < cfg.maker_refresh:
                events.append({"kind": "maker", "owner": maker, "index": index,
                               "error": rng.randint(-cfg.maker_noise, cfg.maker_noise)})
        for informed in self.informed_ids:
            if rng.random() < cfg.informed_activity:
                events.append({"kind": "informed", "owner": informed, "error": rng.choice((-1, 0, 0, 1))})
        arrivals = _poisson(rng, cfg.noise_rate)
        for index in range(arrivals):
            size = max(1, min(20 * cfg.noise_size, round(-cfg.noise_size * math.log(1 - rng.random()))))
            events.append({"kind": "noise", "owner": self.noise_ids[(t * 3 + index) % len(self.noise_ids)],
                           "side": rng.choice((BUY, SELL)), "size": size,
                           "market": rng.random() < cfg.noise_market_share, "offset": rng.randint(-1, 2)})
        if self.institution and self.institution["start"] <= t < self.institution["end"]:
            events.append({"kind": "institution", "owner": self.institution_id})
        if t > 0:
            rng.shuffle(events)                        # in round 0 the makers open the book before anyone else acts
        order = [self.agent_ids[(t + k) % cfg.agents] for k in range(cfg.agents)]
        places = sorted(rng.sample(range(len(events) + cfg.agents), cfg.agents)) if t > 0 else \
            list(range(len(events), len(events) + cfg.agents))
        plan: list[dict[str, Any]] = []
        background = iter(events)
        for position in range(len(events) + cfg.agents):
            if position in places:
                agent = order[places.index(position)]
                plan.append({"kind": "agent", "owner": agent, "place": places.index(position) + 1})
            else:
                plan.append(next(background))
        return plan

    # ----- running the clock -----
    def _advance(self) -> None:
        """Carry out scripted traders' turns until an agent is due or the game ends."""
        while not self.done:
            plan = self.schedule[self.round]
            if self._slot == 0:
                for owner, order_id in self._expiry.pop(self.round, ()):
                    self.book.cancel(owner, order_id)
            if self._slot >= len(plan):
                self.history.append({"round": self.round, "bid": self.book.best(BUY), "ask": self.book.best(SELL),
                                     "volume": self._round_volume})
                self._round_volume = 0
                self.round += 1
                self._slot = 0
                if self.round >= self.cfg.rounds:
                    self.done = True
                    self.round = self.cfg.rounds
                continue
            event = plan[self._slot]
            if event["kind"] == "agent":
                return
            self._background(event)
            self._slot += 1

    def resample_future(self, salt: int, rest_of_round: bool = False) -> None:
        """Redraw the luck that has not happened yet, leaving the past as it is.

        Later moves of the value, later signals and later rounds of the scripted
        traders are drawn afresh from ``salt``. Scoring one decision over several
        such futures averages out what happened to follow it in the real game.

        With ``rest_of_round`` the scripted traders' turns still to come in the
        current round are drawn afresh as well: who trades right after the agent
        now due is the largest piece of luck in a decision's first round. The
        turn now due, everything before it and the order of the agents still to
        act stay as they are.
        """
        if self.done:
            return
        cfg, now = self.cfg, self.round
        self._salt = salt
        rng = _rng(self.seed, f"value-future-{salt}-from-{now}")
        values, news = list(self.values), list(self.news)
        for t in range(now + 1, cfg.rounds):
            step = rng.choice((-1, 1)) if rng.random() < cfg.step_probability else 0
            jump = rng.choice((-1, 1)) * rng.randint(cfg.jump_min, cfg.jump_max) if rng.random() < cfg.jump_probability else 0
            values[t], news[t] = values[t - 1] + step + jump, jump
        self.values, self.news, self.settlement = values, news, values[-1]
        self.signals = [[row[t] if t <= now else values[t] + _rng(self.seed, f"signal-{agent}-{t}-future-{salt}").randint(
            -cfg.signal_noise, cfg.signal_noise) for t in range(cfg.rounds)] for agent, row in enumerate(self.signals)]
        schedule = self.schedule[:now + 1] + [self._plan_round(t) for t in range(now + 1, cfg.rounds)]
        due = schedule[now][self._slot]
        if rest_of_round and now > 0 and due["kind"] == "agent":     # in round 0 every scripted turn comes before the agents
            plan = schedule[now]
            agents = [event for event in plan[self._slot + 1:] if event["kind"] == "agent"]
            rng = _rng(self.seed, f"rest-of-round-{now}-{self._slot}-future-{salt}")
            # A fresh round of scripted turns, thinned to the share of a round that follows an agent in this place:
            # agents sit at random places among the scripted turns, so 4/5 of them follow the first of four agents.
            share = (cfg.agents + 1 - due["place"]) / (cfg.agents + 1)
            fresh = [event for event in self._plan_round(now) if event["kind"] != "agent" and rng.random() < share]
            places = set(rng.sample(range(len(fresh) + len(agents)), len(agents)))
            background, waiting = iter(fresh), iter(agents)
            schedule[now] = plan[:self._slot + 1] + [next(waiting) if position in places else next(background)
                                                      for position in range(len(fresh) + len(agents))]
        self.schedule = schedule

    def to_act(self) -> int | None:
        """The agent whose turn it is, or None when the game is over."""
        return None if self.done else self.schedule[self.round][self._slot]["owner"]

    def act(self, agent: int, instructions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Carry out one agent's turn. Returns one result per instruction."""
        if self.done:
            raise ValueError("The game is over")
        if agent != self.to_act():
            raise ValueError(f"It is agent {self.to_act()}'s turn, not agent {agent}'s")
        results = self._carry_out(agent, instructions)
        self._seen_fills[agent] = len(self.book.fills)   # its own takes are reported in the results
        self._slot += 1
        self._advance()
        return results

    def step(self, instructions: dict[int, list[dict[str, Any]]]) -> dict[int, list[dict[str, Any]]]:
        """One whole round with every agent's instructions chosen in advance (``turns = "simultaneous"``)."""
        if self.done:
            raise ValueError("The game is over")
        if set(instructions) != set(self.agent_ids):
            raise ValueError("Instructions are needed for every agent")
        if self._slot != self._first_agent_slot():
            raise ValueError("step() must be called at the start of a round")
        results, current = {}, self.round
        while not self.done and self.round == current:
            agent = self.to_act()
            results[agent] = self.act(agent, instructions[agent])
        return results

    def _first_agent_slot(self) -> int:
        return next(i for i, event in enumerate(self.schedule[self.round]) if event["kind"] == "agent")

    def _carry_out(self, agent: int, instructions: Any) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        before = len(self.book.fills)
        if not isinstance(instructions, list):
            instructions = [instructions]
        for index, instruction in enumerate(instructions):
            if index >= self.cfg.max_instructions:
                results.append({"status": "rejected", "reason": "too_many_instructions"})
                continue
            results.append(self._one(agent, instruction))
        self._stamp(before)
        self._last_results[agent] = results
        self.log.append({"round": self.round, "agent": agent, "instructions": instructions, "results": results})
        return results

    def _one(self, agent: int, instruction: Any) -> dict[str, Any]:
        if not isinstance(instruction, dict):
            return {"status": "rejected", "reason": "not_an_instruction"}
        kind = instruction.get("type")
        if kind == "cancel_all":
            return {"status": "cancelled", "quantity": self.book.cancel_all(agent)}
        if kind == "cancel":
            quantity = self.book.cancel(agent, instruction.get("id")) if type(instruction.get("id")) is int else 0
            return ({"status": "cancelled", "quantity": quantity} if quantity
                    else {"status": "rejected", "reason": "no_such_open_order"})
        if kind == "limit":
            side = SIDES.get(instruction.get("side"))
            tif = instruction.get("tif", "gtc")
            if side is None or tif not in TIFS:
                return {"status": "rejected", "reason": "bad_order"}
            return self.book.place(agent, side, instruction.get("price"), instruction.get("quantity"), tif)
        return {"status": "rejected", "reason": "unknown_instruction"}

    def _stamp(self, before: int) -> None:
        self.fill_rounds.extend([self.round] * (len(self.book.fills) - before))
        self._round_volume += sum(fill["quantity"] for fill in self.book.fills[before:])

    # ----- scripted traders -----
    def _background(self, event: dict[str, Any]) -> None:
        cfg, book, t, owner = self.cfg, self.book, self.round, event["owner"]
        before = len(book.fills)
        bid, ask = book.best(BUY), book.best(SELL)
        if event["kind"] == "maker":
            lag = cfg.maker_lags[event["index"]]
            estimate = self.values[max(0, t - lag)] + event["error"]
            center = estimate - round(book.accounts[owner].position / cfg.maker_skew)
            book.cancel_all(owner)
            for level in range(cfg.maker_levels):
                away = cfg.maker_half_spread + level * cfg.maker_level_gap
                book.place(owner, BUY, center - away, cfg.maker_size)
                book.place(owner, SELL, center + away, cfg.maker_size)
        elif event["kind"] == "informed":
            estimate = self.values[t] + event["error"]
            if ask is not None and ask <= estimate - cfg.informed_edge:
                book.place(owner, BUY, estimate - cfg.informed_edge, cfg.informed_size, "ioc")
            elif bid is not None and bid >= estimate + cfg.informed_edge:
                book.place(owner, SELL, estimate + cfg.informed_edge, cfg.informed_size, "ioc")
        elif event["kind"] == "noise":
            side = event["side"]
            touch, far = (bid, ask) if side == BUY else (ask, bid)
            if event["market"]:
                if far is not None:
                    book.place(owner, side, far + side * cfg.noise_reach, event["size"], "ioc")
            else:
                anchor = touch if touch is not None else (far - side if far is not None else cfg.reference_price)
                price = anchor - side * event["offset"]
                if far is not None and (price >= far if side == BUY else price <= far):
                    price = far - side                  # stay on its own side of the book
                result = book.place(owner, side, price, event["size"])
                if result["resting"]:
                    self._expiry.setdefault(t + cfg.noise_life, []).append((owner, result["id"]))
        elif event["kind"] == "institution":
            plan = self.institution
            left, rounds_left = plan["shares"] - plan["done"], plan["end"] - t
            far = ask if plan["side"] == BUY else bid
            if left > 0 and far is not None:
                result = book.place(owner, plan["side"], far + plan["side"] * cfg.institution_reach,
                                    math.ceil(left / rounds_left), "ioc")
                plan["done"] += result["filled"]
        self._stamp(before)

    # ----- what an agent sees -----
    def _public_book(self) -> dict[str, Any]:
        levels = self.cfg.book_levels
        return {"bids": self.book.depth(BUY, levels), "asks": self.book.depth(SELL, levels)}

    def observation(self, agent: int) -> dict[str, Any]:
        """Everything the agent may use on its turn. Nothing here reveals the value or another trader's identity."""
        if agent not in self.agent_ids:
            raise ValueError("Unknown agent")
        cfg, book, t = self.cfg, self.book, min(self.round, self.cfg.rounds - 1)
        account = book.accounts[agent]
        plan = self.schedule[t]
        place = next(event["place"] for event in plan if event["kind"] == "agent" and event["owner"] == agent)
        fills = []
        for index in range(self._seen_fills[agent], len(book.fills)):
            fill = book.fills[index]
            if agent in (fill["maker"], fill["taker"]):
                made = fill["maker"] == agent
                fills.append({"round": self.fill_rounds[index], "side": "buy" if fill["buyer"] == agent else "sell",
                              "price": fill["price"], "quantity": fill["quantity"],
                              "role": "maker" if made else "taker",
                              "fee_mils": -cfg.maker_rebate * fill["quantity"] if made else cfg.taker_fee * fill["quantity"]})
        first = max(0, len(book.fills) - cfg.tape_length)
        tape = [{"round": self.fill_rounds[i], "price": book.fills[i]["price"], "quantity": book.fills[i]["quantity"],
                 "taker_side": SIDE_NAMES[book.fills[i]["taker_side"]]} for i in range(first, len(book.fills))]
        return {
            "game": "exchange", "agent": agent, "round": t, "rounds_remaining": cfg.rounds - t,
            "turn": {"place": place, "of": cfg.agents, "mode": cfg.turns},
            "rules": {
                "tick_dollars": 0.01, "taker_fee_mils": cfg.taker_fee, "maker_rebate_mils": cfg.maker_rebate,
                "position_limit": cfg.position_limit, "max_instructions": cfg.max_instructions,
                "signal_noise_ticks": cfg.signal_noise,
                "settlement": "Positions settle at the hidden value when the game ends.",
            },
            "signal": self.signals[agent][t],
            "signal_history": self.signals[agent][max(0, t - cfg.history_length + 1):t + 1],   # oldest first, ends with this round
            "account": {"cash_mils": account.cash, "position": account.position,
                        "open_buy": account.open_buy, "open_sell": account.open_sell,
                        "fees_mils": account.fees, "rebates_mils": account.rebates,
                        "maker_volume": account.maker_volume, "taker_volume": account.taker_volume},
            "book": self._public_book(),
            "orders": [{"id": o.id, "side": SIDE_NAMES[o.side], "price": o.price, "quantity": o.quantity,
                        "ahead": book.queue_ahead(o.id)} for o in book.open_orders(agent)],
            "fills": fills,
            "last_results": self._last_results[agent],
            "tape": tape,
            "history": self.history[-cfg.history_length:],
        }

    # ----- results -----
    def profit(self, owner: int, value: int | None = None) -> int:
        """Profit in mils with the position valued at ``value`` ticks (the settlement value by default)."""
        account = self.book.accounts[owner]
        start = self.cfg.agent_cash if owner in self.agent_ids else 10**15
        return account.cash - start + account.position * (self.settlement if value is None else value) * MILS

    def breakdown(self, owner: int) -> dict[str, int]:
        """Split an owner's profit, in mils, by how it was made.

        ``edge`` values each fill against the value in the round it happened: the
        price advantage captured at the moment of trading. ``drift`` is what the
        value did afterwards to the shares held, which is luck in expectation.
        ``fees`` are rebates received minus fees paid. The three sum to profit.
        """
        edge = {"maker": 0, "taker": 0}
        drift = 0
        for fill, t in zip(self.book.fills, self.fill_rounds):
            if owner not in (fill["maker"], fill["taker"]):
                continue
            sign = 1 if fill["buyer"] == owner else -1
            role = "maker" if fill["maker"] == owner else "taker"
            edge[role] += sign * (self.values[t] - fill["price"]) * MILS * fill["quantity"]
            drift += sign * (self.settlement - self.values[t]) * MILS * fill["quantity"]
        account = self.book.accounts[owner]
        return {"maker_edge": edge["maker"], "taker_edge": edge["taker"], "drift": drift,
                "fees": account.rebates - account.fees}

    def metrics(self) -> dict[str, Any]:
        book = self.book
        return {
            "game": "exchange", "seed": self.seed, "rounds": self.round, "done": self.done,
            "settlement": self.settlement if self.done else None,
            "profit_dollars": [self.profit(a) / DOLLAR for a in self.agent_ids] if self.done else None,
            "position": [book.accounts[a].position for a in self.agent_ids],
            "maker_volume": [book.accounts[a].maker_volume for a in self.agent_ids],
            "taker_volume": [book.accounts[a].taker_volume for a in self.agent_ids],
            "fees_dollars": [book.accounts[a].fees / DOLLAR for a in self.agent_ids],
            "rebates_dollars": [book.accounts[a].rebates / DOLLAR for a in self.agent_ids],
            "volume": sum(f["quantity"] for f in book.fills),
            "exchange_revenue_dollars": book.revenue / DOLLAR,
        }

    def snapshot(self) -> dict[str, Any]:
        """Everything, hidden state included. For analysis and replays, never for a policy."""
        return {"seed": self.seed, "config": asdict(self.cfg), "round": self.round, "done": self.done,
                "values": list(self.values), "news": list(self.news), "settlement": self.settlement,
                "signals": [list(s) for s in self.signals], "institution": dict(self.institution) if self.institution else None,
                "accounts": {owner: asdict(a) for owner, a in self.book.accounts.items()},
                "book": {"bids": self.book.depth(BUY), "asks": self.book.depth(SELL)},
                "fills": [dict(f, round=t) for f, t in zip(self.book.fills, self.fill_rounds)],
                "log": list(self.log), "metrics": self.metrics()}

    def clone(self) -> "Market":
        """An independent copy at the same point of the same game, for replaying alternatives."""
        other = Market.__new__(Market)
        other.seed, other.cfg, other._salt = self.seed, self.cfg, self._salt
        other.book = self.book.clone()
        other.agent_ids, other.maker_ids, other.informed_ids = self.agent_ids, self.maker_ids, self.informed_ids
        other.institution_id, other.noise_ids = self.institution_id, self.noise_ids
        other.values, other.news, other.settlement, other.signals = self.values, self.news, self.settlement, self.signals
        other.schedule = self.schedule                 # never changed after construction
        other.institution = dict(self.institution) if self.institution else None
        other.round, other.done, other._slot = self.round, self.done, self._slot
        other._expiry = {t: list(items) for t, items in self._expiry.items()}
        other._seen_fills = dict(self._seen_fills)
        other._last_results = dict(self._last_results)
        other.history, other._round_volume = list(self.history), self._round_volume
        other.fill_rounds = list(self.fill_rounds)
        other.log = list(self.log)
        return other


def _poisson(rng: random.Random, mean: float) -> int:
    """A Poisson draw by Knuth's method; fine for the small means used here."""
    limit, count, product = math.exp(-mean), 0, rng.random()
    while product > limit:
        count += 1
        product *= rng.random()
    return count
