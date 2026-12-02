"""A continuous limit order book: price-time priority, any quantity, maker-taker fees.

This is only the exchange. It knows nothing about who the traders are, what the
asset is worth or how time passes; ``market.py`` builds the game on top of it.

Conventions, chosen to match how most real books work:

- Prices are whole ticks. One tick is $0.01.
- Quantities are whole shares, any amount from 1 up.
- Money is counted in mils (1/100 of a tick, $0.0001), so per-share fees smaller
  than a tick stay exact. Everything is integer arithmetic.
- Matching is price first, then time: the best-priced resting order trades first
  and, at one price, the earliest. A trade happens at the resting order's price.
- The resting side of a trade is the maker and the arriving side is the taker.
  The taker pays ``taker_fee`` per share and the maker receives ``maker_rebate``
  per share (a negative rebate is a maker fee). US stock exchanges classically
  charge about 30 mils and pay about 20; the exchange keeps the difference.
- Time in force: ``gtc`` rests any unfilled part, ``ioc`` trades what it can at
  once and drops the rest, ``fok`` trades in full at once or not at all, and
  ``post_only`` is refused if it would trade at once, so it is always a maker.
- An order is never matched against its owner's own resting order: the unfilled
  part of the arriving order is cancelled instead ("cancel newest").
- Each account has a position limit that counts open orders, so no sequence of
  fills can take it past the limit. Positions may be negative (short).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MILS = 100                         # mils per tick
BUY, SELL = 1, -1
SIDES = {"buy": BUY, "sell": SELL}
SIDE_NAMES = {BUY: "buy", SELL: "sell"}
TIFS = ("gtc", "ioc", "fok", "post_only")


@dataclass(slots=True)
class Order:
    id: int
    owner: int
    side: int                      # BUY or SELL
    price: int                     # ticks
    quantity: int                  # shares still open
    time: int                      # arrival number; lower is earlier


@dataclass(slots=True)
class Account:
    cash: int                      # mils
    position: int = 0              # shares; negative is short
    limit: int | None = None       # largest absolute position, open orders included
    open_buy: int = 0              # shares in resting buy orders
    open_sell: int = 0
    maker_volume: int = 0          # shares traded as the resting side
    taker_volume: int = 0
    fees: int = 0                  # mils paid as taker (and as maker, if the rebate is negative)
    rebates: int = 0               # mils received as maker


class Book:
    def __init__(self, *, taker_fee: int = 30, maker_rebate: int = 20,
                 min_price: int = 1, max_price: int = 1_000_000):
        if maker_rebate > taker_fee:
            raise ValueError("A rebate above the taker fee would pay traders to trade with themselves")
        if not 1 <= min_price <= max_price:
            raise ValueError("Price bounds must satisfy 1 <= min_price <= max_price")
        self.taker_fee, self.maker_rebate = taker_fee, maker_rebate
        self.min_price, self.max_price = min_price, max_price
        self.levels: dict[int, dict[int, list[Order]]] = {BUY: {}, SELL: {}}   # side -> price -> orders, earliest first
        self.orders: dict[int, Order] = {}
        self.accounts: dict[int, Account] = {}
        self.fills: list[dict[str, Any]] = []
        self.revenue = 0           # mils kept by the exchange
        self.clock = 0             # counts arrivals; gives orders their time priority
        self.next_id = 1
        self._initial_cash = 0
        self._initial_position = 0

    # ----- accounts -----
    def open_account(self, owner: int, cash: int, *, position: int = 0, limit: int | None = None) -> None:
        if owner in self.accounts:
            raise ValueError(f"Account {owner} already exists")
        self.accounts[owner] = Account(cash, position, limit)
        self._initial_cash += cash
        self._initial_position += position

    # ----- reading the book -----
    def best(self, side: int) -> int | None:
        """Best resting price on a side: the highest bid or the lowest ask."""
        prices = self.levels[side]
        if not prices:
            return None
        return max(prices) if side == BUY else min(prices)

    def depth(self, side: int, levels: int | None = None) -> list[dict[str, int]]:
        """Resting quantity by price, best price first."""
        prices = sorted(self.levels[side], reverse=side == BUY)
        if levels is not None:
            prices = prices[:levels]
        return [{"price": p, "quantity": sum(o.quantity for o in self.levels[side][p]),
                 "orders": len(self.levels[side][p])} for p in prices]

    def open_orders(self, owner: int) -> list[Order]:
        return sorted((o for o in self.orders.values() if o.owner == owner), key=lambda o: o.id)

    def queue_ahead(self, order_id: int) -> int:
        """Shares that trade before this order at its own price."""
        order = self.orders[order_id]
        ahead = 0
        for other in self.levels[order.side][order.price]:
            if other.id == order_id:
                break
            ahead += other.quantity
        return ahead

    def fillable(self, owner: int, side: int, price: int) -> int:
        """Shares an order could trade at once, stopping at the owner's own first resting order."""
        total = 0
        opposite = self.levels[-side]
        for level in sorted(opposite, reverse=side == SELL):
            if (level > price) if side == BUY else (level < price):
                break
            for resting in opposite[level]:
                if resting.owner == owner:
                    return total
                total += resting.quantity
        return total

    # ----- changing the book -----
    def place(self, owner: int, side: int, price: int, quantity: int, tif: str = "gtc") -> dict[str, Any]:
        """Submit one limit order. Returns what happened to it; a refused order changes nothing."""
        def refuse(reason: str) -> dict[str, Any]:
            return {"status": "rejected", "reason": reason, "id": None, "filled": 0, "resting": 0,
                    "cancelled": 0, "paid": 0}
        account = self.accounts.get(owner)
        if account is None:
            return refuse("unknown_account")
        if side not in (BUY, SELL) or tif not in TIFS:
            return refuse("bad_order")
        if type(price) is not int or type(quantity) is not int:
            return refuse("price_and_quantity_must_be_whole_numbers")
        if not self.min_price <= price <= self.max_price:
            return refuse("price_out_of_bounds")
        if quantity < 1:
            return refuse("quantity_below_one")
        if account.limit is not None:
            worst = (account.position + account.open_buy + quantity if side == BUY
                     else -(account.position - account.open_sell - quantity))
            if worst > account.limit:
                return refuse("position_limit")
        best_opposite = self.best(-side)
        crosses = best_opposite is not None and ((best_opposite <= price) if side == BUY else (best_opposite >= price))
        if tif == "post_only" and crosses:
            return refuse("would_take")
        if tif == "fok" and self.fillable(owner, side, price) < quantity:
            return refuse("not_fillable_in_full")

        self.clock += 1
        order = Order(self.next_id, owner, side, price, quantity, self.clock)
        self.next_id += 1
        opposite, filled, paid, status = self.levels[-side], 0, 0, "accepted"
        while order.quantity:
            best_opposite = self.best(-side)
            if best_opposite is None or ((best_opposite > price) if side == BUY else (best_opposite < price)):
                break
            queue = opposite[best_opposite]
            resting = queue[0]
            if resting.owner == owner:
                status = "self_trade_prevented"
                break
            units = min(order.quantity, resting.quantity)
            self._trade(order, resting, units)
            filled += units
            paid += units * resting.price
            if not resting.quantity:
                queue.pop(0)
                del self.orders[resting.id]
                if not queue:
                    del opposite[best_opposite]
        resting_quantity = cancelled = 0
        if order.quantity:
            if tif in ("gtc", "post_only") and status == "accepted":
                self.levels[side].setdefault(price, []).append(order)
                self.orders[order.id] = order
                resting_quantity = order.quantity
                if side == BUY:
                    account.open_buy += order.quantity
                else:
                    account.open_sell += order.quantity
            else:
                cancelled = order.quantity
        return {"status": status, "reason": None, "id": order.id, "filled": filled,
                "resting": resting_quantity, "cancelled": cancelled, "paid": paid}

    def _trade(self, taker: Order, maker: Order, units: int) -> None:
        notional = maker.price * MILS * units
        buyer, seller = (taker, maker) if taker.side == BUY else (maker, taker)
        buying, selling = self.accounts[buyer.owner], self.accounts[seller.owner]
        buying.cash -= notional
        buying.position += units
        selling.cash += notional
        selling.position -= units
        taking, making = self.accounts[taker.owner], self.accounts[maker.owner]
        taking.cash -= self.taker_fee * units
        taking.fees += self.taker_fee * units
        taking.taker_volume += units
        making.cash += self.maker_rebate * units
        if self.maker_rebate >= 0:
            making.rebates += self.maker_rebate * units
        else:
            making.fees -= self.maker_rebate * units
        making.maker_volume += units
        if maker.side == BUY:
            making.open_buy -= units
        else:
            making.open_sell -= units
        self.revenue += (self.taker_fee - self.maker_rebate) * units
        taker.quantity -= units
        maker.quantity -= units
        self.fills.append({"time": taker.time, "price": maker.price, "quantity": units,
                           "buyer": buyer.owner, "seller": seller.owner,
                           "maker": maker.owner, "taker": taker.owner,
                           "maker_order": maker.id, "taker_order": taker.id, "taker_side": taker.side})

    def cancel(self, owner: int, order_id: int) -> int:
        """Cancel one resting order. Returns the shares removed (0 if it is not this owner's open order)."""
        order = self.orders.get(order_id)
        if order is None or order.owner != owner:
            return 0
        queue = self.levels[order.side][order.price]
        queue.remove(order)
        if not queue:
            del self.levels[order.side][order.price]
        del self.orders[order_id]
        account = self.accounts[owner]
        if order.side == BUY:
            account.open_buy -= order.quantity
        else:
            account.open_sell -= order.quantity
        return order.quantity

    def cancel_all(self, owner: int) -> int:
        return sum(self.cancel(owner, order.id) for order in self.open_orders(owner))

    # ----- copies and checks -----
    def clone(self) -> "Book":
        """An independent copy, for replaying alternatives. Past fills are shared, since they never change."""
        other = Book.__new__(Book)
        other.taker_fee, other.maker_rebate = self.taker_fee, self.maker_rebate
        other.min_price, other.max_price = self.min_price, self.max_price
        other.levels, other.orders = {BUY: {}, SELL: {}}, {}
        for side, prices in self.levels.items():
            for price, queue in prices.items():
                copies = [Order(o.id, o.owner, o.side, o.price, o.quantity, o.time) for o in queue]
                other.levels[side][price] = copies
                for order in copies:
                    other.orders[order.id] = order
        other.accounts = {owner: Account(a.cash, a.position, a.limit, a.open_buy, a.open_sell, a.maker_volume,
                                         a.taker_volume, a.fees, a.rebates) for owner, a in self.accounts.items()}
        other.fills = list(self.fills)
        other.revenue, other.clock, other.next_id = self.revenue, self.clock, self.next_id
        other._initial_cash, other._initial_position = self._initial_cash, self._initial_position
        return other

    def check(self) -> None:
        """Raise if the book has lost money or shares, or broken its own ordering rules."""
        if sum(a.cash for a in self.accounts.values()) + self.revenue != self._initial_cash:
            raise AssertionError("Cash is not conserved")
        if sum(a.position for a in self.accounts.values()) != self._initial_position:
            raise AssertionError("Shares are not conserved")
        bid, ask = self.best(BUY), self.best(SELL)
        if bid is not None and ask is not None and bid >= ask:
            raise AssertionError("The book is crossed")
        open_buy = {owner: 0 for owner in self.accounts}
        open_sell = dict(open_buy)
        seen = 0
        for side, prices in self.levels.items():
            for price, queue in prices.items():
                if not queue:
                    raise AssertionError("An empty price level was left in the book")
                if [o.time for o in queue] != sorted(o.time for o in queue):
                    raise AssertionError("A price level is out of time order")
                for order in queue:
                    seen += 1
                    if order.quantity < 1 or order.side != side or order.price != price or self.orders.get(order.id) is not order:
                        raise AssertionError("A resting order is inconsistent")
                    (open_buy if side == BUY else open_sell)[order.owner] += order.quantity
        if seen != len(self.orders):
            raise AssertionError("The order index disagrees with the price levels")
        for owner, account in self.accounts.items():
            if (account.open_buy, account.open_sell) != (open_buy[owner], open_sell[owner]):
                raise AssertionError("Open-order totals are wrong")
            if account.limit is not None and max(account.position + account.open_buy,
                                                 account.open_sell - account.position) > account.limit:
                raise AssertionError("A position limit can be exceeded")
