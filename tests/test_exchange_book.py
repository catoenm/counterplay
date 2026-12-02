"""The matching engine: priority, order types, fees and limits."""
import random
import unittest

from selfplay.exchange.book import BUY, MILS, SELL, Book


def book(**kwargs):
    b = Book(**kwargs)
    for owner in range(4):
        b.open_account(owner, 10_000_000_000, limit=10_000)
    return b


class Matching(unittest.TestCase):
    def test_a_resting_order_trades_at_its_own_price(self):
        b = book()
        b.place(0, SELL, 2500, 300)
        result = b.place(1, BUY, 2510, 100)
        self.assertEqual((result["filled"], result["resting"]), (100, 0))
        self.assertEqual(b.fills[-1]["price"], 2500)
        self.assertEqual(b.depth(SELL), [{"price": 2500, "quantity": 200, "orders": 1}])
        b.check()

    def test_best_price_first_then_earliest(self):
        b = book()
        late_better = b.place(0, SELL, 2501, 50)["id"]      # worse price, placed first
        first = b.place(1, SELL, 2500, 50)["id"]
        second = b.place(2, SELL, 2500, 50)["id"]
        b.place(3, BUY, 2501, 120)
        self.assertEqual([f["maker_order"] for f in b.fills], [first, second, late_better])
        self.assertEqual([f["quantity"] for f in b.fills], [50, 50, 20])
        self.assertEqual(b.queue_ahead(late_better), 0)
        b.check()

    def test_any_quantity_fills_across_levels_and_the_rest_waits(self):
        b = book()
        b.place(0, SELL, 2500, 137)
        b.place(0, SELL, 2503, 1)
        result = b.place(1, BUY, 2503, 1_000)
        self.assertEqual((result["filled"], result["resting"]), (138, 862))
        self.assertEqual(result["paid"], 137 * 2500 + 2503)
        self.assertEqual(b.best(BUY), 2503)
        self.assertIsNone(b.best(SELL))
        b.check()

    def test_queue_position_counts_only_orders_ahead_at_the_same_price(self):
        b = book()
        b.place(0, BUY, 2499, 200)
        b.place(1, BUY, 2500, 70)
        mine = b.place(2, BUY, 2499, 10)["id"]
        self.assertEqual(b.queue_ahead(mine), 200)
        b.place(3, SELL, 2499, 150)                           # takes 70 at 2500, then 80 of the first 2499 order
        self.assertEqual(b.queue_ahead(mine), 120)
        b.check()


class OrderTypes(unittest.TestCase):
    def test_immediate_or_cancel_never_rests(self):
        b = book()
        b.place(0, SELL, 2500, 40)
        result = b.place(1, BUY, 2500, 100, "ioc")
        self.assertEqual((result["filled"], result["resting"], result["cancelled"]), (40, 0, 60))
        self.assertIsNone(b.best(BUY))
        missed = b.place(1, BUY, 2500, 100, "ioc")             # the market moved: nothing left at that price
        self.assertEqual((missed["filled"], missed["resting"]), (0, 0))
        self.assertEqual(b.open_orders(1), [])
        b.check()

    def test_fill_or_kill_is_all_or_nothing(self):
        b = book()
        b.place(0, SELL, 2500, 40)
        self.assertEqual(b.place(1, BUY, 2500, 41, "fok")["reason"], "not_fillable_in_full")
        self.assertEqual(len(b.fills), 0)
        self.assertEqual(b.place(1, BUY, 2500, 40, "fok")["filled"], 40)
        b.check()

    def test_post_only_is_refused_when_it_would_trade(self):
        b = book()
        b.place(0, SELL, 2500, 40)
        self.assertEqual(b.place(1, BUY, 2500, 10, "post_only")["reason"], "would_take")
        resting = b.place(1, BUY, 2499, 10, "post_only")
        self.assertEqual((resting["status"], resting["resting"]), ("accepted", 10))
        b.check()

    def test_cancel_one_order_or_all(self):
        b = book()
        first = b.place(0, BUY, 2498, 10)["id"]
        second = b.place(0, BUY, 2499, 20)["id"]
        other = b.place(1, BUY, 2499, 5)["id"]
        self.assertEqual(b.cancel(0, other), 0)                # not yours
        self.assertEqual(b.cancel(0, first), 10)
        self.assertEqual(b.cancel(0, first), 0)                # already gone
        self.assertEqual([o.id for o in b.open_orders(0)], [second])
        self.assertEqual(b.cancel_all(0), 20)
        self.assertEqual(b.depth(BUY), [{"price": 2499, "quantity": 5, "orders": 1}])
        b.check()

    def test_an_order_never_trades_with_its_owners_own_order(self):
        b = book()
        b.place(1, SELL, 2500, 10)
        b.place(0, SELL, 2501, 10)
        result = b.place(0, BUY, 2502, 30)
        self.assertEqual((result["status"], result["filled"], result["resting"], result["cancelled"]),
                         ("self_trade_prevented", 10, 0, 20))
        self.assertEqual(b.depth(SELL), [{"price": 2501, "quantity": 10, "orders": 1}])
        b.check()

    def test_bad_orders_are_refused_and_change_nothing(self):
        b = book(min_price=100, max_price=5000)
        for args, reason in [((0, BUY, 2500, 0), "quantity_below_one"),
                             ((0, BUY, 99, 1), "price_out_of_bounds"),
                             ((0, BUY, 2500.5, 1), "price_and_quantity_must_be_whole_numbers"),
                             ((9, BUY, 2500, 1), "unknown_account"),
                             ((0, BUY, 2500, 1, "day"), "bad_order")]:
            self.assertEqual(b.place(*args)["reason"], reason)
        self.assertEqual((b.orders, b.fills, b.clock), ({}, [], 0))


class FeesAndLimits(unittest.TestCase):
    def test_the_taker_pays_and_the_maker_is_paid_per_share(self):
        b = book(taker_fee=30, maker_rebate=20)
        b.place(0, SELL, 2500, 100)
        b.place(1, BUY, 2500, 100)
        start = 10_000_000_000
        maker, taker = b.accounts[0], b.accounts[1]
        self.assertEqual(maker.cash, start + 2500 * MILS * 100 + 20 * 100)
        self.assertEqual(taker.cash, start - 2500 * MILS * 100 - 30 * 100)
        self.assertEqual((maker.rebates, taker.fees, b.revenue), (2000, 3000, 1000))
        self.assertEqual((maker.maker_volume, taker.taker_volume), (100, 100))
        b.check()

    def test_a_negative_rebate_charges_the_maker(self):
        b = book(taker_fee=10, maker_rebate=-4)
        b.place(0, SELL, 2500, 10)
        b.place(1, BUY, 2500, 10)
        self.assertEqual((b.accounts[0].fees, b.accounts[0].rebates, b.revenue), (40, 0, 140))
        b.check()

    def test_a_rebate_above_the_taker_fee_is_refused(self):
        with self.assertRaises(ValueError):
            Book(taker_fee=10, maker_rebate=11)

    def test_position_limit_counts_open_orders_and_allows_shorts(self):
        b = Book()
        b.open_account(0, 10**9, limit=100)
        b.open_account(1, 10**9, limit=1000)
        self.assertEqual(b.place(0, BUY, 2499, 60)["status"], "accepted")
        self.assertEqual(b.place(0, BUY, 2498, 41)["reason"], "position_limit")
        self.assertEqual(b.place(0, SELL, 2501, 100)["status"], "accepted")   # a short of 100 is within the limit
        self.assertEqual(b.place(0, SELL, 2502, 1)["reason"], "position_limit")
        b.place(1, BUY, 2501, 100)                                            # account 0 is now short 100
        self.assertEqual(b.accounts[0].position, -100)
        self.assertEqual(b.place(0, SELL, 2503, 1)["reason"], "position_limit")
        self.assertEqual(b.place(0, BUY, 2400, 140)["status"], "accepted")    # 60 + 140 open buys from -100
        b.check()


class Copies(unittest.TestCase):
    def test_a_clone_is_independent_and_plays_the_same(self):
        rng = random.Random(7)
        b = book()
        for _ in range(300):
            b.place(rng.randrange(4), rng.choice([BUY, SELL]), 2500 + rng.randint(-5, 5), rng.randint(1, 400),
                    rng.choice(["gtc", "gtc", "ioc", "post_only"]))
        b.check()
        copy = b.clone()
        before = (len(b.fills), b.depth(BUY), b.depth(SELL), [a.cash for a in b.accounts.values()])
        moves = [(rng.randrange(4), rng.choice([BUY, SELL]), 2500 + rng.randint(-5, 5), rng.randint(1, 400))
                 for _ in range(100)]
        for move in moves:
            copy.place(*move)
        copy.check()
        self.assertEqual(before, (len(b.fills), b.depth(BUY), b.depth(SELL), [a.cash for a in b.accounts.values()]))
        for move in moves:
            b.place(*move)
        self.assertEqual((b.fills, b.depth(BUY), b.depth(SELL)), (copy.fills, copy.depth(BUY), copy.depth(SELL)))

    def test_random_trading_keeps_every_invariant(self):
        rng = random.Random(11)
        b = Book(taker_fee=30, maker_rebate=20)
        for owner in range(6):
            b.open_account(owner, 10**10, limit=rng.choice([500, 5_000, None]))
        for step in range(3_000):
            owner = rng.randrange(6)
            if rng.random() < 0.2:
                orders = b.open_orders(owner)
                if orders and rng.random() < 0.7:
                    b.cancel(owner, rng.choice(orders).id)
                else:
                    b.cancel_all(owner)
            else:
                b.place(owner, rng.choice([BUY, SELL]), 2500 + rng.randint(-8, 8), rng.randint(1, 600),
                        rng.choice(["gtc", "gtc", "ioc", "fok", "post_only"]))
            if step % 50 == 0:
                b.check()
        b.check()
        self.assertGreater(len(b.fills), 200)


if __name__ == "__main__":
    unittest.main()
