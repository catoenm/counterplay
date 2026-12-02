"""The exchange game: turns, instructions, what an agent sees, replays and accounting."""
from dataclasses import replace
import unittest

from selfplay.exchange.book import BUY, MILS, SELL
from selfplay.exchange.market import DOLLAR, Market, MarketConfig
from selfplay.exchange.traders import STRATEGIES, estimate, play

MIXED = [STRATEGIES[name] for name in ("taker", "maker", "both", "sniper")]


def finished(seed, strategies=MIXED, config=None):
    market = Market(seed, config)
    play(market, strategies)
    return market


class Turns(unittest.TestCase):
    def test_the_first_agent_rotates_by_one_seat_each_round_and_each_is_told_its_place(self):
        market = Market(3)
        first, places = {}, {}
        while not market.done:
            agent, current = market.to_act(), market.round
            first.setdefault(current, agent)
            places.setdefault(current, []).append(market.observation(agent)["turn"]["place"])
            market.act(agent, [])
        self.assertEqual([first[t] for t in range(8)], [0, 1, 2, 3, 0, 1, 2, 3])
        self.assertTrue(all(order == [1, 2, 3, 4] for order in places.values()))

    def test_only_the_agent_whose_turn_it_is_may_act(self):
        market = Market(3)
        other = (market.to_act() + 1) % 4
        with self.assertRaises(ValueError):
            market.act(other, [])

    def test_what_an_agent_sees_is_what_its_order_meets(self):
        """Nobody acts between the look and the order, so a take fills exactly the visible quantity."""
        for seed in range(20):
            market = Market(seed)
            agent = market.to_act()
            best = market.observation(agent)["book"]["asks"][0]
            result = market.act(agent, [{"type": "limit", "side": "buy", "price": best["price"],
                                         "quantity": best["quantity"] + 1_000, "tif": "ioc"}])[0]
            self.assertEqual((result["filled"], result["resting"]), (best["quantity"], 0))
            self.assertEqual(result["paid"], best["price"] * best["quantity"])

    def test_a_whole_round_at_once_matches_acting_in_turn(self):
        config = replace(MarketConfig(), turns="simultaneous")
        together, in_turn = Market(5, config), Market(5, config)
        for _ in range(10):
            orders = {a: STRATEGIES["both"](together.observation(a)) for a in together.agent_ids}
            together.step(orders)
            current = in_turn.round
            while not in_turn.done and in_turn.round == current:
                in_turn.act(in_turn.to_act(), orders[in_turn.to_act()])
        self.assertEqual(together.book.fills, in_turn.book.fills)


class Instructions(unittest.TestCase):
    def test_several_instructions_in_one_turn_are_carried_out_in_order(self):
        market = Market(1)
        agent = market.to_act()
        book = market.observation(agent)["book"]
        bid, ask = book["bids"][0]["price"], book["asks"][0]["price"]
        first = market.act(agent, [
            {"type": "limit", "side": "buy", "price": bid - 5, "quantity": 700},
            {"type": "limit", "side": "buy", "price": bid - 6, "quantity": 1},
            {"type": "limit", "side": "sell", "price": ask + 5, "quantity": 250, "tif": "post_only"},
        ])
        self.assertEqual([r["resting"] for r in first], [700, 1, 250])
        while market.to_act() != agent:
            market.act(market.to_act(), [])
        mine = {o["id"]: o for o in market.observation(agent)["orders"]}
        self.assertEqual(sorted(o["quantity"] for o in mine.values()), [1, 250, 700])
        second = market.act(agent, [
            {"type": "cancel", "id": first[0]["id"]},
            {"type": "cancel", "id": first[0]["id"]},                   # already cancelled
            {"type": "limit", "side": "sell", "price": ask + 7, "quantity": 12_345},   # beyond the position limit
            {"type": "limit", "side": "buy", "price": bid - 7, "quantity": 3},
            {"type": "cancel_all"},
            {"type": "dance"},
            "not even an instruction",
        ])
        self.assertEqual([r["status"] for r in second],
                         ["cancelled", "rejected", "rejected", "accepted", "cancelled", "rejected", "rejected"])
        self.assertEqual(second[0]["quantity"], 700)
        self.assertEqual(second[2]["reason"], "position_limit")
        self.assertEqual(second[4]["quantity"], 1 + 250 + 3)
        self.assertEqual(market.book.open_orders(agent), [])
        market.book.check()

    def test_instructions_past_the_cap_are_refused(self):
        market = Market(1, replace(MarketConfig(), max_instructions=2))
        results = market.act(market.to_act(), [{"type": "cancel_all"}] * 3)
        self.assertEqual([r["status"] for r in results], ["cancelled", "cancelled", "rejected"])
        self.assertEqual(results[2]["reason"], "too_many_instructions")


class Seeing(unittest.TestCase):
    def test_an_observation_holds_only_what_an_agent_may_know(self):
        seen = Market(2).observation(0)
        self.assertEqual(set(seen), {"game", "agent", "round", "rounds_remaining", "turn", "rules", "signal",
                                     "signal_history", "account", "book", "orders", "fills", "last_results",
                                     "tape", "history"})
        self.assertEqual(set(seen["tape"][0]), {"round", "price", "quantity", "taker_side"})   # trades are anonymous
        self.assertEqual(set(seen["book"]["bids"][0]), {"price", "quantity", "orders"})
        hidden = Market(2).snapshot()
        for key in ("values", "news", "settlement", "institution", "accounts"):
            self.assertIn(key, hidden)
            self.assertNotIn(key, seen)

    def test_signals_stay_within_their_noise_and_history_ends_with_this_round(self):
        market = Market(4)
        while not market.done:
            agent = market.to_act()
            seen = market.observation(agent)
            self.assertLessEqual(abs(seen["signal"] - market.values[market.round]), market.cfg.signal_noise)
            self.assertEqual(seen["signal_history"][-1], seen["signal"])
            self.assertLessEqual(len(seen["signal_history"]), market.cfg.history_length)
            market.act(agent, [])

    def test_fills_of_resting_orders_are_reported_once_with_the_rebate(self):
        market = Market(6)
        reported = 0
        while not market.done:
            agent = market.to_act()
            seen = market.observation(agent)
            if agent == 0:
                for fill in seen["fills"]:
                    self.assertEqual(fill["role"], "maker")
                    self.assertEqual(fill["fee_mils"], -market.cfg.maker_rebate * fill["quantity"])
                    reported += fill["quantity"]
                market.act(agent, STRATEGIES["tight"](seen))
            else:
                market.act(agent, [])
        self.assertGreater(reported, 0)
        self.assertLessEqual(market.book.accounts[0].maker_volume - reported, 2_000)   # only fills after its last turn are unseen
        self.assertEqual(market.book.accounts[0].taker_volume, 0)

    def test_the_estimate_follows_news(self):
        seen = {"rules": {"signal_noise_ticks": 3}, "signal_history": [2500, 2502, 2499, 2501, 2512, 2510]}
        self.assertAlmostEqual(estimate(seen), 2511.0)
        calm = dict(seen, signal_history=[2500, 2502, 2499, 2501])
        self.assertTrue(2499 < estimate(calm) < 2502)


class Replays(unittest.TestCase):
    def test_the_same_seed_and_strategies_give_the_same_game(self):
        one, two, other = finished(8), finished(8), finished(9)
        self.assertEqual(one.book.fills, two.book.fills)
        self.assertEqual(one.metrics(), two.metrics())
        self.assertNotEqual(one.values, other.values)

    def test_a_clone_plays_on_exactly_like_the_original_and_leaves_it_alone(self):
        market = Market(10)
        for _ in range(60):
            agent = market.to_act()
            market.act(agent, MIXED[agent](market.observation(agent)))
        copy = market.clone()
        frozen = (len(market.book.fills), market.round, market.to_act(), market.book.depth(BUY), market.book.depth(SELL))
        play(copy, MIXED)
        self.assertEqual(frozen, (len(market.book.fills), market.round, market.to_act(),
                                  market.book.depth(BUY), market.book.depth(SELL)))
        play(market, MIXED)
        self.assertEqual(market.book.fills, copy.book.fills)
        self.assertEqual(market.metrics(), copy.metrics())

    def test_changing_one_decision_does_not_change_the_luck(self):
        """Random draws are fixed by the seed and the round, so a replay differs only through what the change causes."""
        base, changed = Market(12), Market(12)
        agent = changed.to_act()
        ask = changed.observation(agent)["book"]["asks"][0]["price"]
        changed.act(agent, [{"type": "limit", "side": "buy", "price": ask + 3, "quantity": 2_000, "tif": "ioc"}])
        base.act(agent, [])
        play(base, MIXED); play(changed, MIXED)
        self.assertNotEqual(base.book.fills, changed.book.fills)
        self.assertEqual((base.values, base.signals, base.schedule), (changed.values, changed.signals, changed.schedule))


class Accounting(unittest.TestCase):
    def test_nothing_is_lost_and_profit_splits_exactly(self):
        for seed in range(12):
            market = finished(seed)
            market.book.check()
            everyone = list(market.book.accounts)
            total = sum(market.profit(owner) for owner in everyone) + market.book.revenue
            self.assertEqual(total, 0)                                  # trading only moves money between accounts and the exchange
            for owner in everyone:
                self.assertEqual(sum(market.breakdown(owner).values()), market.profit(owner))
            metrics = market.metrics()
            self.assertEqual(metrics["profit_dollars"], [market.profit(a) / DOLLAR for a in market.agent_ids])

    def test_profit_is_cash_change_plus_position_at_the_settlement_value(self):
        market = finished(1)
        for agent in market.agent_ids:
            account = market.book.accounts[agent]
            self.assertEqual(market.profit(agent),
                             account.cash - market.cfg.agent_cash + account.position * market.settlement * MILS)
            self.assertLessEqual(abs(account.position), market.cfg.position_limit)

    def test_doing_nothing_earns_nothing(self):
        market = finished(5, [STRATEGIES["idle"]] * 4)
        self.assertEqual(market.metrics()["profit_dollars"], [0.0] * 4)
        self.assertGreater(market.metrics()["volume"], 0)              # the scripted traders trade among themselves

    def test_fee_settings_reach_the_exchange(self):
        free = finished(7, config=replace(MarketConfig(), taker_fee=0, maker_rebate=0))
        self.assertEqual(free.book.revenue, 0)
        costly = finished(7, config=replace(MarketConfig(), taker_fee=30, maker_rebate=20))
        self.assertEqual(costly.book.revenue, 10 * sum(f["quantity"] for f in costly.book.fills))


if __name__ == "__main__":
    unittest.main()
