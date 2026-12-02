import copy
import random
import unittest
from fractions import Fraction

from selfplay.arena.orderbook_v2 import OrderBookEnvV2


HOLD = {0: {"type": "hold"}, 1: {"type": "hold"}}


class OrderBookV2Tests(unittest.TestCase):
    def cleared(self, **kwargs):
        env = OrderBookEnvV2(14, **kwargs)
        for owner in env._accounts:
            env._cancel(owner)
        env._background_expiry.clear()
        return env

    def finish(self, env):
        while not env.done:
            env.step(HOLD)
        return env.metrics()

    def test_configuration_is_bounded_and_background_accounts_are_separate(self):
        env = OrderBookEnvV2(4)
        self.assertEqual(env.background_ids, tuple(range(2, 10)))
        self.assertEqual(len(env._accounts), 10)
        self.assertEqual(env.configuration()["background_ttl"], 2)
        self.assertEqual(env.configuration()["signal_noise"], 3)
        self.assertEqual(env.configuration()["value_spread"], 10)
        ood_config = OrderBookEnvV2(4, regime="ood").configuration()
        self.assertEqual((ood_config["signal_noise"], ood_config["value_spread"]), (6, 20))
        self.assertEqual({a.cash for p, a in env._accounts.items() if p >= 2}, {2400})
        self.assertEqual({a.inventory for p, a in env._accounts.items() if p >= 2}, {24})
        for kwargs in ({"background_count": 3}, {"background_count": 0},
                       {"background_count": 66}, {"max_rounds": 0},
                       {"max_rounds": 65}, {"max_rounds": True},
                       {"background_ttl": 3}, {"fee": -1},
                       {"background_cash": -1}, {"background_inventory": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                OrderBookEnvV2(1, **kwargs)

    def test_hidden_state_does_not_leak_to_observation_or_legal_menu(self):
        env = OrderBookEnvV2(8)
        obs, menu = copy.deepcopy(env.observation(0)), copy.deepcopy(env.legal_actions(0))
        env._signals[1] += 1000
        env._terminal_value += 1000
        env._schedule[3]["orders"][0]["price"] += 1000
        self.assertEqual(env.observation(0), obs)
        self.assertEqual(env.legal_actions(0), menu)
        # Own signal is allowed in observation but must not tailor the menu.
        env._signals[0] += 1000
        self.assertEqual(env.legal_actions(0), menu)
        self.assertNotIn("terminal_value", obs)
        self.assertNotIn("schedule", obs)
        self.assertIsNone(env.metrics()["absolute_pnl"])
        self.assertTrue(all(row["absolute_pnl"] is None for row in env.metrics()["background_outcomes"]))

    def test_blind_stream_is_independent_of_private_information_and_actions(self):
        env, other = OrderBookEnvV2(20), OrderBookEnvV2(20, regime="ood", fee=0)
        self.assertEqual(env._schedule, other._schedule)
        self.assertEqual(env._initial_background_orders, other._initial_background_orders)
        fixed = copy.deepcopy(env._schedule)
        other._terminal_value += 1000
        other._signals = [-500, 800]
        chooser = random.Random(42)
        while not env.done:
            env.step(HOLD)
            other.step({p: chooser.choice(other.legal_actions(p)) for p in (0, 1)})
        self.assertEqual(env._schedule, fixed)
        self.assertEqual(other._schedule, fixed)
        # Acceptance can differ with endogenous resources; intentions cannot.
        self.assertEqual([r["intent"] for r in env._background_events],
                         [r["intent"] for r in other._background_events])

    def test_illegal_joint_action_is_atomic(self):
        env = OrderBookEnvV2(2)
        before = env.snapshot()
        for actions in ({0: env.legal_actions(0)[1], 1: {"type": "steal"}},
                        {0: {"type": "hold"}},
                        {False: {"type": "hold"}, 1: {"type": "hold"}}):
            with self.assertRaises(ValueError):
                env.step(actions)
            self.assertEqual(env.snapshot(), before)

    def test_matching_preserves_price_time_priority_partial_fills_and_cash(self):
        env = self.cleared()
        expensive = env._submit(1, "sell", 102, 1)
        first = env._submit(2, "sell", 100, 2)
        second = env._submit(3, "sell", 100, 2)
        env._submit(0, "buy", 103, 3)
        self.assertEqual([t["resting_order_id"] for t in env._trades], [first, second])
        self.assertEqual([t["quantity"] for t in env._trades], [2, 1])
        self.assertEqual(env._accounts[0].cash, 300)
        self.assertEqual(env._accounts[0].inventory, 7)
        self.assertEqual(env._reserved(3), (0, 1))
        self.assertIn(expensive, [o.order_id for o in env._orders])
        env._assert_invariants()

    def test_fee_self_trade_and_reservations(self):
        env = self.cleared(fee=1)
        quote = env._submit(0, "sell", 100, 1)
        env._submit(0, "buy", 100, 1)
        self.assertEqual(env._trades, [])
        self.assertEqual(env._reserved(0), (0, 1))
        self.assertEqual(env._cancel(1, quote), 0)
        env._submit(1, "buy", 100, 1)
        self.assertEqual(env._fees_collected, 2)
        self.assertEqual(env._accounts[0].cash, 699)
        self.assertEqual(env._accounts[1].cash, 499)
        result = self.finish(env)
        self.assertEqual(result["contract_units"]["strategic_to_strategic"], 1)
        self.assertEqual(result["filled_units"], [1, 1])
        self.assertEqual(result["conservation"]["all_account_pnl_plus_fees"], 0)

    def test_expiry_releases_only_background_orders_without_resetting_accounts(self):
        env = self.cleared(max_rounds=4, background_ttl=2)
        bg = env._submit(2, "buy", 50, 2)
        env._background_expiry[bg] = 2
        strategic = env._submit(0, "buy", 50, 1)
        env.step(HOLD)
        self.assertIn(bg, [o.order_id for o in env._orders])
        env.step(HOLD)
        self.assertNotIn(bg, [o.order_id for o in env._orders])
        self.assertIn(strategic, [o.order_id for o in env._orders])
        self.assertIn(bg, env._rounds[-1]["expired_background_order_ids"])
        self.assertEqual(env._reserved(0), (50, 0))
        env._assert_invariants()

    def test_insufficient_blind_resources_are_capped_or_skipped_and_recorded(self):
        empty = OrderBookEnvV2(5, background_cash=0, background_inventory=0)
        self.finish(empty)
        self.assertTrue(all(r["accepted_quantity"] == 0 for r in empty._background_events))
        self.assertTrue(all(r["outcome"] == "skipped_insufficient_resources"
                            for r in empty._background_events))
        self.assertTrue(all(a.cash == 0 and a.inventory == 0
                            for p, a in empty._accounts.items() if p >= 2))
        env = self.cleared(background_cash=100, background_inventory=0)
        env._background_submit({"owner": 2, "side": "buy", "price": 100, "quantity": 2}, phase="round")
        self.assertEqual(env._background_events[-1]["accepted_quantity"], 1)
        self.assertEqual(env._background_events[-1]["outcome"], "capped")
        self.assertEqual(env._reserved(2), (100, 0))

    def test_hold_has_zero_excess_return_and_last_trade_cannot_move_settlement(self):
        env = OrderBookEnvV2(7, fee=1)
        result = self.finish(env)
        self.assertEqual(result["absolute_pnl"], [0, 0])
        self.assertEqual(env.returns(), [0.0, 0.0])
        env._trades[-1]["price"] = 100_000
        self.assertEqual(env.returns(), [0.0, 0.0])
        self.assertEqual(env.active_players(), [])
        self.assertEqual(env.legal_actions(0), [])
        with self.assertRaises(ValueError):
            env.step(HOLD)

    def test_both_players_can_profit_and_fees_are_subtracted_once(self):
        env = self.cleared(fee=2)
        env._terminal_value = 100
        env._submit(2, "sell", 90, 2)
        env._submit(0, "buy", 90, 1)
        env._submit(1, "buy", 90, 1)
        result = self.finish(env)
        self.assertEqual(result["absolute_pnl"], [8, 8])
        self.assertEqual(result["relative_pnl"], [0, 0])
        self.assertEqual(env.returns(), [float(Fraction(8, 136))] * 2)
        self.assertGreater(sum(env.returns()), 0)
        self.assertEqual(result["conservation"]["all_account_pnl_plus_fees"], 0)

    def test_replay_determinism_invariants_and_contract_volume(self):
        for regime in ("train", "ood"):
            for seed in range(20):
                env, twin = OrderBookEnvV2(seed, regime), OrderBookEnvV2(seed, regime)
                chooser = random.Random(5000 + seed)
                while not env.done:
                    actions = {p: chooser.choice(env.legal_actions(p)) for p in (0, 1)}
                    self.assertTrue(all(len(env.legal_actions(p)) <= 14 for p in (0, 1)))
                    env.step(actions)
                    twin.step(actions)
                    self.assertEqual(env.snapshot(), twin.snapshot())
                    env._assert_invariants()
                metrics = env.metrics()
                counts = metrics["contract_units"]
                self.assertEqual(sum(counts.values()), sum(t["quantity"] for t in env._trades))
                self.assertEqual(sum(metrics["filled_units"]),
                                 counts["strategic_to_background"] + 2 * counts["strategic_to_strategic"])
                self.assertEqual(metrics["conservation"]["all_account_pnl_plus_fees"], 0)
                self.assertTrue(all(-1 < r < 1 for r in env.returns()))

    def test_public_signal_bot_is_legal_and_profitable_against_random(self):
        profit, other_profit = 0, 0
        for seed in range(100):
            env, chooser = OrderBookEnvV2(seed), random.Random(seed + 7000)
            while not env.done:
                action = env.heuristic_action(0)
                self.assertIn(action, env.legal_actions(0))
                env.step({0: action, 1: chooser.choice(env.legal_actions(1))})
            ours, theirs = env.metrics()["absolute_pnl"]
            profit += ours
            other_profit += theirs
        self.assertGreater(profit, 0)
        self.assertGreater(profit, other_profit)


if __name__ == "__main__":
    unittest.main()
