"""New CPU-only four-trader environment tests; no old study replay or model calls."""
from collections import Counter
from copy import deepcopy
import json
import random
import unittest
from unittest.mock import patch

from selfplay.arena.orderbook_v3 import OrderBookEnvV3


def hold():
    return {p: {"type": "hold"} for p in range(4)}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


class EnvironmentTests(unittest.TestCase):
    def test_default_four_seats_twelve_traders_two_of_each_persistent_strategy(self):
        env = OrderBookEnvV3(17)
        self.assertEqual(env.active_players(), [0, 1, 2, 3])
        self.assertEqual(env.max_rounds, 128)
        self.assertEqual(env.background_ids, tuple(range(4, 16)))
        self.assertEqual(Counter(p["strategy"] for p in env._background_profiles.values()),
                         {kind: 2 for kind in env.STRATEGIES})
        self.assertEqual(len(env._signals), 4)
        self.assertEqual(len(env._accounts), 16)
        self.assertEqual(len(set(env._pseudonyms.values())), 16)
        self.assertEqual(env._trades, [])
        profiles, priorities = deepcopy(env._background_profiles), deepcopy(env._schedule)
        env.step(hold())
        self.assertEqual(env._background_profiles, profiles)
        self.assertEqual(env._schedule, priorities)
        self.assertTrue(all(set(row["priority"]) == set(range(16)) for row in priorities))

    def test_configuration_reconstructs_identical_initial_state(self):
        original = OrderBookEnvV3(31, regime="ood", max_rounds=7, background_count=6,
            background_cash=800, background_inventory=9, history_rounds=2, recent_trade_limit=5)
        options = {k: original.configuration()[k] for k in ("regime", "max_rounds", "background_count",
            "background_cash", "background_inventory", "fee", "history_rounds", "recent_trade_limit")}
        rebuilt = OrderBookEnvV3(31, **options)
        self.assertEqual(original.snapshot(), rebuilt.snapshot())
        self.assertEqual(original.fee, 1)
        self.assertEqual(original.configuration()["strategic_count"], 4)
        self.assertNotEqual(original.snapshot(), OrderBookEnvV3(32, **options).snapshot())

    def test_bad_config_and_non_strategic_seats_are_rejected(self):
        for options in ({"seed": True}, {"seed": 1, "background_count": 8}, {"seed": 1, "max_rounds": 0},
                        {"seed": 1, "max_rounds": 257}, {"seed": 1, "max_rounds": True},
                        {"seed": 1, "history_rounds": 0}, {"seed": 1, "recent_trade_limit": False},
                        {"seed": 1, "background_cash": -1}, {"seed": 1, "fee": -1}):
            with self.subTest(options=options), self.assertRaises(ValueError): OrderBookEnvV3(**options)
        env = OrderBookEnvV3(1)
        for player in (True, -1, 4, 15, "0"):
            with self.subTest(player=player), self.assertRaises(ValueError): env.observation(player)
            with self.assertRaises(ValueError): env.legal_actions(player)

    def test_all_four_actions_validate_before_any_mutation(self):
        env = OrderBookEnvV3(1)
        before = env.snapshot()
        invalid = [dict(list(hold().items())[:2]), {**hold(), 4: {"type": "hold"}},
                   {**hold(), 3: {"type": "limit", "side": "buy", "price": 1, "quantity": 2}},
                   {**hold(), 2: {"type": "limit", "side": "buy", "price": 100, "quantity": True}},
                   {False: {"type": "hold"}, 1: {"type": "hold"}, 2: {"type": "hold"}, 3: {"type": "hold"}}]
        for actions in invalid:
            with self.subTest(actions=actions), self.assertRaises(ValueError): env.step(actions)
            self.assertEqual(before, env.snapshot())
        for player in range(4):
            actions = env.legal_actions(player)
            self.assertLessEqual(len(actions), 14)
            self.assertTrue(all(a["type"] in ("hold", "cancel", "limit") for a in actions))

    def test_observation_schema_has_only_own_private_data_and_public_identities(self):
        env = OrderBookEnvV3(19)
        env.step(hold())
        observations = [env.observation(p) for p in range(4)]
        public = ("book", "public_orders", "public_trades", "public_activity", "public_memory", "recent_trades")
        expected = {"game", "player", "role_count", "round", "rounds_remaining", "rules",
            "private_signal", "self_pseudonym", "account", "book", "own_orders", "recent_trades",
            "public_orders", "public_trades", "public_activity", "public_memory"}
        forbidden = {"owner", "accounts", "private_signals", "terminal_value", "background_profiles",
            "background_states", "schedule", "strategy", "cash_budget", "belief", "target_inventory"}
        def check_keys(value):
            if isinstance(value, dict):
                self.assertFalse(forbidden & value.keys())
                for child in value.values(): check_keys(child)
            elif isinstance(value, list):
                for child in value: check_keys(child)
        for player, obs in enumerate(observations):
            self.assertEqual(set(obs), expected)
            self.assertEqual(obs["role_count"], 4)
            self.assertEqual(obs["private_signal"], env._signals[player])
            self.assertEqual(obs["self_pseudonym"], env._pseudonyms[player])
            self.assertEqual(obs["account"]["cash"], env._accounts[player].cash)
            check_keys(obs)
            for key in public: self.assertEqual(obs[key], observations[0][key])
            for order in obs["public_orders"]:
                self.assertEqual(set(order), {"id", "trader", "side", "price", "quantity"})
                self.assertIn(order["trader"], env._pseudonyms.values())
            for trade in obs["public_trades"]:
                self.assertEqual(set(trade), {"round", "price", "quantity", "buyer", "seller"})
                self.assertIn(trade["buyer"], env._pseudonyms.values())
                self.assertIn(trade["seller"], env._pseudonyms.values())

    def test_hidden_future_signals_goals_balances_and_settlement_do_not_leak_directly(self):
        env = OrderBookEnvV3(7)
        for _ in range(9): env.step(hold())
        before = env.observation(0)
        public, private = env._public_view(), {p: env._background_private(p) for p in env.background_ids}
        plans = {p: env._background_plan(p, public, private[p]) for p in env.background_ids}
        env._terminal_value += 1000
        for p in (1, 2, 3): env._signals[p] += 1000
        for p in env.background_ids:
            env._background_profiles[p]["belief"] += 9999
            env._accounts[p].cash += 500
        env._schedule[-1]["priority"].reverse()
        self.assertEqual(before, env.observation(0))
        # Background plans depend only on explicitly supplied beginning views,
        # not later mutable simulator fields or another participant's secrets.
        self.assertEqual(plans, {p: env._background_plan(p, public, private[p]) for p in env.background_ids})
        env._signals[0] += 1
        after = env.observation(0)
        self.assertEqual(after["private_signal"], before["private_signal"]+1)
        before["private_signal"] += 1
        self.assertEqual(before, after)

    def test_returned_views_and_snapshots_are_defensive(self):
        env = OrderBookEnvV3(9)
        before = env.snapshot()
        obs = env.observation(0)
        obs["book"]["bids"][0]["quantity"] = 100000
        obs["public_orders"][0]["trader"] = "leak"
        snap = env.snapshot(); snap["background_profiles"][4]["belief"] = -100
        snap["schedule"][0]["priority"].reverse()
        self.assertEqual(before, env.snapshot())

    def test_whole_episode_memory_retains_direction_cadence_and_fills_after_tape_expires(self):
        env = OrderBookEnvV3(550000117, background_cash=0, background_inventory=0)
        for turn in range(8):
            actions = hold()
            if turn in (0, 2, 7):
                side, quantity = ("buy", 1) if turn == 2 else ("sell", 2 if turn == 0 else 1)
                actions[0] = {"type": "limit", "side": side, "price": 100, "quantity": quantity}
                actions[1] = {"type": "limit", "side": "sell" if side == "buy" else "buy",
                              "price": 100, "quantity": quantity}
            env.step(actions)
        obs = env.observation(0)
        self.assertEqual([t["round"] for t in obs["public_trades"]], [7])
        memory = next(row for row in obs["public_memory"] if row["trader"] == env._pseudonyms[0])
        self.assertEqual(memory, {"trader": env._pseudonyms[0], "buy_submitted": 1,
            "sell_submitted": 3, "canceled": 0, "bought": 1, "sold": 3,
            "submission_rounds": 3, "last_submission_round": 7, "submission_gap_sum": 7,
            "submission_gap_squared_sum": 29, "last_trade_round": 7,
            "buy_notional": 100, "sell_notional": 300})
        self.assertEqual(len(obs["public_memory"]), 2)
        self.assertEqual(obs["public_memory"], sorted(obs["public_memory"], key=lambda r: r["trader"]))
        obs["public_memory"][0]["bought"] = 999999
        self.assertNotEqual(obs["public_memory"], env.observation(0)["public_memory"])
        # A future event cannot enter a current policy observation, even if an
        # external caller has materialized it in an internal event container.
        before = env.observation(0)["public_memory"]
        future_activity = deepcopy(env._activity[0]); future_activity["round"] = env.turn
        future_trade = deepcopy(env._trades[0]); future_trade["round"] = env.turn
        env._activity.append(future_activity); env._trades.append(future_trade)
        self.assertEqual(before, env.observation(0)["public_memory"])

    def test_public_memory_is_bounded_and_exact_over_all_128_completed_rounds(self):
        env = OrderBookEnvV3(550000118); rng = random.Random(118)
        self.assertEqual(env.observation(0)["public_memory"], [])
        for _ in range(128):
            env.step({p: rng.choice(env.legal_actions(p)) for p in range(4)})
            memory = env.observation(0)["public_memory"]
            self.assertLessEqual(len(memory), 16)
            for row in memory:
                self.assertEqual(len(row), 13)
                owner = next(p for p, name in env._pseudonyms.items() if name == row["trader"])
                events = [r for r in env._activity if r["round"] < env.turn]
                submissions = [r["round"] for r in events if
                    r["owners"][owner]["buy_submitted"] or r["owners"][owner]["sell_submitted"]]
                gaps = [right-left for left, right in zip(submissions, submissions[1:])]
                self.assertEqual(row["submission_rounds"], len(submissions))
                self.assertEqual(row["last_submission_round"], submissions[-1] if submissions else -1)
                self.assertEqual(row["submission_gap_sum"], sum(gaps))
                self.assertEqual(row["submission_gap_squared_sum"], sum(g*g for g in gaps))
                for key in ("buy_submitted", "sell_submitted", "canceled", "bought", "sold"):
                    self.assertEqual(row[key], sum(r["owners"][owner][key] for r in events))
                fills = [t for t in env._trades if owner in (t["buyer"], t["seller"]) and t["round"] < env.turn]
                self.assertEqual(row["last_trade_round"], fills[-1]["round"] if fills else -1)
                for side, key in (("buyer", "buy_notional"), ("seller", "sell_notional")):
                    self.assertEqual(row[key], sum(t["price"]*t["quantity"] for t in fills if t[side] == owner))
        self.assertTrue(env.done)
        self.assertEqual(env.turn, 128)
        conservation = env.metrics()["conservation"]
        self.assertEqual(conservation["initial_cash"], conservation["cash_plus_fees"])
        self.assertEqual(conservation["initial_inventory"], conservation["inventory"])
        self.assertEqual(conservation["all_account_pnl_plus_fees"], 0)
        self.assertEqual(OrderBookEnvV3(550000118).observation(0)["public_memory"], [])

    def test_supported_256_round_environment_finishes_without_replenishment(self):
        env = OrderBookEnvV3(550000119, max_rounds=256)
        initial = deepcopy(env._initial_accounts)
        for _ in range(256):
            env.step(hold())
        self.assertTrue(env.done)
        self.assertEqual(env.turn, 256)
        self.assertEqual(initial, env._initial_accounts)
        conservation = env.metrics()["conservation"]
        self.assertEqual(conservation["initial_cash"], conservation["cash_plus_fees"])
        self.assertEqual(conservation["initial_inventory"], conservation["inventory"])
        self.assertEqual(conservation["all_account_pnl_plus_fees"], 0)
        self.assertLessEqual(len(env.observation(0)["public_memory"]), 16)
        with self.assertRaises(ValueError):
            env.step(hold())

    def test_pseudonyms_stay_stable_but_assignment_and_public_ordering_hide_internal_groups(self):
        env = OrderBookEnvV3(12)
        mapping = dict(env._pseudonyms)
        other = OrderBookEnvV3(13)
        self.assertNotEqual(mapping, other._pseudonyms)
        self.assertNotEqual({mapping[p] for p in range(4)}, {other._pseudonyms[p] for p in range(4)})
        for _ in range(5):
            env.step(hold())
            self.assertEqual(mapping, env._pseudonyms)
            names = [r["trader"] for r in env.observation(0)["public_activity"]]
            self.assertEqual(names, sorted(names))
        # Reordering the internal account container cannot reveal seat/group
        # order through public activity rows.
        before = env.observation(0)["public_activity"]
        env._accounts = dict(reversed(list(env._accounts.items())))
        self.assertEqual(before, env.observation(0)["public_activity"])

    def test_background_intentions_are_identical_under_strategic_action_and_priority_changes(self):
        left, right = OrderBookEnvV3(16), OrderBookEnvV3(16)
        actions = {p: next(a for a in right.legal_actions(p) if a.get("type") == "limit" and a["side"] == "buy")
                   for p in range(4)}
        right._schedule[0]["priority"].reverse()
        left.step(hold()); right.step(actions)
        self.assertEqual(left._rounds[0]["public_before"], right._rounds[0]["public_before"])
        self.assertEqual(left._rounds[0]["background_private_before"], right._rounds[0]["background_private_before"])
        self.assertEqual(left._rounds[0]["background_intents"], right._rounds[0]["background_intents"])
        self.assertNotEqual(left._rounds[0]["actions"], right._rounds[0]["actions"])

    def test_every_background_plan_is_captured_before_any_execution(self):
        env = OrderBookEnvV3(15)
        before = env.snapshot(); public = env._public_view(); calls = []
        plan, execute = env._background_plan, env._background_execute
        def observed_plan(owner, view, private):
            self.assertEqual(env.snapshot(), before)
            self.assertEqual(view, public)
            calls.append(owner)
            return plan(owner, view, private)
        def observed_execute(owner, intention):
            self.assertEqual(calls, list(env.background_ids))
            return execute(owner, intention)
        with patch.object(env, "_background_plan", side_effect=observed_plan), patch.object(
                env, "_background_execute", side_effect=observed_execute):
            env.step(hold())
        record = env._rounds[0]
        for owner in env.background_ids:
            self.assertEqual(record["background_intents"][owner], plan(owner, public, record["background_private_before"][owner]))
        requested = {(owner, o["side"], o["price"]) for owner, plan_ in record["background_intents"].items() for o in plan_["orders"]}
        for event in record["background_events"]:
            if event["type"] == "limit":
                self.assertIn((event["owner"], event["intent"]["side"], event["intent"]["price"]), requested)
                self.assertLessEqual(event["accepted_quantity"], event["intent"]["quantity"])

    def test_identified_tape_and_activity_are_bounded_causal_and_exact(self):
        env = OrderBookEnvV3(45, history_rounds=2, recent_trade_limit=5)
        for _ in range(env.max_rounds):
            env.step({p: env.heuristic_action(p) for p in range(4)})
            obs = env.observation(0); first = max(0, env.turn-2)
            trades = [t for t in env._trades if first <= t["round"] < env.turn][-5:]
            expected = [{"round": t["round"], "price": t["price"], "quantity": t["quantity"],
                         "buyer": env._pseudonyms[t["buyer"]], "seller": env._pseudonyms[t["seller"]]} for t in trades]
            self.assertEqual(obs["public_trades"], expected)
            self.assertLessEqual(len(expected), 5)
            self.assertEqual(obs["recent_trades"], [{k:t[k] for k in ("round", "price", "quantity")} for t in expected[-4:]])
            self.assertLessEqual(len(obs["public_activity"]), 16)
            for row in obs["public_activity"]:
                self.assertEqual(row["first_round"], first)
                self.assertEqual(row["last_round"], env.turn-1)
                owner = next(p for p, name in env._pseudonyms.items() if name == row["trader"])
                for key in ("buy_submitted", "sell_submitted", "canceled", "bought", "sold"):
                    self.assertEqual(row[key], sum(r["owners"][owner][key] for r in env._activity if r["round"] >= first))

    def test_finite_resources_goal_caps_conservation_and_nonzero_fee_across_full_games(self):
        rng = random.Random(123)
        seen = Counter()
        for seed in range(16):
            env = OrderBookEnvV3(seed, regime="ood" if seed % 2 else "train")
            for _ in range(env.max_rounds):
                env.step({p: rng.choice(env.legal_actions(p)) for p in range(4)})
                env._assert_invariants()
                for owner, profile in env._background_profiles.items():
                    seen[profile["strategy"]] += bool(env._rounds[-1]["background_intents"][owner]["orders"])
                    if "cash_budget" in profile:
                        self.assertLessEqual(env._gross_buy_spending[owner]+env._reserved(owner)[0], profile["cash_budget"])
                    if profile["strategy"] == "urgent_seller":
                        self.assertGreaterEqual(env._available(owner)[1], profile["target_inventory"])
                    if profile["strategy"] == "momentum_trader":
                        self.assertGreaterEqual(env._accounts[owner].inventory, profile["inventory_floor"])
                        self.assertLessEqual(env._accounts[owner].inventory, profile["inventory_ceiling"])
            metrics = env.metrics()
            self.assertEqual(metrics["conservation"]["cash_plus_fees"], metrics["conservation"]["initial_cash"])
            self.assertEqual(metrics["conservation"]["inventory"], metrics["conservation"]["initial_inventory"])
            self.assertEqual(metrics["conservation"]["all_account_pnl_plus_fees"], 0)
            self.assertEqual(metrics["exchange_fees"], sum(t["quantity"]*2*env.fee for t in env._trades))
            self.assertEqual(len(metrics["absolute_pnl"]), 4)
            self.assertEqual(env.returns(), [p/(128+abs(p)) for p in metrics["absolute_pnl"]])
            for p in range(4):
                account = env._accounts[p]
                self.assertEqual(metrics["absolute_pnl"][p], account.cash-600+(account.inventory-4)*env._terminal_value)
            self.assertEqual(env.active_players(), [])
            self.assertEqual(env._orders, [])
            self.assertTrue(all(env.legal_actions(p) == [] for p in range(4)))
            with self.assertRaises(ValueError): env.step(hold())
        self.assertTrue(all(seen[k] > 0 for k in OrderBookEnvV3.STRATEGIES))

    def test_zero_background_endowment_cannot_create_or_replenish_resources(self):
        env = OrderBookEnvV3(23, background_cash=0, background_inventory=0)
        for _ in range(env.max_rounds): env.step(hold())
        for p in env.background_ids:
            self.assertEqual(env._accounts[p].cash, 0)
            self.assertEqual(env._accounts[p].inventory, 0)
        self.assertEqual(env._trades, [])
        self.assertEqual(env.returns(), [0., 0., 0., 0.])

    def test_replay_saved_strategic_actions_reconstructs_every_full_state(self):
        env = OrderBookEnvV3(119, max_rounds=9, history_rounds=3)
        rng = random.Random(8); records = []
        for _ in range(env.max_rounds):
            actions = {p: rng.choice(env.legal_actions(p)) for p in range(4)}
            env.step(actions)
            records.append((actions, canonical(env.snapshot())))
        replay = OrderBookEnvV3(119, max_rounds=9, history_rounds=3)
        for actions, snapshot in records:
            replay.step(deepcopy(actions))
            self.assertEqual(canonical(replay.snapshot()), snapshot)
        self.assertEqual(replay.metrics(), env.metrics())
        self.assertTrue(all(len(record["background_intents"]) == 12 for record in replay._rounds))

    def test_strategic_quotes_persist_and_cancel_only_their_owner(self):
        env = OrderBookEnvV3(42)
        # A deliberately far-away but engine-valid quote demonstrates the
        # persistent engine semantics without depending on a favorable market.
        identifier = env._submit(3, "buy", 50, 1)
        for _ in range(3): env.step(hold())
        self.assertIn(identifier, [o.order_id for o in env._orders])
        actions = hold(); actions[3] = {"type": "cancel"}; env.step(actions)
        self.assertNotIn(identifier, [o.order_id for o in env._orders])
        self.assertTrue(all(o.owner != 3 for o in env._orders))


class StrategyTests(unittest.TestCase):
    def setUp(self):
        self.env = OrderBookEnvV3(1)
        self.public = {"round": 0, "book": {"bids": [{"price": 90, "quantity": 20}],
                      "asks": [{"price": 100, "quantity": 20}]}, "public_orders": [],
                      "public_trades": [], "public_activity": []}

    def plan(self, profile, *, turn=0, inventory=24, spending=0, tape=None):
        public = deepcopy(self.public); public["round"] = turn
        if tape is not None: public["public_trades"] = [{"price": p} for p in tape]
        private = {"profile": profile, "account": {"cash": 2400, "inventory": inventory}, "gross_buy_spending": spending}
        return self.env._background_plan(4, public, private)

    def test_dca_uses_scheduled_cash_installments_and_cadence_not_valuation(self):
        profile = {"strategy": "dca_buyer", "belief": 80, "interval": 2, "phase": 0,
                   "cash_budget": 1000, "installment_count": 4}
        self.assertEqual(self.plan(profile), {"cancel": True, "orders": [{"side": "buy", "price": 100, "quantity": 2}]})
        self.assertEqual(self.plan(profile, turn=1), {"cancel": False, "orders": []})
        self.assertEqual(self.plan(profile, turn=2), self.plan({**profile, "belief": 140}, turn=2))
        self.assertEqual(self.plan(profile, spending=950)["orders"], [])

    def test_long_horizon_dca_carries_small_installments_forward_without_new_cash(self):
        profile = {"strategy": "dca_buyer", "belief": 80, "interval": 1, "phase": 0,
                   "cash_budget": 1200, "installment_count": 64}
        self.assertEqual(self.plan(profile)["orders"], [])
        # 6 * 18.75 scheduled dollars first permits one whole unit; the
        # remainder persists and later units come from the same finite budget.
        self.assertEqual(self.plan(profile, turn=5)["orders"], [{"side": "buy", "price": 100, "quantity": 1}])
        self.assertEqual(self.plan(profile, turn=9, spending=100)["orders"], [])
        self.assertEqual(self.plan(profile, turn=10, spending=100)["orders"], [{"side": "buy", "price": 100, "quantity": 1}])
        self.assertEqual(self.plan(profile, turn=63, spending=1100)["orders"], [{"side": "buy", "price": 100, "quantity": 1}])
        self.assertEqual(self.plan(profile, turn=63, spending=1200)["orders"], [])

    def test_dca_execution_caps_earlier_same_round_fills_against_released_budget(self):
        profile = {"strategy": "dca_buyer", "belief": 80, "interval": 1, "phase": 0,
                   "cash_budget": 1200, "installment_count": 64}
        plan = self.plan(profile, turn=10, spending=100)
        self.assertEqual(plan["orders"][0]["quantity"], 1)
        self.env._background_profiles[4] = profile
        self.env.turn = 10
        # Model an earlier match of an existing resting bid after plans were
        # frozen. It consumed the newly available whole unit already.
        self.env._gross_buy_spending[4] = 200
        events = self.env._background_execute(4, plan)
        self.assertEqual(events[-1]["accepted_quantity"], 0)
        self.assertEqual(events[-1]["intent"], plan["orders"][0])

    def test_patient_buyer_waits_below_private_estimate_and_respects_cash_goal(self):
        profile = {"strategy": "patient_buyer", "belief": 100, "margin": 5, "lot_size": 3, "cash_budget": 500}
        self.assertEqual(self.plan(profile)["orders"], [{"side": "buy", "price": 95, "quantity": 3}])
        self.assertEqual(self.plan(profile, spending=450)["orders"], [])
        self.public["book"]["asks"][0]["price"] = 90
        self.assertEqual(self.plan(profile)["orders"][0]["price"], 90)

    def test_urgent_seller_changes_urgency_at_private_deadline_and_stops_at_target(self):
        profile = {"strategy": "urgent_seller", "belief": 100, "target_inventory": 10,
                   "deadline": 4, "initial_markup": 4}
        early = self.plan(profile)["orders"][0]
        late = self.plan(profile, turn=3)["orders"][0]
        self.assertEqual(early, {"side": "sell", "price": 104, "quantity": 4})
        self.assertEqual(late, {"side": "sell", "price": 90, "quantity": 14})
        self.assertEqual(self.plan(profile, turn=5, inventory=10)["orders"], [])

    def test_momentum_follows_public_flow_with_private_inventory_limits(self):
        profile = {"strategy": "momentum_trader", "belief": 100, "trend_threshold": 2,
                   "lot_size": 2, "inventory_floor": 20, "inventory_ceiling": 28}
        self.assertEqual(self.plan(profile, tape=[98, 103])["orders"], [{"side": "buy", "price": 100, "quantity": 2}])
        self.assertEqual(self.plan(profile, tape=[103, 98])["orders"], [{"side": "sell", "price": 90, "quantity": 2}])
        self.assertEqual(self.plan(profile, tape=[100, 100])["orders"], [])
        self.assertEqual(self.plan(profile, tape=[98, 103], inventory=28)["orders"], [])
        self.assertEqual(self.plan(profile, tape=[103, 98], inventory=20)["orders"], [])

    def test_value_trader_requires_private_positive_edge_not_just_a_direction(self):
        profile = {"strategy": "value_trader", "belief": 105, "margin": 2, "lot_size": 2}
        self.assertEqual(self.plan(profile)["orders"], [{"side": "buy", "price": 100, "quantity": 2}])
        self.assertEqual(self.plan({**profile, "belief": 85})["orders"], [{"side": "sell", "price": 90, "quantity": 2}])
        self.assertEqual(self.plan({**profile, "belief": 95})["orders"], [])

    def test_maker_cancels_and_requotes_both_sides_with_inventory_skew(self):
        profile = {"strategy": "inventory_market_maker", "belief": 100, "inventory_target": 24,
                   "spread": 2, "skew_scale": 2, "quote_size": 2}
        neutral, excess, shortage = (self.plan(profile, inventory=i) for i in (24, 28, 20))
        self.assertTrue(all(p["cancel"] for p in (neutral, excess, shortage)))
        self.assertEqual(neutral["orders"], [{"side": "buy", "price": 93, "quantity": 2},
                                               {"side": "sell", "price": 97, "quantity": 2}])
        self.assertEqual([o["price"] for o in excess["orders"]], [91, 95])
        self.assertEqual([o["price"] for o in shortage["orders"]], [95, 99])


if __name__ == "__main__": unittest.main()
