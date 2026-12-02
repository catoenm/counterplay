from copy import deepcopy
import json
import unittest

from selfplay.arena.orderbook_v2 import OrderBookEnvV2
from selfplay.orderbook_screen import play, screen, scenario_fingerprint


class OrderbookScreenTests(unittest.TestCase):
    def test_scenario_identity_ignores_labels_but_detects_hidden_content(self):
        initial = OrderBookEnvV2(7).snapshot()
        relabeled = deepcopy(initial)
        relabeled['seed'] = 123456
        relabeled['configuration']['regime'] = 'eval'
        relabeled['metrics']['regime'] = 'eval'
        self.assertEqual(scenario_fingerprint(initial), scenario_fingerprint(relabeled))
        relabeled['terminal_value'] += 1
        self.assertNotEqual(scenario_fingerprint(initial), scenario_fingerprint(relabeled))

    def test_scenario_identity_survives_json_with_multi_digit_account_ids(self):
        initial = OrderBookEnvV2(7, background_count=12).snapshot()
        self.assertEqual(scenario_fingerprint(initial),
                         scenario_fingerprint(json.loads(json.dumps(initial))))

    def test_signed_trade_attribution_matches_cash_inventory_settlement(self):
        for policies in [("signal", "random"), ("random", "signal"), ("signal", "signal")]:
            for seed in range(10):
                row = play(seed, policies)
                self.assertEqual([sum(parts.values()) for parts in row["pnl_by_counterparty"]],
                                 row["metrics"]["absolute_pnl"])

    def test_hold_is_zero_and_policy_changes_do_not_change_scenario(self):
        a = play(17, ("hold", "hold"))
        b = play(17, ("signal", "random"))
        self.assertEqual(a["metrics"]["absolute_pnl"], [0, 0])
        self.assertEqual(a["scenario_sha256"], b["scenario_sha256"])

    def test_screen_pairs_roles_and_preserves_scenario_sampling_unit(self):
        result = screen(scenarios=4)
        self.assertEqual(len(result["records"]), 40)
        self.assertEqual(result["neural_model_calls"], 0)
        for summary in result["summaries"].values():
            self.assertEqual(summary["episodes"], 8)
            self.assertEqual(summary["scenario_count"], 4)
            self.assertEqual(len(summary["candidate_mean_pnl_by_scenario"]), 4)


if __name__ == "__main__":
    unittest.main()
