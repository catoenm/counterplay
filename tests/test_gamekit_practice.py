import random
import unittest

from selfplay.gamekit import config, family, practice
from scripts.gamekit_practice_study import comparisons, select


class PracticeComparison(unittest.TestCase):
    def test_screen_keeps_the_base_and_maximizes_the_smaller_gap(self):
        ranks = select({0: 0.5, 40: 0.1, 80: 0.7, 120: 1.0, 160: 0.0})
        self.assertEqual(ranks, [160, 0, 120])
        self.assertEqual(comparisons(ranks), [(0, 5100), (120, 5200), (160, 5300)])
        self.assertEqual(select({0: 0, 40: 3, 80: 3, 120: 6, 160: 6}), [0, 40, 120])

    def test_only_selector_changes(self):
        random_arm = config.load("configs/gamekit/practice-random.toml").to_dict()
        targeted_arm = config.load("configs/gamekit/practice-targeted.toml").to_dict()
        self.assertEqual(random_arm["train"].pop("practice"), "random")
        self.assertEqual(targeted_arm["train"].pop("practice"), "targeted")
        self.assertEqual(random_arm, targeted_arm)

    def test_menus_and_panels_are_disjoint(self):
        panels = family.practice_panels()
        reserved = sum(panels.values(), [])
        self.assertEqual(len(set(reserved)), 36)
        menus = practice.candidate_menus(37, 3, reserved)
        self.assertEqual(menus, practice.candidate_menus(37, 3, reserved))
        games = [g for menu in menus for g in menu.values()]
        self.assertEqual(len(set(games)), 18)
        self.assertFalse(set(games).intersection(reserved))
        for menu in menus:
            self.assertEqual(set(menu), set(family.KINDS))
            for kind, game in menu.items():
                self.assertEqual(kind, family.kind(game))
                self.assertFalse(family.kept_out(game))

    def test_targeting_tracks_the_current_diagnostic_and_random_ignores_it(self):
        first = {kind: i for i, kind in enumerate(family.KINDS)}
        second = {k: -v for k, v in first.items()}
        choices = lambda arm, scores: [practice.choose_kind(arm, 33, step, scores) for step in range(200)]
        self.assertEqual(choices("random", first), choices("random", second))
        for scores in (first, second):
            top = sorted(scores, key=scores.get, reverse=True)[:2]
            self.assertGreater(sum(k in top for k in choices("targeted", scores)), 140)
            self.assertLess(sum(k in top for k in choices("random", scores)), 100)
        rows = [{"kind": k, "share_of_random": v + d} for k, v in first.items() for d in (-0.1, 0.1)]
        random.Random(9).shuffle(rows)
        self.assertEqual(practice.weaknesses(rows), first)
        with self.assertRaises(ValueError):
            practice.weaknesses(rows[:-1])
