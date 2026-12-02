from itertools import product
import random
import unittest

from selfplay.gamekit import config, engine, family, named, solve, text
from selfplay.gamekit.spec import CALL, CHALLENGE, FOLD, RAISE, Bet, Claims, Game, Reveal, Showdown, Source
from selfplay.poker import config as poker_config
from selfplay.poker import game as poker_game
from selfplay.poker import solve as poker_solve
from selfplay.poker import text as poker_text

try:
    import trl  # noqa: F401
except ImportError:                                            # the plain environment has no trainer
    trl = None

# One die each with faces 1 to 3; claims that the two add up to at least 3, 5 or 6; the loser of a challenge pays 2.
TOTALS = Game(Source((1, 2, 3), copies=0), (Claims("total", ((3,), (5,), (6,)), stake=2),), ante=0)
LIARS = named.GAMES["liars-dice"]().game


def some_strategy(game, seed=1):
    rng, out = random.Random(seed), {}
    for point in engine.infosets(game):
        options = engine.legal(game, point[3])
        weights = [rng.random() for _ in options]
        out[point] = {action: weight / sum(weights) for action, weight in zip(options, weights)}
    return out


class Rules(unittest.TestCase):
    def test_poker_put_together_from_parts_is_the_poker_already_tested(self):
        unwrap = lambda point: (point[0], point[1][0], point[2][0] if point[2] else None, point[3])   # noqa: E731
        for name in ("kuhn", "leduc-1-raise", "leduc"):
            game, rules = named.GAMES[name]().game, poker_config.GAMES[name]
            self.assertEqual(sorted(map(str, map(unwrap, engine.infosets(game)))), sorted(map(str, poker_game.infosets(rules))))
            strategy = some_strategy(game)
            there = {unwrap(point): probabilities for point, probabilities in strategy.items()}
            self.assertAlmostEqual(solve.exploitability(game, solve.uniform(game)),
                                   poker_solve.exploitability(rules, poker_solve.uniform(rules)), places=9)
            self.assertAlmostEqual(solve.exploitability(game, strategy), poker_solve.exploitability(rules, there), places=9)
            self.assertAlmostEqual(solve.value(game, strategy, solve.uniform(game)),
                                   poker_solve.value(rules, there, poker_solve.uniform(rules)), places=9)
            mine, theirs = solve.action_values(game, strategy, strategy), poker_solve.action_values(rules, there, there)
            self.assertEqual(len(mine), len(theirs))
            for point, values in mine.items():
                for action, value in values.items():
                    self.assertAlmostEqual(value, theirs[unwrap(point)][action], places=9)

    def test_a_ladder_of_claims_is_played_and_paid_as_the_rules_say(self):
        c0, c1, c2 = engine.claim(0), engine.claim(1), engine.claim(2)
        self.assertEqual(engine.legal(TOTALS, ((),)), (c0, c1, c2))                 # the first player must make a claim
        self.assertEqual(engine.legal(TOTALS, ((c0,),)), (c1, c2, CHALLENGE))       # then: a higher claim, or a challenge
        self.assertEqual(engine.legal(TOTALS, ((c1,),)), (c2, CHALLENGE))
        with self.assertRaises(ValueError):
            engine.step(TOTALS, ((c1,),), c0)
        self.assertTrue(engine.finished(TOTALS, ((c0, CHALLENGE),)))
        self.assertTrue(engine.finished(TOTALS, ((c0, c2),)))                       # the highest claim is challenged at once
        self.assertFalse(engine.finished(TOTALS, ((c0, c1),)))
        deal = ((0,), (1,), ())                                                     # the dice show 1 and 2: a total of 3
        self.assertEqual(engine.payoff(TOTALS, ((c0, CHALLENGE),), deal), 2.0)      # "at least 3" is true: the claimant wins
        self.assertEqual(engine.payoff(TOTALS, ((c1, CHALLENGE),), deal), -2.0)     # "at least 5" is false: the challenger wins
        self.assertEqual(engine.payoff(TOTALS, ((c0, c1, CHALLENGE),), deal), 2.0)  # the second player's false claim
        self.assertEqual(engine.payoff(TOTALS, ((c2,),), ((2,), (2,), ())), 2.0)    # two threes: "at least 6" is true
        rising = Game(TOTALS.source, (Claims("total", ((3,), (5,), (6,)), stake=2, step=3),), ante=0)
        self.assertEqual(engine.payoff(rising, ((c0, c1, CHALLENGE),), deal), 5.0)  # 2, and 3 for the second claim
        self.assertEqual(engine.unit(rising), 4.0)                                  # the most to lose is 2 + 3 + 3
        high = Game(TOTALS.source, (Claims("high", ((2,), (3,)), stake=1),), ante=0)
        self.assertEqual(engine.payoff(high, ((c0, CHALLENGE),), deal), 1.0)        # one of them is 2 or higher
        self.assertEqual(engine.payoff(high, ((c1,),), deal), -1.0)                 # neither is a 3
        # Liar's dice: the dice show 1 and 3.
        deal = ((0,), (2,), ())
        self.assertEqual(LIARS.phases[0].levels[2:4], ((1, 3), (2, 1)))
        self.assertEqual(engine.payoff(LIARS, ((engine.claim(2), CHALLENGE),), deal), 1.0)    # "at least one 3": true
        self.assertEqual(engine.payoff(LIARS, ((engine.claim(3), CHALLENGE),), deal), -1.0)   # "at least two 1s": false
        self.assertEqual(len(engine.infosets(LIARS)), 96)
        self.assertEqual(len(engine.deals(LIARS)), 9)
        self.assertAlmostEqual(sum(chance for _, chance in engine.deals(LIARS)), 1.0)

    def test_who_wins_a_showdown_follows_the_games_rule(self):
        def winner(rule, target, first, second, hand=1, values=(2, 5, 7, 9)):
            game = Game(Source(values, copies=2, hand=hand), (Bet(1),), Showdown(rule, target))
            place = lambda cards: tuple(sorted(values.index(card) for card in cards))   # noqa: E731
            return engine.payoff(game, ((CALL, CALL),), (place(first), place(second), ()))
        self.assertEqual(winner("high", 0, [7], [5]), 1.0)
        self.assertEqual(winner("low", 0, [7], [5]), -1.0)
        self.assertEqual(winner("near", 6, [9], [5]), -1.0)                          # 5 is one from 6, 9 is three
        self.assertEqual(winner("near", 6, [7], [5]), 0.0)                           # equally close: the pot is split
        self.assertEqual(winner("wild", 2, [2], [9]), 1.0)                           # the wild card beats everything
        self.assertEqual(winner("wild", 2, [5], [9]), -1.0)
        self.assertEqual(winner("high", 0, [2, 9], [5, 5], hand=2), 1.0)             # two each: totals of 11 and 10
        self.assertEqual(winner("wild", 2, [2, 5], [9, 9], hand=2), 1.0)
        leduc = named.GAMES["leduc"]().game                                          # a pair with the public card beats a higher card
        self.assertEqual(engine.payoff(leduc, ((CALL, CALL), (CALL, CALL)), ((0,), (2,), (0,))), 1.0)
        self.assertEqual(engine.payoff(leduc, ((RAISE, FOLD),), ((0,), (2,), (0,))), 1.0)

    def test_games_that_cannot_be_played_are_refused(self):
        source = Source((1, 2, 3))
        for bad in (lambda: Game(Source((3, 2, 1)), (Bet(1),), Showdown("high")),
                    lambda: Game(source, (Bet(1),)),                                 # a betting game needs a showdown rule
                    lambda: Game(source, (Claims("total", ((3,),)),), Showdown("high"), ante=0),
                    lambda: Game(source, (Claims("total", ((3,),)), Bet(1)), Showdown("high")),   # a ladder can only come last
                    lambda: Game(source, (Bet(1), Reveal()), Showdown("high")),
                    lambda: Game(source, (Bet(1),), Showdown("pair")),               # pairs need a public card
                    lambda: Game(source, (Bet(1),), Showdown("wild", 8)),
                    lambda: Game(Source((1, 2, 3), hand=2), (Bet(1),), Showdown("high")),   # three cards cannot make two hands of two
                    lambda: Game(source, (Claims("count", ((1, 7),)),), ante=0),
                    lambda: Game(source, (Claims("total", ((5,), (3,))),), ante=0),
                    lambda: Game(source, (Claims("total", ((3,),), stake=0),), ante=0)):
            with self.assertRaises(ValueError):
                bad()


class Exact(unittest.TestCase):
    def test_the_solver_finds_kuhn_pokers_known_value_and_solves_the_other_games(self):
        kuhn = named.GAMES["kuhn"]().game
        solved = solve.solve(kuhn, 2000)
        self.assertAlmostEqual(solve.value(kuhn, solved, solved), -1 / 18, places=3)
        self.assertLess(solve.exploitability(kuhn, solved), 0.002)
        for game in (TOTALS, LIARS, family.evaluation(4)[2]):
            solved = solve.solve(game, 300)
            self.assertLess(solve.exploitability(game, solved) / engine.unit(game), 0.06)
            self.assertGreater(solve.exploitability(game, solve.uniform(game)) / engine.unit(game), 0.25)
            self.assertAlmostEqual(solve.edge(game, solved, solved), 0.0, places=9)

    def test_the_best_reply_is_the_best_of_every_pure_reply(self):
        """Exploitability rests on the best reply. Here it is checked against every way of playing a seat, tried
        one by one, in a game small enough for that (216 ways a seat)."""
        strategy = some_strategy(TOTALS, seed=3)
        for seat in (0, 1):
            mine = [point for point in engine.infosets(TOTALS) if point[0] == seat]
            best = -99.0
            for choice in product(*(engine.legal(TOTALS, point[3]) for point in mine)):
                reply = dict(strategy)
                reply.update({point: {action: 1.0} for point, action in zip(mine, choice)})
                worth = solve.value(TOTALS, reply, strategy) if seat == 0 else -solve.value(TOTALS, strategy, reply)
                best = max(best, worth)
            self.assertAlmostEqual(solve.best_response_value(TOTALS, strategy, seat), best, places=9)

    def test_action_values_agree_with_the_value_of_the_game(self):
        strategy, rival = some_strategy(LIARS, 1), some_strategy(LIARS, 2)
        worth = solve.action_values(LIARS, strategy, rival)
        first = [point for point in engine.infosets(LIARS) if point[3] == ((),)]
        chance = {point[1]: sum(c for deal, c in engine.deals(LIARS) if deal[0] == point[1]) for point in first}
        through = sum(chance[point[1]] * sum(strategy[point][action] * value for action, value in worth[point].items()) for point in first)
        self.assertAlmostEqual(through, solve.value(LIARS, strategy, rival), places=9)


class Text(unittest.TestCase):
    def test_the_rules_are_written_from_the_parts_in_the_games_own_words(self):
        game = Game(Source((12, 31, 47, 68), copies=2), (Bet(6, 2),), Showdown("near", 40), ante=4, skin="tiles")
        point = next(p for p in engine.infosets(game) if p[3] == ((CALL, RAISE),) and p[1] == (2,))
        prompt = text.render(game, point)
        for part in ("The bag has 8 tiles, numbered 12, 31, 47 and 68, two of each.", "Each player puts 4 coins in the kitty",
                     "at most 2 pushes can be made in the round", "the tile closest to 40 wins the kitty", "Your tile: 47. You act first.",
                     "So far: you passed, then the other player pushed.", "The kitty holds 14 coins, 4 of them yours. It costs you 6 to match.",
                     "where X is DROP, MATCH or PUSH."):
            self.assertIn(part, prompt)
        self.assertNotIn("chip", prompt)                                             # no word of another skin
        self.assertEqual(text.action_of(game, point, "It is close to 40.\nAction: MATCH"), (CALL, True))
        self.assertEqual(text.action_of(game, point, "Action: CALL"), (None, True))  # the card game's word is not this game's
        self.assertEqual(text.action_of(game, point, "Action: PASS"), (CALL, True))  # the rules' own word for a match with nothing to match
        self.assertEqual(text.action_of(game, point, "I would match."), (None, False))
        cards = Game(game.source, game.phases, Showdown("wild", 12), ante=4)
        self.assertIn("The 12 is the best card: it beats every other.", text.describe(cards))
        self.assertEqual(text.action_of(cards, point, "Action: bet"), (RAISE, True))  # in the card skin a bet reads as a raise
        lettered = Game(Source((1, 2, 3), names=("G", "M", "Z")), (Bet(2),), Showdown("low"), skin="tokens")
        self.assertIn("The pouch has 3 tokens: G, M and Z, one of each, lowest to highest.", text.describe(lettered))
        self.assertIn("the lower token wins the pool.", text.describe(lettered))

    def test_a_claims_game_reads_as_a_prompt_and_claims_are_read_from_answers(self):
        game = Game(TOTALS.source, (Claims("total", ((3,), (5,), (6,)), stake=2, step=1),), ante=0, skin="tiles")
        point = next(p for p in engine.infosets(game) if p[3] == ((engine.claim(0),),) and p[1] == (2,))
        prompt = text.render(game, point)
        for part in ("Each player rolls one die with faces 1, 2 and 3, keeping it hidden from the other.",
                     "says \"the two hidden dice add up to at least N\". N can be 3, 5 or 6",
                     "The loser pays the winner 2 coins, plus 1 coin for every declaration made after the first.",
                     "A declaration of 6, the highest, counts as doubted at once.", "Your die: 3. You act second.",
                     "So far: the other player declared 3.", "If the last declaration is doubted now, the loser pays 2 coins.",
                     "where X is DECLARE 5, DECLARE 6 or DOUBT."):
            self.assertIn(part, prompt)
        read = lambda reply: text.action_of(game, point, reply)   # noqa: E731
        self.assertEqual(read("My die is 3.\nAction: DECLARE 5"), (engine.claim(1), True))
        self.assertEqual(read("Action: declare at least 6."), (engine.claim(2), True))
        self.assertEqual(read("Action: 6"), (engine.claim(2), True))
        self.assertEqual(read("Action: Doubt"), (CHALLENGE, True))
        self.assertEqual(read("Action: DECLARE 3"), (None, True))                    # not higher than the last claim
        self.assertEqual(read("Action: DECLARE 56"), (None, True))
        self.assertEqual(read("Action: CHALLENGE"), (None, True))                    # another skin's word

    def test_the_named_games_are_shown_in_their_usual_words(self):
        liars = named.GAMES["liars-dice"]()
        point = next(p for p in engine.infosets(liars.game) if p[3] == ((engine.claim(0), engine.claim(2)),) and p[1] == (1,))
        prompt = liars.show(point, "brief")
        for part in ("You are playing liar's dice against one other player, for chips.", "written like 2x3, which says \"at least 2 of the two hidden dice show a 3\"",
                     "are 1x1, 1x2, 1x3, 2x1, 2x2 and 2x3", "Your die: 2. You act first.", "So far: you bid 1x1, then the other player bid 1x3.",
                     "where X is BID 2x1, BID 2x2, BID 2x3 or LIAR."):
            self.assertIn(part, prompt)
        self.assertEqual(liars.read("Action: BID 2x2", point, "brief"), (engine.claim(4), True))
        self.assertEqual(liars.read("Action: bid two 3s", point, "brief"), (engine.claim(5), True))
        self.assertEqual(liars.read("Action: Liar!", point, "brief"), (CHALLENGE, True))
        self.assertEqual(liars.read("Action: BID 1x2", point, "brief"), (None, True))
        kuhn = named.GAMES["kuhn"]()                                                 # word for word what the poker runs were asked
        for point in engine.infosets(kuhn.game):
            there = (point[0], point[1][0], None, point[3])
            self.assertEqual(kuhn.show(point, "brief"), poker_text.render(poker_config.GAMES["kuhn"], there, "brief"))
        self.assertEqual(kuhn.read("So I fold.\nAction: FOLD", engine.infosets(kuhn.game)[0], "brief"), (FOLD, True))


class Family(unittest.TestCase):
    def test_games_are_drawn_reproducibly_from_every_kind_and_never_from_what_is_kept_out(self):
        games = family.training(1, 300)
        self.assertEqual(games, family.training(1, 300))
        self.assertNotEqual(games[:20], family.training(2, 20))
        self.assertEqual({family.kind(game) for game in games}, set(family.KINDS))
        self.assertEqual({game.skin for game in games}, set(family.SKINS))
        self.assertTrue({1, 2} == {game.source.hand for game in games})
        for game in games:
            self.assertFalse(family.kept_out(game))
            self.assertLessEqual(len(engine.infosets(game)), family.CAP)
            self.assertEqual(len(game.phases), 1)                                    # one round, no public card
            self.assertTrue(text.describe(game))
        fixed = family.evaluation(12)
        self.assertEqual(fixed, family.evaluation(12))
        self.assertEqual([family.kind(game) for game in fixed], list(family.KINDS) * 2)
        self.assertFalse(set(fixed) & set(family.training(1, 300, avoid=fixed)))
        self.assertEqual(len({family.name(game) for game in fixed + games}), len(set(fixed + games)))   # a name says which game
        small = family.training(3, 30, cap=12)
        self.assertTrue(all(len(engine.infosets(game)) <= 12 for game in small))
        self.assertTrue(all(family.kind(game).startswith("claims") for game in family.training(3, 10, shapes=("claims",))))

    def test_the_named_games_and_what_marks_them_out_are_kept_out_of_the_family(self):
        for name in named.GAMES:
            self.assertTrue(family.kept_out(named.GAMES[name]().game), name)
        kuhn_like = Game(Source((12, 40, 77)), (Bet(4),), Showdown("high"), ante=4)   # Kuhn poker with other numbers
        self.assertTrue(family.kept_out(kuhn_like))
        self.assertFalse(family.kept_out(Game(Source((12, 40, 77)), (Bet(5),), Showdown("high"), ante=4)))
        self.assertTrue(family.kept_out(Game(Source((1, 2, 3, 4), names=("B", "C", "K", "Z")), (Bet(5),), Showdown("high"), ante=4)))
        self.assertTrue(family.kept_out(Game(Source((1, 2, 3), copies=2), (Bet(2), Reveal(), Bet(4)), Showdown("pair"))))

    def test_a_strategy_is_read_from_answers_and_rules_of_thumb_are_strategies(self):
        points = list(engine.infosets(TOTALS))
        first = points[0]
        strategy = family.strategy_from_answers(TOTALS, [engine.claim(0), engine.claim(0), engine.claim(2), None, "nonsense"], [first] * 5)
        self.assertEqual(strategy[first], {engine.claim(0): 2.5 / 4.5, engine.claim(1): 0.5 / 4.5, engine.claim(2): 1.5 / 4.5})
        self.assertEqual(strategy[points[1]], solve.uniform(TOTALS)[points[1]])       # no answers: played at random
        for habit in family.habits(TOTALS).values():
            self.assertEqual(set(habit), set(points))
            self.assertGreater(solve.exploitability(TOTALS, habit), 0.5)             # ignoring the die is costly here
        low = Game(Source((12, 31, 47, 68)), (Bet(6),), Showdown("low"), ante=4)
        blind = family.by_the_number(low, 200)                                       # plays as if the higher card won
        self.assertGreater(solve.exploitability(low, blind), solve.exploitability(low, solve.uniform(low)))
        self.assertIsNone(family.by_the_number(TOTALS))


class Settings(unittest.TestCase):
    def test_shipped_configs_load_and_bad_settings_are_refused(self):
        self.assertEqual(config.load("configs/gamekit/selfplay.toml").train.rival, "latest")
        self.assertEqual(config.load("configs/gamekit/fixed.toml").train.rival, "random")
        self.assertEqual(config.load("configs/gamekit/probe.toml").train.steps, 6)
        for bad in ('train.rival="nobody"', 'measure.named=["bridge"]', "train.answers=1", 'train.shapes=["boards"]',
                    "model.thinking=true", "train.points_per_step=4", "nothing.here=1"):
            with self.assertRaises(ValueError):
                config.load(None, [bad])


class Scoring(unittest.TestCase):
    def test_answers_are_scored_by_the_exact_value_of_the_action_they_name(self):
        from selfplay.gamekit import run
        table = named.family_game("totals", TOTALS)
        points = run.step_points(TOTALS, 14)
        self.assertEqual(points[:12], list(engine.infosets(TOTALS)))
        self.assertEqual(points[12:], list(engine.infosets(TOTALS))[:2])             # a small game: some points asked twice
        rng = random.Random(4)
        answers, asked = [], []
        for point in points:
            for _ in range(4):
                asked.append(point)
                answers.append(f"Action: {text.word(TOTALS, point[3], rng.choice(engine.legal(TOTALS, point[3])))}")
        answers[0], answers[1] = "Action: CLAIM 99", "still thinking"
        rewards, unfinished, illegal = run.score_game(table, answers, asked, rival="latest", pull=0.5, illegal_cost=2.0, style="brief")
        self.assertEqual((unfinished, illegal, len(rewards)), (1, 1, 56))
        actions = [text.action_of(TOTALS, point, answer)[0] for answer, point in zip(answers, asked)]
        strategy = family.strategy_from_answers(TOTALS, actions, asked)
        worth = solve.action_values(TOTALS, strategy, strategy)
        import math
        for reward, action, point in list(zip(rewards, actions, asked))[2:]:
            self.assertAlmostEqual(reward, worth[point][action] / engine.unit(TOTALS) - 0.5 * math.log(strategy[point][action]), places=9)
        self.assertAlmostEqual(rewards[0], min(worth[asked[0]].values()) / engine.unit(TOTALS) - 2.0, places=9)
        same_point = [reward for reward, point in list(zip(rewards, asked))[2:] if point == asked[1]] + [rewards[0]]
        self.assertAlmostEqual(rewards[1], sum(same_point) / len(same_point), places=9)   # unfinished: the mean of the others there
        fixed, _, _ = run.score_game(table, answers, asked, rival="random", pull=0.0, illegal_cost=2.0, style="brief")
        against_random = solve.action_values(TOTALS, strategy, solve.uniform(TOTALS))
        self.assertAlmostEqual(fixed[5], against_random[asked[5]][actions[5]] / engine.unit(TOTALS), places=9)
        # A floor on the reasoning: an action with too few words before it counts as no legal action.
        floored, _, bad = run.score_game(table, answers, asked, rival="latest", pull=0.5, illegal_cost=2.0, style="brief", min_reason_words=5)
        self.assertEqual(bad, 55)


@unittest.skipIf(trl is None, "trl is not installed in this environment")
class Training(unittest.TestCase):
    def toy(self):
        from selfplay.orderbook_lab.policy import _toy
        tokenizer, model = _toy(0)
        tokenizer.eos_token = "<|im_end|>"
        model.generation_config.eos_token_id = tokenizer.eos_token_id
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        return tokenizer, model

    def test_self_play_trains_at_a_new_game_each_step_and_measures_at_fixed_and_named_games(self):
        import json
        import tempfile
        from collections import Counter
        from pathlib import Path
        from unittest import mock
        from selfplay.gamekit import run
        common = ["model.max_completion_tokens=12", "train.points_per_step=12", "train.answers=2", "train.learning_rate=0.01",
                  "train.min_reason_words=0", "measure.every=1", "measure.games=2", "measure.table_samples=2", 'measure.named=["kuhn"]',
                  "measure.named_every=2", "measure.named_samples=2", "measure.named_answers=0", "measure.solver_iterations=30", "measure.keep_all=true"]
        toy_settings = {"bf16": False, "use_cpu": True, "gradient_checkpointing": False}
        lines, scored = [], []
        real = run.score_game

        def watched(table, texts, points, **settings):
            scored.append((table.game, list(points), settings["rival"]))
            return real(table, texts, points, **settings)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(run, "score_game", watched):
            out = Path(folder) / "trained"
            tokenizer, model = self.toy()
            trained = run.run(config.load(None, common + ["train.steps=2"]), 1, out, model=model, tokenizer=tokenizer, use_vllm=False,
                              echo=lines.append, extra=toy_settings)
            fixed = family.evaluation(2, cap=12)
            # Each step scored one game, a new one, with two answers at every one of its decision points.
            self.assertEqual([game for game, _, _ in scored], family.training(1, 2, avoid=fixed, cap=12))
            for game, points, rival in scored:
                self.assertEqual(Counter(points), Counter(run.step_points(game, 12) * 2))
                self.assertEqual(set(points), set(engine.infosets(game)))
                self.assertEqual(rival, "latest")
            curve = [json.loads(line) for line in (out / "curve.jsonl").read_text().splitlines()]
            self.assertEqual([row["step"] for row in curve], [0, 1, 2])
            self.assertEqual(["named" in row for row in curve], [True, False, True])   # the named games every second step here
            for row in curve:
                played = row["family"]
                self.assertEqual([game["game"] for game in played["games"]], [family.name(game) for game in fixed])
                self.assertEqual(set(played["by_kind"]), {"bet/high", "claims/total"})
                self.assertGreaterEqual(played["exploitability"], 0.0)
                self.assertAlmostEqual(played["share_of_random"], sum(game["share_of_random"] for game in played["games"]) / 2)
            self.assertEqual(len(curve[0]["named"]["kuhn"]["strategy"]), 12)
            reference = json.loads((out / "reference.json").read_text())
            self.assertEqual(set(reference), {family.name(game) for game in fixed} | {"kuhn"})
            self.assertAlmostEqual(reference["kuhn"]["random_exploitability"], 11 / 24, places=6)
            kept = [json.loads(line) for line in (out / "samples.jsonl").read_text().splitlines()]
            points = sum(len(engine.infosets(game)) for game in fixed)
            self.assertEqual({what: sum(row["what"] == what for row in kept) for what in ("family", "named")}, {"family": 3 * points, "named": 2 * 12})
            self.assertEqual((trained["rival"], trained["steps"]), ("latest", 2))
            self.assertTrue((out / "adapter/adapter_config.json").exists())
            self.assertTrue(any(line.startswith("step 2: at the fixed games") and "never trained at: kuhn" in line for line in lines), lines)
            self.assertEqual(lines[-1], "Run complete.")
            # The control is the same run with a fixed opponent; a saved adapter can be measured without training.
            scored.clear()
            tokenizer, model = self.toy()
            control = run.run(config.load(None, common + ["train.steps=1", 'train.rival="random"']), 1, Path(folder) / "control", model=model,
                              tokenizer=tokenizer, use_vllm=False, echo=lines.append, extra=toy_settings)
            self.assertEqual((control["rival"], [rival for _, _, rival in scored]), ("random", ["random"]))
            tokenizer, model = self.toy()
            start = f"train.init_from={json.dumps(str(out / 'adapter'))}"
            measured = run.run(config.load(None, common + ["train.steps=0", start]), 2, Path(folder) / "measured", model=model,
                               tokenizer=tokenizer, use_vllm=False, echo=lines.append, extra=toy_settings)
            adapter = lambda result: {name: value.detach() for name, value in result["trainer"].model.named_parameters() if "lora_" in name}   # noqa: E731
            before, after = adapter(trained), adapter(measured)
            self.assertTrue(all(bool((before[name] == after[name]).all()) for name in before))
            self.assertEqual(measured["steps"], 0)
            self.assertEqual(set(measured["named_last"]), {"kuhn"})


if __name__ == "__main__":
    unittest.main()
