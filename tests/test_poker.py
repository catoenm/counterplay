"""Small betting games: the rules, and the exact answers about strategies that training and measuring rest on."""
import unittest

from selfplay.poker import game, solve
from selfplay.poker.game import CALL, FOLD, RAISE

KUHN = game.Rules(suits=1, bets=(1,), raises=1)
LEDUC = game.Rules()


class Rules(unittest.TestCase):
    def test_a_hand_of_leduc_is_played_as_the_rules_say(self):
        start = ((),)
        self.assertEqual(game.legal(LEDUC, start), (CALL, RAISE))                    # nothing to fold to
        bet = game.step(LEDUC, start, RAISE)
        self.assertEqual((game.to_act(bet), game.legal(LEDUC, bet)), (1, (FOLD, CALL, RAISE)))
        capped = game.step(LEDUC, bet, RAISE)
        self.assertEqual(game.legal(LEDUC, capped), (FOLD, CALL))                    # two raises a round
        second = game.step(LEDUC, capped, CALL)
        self.assertEqual(second, ((RAISE, RAISE, CALL), ()))                         # the second round opens
        self.assertTrue(game.needs_public_card(LEDUC, second))
        self.assertEqual(game.committed(LEDUC, second), (5, 5))                      # ante 1 and two bets of 2 each
        done = game.step(LEDUC, game.step(LEDUC, second, RAISE), CALL)
        self.assertTrue(game.finished(LEDUC, done))
        self.assertEqual(game.committed(LEDUC, done), (9, 9))                        # a bet of 4 in the second round
        self.assertEqual(game.payoff(LEDUC, done, (0, 2), public=0), 9.0)            # a pair beats a higher card
        self.assertEqual(game.payoff(LEDUC, done, (0, 2), public=1), -9.0)
        self.assertEqual(game.payoff(LEDUC, done, (1, 1), public=0), 0.0)
        folded = game.step(LEDUC, bet, FOLD)
        self.assertTrue(game.finished(LEDUC, folded))
        self.assertEqual(game.payoff(LEDUC, folded, (0, 2), None), 1.0)              # seat 1 folded: seat 0 wins its ante
        with self.assertRaises(ValueError):
            game.step(LEDUC, start, FOLD)

    def test_chance_and_decision_points_are_enumerated_completely(self):
        self.assertAlmostEqual(sum(chance for _, _, chance in game.deals(LEDUC)), 1.0)
        self.assertAlmostEqual(sum(chance for cards, _, chance in game.deals(LEDUC) if cards == (2, 2)), 1 / 15)   # both kings
        self.assertEqual((len(game.infosets(KUHN)), len(game.infosets(LEDUC))), (12, 288))
        self.assertEqual({public for _, public, _ in game.deals(KUHN)}, {None})
        for rules in (game.Rules(ranks=4), game.Rules(raises=3), game.Rules(bets=(1, 2))):
            self.assertAlmostEqual(sum(chance for _, _, chance in game.deals(rules)), 1.0)
        for bad in (dict(ranks=1), dict(bets=()), dict(bets=(1, 2, 3)), dict(suits=1, ranks=2), dict(raises=0)):
            with self.assertRaises(ValueError):
                game.Rules(**bad)


class Exact(unittest.TestCase):
    def test_random_play_is_as_exploitable_as_the_published_figures_say(self):
        # OpenSpiel's NashConv for the uniform random strategy is 11/12 in Kuhn poker and 4.747222 in Leduc;
        # exploitability here is half of that (the average over the two seats).
        self.assertAlmostEqual(2 * solve.exploitability(KUHN, solve.uniform(KUHN)), 11 / 12, places=9)
        self.assertAlmostEqual(2 * solve.exploitability(LEDUC, solve.uniform(LEDUC)), 4.747222222, places=6)

    def test_the_solver_finds_kuhn_pokers_known_value(self):
        solved = solve.solve(KUHN, 1500)
        self.assertAlmostEqual(solve.value(KUHN, solved, solved), -1 / 18, places=3)   # the first player loses 1/18 a hand
        self.assertLess(solve.exploitability(KUHN, solved), 0.002)
        self.assertLess(solve.exploitability(LEDUC, solve.solve(LEDUC, 60)), 0.1)

    def test_action_values_agree_with_the_value_of_the_game(self):
        mine, rival = solve.solve(LEDUC, 5), solve.uniform(LEDUC)
        worth = solve.action_values(LEDUC, mine, rival)
        # Averaged over the first player's cards, the value of its first decision is the value of the game to it.
        opening = [i for i in worth if i[0] == 0 and i[3] == ((),)]
        self.assertAlmostEqual(sum(sum(mine[i][a] * worth[i][a] for a in worth[i]) for i in opening) / LEDUC.ranks,
                               solve.value(LEDUC, mine, rival), places=9)
        # Playing the best action everywhere against a fixed rival cannot do worse than the strategy it started from.
        greedy = {i: {a: float(a == max(worth[i], key=worth[i].get)) if i in worth else p for a, p in mine[i].items()} for i in mine}
        self.assertGreaterEqual(solve.value(LEDUC, greedy, rival), solve.value(LEDUC, mine, rival))
        self.assertGreaterEqual(-solve.value(LEDUC, rival, greedy), -solve.value(LEDUC, rival, mine))
        # And nothing does better against the rival than the best response to it.
        self.assertLessEqual(solve.value(LEDUC, greedy, rival), solve.best_response_value(LEDUC, rival, 0) + 1e-9)

    def test_a_strategy_that_always_folds_to_a_bet_loses_exactly_its_antes_to_a_bettor(self):
        timid = {i: {a: float(a == (FOLD if FOLD in p else CALL)) for a in p} for i, p in solve.uniform(KUHN).items()}
        bettor = {i: {a: float(a == (RAISE if RAISE in p else CALL)) for a in p} for i, p in solve.uniform(KUHN).items()}
        self.assertEqual(solve.value(KUHN, bettor, timid), 1.0)                       # every hand: a bet, a fold, one ante won
        self.assertGreaterEqual(solve.best_response_value(KUHN, timid, 0), 1.0)


class Text(unittest.TestCase):
    def test_a_decision_point_reads_as_a_prompt_and_one_word_reads_as_an_action(self):
        from selfplay.poker import text
        point = next(i for i in game.infosets(LEDUC) if i[3] == ((RAISE, RAISE, CALL), (CALL, RAISE)) and i[1] == 2 and i[2] == 0)
        prompt = text.render(LEDUC, point)
        for part in ("Your card: A.", "you bet, then the other player raised, then you called", "Public card: Q.",
                     "you checked, then the other player bet", "The pot holds 14 chips, 5 of them yours. It costs you 4 to call.",
                     "Answer with one word: FOLD, CALL or RAISE."):
            self.assertIn(part, prompt)
        opening = text.render(KUHN, next(i for i in game.infosets(KUHN) if i[3] == ((),) and i[1] == 0))
        self.assertIn("There is no bet to you.", opening)
        self.assertIn("Answer with one word: CALL or RAISE.", opening)
        self.assertEqual([text.parse(t) for t in ("FOLD", " call", "Raise.", "CHECK", "bet", "", "pass")],
                         [FOLD, CALL, RAISE, CALL, RAISE, None, None])
        self.assertEqual(len({text.render(LEDUC, i) for i in game.infosets(LEDUC)}), 288)    # no two points read alike


class Settings(unittest.TestCase):
    def test_shipped_configs_load_and_bad_settings_are_refused(self):
        from selfplay.poker import config
        root = __import__("pathlib").Path(__file__).resolve().parents[1]
        for path in sorted((root / "configs/poker").glob("*.toml")):
            config.load(path)
        cfg = config.load(None, ["train.steps=5"])
        self.assertEqual((cfg.model.thinking, cfg.model.max_completion_tokens, cfg.train.game), (False, 6, "leduc"))
        config.load(None, ["train.reasoning=true", 'train.style="brief"', "train.min_reason_words=20"])   # brief reasoning uses the ordinary mode
        config.load(None, ["train.reasoning=true", "model.thinking=true"])
        for bad in ('train.game="chess"', 'measure.held_out=["leduc"]', 'train.rival="me"', "model.thinking=true", "nope.x=1",
                    "train.answers=1", "train.pull=-1", "train.reasoning=true", 'train.style="aloud"', "train.min_reason_words=20"):
            with self.assertRaises(ValueError, msg=bad):
                config.load(None, [bad])


class Battery(unittest.TestCase):
    def test_questions_are_reproducible_exact_and_graded_from_the_final_answer_line(self):
        from fractions import Fraction
        from selfplay.battery import questions as q
        first = q.generate(1, 30)
        self.assertEqual(first, q.generate(1, 30))
        self.assertNotEqual(first, q.generate(2, 30))
        self.assertEqual({x.family for x in first}, set(q.FAMILIES))
        self.assertEqual(len({x.prompt for x in first}), 30 * len(q.FAMILIES))
        self.assertFalse(any(word in x.prompt.lower() for x in first for word in ("card", "poker", "pot ", "fold", "bluff")))
        for x in first:                                              # every question is right when answered with its own answer
            self.assertTrue(q.grade(x, f"Working...\nAnswer: {x.answer}"), x)
            self.assertFalse(q.grade(x, "Answer: 987654"), x)
            self.assertFalse(q.grade(x, f"I think {x.answer}"), x)    # no final answer line
        number = q.Question("dice", "", "3/8", "number")
        for reply, right in (("Answer: 0.375", True), ("Answer: 37.5%", True), ("Answer: 3 / 8", True), ("Answer: 0.38", True),
                             ("Answer: 0.4", False), ("first Answer: 0.4\nthen Answer: 3/8", True)):
            self.assertEqual(q.grade(number, reply), right, reply)
        self.assertTrue(q.grade(q.Question("expected_value", "", "-3/2", "number"), "Answer: −$1.50"))
        self.assertEqual(q.as_number("1,234 dollars"), Fraction(1234))
        with self.assertRaises(ValueError):
            q.generate(1, 5000)

    def test_asking_reports_accuracy_by_group_and_compares_two_askings_question_by_question(self):
        from selfplay.battery import questions as q, score
        asked = q.generate(3, 10)
        by_prompt = {x.prompt: x for x in asked}

        def model(prompts, **settings):                               # right on everything but probability; reasons first
            self.assertEqual(settings["thinking"], True)
            return [{"text": f"let me see</think>\nAnswer: {by_prompt[p].answer if by_prompt[p].group != 'probability' else '0'}",
                     "tokens": 9, "finished": True} for p in prompts]

        result = score.ask(asked, model, thinking=True, max_tokens=64)
        self.assertEqual(result["by_group"], {"control": 1.0, "decisions": 1.0, "probability": 0.0})
        self.assertEqual((result["finished"], result["answered"], result["mean_tokens"]), (1.0, 1.0, 9.0))
        self.assertEqual(len(result["right"]), 90)
        unfinished = score.ask(asked, lambda prompts, **_: [{"text": "still thinking, Answer: 1", "tokens": 64, "finished": False}] * len(prompts),
                               thinking=True, max_tokens=64)
        self.assertEqual((unfinished["accuracy"], unfinished["answered"]), (0.0, 0.0))   # an answer inside unfinished reasoning does not count
        groups = score.group_indexes(asked)
        gained = score.change(result["right"], "1" * 90, groups["probability"])
        self.assertEqual((gained["questions"], gained["change_points"], gained["newly_right"], gained["newly_wrong"]), (30, 100.0, 30, 0))
        self.assertEqual(score.change(result["right"], result["right"])["change_points"], 0.0)


class Reasoned(unittest.TestCase):
    """Self-play with reasoning: reading a strategy from sampled answers and scoring answers, without a model."""

    def test_a_strategy_is_read_from_sampled_answers(self):
        from selfplay.poker import reason, text
        def sample(prompts, **settings):                              # always bets or raises when it can, and one answer in four runs out
            self.assertIsNone(settings["seed"])                       # the same prompt must be free to give different answers
            replies = []
            for index, prompt in enumerate(prompts):
                options = prompt.rsplit("Answer with one word: ", 1)[1]
                word = "RAISE" if "RAISE" in options else "CALL"
                replies.append({"text": "thinking" if index % 4 == 3 else f"it is worth it</think>\n\n{word}", "tokens": 20,
                                "finished": index % 4 != 3})
            return replies
        strategy, stats = reason.read_strategy(KUHN, sample, samples=8, max_tokens=64)
        self.assertEqual(set(strategy), set(game.infosets(KUHN)))
        self.assertEqual((stats["finished"], stats["legal"]), (0.75, 0.75))
        opening = next(i for i in strategy if i[3] == ((),))
        self.assertAlmostEqual(strategy[opening][RAISE], 6.5 / 7)     # six answers named it, plus half an answer for each of two actions
        facing = next(i for i in strategy if i[3] == ((RAISE,),))
        self.assertAlmostEqual(strategy[facing][CALL], 6.5 / 7)
        self.assertIn("Answer with one word", text.render(KUHN, opening))

    def test_the_brief_style_asks_for_reasoning_in_the_reply_and_reads_the_final_action_line(self):
        from selfplay.poker import reason, text
        opening = next(i for i in game.infosets(KUHN) if i[3] == ((),) and i[1] == 2)
        prompt = text.render(KUHN, opening, "brief")
        self.assertIn('Then finish with a line of the form "Action: X", where X is CALL or RAISE.', prompt)
        self.assertNotIn("Answer with one word", prompt)
        self.assertEqual(text.action_of("I hold the best card, so betting wins more.\nAction: RAISE", "brief"), (RAISE, True))
        self.assertEqual(text.action_of("Action: CALL at first, but on reflection...\nAction: raise.", "brief"), (RAISE, True))
        self.assertEqual(text.action_of("I would bet here", "brief"), (None, False))          # never got to an answer line
        self.assertEqual(text.action_of("Action: wait", "brief"), (None, True))               # answered, with no action
        self.assertEqual(text.action_of("weighing it</think>\n\nCALL", "think"), (CALL, True))
        self.assertEqual(text.action_of("Action: CALL", "think"), (None, False))              # the reasoning channel never closed
        self.assertEqual(text.reasoning_words("I hold the best card, so betting wins more.\nAction: RAISE"), 9)
        self.assertEqual(text.reasoning_words("Action: CALL"), 0)

        def sample(prompts, **settings):
            self.assertEqual(settings["thinking"], False)                                     # the model's ordinary mode
            self.assertTrue(all("Action: X" in prompt for prompt in prompts))
            return [{"text": "Betting is safe here.\nAction: RAISE" if "RAISE" in prompt.rsplit("where X is", 1)[1] else "Nothing to gain.\nAction: FOLD",
                     "tokens": 14, "finished": True} for prompt in prompts]
        strategy, stats = reason.read_strategy(KUHN, sample, samples=4, max_tokens=64, style="brief", keep=2)
        self.assertEqual((stats["finished"], stats["legal"], len(stats["samples"])), (1.0, 1.0, 2))
        self.assertAlmostEqual(strategy[opening][RAISE], 4.5 / 5)
        facing = next(i for i in strategy if i[3] == ((RAISE,),))
        self.assertAlmostEqual(strategy[facing][FOLD], 4.5 / 5)

    def test_answers_are_scored_by_the_exact_value_of_the_action_they_name(self):
        from selfplay.poker import reason
        mine = solve.uniform(KUHN)
        worth = solve.action_values(KUHN, mine, mine)
        point = next(i for i in game.infosets(KUHN) if i[3] == ((RAISE,),) and i[1] == 2)      # the best card, facing a bet
        texts = ["I hold the best card</think>CALL", "too risky</think>\nFOLD", "hmm</think>RAISE", "still weighing it up", "I pass</think>dunno"]
        rewards, unfinished, illegal = reason.score_answers(KUHN, texts, [point] * 5, worth, mine, pull=0.0, illegal_cost=2.0)
        self.assertEqual((unfinished, illegal), (1, 2))               # raising is not allowed after a bet in this game, and "dunno" is no action
        self.assertEqual(rewards[0], worth[point][CALL])
        self.assertEqual(rewards[1], worth[point][FOLD])
        self.assertGreater(rewards[0], rewards[1])                    # calling with the best card beats folding it
        self.assertEqual(rewards[2], min(worth[point].values()) - 2.0)
        self.assertEqual(rewards[2], rewards[4])
        self.assertAlmostEqual(rewards[3], sum(rewards[i] for i in (0, 1, 2, 4)) / 4)   # the unfinished one sits at the others' mean
        # With a floor on reasoning, an action given with almost none is scored like no legal action at all.
        brief = ["Action: CALL", "I hold the best card here, so matching the bet wins the pot at showdown every time.\nAction: CALL"]
        free, _, none_illegal = reason.score_answers(KUHN, brief, [point] * 2, worth, mine, pull=0.0, illegal_cost=2.0, style="brief")
        floor, _, one_illegal = reason.score_answers(KUHN, brief, [point] * 2, worth, mine, pull=0.0, illegal_cost=2.0, style="brief",
                                                     min_reason_words=10)
        self.assertEqual((free[0], free[1], none_illegal), (worth[point][CALL], worth[point][CALL], 0))
        self.assertEqual((floor[0], floor[1], one_illegal), (min(worth[point].values()) - 2.0, worth[point][CALL], 1))
        pulled, _, _ = reason.score_answers(KUHN, texts[:2], [point] * 2, worth, {**mine, point: {FOLD: 0.9, CALL: 0.1}}, pull=1.0, illegal_cost=2.0)
        self.assertGreater(pulled[0] - rewards[0], pulled[1] - rewards[1])               # the rarer choice gets the larger bonus


class Stakes(unittest.TestCase):
    """The family of tables whose cards and stakes change: still exact, and nothing to memorise."""

    def test_a_table_is_kuhn_poker_with_other_numbers_and_tables_are_drawn_reproducibly(self):
        import random
        from selfplay.poker import stakes
        plain = stakes.Table((7, 30, 81), ante=1, bet=1)
        self.assertEqual(plain.rules, KUHN)
        self.assertEqual((plain.unit, stakes.Table((7, 30, 81), 4, 6).unit), (1.0, 5.0))
        for bad in (((30, 7, 81), 1, 1), ((7, 7, 81), 1, 1), ((7, 30), 1, 1), ((7, 30, 81), 0, 1), ((7, 30, 81), 1, 0)):
            with self.assertRaises(ValueError, msg=bad):
                stakes.Table(*bad)
        # The same strategy is as exploitable, in antes, whatever the size of the chips.
        small, large = stakes.Table((2, 3, 4, 5, 6), 1, 2), stakes.Table((10, 20, 30, 40, 50), 3, 6)
        self.assertAlmostEqual(solve.exploitability(small.rules, solve.uniform(small.rules)) / small.ante,
                               solve.exploitability(large.rules, solve.uniform(large.rules)) / large.ante)
        fixed = stakes.evaluation(5, 6)
        self.assertEqual(fixed, stakes.evaluation(5, 6))                       # the same for every run
        self.assertEqual(fixed[:4], stakes.evaluation(5, 4))
        self.assertEqual([table.bet / table.ante for table in fixed], [0.5, 1, 2, 3, 0.25, 1.5])
        self.assertTrue(all(len(table.labels) == 5 for table in fixed))
        drawn = stakes.training_tables(1, 300, 5, avoid=fixed)
        self.assertEqual(drawn, stakes.training_tables(1, 300, 5, avoid=fixed))
        self.assertNotEqual(drawn[:20], stakes.training_tables(2, 20, 5))
        self.assertFalse(set(drawn) & set(fixed))
        self.assertGreater(len(set(drawn)), 295)                               # a new table at practically every step
        self.assertTrue(all(1 <= table.ante <= 10 and 1 <= table.bet <= 3 * table.ante and len(table.labels) == 5 for table in drawn))
        self.assertGreater(len({(table.ante, table.bet) for table in drawn}), 100)
        self.assertEqual(stakes.draw(random.Random(5), 7), stakes.draw(random.Random(5), 7))

    def test_a_decision_point_at_a_table_reads_as_a_prompt_with_that_tables_numbers(self):
        from selfplay.poker import stakes, text
        table = stakes.Table((12, 31, 47, 68, 90), ante=4, bet=6)
        points = game.infosets(table.rules)
        self.assertEqual(len(points), 20)
        opening = next(i for i in points if i[3] == ((),) and i[1] == 2)
        prompt = stakes.render(table, opening, "steps")
        for part in ("The deck has 5 cards, numbered 12, 31, 47, 68 and 90, one of each.", "Each player puts 4 chips in the pot",
                     "A bet is 6 chips", "Your card: 47. You act first.", "So far: no one has acted.",
                     "The pot holds 8 chips, 4 of them yours. There is no bet to you.",
                     'Work through it step by step before you decide. Then finish with a line of the form "Action: X", where X is CALL or RAISE.'):
            self.assertIn(part, prompt)
        facing = next(i for i in points if i[3] == ((CALL, RAISE),) and i[1] == 0)
        prompt = stakes.render(table, facing, "brief")
        for part in ("Your card: 12. You act first.", "So far: you checked, then the other player bet.",
                     "The pot holds 14 chips, 4 of them yours. It costs you 6 to call.", "where X is FOLD or CALL."):
            self.assertIn(part, prompt)
        self.assertIn("puts 1 chip in", stakes.render(stakes.Table((2, 5, 9), 1, 1), game.infosets(KUHN)[0]))
        self.assertEqual(stakes.point_name(table, facing), "first, card 12 (1 of 5), after cr")
        # The closing line of the brief style is the one the Kuhn runs used, word for word.
        self.assertEqual(text.render(KUHN, game.infosets(KUHN)[0], "brief").splitlines()[-1], text.closing((CALL, RAISE), "brief"))

    def test_a_steps_answers_give_the_strategy_at_its_table_and_are_scored_against_it(self):
        from selfplay.poker import reason, stakes
        table = stakes.Table((12, 31, 47, 68, 90), ante=4, bet=6)
        rules = table.rules
        points = list(game.infosets(rules))

        def answer(point, k):                                                 # bets and calls with the top two cards, else gives up
            strong = point[1] >= 3
            if FOLD in game.legal(rules, point[3]):
                word = "CALL" if strong else "FOLD"
            else:
                word = "RAISE" if strong else "CALL"
            if point[1] == 2 and k == 0:                                      # the middle card once does the other thing
                word = {"FOLD": "CALL", "CALL": "RAISE"}[word]
            return f"Counting what my card beats and what it costs to stay in, this is the better choice.\nAction: {word}"
        infosets = [point for point in points for _ in range(4)]
        texts = [answer(point, k) for point in points for k in range(4)]
        strategy = stakes.strategy_from_answers(rules, [reason.action_of(text, "steps")[0] for text in texts], infosets)
        top = next(i for i in points if i[3] == ((),) and i[1] == 4)
        middle = next(i for i in points if i[3] == ((RAISE,),) and i[1] == 2)
        self.assertAlmostEqual(strategy[top][RAISE], 4.5 / 5)
        self.assertAlmostEqual(strategy[middle][FOLD], 3.5 / 5)
        self.assertEqual(stakes.strategy_from_answers(rules, [None, "sing"], [top, top])[top], {CALL: 0.5, RAISE: 0.5})
        ranks = stakes.by_rank(rules, strategy)
        self.assertEqual(ranks["folds_to_a_bet"], sorted(ranks["folds_to_a_bet"], reverse=True))   # low cards fold more
        self.assertEqual(ranks["bets"], sorted(ranks["bets"]))                                     # high cards bet more
        flat = stakes.by_rank(rules, solve.uniform(rules))
        self.assertEqual(flat, {"bets": [0.5] * 5, "folds_to_a_bet": [0.5] * 5})

        settings = dict(pull=0.0, illegal_cost=2.0, style="steps")
        rewards, unfinished, illegal = reason.score_table(table, texts, infosets, rival="latest", **settings)
        self.assertEqual((len(rewards), unfinished, illegal), (80, 0, 0))
        worth = solve.action_values(rules, strategy, strategy)
        where = infosets.index(middle)
        self.assertAlmostEqual(rewards[where], worth[middle][CALL] / table.unit)        # in units of half the most one can lose
        self.assertAlmostEqual(rewards[where + 1], worth[middle][FOLD] / table.unit)
        # Against random play the same answers are worth something else: calling with the middle card now pays.
        fixed, _, _ = reason.score_table(table, texts, infosets, rival="random", **settings)
        against_random = solve.action_values(rules, strategy, solve.uniform(rules))
        self.assertAlmostEqual(fixed[where], against_random[middle][CALL] / table.unit)
        self.assertGreater(fixed[where] - fixed[where + 1], rewards[where] - rewards[where + 1])
        # The pull pays the rarer choice more, and a floor on reasoning turns a bare action into no answer.
        pulled, _, _ = reason.score_table(table, texts, infosets, rival="latest", **{**settings, "pull": 0.5})
        self.assertGreater(pulled[where] - rewards[where], pulled[where + 1] - rewards[where + 1])
        bare, _, bad = reason.score_table(table, ["Action: CALL"] + texts[1:], infosets, rival="latest", **settings, min_reason_words=10)
        self.assertEqual(bad, 1)
        self.assertLess(bare[0], min(bare[1:4]))

    def test_stakes_settings_are_checked(self):
        from selfplay.poker import config
        base = ['train.game="stakes"', "train.reasoning=true", 'train.style="steps"', "train.cards=5", "train.points_per_step=20",
                "measure.held_out=[]"]
        cfg = config.load(None, base + ["measure.other_cards=[3,7]", "battery.version=2", "train.min_reason_words=30"])
        self.assertEqual((cfg.train.cards, cfg.measure.tables, cfg.measure.other_cards, cfg.model.thinking), (5, 4, [3, 7], False))
        for bad in ("train.points_per_step=12", "train.reasoning=false", 'measure.held_out=["kuhn"]', 'train.rival="average"',
                    "train.cards=2", "measure.other_cards=[5]", "measure.other_cards=[12]", "measure.tables=0", "battery.version=3"):
            with self.assertRaises(ValueError, msg=bad):
                config.load(None, base + [bad])

    def test_a_table_told_as_another_story_keeps_its_numbers_and_drops_the_card_game_words(self):
        import re
        from selfplay.poker import reason, stakes
        from selfplay.poker.text import action_of
        table = stakes.Table((12, 31, 47, 68, 90), ante=4, bet=6)
        points = game.infosets(table.rules)
        for point in points:
            plain, told = stakes.render(table, point, "brief"), stakes.render(table, point, "brief", story=True)
            self.assertIsNone(re.search(r"\b(cards?|deck|bets?|betting|pot|chips?|fold|call|raise|check(ed|s)?|ante|poker)\b", told, re.IGNORECASE), told)
            self.assertEqual(re.findall(r"\d+", plain), re.findall(r"\d+", told))          # the same numbers, in the same order
            words = told.rsplit("where X is ", 1)[1]
            self.assertEqual([word for word in ("YIELD", "MATCH", "PUSH") if word in words],
                             [stakes.STORY_WORDS[action] for action in game.legal(table.rules, point[3])])
        self.assertIn("you waited, then the other trader pushed", stakes.render(table, (0, 2, None, ((CALL, RAISE),)), "brief", story=True))
        self.assertEqual([action_of(f"So.\nAction: {word}", "brief", stakes.STORY_LETTERS)[0] for word in ("YIELD", "MATCH.", "push", "FOLD", "CALL")],
                         [FOLD, CALL, RAISE, None, None])                               # the card game's words are not answers here
        self.assertEqual(action_of("So.\nAction: PUSH", "brief")[0], None)              # and the story's are not answers at the tables

        def timid(prompts, **_):                                                        # yields to every push, never pushes
            return [{"text": "Thinking.\nAction: " + ("YIELD" if "to match" in prompt else "MATCH"), "tokens": 5, "finished": True}
                    for prompt in prompts]
        strategy, stats = reason.read_strategy(table.rules, timid, samples=4, max_tokens=8, style="brief",
                                               show=lambda point: stakes.render(table, point, "brief", story=True), letters=stakes.STORY_LETTERS)
        self.assertEqual(stats["legal"], 1.0)
        self.assertTrue(all(probabilities.get(FOLD, probabilities[CALL]) == 0.9 for probabilities in strategy.values()))
        unread, stats = reason.read_strategy(table.rules, timid, samples=4, max_tokens=8, style="brief",
                                             show=lambda point: stakes.render(table, point, "brief", story=True))
        self.assertEqual(stats["legal"], 0.0)                                            # read as the card game, nothing is legal


try:
    import trl
except ImportError:                                    # only the trainer's own environment has it
    trl = None


@unittest.skipIf(trl is None, "trl is not installed in this environment")
class Training(unittest.TestCase):
    def toy(self):
        from selfplay.orderbook_lab.policy import _toy
        tokenizer, model = _toy(0)
        tokenizer.eos_token = "<|im_end|>"
        model.generation_config.eos_token_id = tokenizer.eos_token_id
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        return tokenizer, model

    def test_a_models_strategy_is_read_from_its_answer_probabilities(self):
        from selfplay.poker import table
        tokenizer, model = self.toy()
        ids = table.action_token_ids(tokenizer)
        self.assertTrue(all(ids[action] for action in (FOLD, CALL, RAISE)))
        self.assertFalse(set(ids[FOLD]) & set(ids[CALL]) or set(ids[CALL]) & set(ids[RAISE]))
        strategy, stats = table.policy_table(model, tokenizer, LEDUC, ids=ids)
        self.assertEqual(set(strategy), set(game.infosets(LEDUC)))
        for point, probabilities in strategy.items():
            self.assertEqual(tuple(probabilities), game.legal(LEDUC, point[3]))               # only what is legal there
            self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=6)
        self.assertTrue(0 < stats["lowest_legal_share"] <= stats["legal_share"] < 1)
        again, _ = table.policy_table(model, tokenizer, LEDUC, ids=ids, batch=7)                # batching does not change it
        for point in strategy:
            for action in strategy[point]:
                self.assertAlmostEqual(strategy[point][action], again[point][action], places=5)

    def test_self_play_trains_and_measures_with_a_toy_model(self):
        import json
        import tempfile
        from pathlib import Path
        from selfplay.poker import config, train
        tokenizer, model = self.toy()
        cfg = config.load(None, ['train.game="kuhn"', "train.steps=4", "train.answers=4", "train.points_per_step=6",
                                 "train.learning_rate=0.01", 'measure.held_out=["leduc-1-raise"]', "measure.every=2",
                                 "measure.solver_iterations=30"])
        lines = []
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            summary = train.run(cfg, 1, out, model=model, tokenizer=tokenizer, use_vllm=False, echo=lines.append,
                                extra={"bf16": False, "use_cpu": True, "gradient_checkpointing": False})
            curve = [json.loads(line) for line in (out / "curve.jsonl").read_text().splitlines()]
            self.assertEqual([row["step"] for row in curve], [0, 2, 4])
            for row in curve:
                for name in ("kuhn", "leduc-1-raise"):
                    self.assertGreaterEqual(row[name]["exploitability"], -1e-9)
                    self.assertLessEqual(row[name]["against_solver"], 0.05)                  # nothing beats the solver's strategy by much
            # The adapters moved the strategy: later measurements differ from the first.
            self.assertNotEqual(curve[0]["kuhn"]["exploitability"], curve[-1]["kuhn"]["exploitability"])
            reference = json.loads((out / "reference.json").read_text())
            self.assertAlmostEqual(reference["kuhn"]["random_exploitability"], 11 / 24, places=6)
            self.assertEqual(summary["steps"], 4)
            self.assertTrue((out / "adapter/adapter_config.json").exists())
            self.assertTrue(any(line.startswith("step 4: exploitable for") for line in lines), lines)
            self.assertEqual(lines[-1], "Run complete.")
            self.assertEqual(train.run(cfg, 1, out, echo=lambda _: None)["steps"], 4)          # a finished run is not redone

    def test_reasoning_self_play_measures_the_game_and_the_battery_at_every_checkpoint(self):
        import json
        import tempfile
        from pathlib import Path
        from selfplay.battery.questions import Question
        from selfplay.poker import config, reason
        tokenizer, model = self.toy()
        cfg = config.load(None, ["model.thinking=true", "model.max_completion_tokens=12", "train.reasoning=true", 'train.game="kuhn"',
                                 "train.steps=2", "train.answers=4", "train.points_per_step=3", "train.table_samples=2",
                                 "train.learning_rate=0.01", "train.save_every=1", "measure.every=1", "measure.table_samples=3",
                                 "measure.held_out=[]", "measure.solver_iterations=30", "battery.per_family=2", "battery.standard=2",
                                 "battery.max_tokens=16"])
        extra_questions = [Question("gsm8k", "A farm has 3 hens and 4 cows. How many animals?", "7", "number")] * 2
        lines = []
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            summary = reason.run(cfg, 1, out, model=model, tokenizer=tokenizer, use_vllm=False, standard=extra_questions,
                                 echo=lines.append, extra={"bf16": False, "use_cpu": True, "gradient_checkpointing": False})
            curve = [json.loads(line) for line in (out / "curve.jsonl").read_text().splitlines()]
            self.assertEqual([row["step"] for row in curve], [0, 1, 2])
            for row in curve:
                self.assertGreaterEqual(row["game"]["exploitability"], 0.0)
                self.assertEqual(len(row["battery"]["right"]), 20)       # nine families of two, and two benchmark problems
                self.assertEqual(set(row["battery"]["by_group"]), {"control", "decisions", "probability", "standard"})
                self.assertIn("mean_tokens", row["game"])
                self.assertEqual(len(row["game"]["strategy"]), 12)       # the strategy as read is kept, by decision point
                self.assertIn("first, card 0, after -", row["game"]["strategy"])
                self.assertAlmostEqual(sum(row["game"]["strategy"]["second, card 2, after r"].values()), 1.0)
                self.assertIn("against_random", row["game"])
                self.assertNotIn("replies", row["battery"])
            self.assertEqual(len(json.loads((out / "questions.json").read_text())), 20)
            # Every battery reply is kept before training and at the end, and at no checkpoint between.
            self.assertEqual(sorted(path.name for path in out.glob("battery-replies-*.jsonl")),
                             ["battery-replies-0000.jsonl", "battery-replies-0002.jsonl"])
            replies = [json.loads(line) for line in (out / "battery-replies-0002.jsonl").read_text().splitlines()]
            self.assertEqual([reply["index"] for reply in replies], list(range(20)))
            self.assertEqual("".join("1" if reply["right"] else "0" for reply in replies), curve[-1]["battery"]["right"])
            self.assertEqual(summary["steps"], 2)
            self.assertEqual(set(summary["battery_change"]), {"control", "decisions", "probability", "standard", "all"})
            self.assertTrue((out / "adapter/adapter_config.json").exists())
            self.assertTrue((out / "adapter-0001/adapter_config.json").exists())
            self.assertTrue(any(line.startswith("Battery: 20 questions") for line in lines), lines)
            self.assertTrue(any(line.startswith("step 2: exploitable for") and "battery" in line for line in lines), lines)
            self.assertEqual(lines[-1], "Run complete.")
            kept = [json.loads(line) for line in (out / "samples.jsonl").read_text().splitlines()]
            self.assertEqual({row["what"] for row in kept}, {"game", "battery"})              # whole replies are kept to read
            self.assertTrue(all("text" in row and "prompt" in row for row in kept))
        # A fixed opponent is a setting, not different code: the same run against random play, here in the brief style.
        tokenizer, model = self.toy()
        control = config.load(None, ["model.max_completion_tokens=12", "train.reasoning=true", 'train.style="brief"', 'train.game="kuhn"',
                                     "train.steps=1", "train.answers=4", "train.points_per_step=3", "train.table_samples=2",
                                     'train.rival="random"', "measure.every=1", "measure.table_samples=2", "measure.held_out=[]",
                                     "measure.solver_iterations=30"])
        with tempfile.TemporaryDirectory() as folder:
            summary = reason.run(control, 1, Path(folder), model=model, tokenizer=tokenizer, use_vllm=False, echo=lines.append,
                                 extra={"bf16": False, "use_cpu": True, "gradient_checkpointing": False})
            self.assertEqual((summary["rival"], summary["steps"]), ("random", 1))
            self.assertNotIn("battery_change", summary)

    def test_stakes_self_play_trains_at_a_new_table_each_step_and_measures_at_fixed_tables(self):
        import json
        import tempfile
        from collections import Counter
        from pathlib import Path
        from unittest import mock
        from selfplay.poker import config, reason, stakes
        tokenizer, model = self.toy()
        cfg = config.load(None, ["model.max_completion_tokens=12", "train.reasoning=true", 'train.style="steps"', 'train.game="stakes"',
                                 "train.cards=3", "train.points_per_step=12", "train.steps=2", "train.answers=2",
                                 "train.learning_rate=0.01", "measure.every=1", "measure.table_samples=2", "measure.tables=2",
                                 "measure.other_cards=[4]", "measure.keep_all=true", "measure.held_out=[]",
                                 "measure.solver_iterations=30", "battery.per_family=1", "battery.version=2", "battery.max_tokens=16",
                                 "battery.every=2"])
        lines, scored = [], []
        real = reason.score_table

        def watched(board, texts, infosets, **settings):
            scored.append((board, list(infosets), settings["rival"]))
            return real(board, texts, infosets, **settings)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(reason, "score_table", watched):
            out = Path(folder)
            summary = reason.run(cfg, 1, out, model=model, tokenizer=tokenizer, use_vllm=False, echo=lines.append,
                                 extra={"bf16": False, "use_cpu": True, "gradient_checkpointing": False})
            fixed = stakes.evaluation(3, 2) + stakes.evaluation(4, 1)
            # Each step scored one table, a new one, with two answers at every one of its decision points.
            self.assertEqual([board for board, _, _ in scored], stakes.training_tables(1, 2, 3, avoid=fixed))
            for board, infosets, rival in scored:
                self.assertEqual(Counter(infosets), Counter({point: 2 for point in game.infosets(board.rules)}))
                self.assertEqual(rival, "latest")
            curve = [json.loads(line) for line in (out / "curve.jsonl").read_text().splitlines()]
            self.assertEqual([row["step"] for row in curve], [0, 1, 2])
            for row in curve:
                played = row["game"]
                self.assertGreaterEqual(played["exploitability"], 0.0)
                self.assertEqual([table["table"] for table in played["tables"]], [table.name for table in fixed])
                self.assertEqual([len(table["strategy"]) for table in played["tables"]], [12, 12, 16])
                self.assertEqual((len(played["by_rank"]["bets"]), len(played["by_rank"]["folds_to_a_bet"])), (3, 3))
                self.assertEqual(set(played["other_cards"]), {"4"})
                self.assertAlmostEqual(played["exploitability"], sum(table["exploitability"] for table in played["tables"][:2]) / 2)
            reference = json.loads((out / "reference.json").read_text())
            self.assertEqual(set(reference), {"stakes", "4 cards"})
            self.assertEqual(reference["stakes"]["tables"], 2)
            # With measure.keep_all, every checkpoint keeps a game reply for each decision point and every battery reply.
            kept = [json.loads(line) for line in (out / "samples.jsonl").read_text().splitlines()]
            self.assertEqual(sum(row["what"] == "game" for row in kept), 3 * (12 + 12 + 16))
            # The battery is asked every second step here (battery.every), the game at every measurement.
            self.assertEqual(["battery" in row for row in curve], [True, False, True])
            self.assertEqual(sorted(path.name for path in out.glob("battery-replies-*.jsonl")),
                             ["battery-replies-0000.jsonl", "battery-replies-0002.jsonl"])
            asked = json.loads((out / "questions.json").read_text())          # version 2 of the battery: eleven families, by template
            self.assertEqual((len(asked), len({question["template"] for question in asked})), (11, 11))
            self.assertTrue(all("/" in question["template"] for question in asked))
            self.assertEqual(summary["battery_change"]["all"]["clusters"], 11)
            self.assertEqual((summary["game"], summary["steps"]), ("stakes", 2))
            self.assertTrue(any(line.startswith("step 2: exploitable for") and "antes a hand" in line and "4 cards" in line for line in lines), lines)
            self.assertEqual(lines[-1], "Run complete.")
        # The fixed opponent is the same run with another setting.
        tokenizer, model = self.toy()
        control = config.load(None, ["model.max_completion_tokens=12", "train.reasoning=true", 'train.style="brief"', 'train.game="stakes"',
                                     "train.cards=3", "train.points_per_step=12", "train.steps=1", "train.answers=2", 'train.rival="random"',
                                     "measure.every=1", "measure.table_samples=2", "measure.tables=1", "measure.held_out=[]",
                                     "measure.solver_iterations=30"])
        scored.clear()
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(reason, "score_table", watched):
            summary = reason.run(control, 1, Path(folder), model=model, tokenizer=tokenizer, use_vllm=False, echo=lines.append,
                                 extra={"bf16": False, "use_cpu": True, "gradient_checkpointing": False})
            self.assertEqual((summary["rival"], summary["steps"], [rival for _, _, rival in scored]), ("random", 1, ["random"]))

    def test_a_saved_adapter_is_measured_at_games_and_a_story_it_never_trained_at(self):
        import json
        import tempfile
        from pathlib import Path
        from selfplay.poker import config, reason
        common = ["model.max_completion_tokens=12", "train.reasoning=true", 'train.style="brief"', 'train.game="stakes"', "train.cards=3",
                  "train.points_per_step=12", "train.answers=2", "train.learning_rate=0.01", "measure.every=1", "measure.table_samples=2",
                  "measure.tables=2", "measure.held_out=[]", "measure.solver_iterations=30", 'measure.other_games=["kuhn"]',
                  "measure.retold=true", "measure.keep_all=true"]
        toy_settings = {"bf16": False, "use_cpu": True, "gradient_checkpointing": False}
        with tempfile.TemporaryDirectory() as folder:
            first, lines = Path(folder) / "trained", []
            tokenizer, model = self.toy()
            trained = reason.run(config.load(None, common + ["train.steps=1"]), 1, first, model=model, tokenizer=tokenizer, use_vllm=False,
                                 echo=lines.append, extra=toy_settings)
            curve = [json.loads(line) for line in (first / "curve.jsonl").read_text().splitlines()]
            for row in curve:
                self.assertEqual(set(row["others"]), {"kuhn", "retold"})
                self.assertEqual(len(row["others"]["kuhn"]["strategy"]), 12)
                self.assertGreaterEqual(row["others"]["kuhn"]["exploitability"], 0.0)
                self.assertEqual(len(row["others"]["retold"]["tables"]), 2)             # the tables of the trained deck size
                self.assertEqual(len(row["others"]["retold"]["by_rank"]["folds_to_a_bet"]), 3)
            self.assertEqual(set(json.loads((first / "reference.json").read_text())), {"stakes", "kuhn"})
            kept = [json.loads(line) for line in (first / "samples.jsonl").read_text().splitlines()]
            self.assertEqual({what: sum(row["what"] == what for row in kept) for what in ("game", "kuhn", "retold")},
                             {"game": 2 * 24, "kuhn": 2 * 12, "retold": 2 * 24})
            self.assertTrue(all("Two traders" in row["prompt"] for row in kept if row["what"] == "retold"))
            self.assertTrue(any("never trained at: kuhn" in line and "retold" in line for line in lines), lines)
            # A second run starts from the adapter the first one saved, trains nothing, and measures it once.
            second, lines = Path(folder) / "measured", []
            tokenizer, model = self.toy()
            start = f"train.init_from={json.dumps(str(first / 'adapter'))}"
            measured = reason.run(config.load(None, common + ["train.steps=0", start]), 2, second, model=model, tokenizer=tokenizer,
                                  use_vllm=False, echo=lines.append, extra=toy_settings)
            adapter = lambda run: {name: value.detach() for name, value in run["trainer"].model.named_parameters() if "lora_" in name}   # noqa: E731
            before, after = adapter(trained), adapter(measured)
            self.assertEqual(set(before), set(after))
            self.assertTrue(all(bool((before[name] == after[name]).all()) for name in before))
            self.assertTrue(any(line.startswith("Starting from the adapter in") for line in lines), lines)
            self.assertEqual([json.loads(line)["step"] for line in (second / "curve.jsonl").read_text().splitlines()], [0])
            self.assertEqual((measured["steps"], measured["measurements"]), (0, 1))
            self.assertFalse((second / "adapter").exists())
        for bad in (['measure.other_games=["kuhn"]'], ["train.reasoning=true", 'train.style="brief"', 'measure.other_games=["chess"]'],
                    ["train.reasoning=true", 'train.style="brief"', 'train.game="kuhn"', 'measure.other_games=["kuhn"]', "measure.held_out=[]"],
                    ["train.reasoning=true", 'train.style="brief"', "measure.retold=true"], ['train.init_from="runs/poker/x/adapter"']):
            with self.assertRaises(ValueError, msg=bad):
                config.load(None, bad)


if __name__ == "__main__":
    unittest.main()
