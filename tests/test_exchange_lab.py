"""The exchange lab: orders as text, the prompt, playing with model seats, and learning to write orders."""
import json
from pathlib import Path
import random
import tempfile
import unittest

from selfplay.exchange.market import Market
from selfplay.exchange.text import HOLD, parse, render, to_text
from selfplay.exchange.traders import STRATEGIES
from selfplay.exchange_lab import config, game

try:
    import torch
except ImportError:                                    # the launcher's environment has no torch
    torch = None

ROOT = Path(__file__).resolve().parents[1]
TOY = ["model.name=toy", "model.device=cpu", "model.trainable=all", "model.max_new_tokens=24", "market.rounds=3",
       "eval.dev_families=1", "eval.final_families=1", 'eval.opponents=["both"]', "eval.candidate_seats=[0]"]


def toy(*extra):
    return config.load(None, TOY + list(extra))


class Text(unittest.TestCase):
    def test_every_strategys_orders_survive_a_round_trip_through_text(self):
        market, names = Market(3), ["both", "taker", "maker", "sniper"]
        while not market.done:
            agent = market.to_act()
            instructions = STRATEGIES[names[agent]](market.observation(agent))
            expected = [dict(i, tif=i.get("tif", "gtc")) if i["type"] == "limit" else i for i in instructions]
            self.assertEqual(parse(to_text(instructions)), expected)
            market.act(agent, instructions)

    def test_reading_is_forgiving_about_case_and_spacing_but_not_about_form(self):
        self.assertEqual(parse("buy 10 @ 2500 ioc\n  SELL 5@2501   post \n\nCancel 12\ncancel all\nHOLD"), [
            {"type": "limit", "side": "buy", "price": 2500, "quantity": 10, "tif": "ioc"},
            {"type": "limit", "side": "sell", "price": 2501, "quantity": 5, "tif": "post_only"},
            {"type": "cancel", "id": 12}, {"type": "cancel_all"}])
        self.assertEqual(parse(HOLD), [])
        self.assertEqual(parse(""), [])
        self.assertEqual(to_text([]), HOLD)
        for bad in ("BUY ten @ 2500", "BUY 10 2500", "BUY 10 @ 25.00", "BUY -5 @ 2500", "I will buy 10 @ 2500", "SELL 1 @ 2 NOW"):
            self.assertEqual([i["type"] for i in parse(bad)], ["unreadable"], bad)

    def test_an_unreadable_line_is_refused_without_stopping_the_turn(self):
        market = Market(1)
        agent = market.to_act()
        bid = market.observation(agent)["book"]["bids"][0]["price"]
        results = market.act(agent, parse(f"please buy some\nBUY 7 @ {bid - 4}"))
        self.assertEqual([r["status"] for r in results], ["rejected", "accepted"])
        self.assertEqual(results[1]["resting"], 7)

    def test_the_prompt_shows_the_turn_and_last_turns_results_and_no_hidden_value(self):
        market = Market(4)
        last = {a: None for a in market.agent_ids}
        for _ in range(9):
            agent = market.to_act()
            orders = STRATEGIES["both"](market.observation(agent))
            market.act(agent, orders)
            last[agent] = orders
        agent = market.to_act()
        seen = market.observation(agent)
        prompt = render(seen, last[agent])
        self.assertIn(f"Round {seen['round'] + 1} of {market.cfg.rounds}", prompt)
        self.assertIn("Your signals, oldest first: " + " ".join(map(str, seen["signal_history"])), prompt)
        self.assertIn("CANCEL ALL -> cancelled", prompt)
        self.assertIn("POST -> ", prompt)
        self.assertIn(f"id {seen['orders'][0]['id']} ", prompt)
        for order in seen["orders"]:
            self.assertIn(f"{order['side']} {order['quantity']} @ {order['price']}", prompt)
        self.assertEqual(prompt, render(seen, last[agent]))        # a function of what the agent sees, nothing else
        self.assertNotIn("None", prompt)


    def test_a_prompt_stays_a_bounded_size_whatever_the_trader_does(self):
        """A seat that piles up resting orders and writes pages of lines is shown the first of each and a count."""
        market, last, longest = Market(5), None, 0
        while not market.done:
            agent = market.to_act()
            if agent != 0:
                market.act(agent, [])
                continue
            seen = market.observation(agent)
            prompt = render(seen, last)
            longest = max(longest, len(prompt))
            bid = seen["book"]["bids"][0]["price"] if seen["book"]["bids"] else 2400
            last = parse("\n".join([f"BUY 1 @ {bid - 30 - i}" for i in range(3)] + ["mumble mumble " * 9] * 17))
            market.act(agent, last)
        self.assertGreater(len(market.book.open_orders(0)), 100)
        self.assertLess(longest, 5200)                                   # an ordinary turn is about 2,400 characters
        self.assertIn("and 4 more lines, 4 of them refused", prompt)
        self.assertIn(f"and {len(seen['orders']) - 12} more, {len(seen['orders']) - 12} shares", prompt)
        self.assertEqual(prompt.count(" ahead)"), 12)                    # twelve resting orders are listed
        self.assertNotIn("mumble " * 7, prompt)                          # unreadable text is cut short

    def test_an_ordinary_prompt_is_unchanged_by_the_bounds(self):
        market, last = Market(3), {a: None for a in range(4)}
        for _ in range(40):
            agent = market.to_act()
            seen = market.observation(agent)
            prompt = render(seen, last[agent])
            self.assertNotIn(" more", prompt.split("Write your orders")[0].replace("more than", ""))
            last[agent] = STRATEGIES["both"](seen)
            market.act(agent, last[agent])


class Lab(unittest.TestCase):
    def test_shipped_configs_load_and_bad_settings_are_refused(self):
        for path in sorted((ROOT / "configs/exchange").glob("*.toml")):
            cfg = config.load(path)
            self.assertEqual(config.from_dict(cfg.to_dict()).to_dict(), cfg.to_dict(), path.name)
        self.assertEqual(config.load(None, ["market.maker_lags=[1,1,2]", "market.taker_fee=100"]).market.maker_lags, (1, 1, 2))
        self.assertEqual(config.load(None).market.rounds, 32)
        for bad in ("market.nonsense=1", "market.rounds=2.5", "train.mode=\"rl\"", "train.teacher=\"nobody\"",
                    'train.lineup=["both"]', "eval.candidate_seats=[7]", "model.max_new_tokens=0"):
            with self.assertRaises(ValueError, msg=bad):
                config.load(None, [bad])

    def test_scripted_games_are_recorded_with_the_teachers_answer(self):
        cfg = toy()
        lineups = [["both", "taker", "maker", "idle"], ["idle", "both", "taker", "maker"]]
        games = game.play_games(cfg, [5, 6], lineups, {}, record="all", teacher="both")
        again = game.play_games(cfg, [5, 6], lineups, {}, record="all", teacher="both")
        self.assertEqual([g.profit for g in games], [g.profit for g in again])
        for played in games:
            self.assertEqual(len(played.decisions), 4 * cfg.market.rounds)
            for d in played.decisions:
                self.assertEqual(parse(d.text), d.instructions)
                self.assertEqual(len(d.results), len(d.instructions))
                if d.controller == "both":
                    self.assertEqual(d.text, d.teacher)
            idle = played.lineup.index("idle")
            self.assertEqual(played.profit[idle], 0.0)
            self.assertAlmostEqual(sum(played.parts[0].values()), played.profit[0])
        self.assertEqual(game.play_games(cfg, [5], [lineups[0]], {})[0].decisions, [])   # only model seats are kept by default

    def test_an_actor_plays_a_seat_and_sees_its_previous_orders(self):
        cfg, calls = toy(), []

        def scripted_through_text(items, rngs):
            calls.append([item["last"] for item in items])
            return [(to_text(STRATEGIES["both"](item["observation"])), -1.5) for item in items]

        lineup = ["learner", "both", "both", "both"]
        through_text = game.play_games(cfg, [7, 8, 9], [lineup] * 3, {"learner": scripted_through_text}, teacher="both")
        direct = game.play_games(cfg, [7, 8, 9], [["both"] * 4] * 3, {})
        self.assertEqual([g.profit for g in through_text], [g.profit for g in direct])     # text loses nothing
        self.assertEqual(len(calls), cfg.market.rounds)                                    # one batch per round, all games together
        self.assertEqual(calls[0], [None, None, None])
        self.assertTrue(all(last is not None for last in calls[1]))
        for played in through_text:
            self.assertEqual([d.seat for d in played.decisions], [0] * cfg.market.rounds)
            self.assertTrue(all(d.logp == -1.5 and d.text == d.teacher for d in played.decisions))

    def test_the_panel_scores_a_strategy_and_counts_what_it_wrote(self):
        cfg = toy("market.rounds=8", "eval.final_families=2", 'eval.opponents=["both","taker"]', "eval.candidate_seats=[0,2]")
        both, idle = game.evaluate(cfg, "both", {}, "final"), game.evaluate(cfg, "idle", {}, "final")
        self.assertEqual((both["games"], both["turns"]), (8, 64))
        self.assertEqual(both["teacher_agreement"], 1.0)
        self.assertEqual((idle["mean_profit"], idle["lines_per_turn"], idle["silent_turn_share"]), (0.0, 0.0, 1.0))
        self.assertAlmostEqual(both["mean_profit"], sum(both["mean_parts"].values()))
        self.assertAlmostEqual(both["mean_trading_profit"], both["mean_profit"] - both["mean_parts"]["drift"])
        self.assertEqual(set(both["family_mean_profit"]), set(idle["family_mean_profit"]))
        garbage = game.evaluate(cfg, "learner", {"learner": lambda items, rngs: [("to the moon\nBUY 1 @ 1", None)] * len(items)}, "final")
        self.assertEqual((garbage["unreadable_line_share"], garbage["refused_line_share"]), (0.5, 1.0))
        self.assertEqual(garbage["mean_profit"], 0.0)
        difference = game.paired_difference(idle, both, 200, 1)
        self.assertAlmostEqual(difference["mean_difference"], both["mean_profit"])


@unittest.skipIf(torch is None, "torch is not installed in this environment")
class Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from selfplay.exchange_lab.policy import TextPolicy
        cls.cfg = toy()
        cls.policy = TextPolicy(cls.cfg.model, seed=0)
        market = Market(2, cls.cfg.market)
        cls.items = []
        while not market.done:
            agent = market.to_act()
            seen = market.observation(agent)
            orders = STRATEGIES["both"](seen)
            cls.items.append({"observation": seen, "last": None, "text": to_text(orders)})
            market.act(agent, orders)

    def rngs(self, count):
        return [random.Random(i) for i in range(count)]

    def test_writing_returns_text_and_its_log_probability(self):
        items = self.items[:4]
        written = self.policy.write(items, self.rngs(4))
        self.assertEqual(len(written), 4)
        for item, (text, logp) in zip(items, written):
            self.assertIsInstance(text, str)
            self.assertLess(logp, 0.0)
            prompt = self.policy.encode(item["observation"], item["last"])
            answer = self.policy.encode_answer(text)
            if len(answer) - 1 < self.cfg.model.max_new_tokens:          # it stopped by itself
                with torch.no_grad():
                    forced = float(self.policy.answer_log_probs([prompt], [answer])[0].sum())
                self.assertAlmostEqual(logp, forced, places=3)
        self.assertEqual(self.policy.write(items, self.rngs(4), greedy=True), self.policy.write(items, self.rngs(4), greedy=True))

    def test_an_items_sampled_answer_does_not_depend_on_its_batch(self):
        together = self.policy.write(self.items[:3], self.rngs(3))
        alone = [self.policy.write([item], [random.Random(i)])[0] for i, item in enumerate(self.items[:3])]
        self.assertEqual([text for text, _ in together], [text for text, _ in alone])

    def test_learning_makes_the_teachers_answer_likely_enough_to_be_written(self):
        from selfplay.exchange_lab.policy import TextPolicy
        policy = TextPolicy(toy("model.max_new_tokens=120").model, seed=1)
        optimizer = torch.optim.AdamW(list(policy.trainable().values()), lr=3e-3)
        examples = [dict(item, weight=1.0) for item in self.items[:2]]
        first = policy.gradient_step(examples, optimizer)
        for _ in range(150):
            last = policy.gradient_step(examples, optimizer)
        self.assertLess(last["answer_nll"], 0.2 * first["answer_nll"])
        written = policy.write(examples, self.rngs(2), greedy=True)
        self.assertEqual([text for text, _ in written], [e["text"] for e in examples])
        self.assertEqual(parse(written[0][0]), parse(examples[0]["text"]))
        for example, (text, logp) in zip(examples, written):     # writing and learning agree on an answer's likelihood
            with torch.no_grad():
                forced = policy.answer_log_probs([policy.encode(example["observation"], example["last"])],
                                                 [policy.encode_answer(text)])[0].sum()
            self.assertAlmostEqual(logp, float(forced), places=3)

    def test_a_negative_weight_makes_an_answer_less_likely(self):
        from selfplay.exchange_lab.policy import TextPolicy
        policy = TextPolicy(self.cfg.model, seed=2)
        optimizer = torch.optim.SGD(list(policy.trainable().values()), lr=1e-2)
        example = dict(self.items[0], weight=-1.0)
        before = policy.gradient_step([example], optimizer)["answer_logp"]
        after = policy.gradient_step([example], optimizer)["answer_logp"]
        self.assertLess(after, before)

    def test_gradient_accumulates_identically_across_batch_sizes(self):
        from selfplay.exchange_lab.policy import TextPolicy
        states = []
        for budget in (1, 10**9):
            policy = TextPolicy(toy(f"model.train_batch_tokens={budget}").model, seed=3)
            optimizer = torch.optim.SGD(list(policy.trainable().values()), lr=1e-2)
            policy.gradient_step([dict(item, weight=1.0) for item in self.items[:4]], optimizer)
            states.append(policy.state())
        for name in states[0]:
            self.assertTrue(torch.allclose(states[0][name], states[1][name], atol=1e-5), name)


@unittest.skipIf(torch is None, "torch is not installed in this environment")
class Runs(unittest.TestCase):
    def test_a_supervised_run_writes_a_complete_folder_and_resumes_to_the_same_weights(self):
        from selfplay.exchange_lab.train import run
        cfg = toy("train.updates=4", "train.games_per_update=1", "train.examples_per_update=6", "train.steps_per_update=2",
                  "train.checkpoint_every=2", "eval.every=2", "train.learning_rate=0.001")
        lines = []
        with tempfile.TemporaryDirectory() as folder:
            whole = run(cfg, 1, Path(folder) / "whole", echo=lines.append)
            out = Path(folder) / "whole"
            for name in ("config.json", "reference.json", "base-final.json", "metrics.jsonl", "eval.jsonl", "summary.json"):
                self.assertTrue((out / name).exists(), name)
            self.assertEqual(len((out / "metrics.jsonl").read_text().splitlines()), 4)
            self.assertEqual(whole["updates"], 4)
            self.assertEqual(whole["strategies"]["idle"], 0.0)
            self.assertIn("final_minus_teacher", whole)
            self.assertTrue(any(line.startswith("update 4: loss") for line in lines))
            metrics = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual(metrics[0]["steps"], 2.0)
            self.assertEqual(run(cfg, 1, out, echo=lambda _: None), whole)            # a finished run is not redone

            # A run with no updates only scores its starting checkpoint, once.
            scoring = toy("train.updates=0", f'train.init_from="{out}/checkpoints/update-00004"')
            scored = run(scoring, 1, Path(folder) / "scored", echo=lambda _: None)
            evaluations = (Path(folder) / "scored/eval.jsonl").read_text().splitlines()
            self.assertEqual(len(evaluations), 2)                                      # one final panel, one dev panel
            self.assertEqual(scored["base"], scored["final"])
            self.assertEqual(scored["final"]["mean_profit"], whole["final"]["mean_profit"])

            part = toy("train.updates=2", "train.games_per_update=1", "train.examples_per_update=6", "train.steps_per_update=2",
                       "train.checkpoint_every=2", "eval.every=2", "train.learning_rate=0.001")
            split = Path(folder) / "split"
            run(part, 1, split, echo=lambda _: None)
            (split / "summary.json").unlink()
            (split / "config.json").write_text(json.dumps({"config": cfg.to_dict(), "seed": 1}, indent=2, sort_keys=True))
            run(cfg, 1, split, resume=True, echo=lambda _: None)
            a = torch.load(out / "checkpoints/update-00004/state.pt", weights_only=False)["trainable"]
            b = torch.load(split / "checkpoints/update-00004/state.pt", weights_only=False)["trainable"]
            for name in a:
                self.assertTrue(torch.allclose(a[name], b[name], atol=1e-6), name)


if __name__ == "__main__":
    unittest.main()
