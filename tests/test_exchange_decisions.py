"""Single decisions: rebuilding a situation, reading an answer with reasoning, and scoring answers by replay."""
import random
import unittest

from selfplay.exchange.market import DOLLAR, Market, MarketConfig
from selfplay.exchange.text import render, to_text
from selfplay.exchange.traders import STRATEGIES, play
from selfplay.exchange_lab import decisions

CFG = MarketConfig(rounds=12)


def trading(market, seat):
    parts = market.breakdown(seat)
    return (parts["maker_edge"] + parts["taker_edge"] + parts["fees"]) / DOLLAR


class Answers(unittest.TestCase):
    def test_orders_are_what_follows_the_reasoning(self):
        self.assertEqual(decisions.orders_text("BUY 1 @ 2500"), "BUY 1 @ 2500")
        self.assertEqual(decisions.orders_text("<think>\nask is 2501, value near 2504\n</think>\n\nBUY 1 @ 2501 IOC\n"), "BUY 1 @ 2501 IOC")
        self.assertEqual(decisions.orders_text("<think>a</think>HOLD<think>b</think>\nSELL 2 @ 2510"), "HOLD\nSELL 2 @ 2510")
        self.assertEqual(decisions.orders_text("<think>still working out the average of 2498 and"), "")
        self.assertEqual(decisions.orders_text("reasoning without an opening tag</think>\nCANCEL ALL"), "CANCEL ALL")
        # When the chat template opens the reasoning itself, an answer that never closes it has no orders.
        self.assertEqual(decisions.orders_text("the ask is cheap so BUY 5 @ 2501", reasoning_expected=True), "")
        self.assertEqual(decisions.orders_text("the ask is cheap</think>BUY 5 @ 2501", reasoning_expected=True), "BUY 5 @ 2501")


class Situations(unittest.TestCase):
    def setUp(self):
        self.situations = decisions.collect(CFG, [11, 12, 13], ["both", "taker", "maker", "sniper"], per_game=5,
                                            rng=random.Random(1))

    def test_a_situation_rebuilds_the_exact_point_of_its_game(self):
        self.assertEqual(len(self.situations), 15)
        for situation in self.situations:
            copy = decisions.Situation.from_json(situation.to_json())
            self.assertEqual(copy, situation)
            market, last = copy.rebuild()
            self.assertEqual((market.to_act(), market.round), (situation.seat, situation.round))
            self.assertEqual(copy.prompt(), render(market.observation(situation.seat), last))
            self.assertIn(f"Round {situation.round + 1} of {CFG.rounds}", copy.prompt())
            mine = [instructions for agent, instructions in situation.history if agent == situation.seat]
            self.assertEqual(last, mine[-1] if mine else None)

    def test_focus_keeps_only_one_strategys_turns(self):
        only = decisions.collect(CFG, [11, 12], ["both", "taker", "maker", "sniper"], per_game=4, rng=random.Random(1),
                                 focus="maker")
        self.assertEqual(len(only), 8)
        self.assertTrue(all(s.lineup[s.seat] == "maker" for s in only))

    def test_a_broken_history_is_refused(self):
        situation = self.situations[-1]
        wrong = decisions.Situation(situation.seed, situation.market, situation.lineup, situation.seat,
                                    situation.round, situation.history[:-1])
        with self.assertRaises(ValueError):
            wrong.rebuild()

    def test_training_seeds_avoid_the_evaluation_panels(self):
        seeds = decisions.training_seeds(1, 50)
        self.assertEqual(len(set(seeds)), 50)
        self.assertTrue(all(seed >= 3_000_000_000 for seed in seeds))
        self.assertNotEqual(seeds, decisions.training_seeds(2, 50))
        self.assertEqual(decisions.training_seeds(1, 60)[:50], seeds)


class Scoring(unittest.TestCase):
    def test_the_teachers_answer_scores_what_the_real_game_went_on_to_earn(self):
        """With the seat continued by its own strategy, the replay of its own answer is the real game."""
        lineup = ["both", "taker", "maker", "sniper"]
        for situation in decisions.collect(CFG, [21, 22], lineup, per_game=4, rng=random.Random(2), rotate_seats=False):
            name = lineup[situation.seat]
            real = Market(situation.seed, CFG)
            play(real, [STRATEGIES[n] for n in lineup])
            at_decision, _ = situation.rebuild()
            answer = decisions.teacher_answer(situation, name)
            scored = decisions.score(situation, [answer], continuation=name)[0]
            self.assertAlmostEqual(scored["reward"], trading(real, situation.seat) - trading(at_decision, situation.seat))
            whole = decisions.score(situation, [answer], continuation=name, reward="profit")[0]
            self.assertAlmostEqual(whole["reward"], (real.profit(situation.seat)
                                                      - at_decision.profit(situation.seat, real.settlement)) / DOLLAR)

    def test_answers_to_one_situation_are_compared_on_the_same_game(self):
        situations = decisions.collect(MarketConfig(rounds=24), decisions.training_seeds(0, 12),
                                       ["both", "taker", "maker", "sniper"], per_game=8, rng=random.Random(3))
        gaps = []
        for situation in situations:
            market, _ = situation.rebuild()
            ask = market.observation(situation.seat)["book"]["asks"][0]["price"]
            hold, reckless, repeat = decisions.score(situation, ["HOLD", f"BUY 500 @ {ask + 5} IOC", "HOLD"], horizon=2)
            self.assertEqual(hold, repeat)                                   # scoring changes nothing
            self.assertEqual((hold["lines"], reckless["lines"]), (0, 1))
            gaps.append(reckless["reward"] - hold["reward"])
        self.assertLess(sum(gaps) / len(gaps), -3.0)                         # overpaying is plainly worse
        self.assertGreater(sum(gap < 0 for gap in gaps) / len(gaps), 0.6)

    def test_what_became_of_the_lines_is_reported(self):
        situation = decisions.collect(CFG, [31], ["both"] * 4, per_game=1, rng=random.Random(4))[0]
        answers = ["<think>buy low</think>\nBUY 1 @ 2000 POST\nBUY 99999 @ 2000\nwhatever",
                   "<think>never finished", "HOLD"]
        first, second, third = decisions.score(situation, answers, horizon=0)
        self.assertEqual((first["lines"], first["refused"], first["unreadable"], first["thought"], first["unfinished"]),
                         (3, 2, 1, True, False))
        self.assertEqual((second["lines"], second["thought"], second["unfinished"]), (0, True, True))
        self.assertEqual(second["reward"], third["reward"])                 # no orders is a hold
        cut_off = decisions.score(situation, ["thinking aloud, BUY 3 @ 2400", "ok</think>BUY 3 @ 2400 POST"],
                                  horizon=0, reasoning_expected=True)
        self.assertEqual([(r["lines"], r["unfinished"], r["thought"]) for r in cut_off], [(0, True, False), (1, False, True)])

    def test_a_shorter_horizon_counts_only_the_next_rounds(self):
        situation = next(s for s in decisions.collect(CFG, [41, 42, 43], ["tight"] * 4, per_game=6, rng=random.Random(5))
                         if s.round <= 6)
        answer = decisions.teacher_answer(situation, "tight")
        now = decisions.score(situation, [answer], continuation="tight", horizon=0)[0]["reward"]
        end = decisions.score(situation, [answer], continuation="tight")[0]["reward"]
        long = decisions.score(situation, [answer], continuation="tight", horizon=100)[0]["reward"]
        self.assertEqual(end, long)
        self.assertNotEqual(now, end)

    def test_alternative_futures_share_the_present_and_average_the_rest(self):
        situation = next(s for s in decisions.collect(CFG, [51, 52], ["both"] * 4, per_game=6, rng=random.Random(6))
                         if s.round <= 4)
        answer = decisions.teacher_answer(situation)
        one = decisions.score(situation, [answer, "HOLD"])
        self.assertEqual(one, decisions.score(situation, [answer, "HOLD"], futures=1))
        many = decisions.score(situation, [answer, "HOLD"], futures=6)
        self.assertEqual(many, decisions.score(situation, [answer, "HOLD"], futures=6))
        self.assertNotEqual([r["reward"] for r in many], [r["reward"] for r in one])
        self.assertEqual([r["lines"] for r in many], [r["lines"] for r in one])
        with self.assertRaises(ValueError):
            decisions.score(situation, [answer], futures=0)


class SelfPlayScoring(unittest.TestCase):
    """Replays in which an actor plays every seat: the scorer self-play training uses."""

    @staticmethod
    def scripted(name, calls=None):
        def actor(items, rngs):
            if calls is not None:
                calls.append(len(items))
            return [(to_text(STRATEGIES[name](item["observation"])), None) for item in items]
        return actor

    def situations(self, lineup):
        return decisions.collect(CFG, decisions.training_seeds(5, 3), lineup, per_game=3, rng=random.Random(2),
                                 rotate_seats=False)

    def test_an_actor_that_plays_like_the_scripts_scores_exactly_as_the_scripted_replay_does(self):
        situations = self.situations(["both"] * 4)
        answers = ["HOLD", "CANCEL ALL", "BUY 300 @ 2600 IOC", "this is not an order"]
        jobs = [(situation, answers + [decisions.teacher_answer(situation)]) for situation in situations]
        calls = []
        for horizon in (0, 1, 3):
            live = decisions.score_with_players(jobs, self.scripted("both", calls), horizon=horizon)
            for (situation, texts), results in zip(jobs, live):
                scripted = decisions.score(situation, texts, continuation="both", horizon=horizon, futures=1)
                self.assertEqual([r["reward"] for r in results], [r["reward"] for r in scripted])
                for key in ("lines", "refused", "unreadable"):
                    self.assertEqual([r[key] for r in results], [r[key] for r in scripted])
        # Turns due at the same moment in different replays reach the actor in one call.
        self.assertGreater(max(calls), len(answers))
        self.assertLess(len(calls), sum(r["model_turns"] for job in live for r in job))

    def test_situations_from_self_play_games_rebuild_without_the_model(self):
        seeds = decisions.training_seeds(5, 3)
        own = decisions.collect_selfplay(CFG, seeds, self.scripted("both"), per_game=3, rng=random.Random(2))
        scripted = decisions.collect(CFG, seeds, ["both"] * 4, per_game=3, rng=random.Random(2), rotate_seats=False)
        # With an actor that plays like the script, the games are the script's games and so are the situations drawn.
        self.assertEqual([(s.seed, s.seat, s.round, s.history) for s in own],
                         [(s.seed, s.seat, s.round, s.history) for s in scripted])
        self.assertEqual({tuple(s.lineup) for s in own}, {("self",) * 4})
        for situation in own:
            again = decisions.Situation.from_json(situation.to_json())
            market, _ = again.rebuild()
            self.assertEqual((market.to_act(), market.round), (situation.seat, situation.round))
            self.assertTrue(again.prompt().startswith("You are one of 4 competing traders"))
        # A model that writes nonsense still leaves games that rebuild: its lines are kept as it sent them.
        noisy = decisions.collect_selfplay(CFG, seeds[:1], lambda items, rngs: [("BUY lots\nSELL 5 @ 2600", None)] * len(items),
                                           per_game=4, rng=random.Random(3))
        self.assertEqual(len(noisy), 4)
        self.assertEqual(noisy[-1].rebuild()[0].round, noisy[-1].round)

    def test_who_plays_the_other_seats_changes_the_score(self):
        situation = next(s for s in self.situations(["both"] * 4) if 2 <= s.round <= 8)
        answer = [decisions.teacher_answer(situation)]
        against_makers = decisions.score_with_players([(situation, answer)], self.scripted("both"), horizon=3)[0][0]
        against_no_one = decisions.score_with_players([(situation, answer)], self.scripted("idle"), horizon=3)[0][0]
        self.assertNotEqual(against_makers["reward"], against_no_one["reward"])
        self.assertGreater(against_makers["model_turns"], 0)
        # The last round has no later turns for anyone else once the horizon is the round itself and the seat acts last.
        self.assertEqual(decisions.score_with_players([], self.scripted("both")), [])


class Server(unittest.TestCase):
    """A seat played through a chat-completions server, with a stand-in server that answers like the teacher."""

    def setUp(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import json
        import threading
        seen = self.seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append(body)
                prompt = body["messages"][0]["content"]
                thinking = body["chat_template_kwargs"]["enable_thinking"]
                if "Round 1 of" in prompt and body["model"] == "strict":       # a server that will not take this prompt
                    data = json.dumps({"error": {"message": "This model's maximum context length is 2304 tokens."}}).encode()
                    self.send_response(400); self.send_header("Content-Length", str(len(data))); self.end_headers()
                    self.wfile.write(data)
                    return
                orders = "BUY 1 @ 2000 POST" if "Round 2 of" in prompt else "HOLD"
                content = (f"round check</think>\n\n{orders}" if thinking else orders)   # the chat template opened the reasoning
                message, finish = {"role": "assistant", "content": content}, "stop"
                if "Round 3 of" in prompt and thinking:                                  # cut off while still reasoning
                    message, finish = {"role": "assistant", "content": "still weighing BUY 9 @ 2400"}, "length"
                elif "Round 4 of" in prompt and thinking:                                # reasoning handed back separately
                    message = {"role": "assistant", "content": orders, "reasoning_content": "kept apart by the server"}
                reply = {"choices": [{"message": message, "finish_reason": finish}],
                         "usage": {"prompt_tokens": 900, "completion_tokens": 40}}
                data = json.dumps(reply).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def test_the_game_is_played_through_the_server_and_reasoning_is_set_aside(self):
        from selfplay.exchange_lab import config, game
        from selfplay.exchange_lab.remote import endpoint_actor
        cfg = config.load(None, ["market.rounds=4"])
        actor = endpoint_actor(self.url, "some-model", thinking=True, max_tokens=64, concurrency=4)
        games = game.play_games(cfg, [1, 2], [["learner", "both", "both", "both"]] * 2, {"learner": actor})
        self.assertEqual(actor.usage["requests"], 8)
        self.assertEqual((actor.usage["prompt_tokens"], actor.usage["completion_tokens"]), (7200, 320))
        self.assertEqual(actor.usage["unfinished"], 2)                       # round 3 in each game
        for played in games:
            texts = [d.text for d in played.decisions]
            self.assertEqual(texts, ["HOLD", "BUY 1 @ 2000 POST", "", "HOLD"])
            self.assertEqual(played.decisions[1].results[0]["resting"], 1)
        first = self.seen[0]
        self.assertEqual((first["model"], first["max_tokens"], first["temperature"]), ("some-model", 64, 0.0))
        self.assertEqual(first["chat_template_kwargs"], {"enable_thinking": True})
        self.assertIn("Write your orders, one per line", first["messages"][0]["content"])
        quiet = endpoint_actor(self.url, "some-model", thinking=False)
        self.assertEqual(quiet([], []), [])

    def test_a_request_the_server_refuses_plays_as_a_hold_and_is_counted(self):
        from selfplay.exchange_lab import config, game
        from selfplay.exchange_lab.remote import endpoint_actor
        cfg = config.load(None, ["market.rounds=4"])
        actor = endpoint_actor(self.url, "strict", thinking=False, concurrency=4)
        games = game.play_games(cfg, [1, 2], [["learner", "both", "both", "both"]] * 2, {"learner": actor})
        self.assertEqual((actor.usage["requests"], actor.usage["refused"]), (8, 2))
        self.assertIn("maximum context length", actor.usage["first_refusal"])
        for played in games:
            self.assertEqual([d.text for d in played.decisions], ["", "BUY 1 @ 2000 POST", "HOLD", "HOLD"])

    def test_a_server_that_is_down_still_stops_the_evaluation(self):
        import urllib.error
        from selfplay.exchange_lab import remote
        with self.assertRaises((urllib.error.URLError, ConnectionError)):
            remote._post("http://127.0.0.1:9/v1/chat/completions", {}, timeout=2, attempts=1)


class Futures(unittest.TestCase):
    def test_resampling_changes_only_what_has_not_happened(self):
        market = Market(7, CFG)
        strategies = [STRATEGIES["both"]] * 4
        while market.round < 5:
            agent = market.to_act()
            market.act(agent, strategies[agent](market.observation(agent)))
        other = market.clone()
        other.resample_future(3)
        now = market.round
        self.assertEqual(other.values[:now + 1], market.values[:now + 1])
        self.assertNotEqual(other.values[now + 1:], market.values[now + 1:])
        self.assertEqual([row[:now + 1] for row in other.signals], [row[:now + 1] for row in market.signals])
        self.assertEqual(other.schedule[:now + 1], market.schedule[:now + 1])
        self.assertNotEqual(other.schedule[now + 1:], market.schedule[now + 1:])
        self.assertEqual((other.book.fills, other.to_act(), other.observation(other.to_act())),
                         (market.book.fills, market.to_act(), market.observation(market.to_act())))
        again = market.clone()
        again.resample_future(3)
        play(other, strategies); play(again, strategies); play(market, strategies)
        self.assertEqual(other.book.fills, again.book.fills)                 # the same alternative future every time
        self.assertNotEqual(other.book.fills, market.book.fills)
        for finished in (other, market):
            finished.book.check()
            for agent in finished.agent_ids:
                self.assertEqual(sum(finished.breakdown(agent).values()), finished.profit(agent))
            for t, signals in enumerate(zip(*finished.signals)):
                self.assertTrue(all(abs(s - finished.values[t]) <= CFG.signal_noise for s in signals))


if __name__ == "__main__":
    unittest.main()
