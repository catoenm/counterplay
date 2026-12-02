"""Single-decision GRPO on the exchange game: settings, the reward function, and the staged run with stand-ins."""
import json
from pathlib import Path
import sys
import tempfile
import textwrap
import unittest

from selfplay.exchange_grpo import config, rewards, run as stages, server
from selfplay.exchange_lab import decisions

ROOT = Path(__file__).resolve().parents[1]
SMALL = ["market.rounds=6", "situations.games=3", "situations.per_game=2", "eval.dev_families=1",
         'eval.opponents=["both"]', "eval.candidate_seats=[0]", "train.steps=2", "train.situations_per_step=2",
         "train.generations=4"]

# A stand-in for the inference server: answers every turn with HOLD, or with a resting order when it "reasons".
FAKE_SERVER = textwrap.dedent('''
    import json, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer
    class Handler(BaseHTTPRequestHandler):
        def reply(self, payload):
            data = json.dumps(payload).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            self.reply({"data": [{"id": "candidate"}]})
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            thinking = body["chat_template_kwargs"]["enable_thinking"]
            content = "bid low</think>\\n\\nBUY 5 @ 2000 POST" if thinking else "HOLD"
            self.reply({"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 900, "completion_tokens": 30 if thinking else 3}})
        def log_message(self, *args):
            pass
    print("serving", sys.argv[2], flush=True)
    HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
''')
FAKE_TRAINER = textwrap.dedent('''
    import json, pathlib, sys
    out = pathlib.Path(sys.argv[1])
    (out / "adapter").mkdir(parents=True)
    history = [{"step": i + 1, "seconds": 3.0 * (i + 1), "reward": float(i)} for i in range(5)]
    (out / "training.json").write_text(json.dumps(history))
    print("12 situations from 3 scripted games")
    print("  2%|# | 5/240 [01:55<1:30:14, 23.04s/it]step 5: reward $+4.00"); print("Training finished: 5 steps")
''')


# A stand-in for the process that makes the starting model: it leaves an adapter folder and a merged model folder.
FAKE_START = textwrap.dedent('''
    import pathlib, sys
    for folder in sys.argv[1:3]:
        pathlib.Path(folder).mkdir(parents=True, exist_ok=True)
    print("8 imitation examples of the 'both' strategy"); print("Imitation finished: 2 steps")
''')


# Stand-ins for self-play: a server whose answer depends on which generation it serves (generation 0 does
# nothing, later ones buy a hundred shares well above the market), a merge that only leaves a folder, and a trainer that checks it was
# handed its situations and a live server for the replays, then leaves the next generation's folder.
GENERATION_SERVER = FAKE_SERVER.replace(
    'content = "bid low</think>\\n\\nBUY 5 @ 2000 POST" if thinking else "HOLD"',
    'content = "HOLD" if sys.argv[2].endswith("-g0") else "BUY 100 @ 2600 IOC"')
GENERATION_TRAINER = textwrap.dedent('''
    import json, pathlib, sys, urllib.request
    folder, merged, situations, players = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), sys.argv[4]
    assert len(situations.read_text().splitlines()) == 8, "situations from the generation's own games"
    assert urllib.request.urlopen(players + "/models", timeout=5).status == 200, "the replay players are being served"
    merged.mkdir(parents=True)
    (folder / "training.json").write_text(json.dumps([{"step": i + 1, "seconds": 2.0 * (i + 1), "reward": float(i)} for i in range(2)]))
    print("8 situations from the model's own games"); print("step 2: reward $+1.00"); print("Training finished: 2 steps")
''')


class Settings(unittest.TestCase):
    def test_shipped_configs_load_and_bad_settings_are_refused(self):
        paths = sorted((ROOT / "configs/grpo").glob("*.toml"))
        self.assertTrue(paths)
        for path in paths:
            cfg = config.load(path)
            self.assertEqual(cfg.train.generations * cfg.train.situations_per_step % cfg.train.generations, 0)
            self.assertGreaterEqual(cfg.situations.games * cfg.situations.per_game,
                                    cfg.train.steps * cfg.train.situations_per_step, path.name)
        cfg = config.load(None, SMALL)
        self.assertEqual((cfg.market.rounds, cfg.lab().eval.opponents, cfg.lab().train.teacher), (6, ["both"], "both"))
        for bad in ("train.generations=1", 'reward.kind="luck"', "reward.futures=0", 'eval.before=["loud"]',
                    "train.top_k=0", 'situations.lineup=["both"]', "model.context_tokens=100", "nonsense.x=1",
                    "train.max_minutes=-1", "reward.unreadable_cost=-1", "imitation.steps=4", 'imitation.teacher="nobody"',
                    "imitation.batch=0"):
            with self.assertRaises(ValueError, msg=bad):
                config.load(None, [bad])


class Reward(unittest.TestCase):
    def setUp(self):
        self.cfg = config.load(None, SMALL)
        self.rows = rewards.dataset_rows(self.cfg, 1)

    def test_rows_hold_a_chat_prompt_and_a_rebuildable_situation(self):
        self.assertEqual(len(self.rows), 6)
        self.assertEqual(self.rows, rewards.dataset_rows(self.cfg, 1))
        self.assertNotEqual(self.rows, rewards.dataset_rows(self.cfg, 2))
        for row in self.rows:
            situation = decisions.Situation.from_json(row["situation"])
            self.assertEqual(row["prompt"], [{"role": "user", "content": situation.prompt()}])

    def test_answers_are_scored_per_situation_in_the_trainers_shape(self):
        replay = rewards.make_reward(self.cfg)
        self.assertEqual(replay.__name__, "replay")
        first, second = self.rows[0]["situation"], self.rows[1]["situation"]
        ask = decisions.Situation.from_json(first).rebuild()[0].observation(decisions.Situation.from_json(first).seat)["book"]["asks"][0]["price"]
        chat = lambda text: [{"role": "assistant", "content": text}]          # how the trainer hands over a chat answer
        completions = [chat("stay out</think>\n\nHOLD"), chat(f"pay up</think>\nBUY 500 @ {ask + 5} IOC"),
                       chat("still thinking about the average of my signals"), "no reasoning at all HOLD",
                       chat("fine</think>HOLD"), chat("fine</think>\nHOLD\nplus nonsense")]
        logged = {}
        got = replay(completions=completions, situation=[first, first, first, first, second, second],
                     prompts=None, completion_ids=None, trainer_state=None, log_metric=logged.__setitem__)
        self.assertEqual(len(got), 6)
        self.assertTrue(all(isinstance(value, float) for value in got))
        self.assertEqual(got[0], got[2])                                      # no orders scores as a hold
        self.assertEqual(got[0], got[3])
        self.assertLess(got[1], got[0])                                       # overpaying scores below holding
        self.assertEqual(got[4], got[5])                                      # the unreadable line changes nothing
        self.assertEqual(logged["answers/unfinished_share"], 2 / 6)
        self.assertEqual(logged["answers/silent_share"], 4 / 6)                # two answers placed a line
        self.assertEqual(logged["answers/unreadable_line_share"], 1 / 2)
        same = replay(completions=[completions[1], completions[0]], situation=[first, first])
        self.assertEqual(same, [got[1], got[0]])                              # an answer's score does not depend on its place

    def test_a_line_that_is_not_an_order_can_be_made_to_cost(self):
        rows = rewards.dataset_rows(config.load(None, SMALL), 1)[:1]
        answers = ["HOLD", "2", "SELL\nPOST\n1", "BUY 100 @ 1 POST"]

        def scores(*overrides):
            cfg = config.load(None, SMALL + ["model.thinking=false", *overrides])
            return rewards.make_reward(cfg)(completions=[[{"role": "assistant", "content": a}] for a in answers],
                                            situation=[rows[0]["situation"]] * len(answers))

        free, costly = scores(), scores("reward.unreadable_cost=1.5")
        self.assertEqual(free[0], free[1])                           # a fragment scores like doing nothing...
        self.assertEqual(free[0], free[2])
        self.assertEqual(costly[0], free[0])                         # ...until it costs: by the line
        self.assertAlmostEqual(costly[1], free[1] - 1.5)
        self.assertAlmostEqual(costly[2], free[2] - 4.5)
        self.assertEqual(costly[3], free[3])                         # an order the exchange can read is not charged

    def test_imitation_examples_pair_a_turn_with_what_the_teacher_writes(self):
        from selfplay.exchange_grpo import imitation
        cfg = config.load(None, SMALL + ["model.thinking=false", "imitation.steps=3", "imitation.batch=2", "imitation.accumulate=2",
                                         "imitation.per_game=4"])
        rows = imitation.examples(cfg, 1)
        self.assertEqual(len(rows), 12)                              # three steps of two passes of two, from three games of four turns
        self.assertEqual(rows, imitation.examples(cfg, 1))
        self.assertNotEqual(rows, imitation.examples(cfg, 2))
        self.assertTrue(all(row["prompt"].startswith("You are one of") for row in rows))
        self.assertTrue(any(row["answer"].startswith("CANCEL ALL") for row in rows))
        used = {json.loads(row["situation"])["seed"] for row in rewards.dataset_rows(cfg, 1)}
        self.assertTrue(used.isdisjoint(decisions.training_seeds(1, 3, start=1_000_000)))   # the two stages share no game

    def test_plain_answers_are_read_as_orders_when_reasoning_is_off(self):
        replay = rewards.make_reward(config.load(None, SMALL + ["model.thinking=false"]))
        first = self.rows[0]["situation"]
        hold, order = replay(completions=["HOLD", "BUY 1 @ 2000 POST"], situation=[first, first])
        self.assertIsInstance(order, float)
        thinking = rewards.make_reward(self.cfg)(completions=["BUY 1 @ 2000 POST"], situation=[first])
        self.assertEqual(thinking, [hold])                                    # with reasoning expected, that answer never finished


class Stages(unittest.TestCase):
    def test_a_run_scores_trains_and_scores_again_and_stops_its_servers(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "server.py").write_text(FAKE_SERVER)
            (folder / "trainer.py").write_text(FAKE_TRAINER)
            port = 18000 + (hash(str(folder)) % 2000)
            cfg = config.load(None, SMALL + [f"server.port={port}", "server.start_seconds=30", "eval.final_panel=true",
                                             "eval.final_families=1"])
            out, lines, launched = folder / "run", [], []

            def launch(model):
                launched.append(model)
                return [sys.executable, str(folder / "server.py"), str(port), model]

            summary = stages.run(cfg, 1, out, merged=folder / "merged", launch=launch,
                                 train_command=[sys.executable, str(folder / "trainer.py"), str(out)], echo=lines.append)
            self.assertEqual(launched, [cfg.model.name, str(folder / "merged")])     # the base model, then the trained one
            rows = [json.loads(line) for line in (out / "eval.jsonl").read_text().splitlines()]
            self.assertEqual([(r["stage"], r["mode"], r["panel"]) for r in rows],
                             [("before", "plain", "dev"), ("before", "thinking", "dev"),
                              ("after", "thinking", "dev"), ("after", "thinking", "final")])
            plain, thinking = rows[0], rows[1]
            self.assertEqual((plain["lines_per_turn"], plain["mean_profit"]), (0.0, 0.0))
            self.assertEqual(thinking["lines_per_turn"], 1.0)
            self.assertEqual(thinking["usage"]["requests"], cfg.market.rounds)
            self.assertEqual(thinking["completion_tokens_per_turn"], 30)
            self.assertEqual(summary["strategies"]["idle"]["profit"], 0.0)
            self.assertEqual((summary["training"]["first_fifth_reward"], summary["training"]["last_fifth_reward"]), (0.0, 4.0))
            self.assertEqual(summary["training"]["seconds_per_step"], 3.0)
            self.assertEqual(summary["dev_trading_profit_change_before_to_after_thinking"]["mean_difference"], 0.0)
            # The trained model is also set against the scripted strategy the replays continue with.
            teacher = summary["strategies"]["both"]["trading"]
            self.assertAlmostEqual(summary["dev_trading_profit_after_minus_teacher_thinking"]["mean_difference"],
                                   rows[2]["mean_trading_profit"] - teacher)
            self.assertIn("final_trading_profit_after_minus_teacher_thinking", summary)
            self.assertTrue(any(line.startswith("step 5: reward") for line in lines))
            self.assertEqual(lines[-1], "Run complete.")
            self.assertFalse(server._ready(f"http://127.0.0.1:{port}/v1"))           # nothing is left listening
            self.assertEqual(stages.run(cfg, 1, out, echo=lambda _: None), summary)   # a finished run is not redone

    def test_a_run_can_start_from_imitation_or_from_an_earlier_adapter(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "server.py").write_text(FAKE_SERVER)
            (folder / "trainer.py").write_text(FAKE_TRAINER)
            (folder / "start.py").write_text(FAKE_START)
            port = 22000 + (hash(str(folder)) % 2000)
            plain = SMALL + [f"server.port={port}", "server.start_seconds=30", "model.thinking=false",
                             'eval.before=["plain"]', 'eval.after=["plain"]']

            def launch(model):
                launched.append(model)
                return [sys.executable, str(folder / "server.py"), str(port), model]

            # 1. Imitation, then profit: three models are served, and each stage is compared with the one before.
            out, lines, launched = folder / "both-stages", [], []
            cfg = config.load(None, plain + ["imitation.steps=2"])
            summary = stages.run(cfg, 1, out, merged=folder / "merged", launch=launch, echo=lines.append,
                                 start_command=[sys.executable, str(folder / "start.py"), str(out / "imitation"), str(folder / "merged-start")],
                                 train_command=[sys.executable, str(folder / "trainer.py"), str(out)])
            self.assertEqual(launched, [cfg.model.name, str(folder / "merged-start"), str(folder / "merged")])
            rows = [json.loads(line) for line in (out / "eval.jsonl").read_text().splitlines()]
            self.assertEqual([r["stage"] for r in rows], ["before", "start", "after"])
            for key in ("dev_trading_profit_change_before_to_start_plain", "dev_trading_profit_change_start_to_after_plain",
                        "dev_trading_profit_start_minus_teacher_plain", "dev_trading_profit_after_minus_teacher_plain"):
                self.assertIn(key, summary)
            self.assertNotIn("dev_trading_profit_change_before_to_after_plain", summary)
            self.assertTrue(any(line.startswith("8 imitation examples") for line in lines), lines)
            self.assertTrue(any("start to end: trading profit changed by" in line for line in lines), lines)

            # 2. Imitation alone: the run ends with the starting model scored, and trains nothing on profit.
            out, launched = folder / "imitation-only", []
            cfg = config.load(None, plain + ["imitation.steps=2", "train.steps=0", "eval.before=[]"])
            summary = stages.run(cfg, 1, out, merged=folder / "merged2", launch=launch, echo=lambda _: None,
                                 start_command=[sys.executable, str(folder / "start.py"), str(out / "imitation"), str(folder / "merged2-start")])
            self.assertEqual(launched, [str(folder / "merged2-start")])
            self.assertEqual((summary["steps"], [e["stage"] for e in summary["evaluations"]]), (0, ["start"]))
            self.assertIn("dev_trading_profit_start_minus_teacher_plain", summary)

            # 3. An earlier run's adapter as the start: it is merged first, then scored and trained from.
            out, launched = folder / "from-adapter", []
            cfg = config.load(None, plain + ['train.init_from="runs/grpo/earlier-s1/imitation"', "eval.before=[]"])
            stages.run(cfg, 1, out, merged=folder / "merged3", launch=launch, echo=lambda _: None,
                       start_command=[sys.executable, str(folder / "start.py"), str(folder / "unused"), str(folder / "merged3-start")],
                       train_command=[sys.executable, str(folder / "trainer.py"), str(out)])
            self.assertEqual(launched, [str(folder / "merged3-start"), str(folder / "merged3")])
            self.assertFalse(server._ready(f"http://127.0.0.1:{port}/v1"))

    def test_self_play_runs_in_generations_and_measures_each_against_the_last(self):
        from selfplay.exchange_grpo import selfplay
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "server.py").write_text(GENERATION_SERVER)
            (folder / "trainer.py").write_text(GENERATION_TRAINER)
            (folder / "start.py").write_text(FAKE_START)
            port = 24000 + (hash(str(folder)) % 2000)
            settings = SMALL + [f"server.port={port}", "server.start_seconds=30", "server.memory=0.45", "model.thinking=false",
                                'eval.before=[]', 'eval.after=["plain"]', 'train.init_from="runs/grpo/earlier-s1/imitation"',
                                "selfplay.generations=2", "selfplay.games=2", "selfplay.per_game=4",
                                "selfplay.null_check=true", "shifted_market.noise_rate=8.0"]
            cfg = config.load(None, settings)
            out, merged, lines, launched = folder / "run", folder / "merged", [], []

            def launch(model, at, memory):
                launched.append((Path(model).name, at - port, memory))
                return [sys.executable, str(folder / "server.py"), str(at), model]

            def train(g):
                return [sys.executable, str(folder / "trainer.py"), str(out / f"g{g:02d}"), f"{merged}-g{g + 1}",
                        str(out / f"g{g:02d}/situations.jsonl"), f"http://127.0.0.1:{port + 2}/v1"]

            summary = selfplay.run(cfg, 1, out, merged=merged, launch=launch, train_command=train, echo=lines.append,
                                   start_command=[sys.executable, str(folder / "start.py"), f"{merged}-g0", f"{merged}-g0"])
            # Each generation is served to be measured (with the one before it as its rival), then to play the replays.
            self.assertEqual(launched, [
                ("merged-g0", 0, 0.45), ("merged-g0", 1, 0.4), ("merged-g0", 2, 0.2),
                ("merged-g1", 0, 0.45), ("merged-g0", 1, 0.4), ("merged-g1", 2, 0.2),
                ("merged-g2", 0, 0.45), ("merged-g1", 1, 0.4), ("merged-g0", 1, 0.4)])
            rows = [json.loads(line) for line in (out / "generations.jsonl").read_text().splitlines()]
            self.assertEqual([r["generation"] for r in rows], [0, 1, 2])
            self.assertEqual((summary["generations"], len(summary["curve"])), (2, 3))
            # Generation 0 holds, so it earns nothing anywhere; the later ones buy at any price and pay for it.
            self.assertEqual((rows[0]["scripted"]["mean_trading_profit"], rows[0]["copies"]["trading_a_seat"]), (0.0, 0.0))
            self.assertLess(rows[1]["scripted"]["mean_trading_profit"], 0.0)
            self.assertIn("shifted", rows[1])
            self.assertNotEqual(rows[1]["shifted"]["mean_trading_profit"], rows[1]["scripted"]["mean_trading_profit"])
            self.assertEqual(rows[0]["versus_self"]["trading"]["mean_difference"], 0.0)   # the same model on both sides
            self.assertNotIn("versus_self", rows[1])
            versus = rows[1]["versus_previous"]
            self.assertEqual(versus["trading_old"], 0.0)                 # generation 0's seat among its own copies
            self.assertLess(versus["trading_new"], 0.0)                  # generation 1 in that seat
            self.assertAlmostEqual(versus["trading"]["mean_difference"], versus["trading_new"] - versus["trading_old"])
            self.assertNotIn("versus_first", rows[1])
            self.assertLess(rows[2]["versus_first"]["trading"]["mean_difference"], 0.0)
            self.assertEqual(summary["generations_that_beat_the_one_before"], "0 of 2")
            self.assertLess(summary["scripted_trading_change_first_to_last"]["mean_difference"], 0.0)
            self.assertIn("shifted_trading_change_first_to_last", summary)
            self.assertEqual(rows[0]["training"]["steps"], 2)
            # The situations come from the generation's own games and rebuild without a model.
            first = [decisions.Situation.from_json(line) for line in (out / "g00/situations.jsonl").read_text().splitlines()]
            self.assertEqual((len(first), {tuple(s.lineup) for s in first}), (8, {("self",) * 4}))
            first[-1].rebuild()
            self.assertNotEqual((out / "g00/situations.jsonl").read_text(), (out / "g01/situations.jsonl").read_text())
            self.assertTrue(any(line.startswith("generation 2 in one seat among three of generation 0") for line in lines), lines)
            self.assertEqual(lines[-1], "Run complete.")
            # Model folders are large: one that has played its last game is removed, and the first is kept.
            self.assertEqual(sorted(path.name for path in folder.glob("merged-g*")), ["merged-g0", "merged-g1", "merged-g2"])
            for offset in range(3):
                self.assertFalse(server._ready(f"http://127.0.0.1:{port + offset}/v1"))
            self.assertEqual(selfplay.run(cfg, 1, out, echo=lambda _: None), summary)

            # A time limit stops new generations from starting, and the last one trained is still measured.
            ticks = iter(range(0, 10_000_000, 600))                      # every look at the clock is ten minutes later
            out2, launched[:] = folder / "short", []
            train2 = lambda g: [sys.executable, str(folder / "trainer.py"), str(out2 / f"g{g:02d}"), f"{folder}/short-merged-g{g + 1}",  # noqa: E731
                                str(out2 / f"g{g:02d}/situations.jsonl"), f"http://127.0.0.1:{port + 2}/v1"]
            limited = config.load(None, settings + ["selfplay.generations=5", "selfplay.max_minutes=60"])
            summary = selfplay.run(limited, 1, out2, merged=folder / "short-merged", launch=launch, train_command=train2,
                                   echo=lines.append, clock=lambda: next(ticks),
                                   start_command=[sys.executable, str(folder / "start.py"), f"{folder}/short-merged-g0", f"{folder}/short-merged-g0"])
            self.assertEqual((summary["generations"], summary["generations_planned"]), (1, 5))
            self.assertTrue(any(line.startswith("Stopping at generation 1") for line in lines), lines)

    def test_with_promotion_a_generation_that_does_not_beat_the_best_is_dropped(self):
        from selfplay.exchange_grpo import selfplay
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            # Generation 0 and generation 2 buy well above the market and lose by it; generation 1 does nothing, which is better.
            (folder / "server.py").write_text(GENERATION_SERVER.replace('sys.argv[2].endswith("-g0")', 'sys.argv[2].endswith("-g1")'))
            (folder / "trainer.py").write_text(GENERATION_TRAINER)
            (folder / "start.py").write_text(FAKE_START)
            port = 26000 + (hash(str(folder)) % 2000)
            cfg = config.load(None, SMALL + [
                f"server.port={port}", "server.start_seconds=30", "server.memory=0.45", "model.thinking=false", 'eval.before=[]',
                'eval.after=["plain"]', 'train.init_from="runs/grpo/earlier-s1/imitation"', "selfplay.generations=3",
                "selfplay.games=2", "selfplay.per_game=4", "selfplay.promote=true"])
            out, merged, lines, launched = folder / "run", folder / "merged", [], []

            def launch(model, at, memory):
                launched.append((Path(model).name, at - port))
                return [sys.executable, str(folder / "server.py"), str(at), model]

            def train(g):
                return [sys.executable, str(folder / "trainer.py"), str(out / f"g{g:02d}"), f"{merged}-g{g + 1}",
                        str(out / f"g{g:02d}/situations.jsonl"), f"http://127.0.0.1:{port + 2}/v1"]

            summary = selfplay.run(cfg, 1, out, merged=merged, launch=launch, train_command=train, echo=lines.append,
                                   start_command=[sys.executable, str(folder / "start.py"), f"{merged}-g0", f"{merged}-g0"])
            rows = [json.loads(line) for line in (out / "generations.jsonl").read_text().splitlines()]
            self.assertEqual([(r["generation"], r.get("parent"), r.get("promoted")) for r in rows],
                             [(0, None, None), (1, 0, True), (2, 1, False), (3, 1, False)])
            self.assertEqual((summary["best"], summary["promoted"]), (1, [1]))
            self.assertEqual(launched, [
                ("merged-g0", 0), ("merged-g0", 2),                          # measure the start; it plays the replays
                ("merged-g1", 0), ("merged-g0", 1), ("merged-g1", 2),        # generation 1 beats it and takes over
                ("merged-g2", 0), ("merged-g1", 1),                          # generation 2 does not,
                ("merged-g1", 0), ("merged-g1", 2),                          # so generation 1 plays the next games and replays
                ("merged-g3", 0), ("merged-g1", 1),                          # generation 3, trained from generation 1 again
                ("merged-g1", 0), ("merged-g0", 1)])                         # the best against the first, on fresh games
            # Generation 3 came from different games than generation 2 did, though both started from generation 1.
            self.assertNotEqual((out / "g01/situations.jsonl").read_text(), (out / "g02/situations.jsonl").read_text())
            fresh = summary["best_versus_first_on_fresh_games"]
            self.assertGreater(fresh["trading"]["mean_difference"], 0.0)
            self.assertEqual(fresh["trading_new"], 0.0)                      # generation 1 does nothing
            self.assertLess(fresh["trading_old"], 0.0)
            # The summary's first-to-best change is about the model that was kept.
            self.assertAlmostEqual(summary["scripted_trading_change_first_to_last"]["mean_difference"],
                                   rows[1]["scripted"]["mean_trading_profit"] - rows[0]["scripted"]["mean_trading_profit"])
            self.assertTrue(any("generation 2 is dropped; generation 1 stays the best model" in line for line in lines), lines)
            self.assertTrue(any(line.startswith("The best model, generation 1, on") for line in lines), lines)
            self.assertFalse(Path(f"{merged}-g2").exists())                  # a dropped model's folder is removed
            self.assertTrue(Path(f"{merged}-g1").exists())
            for offset in range(3):
                self.assertFalse(server._ready(f"http://127.0.0.1:{port + offset}/v1"))

    def test_self_play_settings_are_checked(self):
        good = ["model.thinking=false", 'eval.after=["plain"]', "server.memory=0.45", "selfplay.generations=2",
                'train.init_from="runs/grpo/x/imitation"']
        config.load(None, good)
        for bad in ("model.thinking=true", "server.memory=0.85", "selfplay.games=1", "imitation.steps=3", "train.steps=0",
                    'eval.after=["plain","thinking"]', "selfplay.players_memory=0.4", "shifted_market.rounds=8"):
            with self.assertRaises(ValueError, msg=bad):
                config.load(None, good + [bad])

    def test_a_port_that_something_else_answers_on_is_not_taken_for_our_server(self):
        """On a rented pod port 8001 was a proxy to port 8000: the second server died on start-up while its
        port answered, and games meant to be between two models were one model against itself."""
        import socket
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "server.py").write_text(FAKE_SERVER)
            port = 28000 + (hash(str(folder)) % 1500)
            # 1. Something else is already listening: refuse, before starting anything.
            with socket.socket() as squatter:
                squatter.bind(("127.0.0.1", port))
                squatter.listen(1)
                with self.assertRaises(RuntimeError) as failure:
                    with server.serving([sys.executable, str(folder / "server.py"), str(port), "ours"], port=port, log=folder / "a.log"):
                        self.fail("a busy port was taken for a started server")
                self.assertIn("already in use", str(failure.exception))
            # 2. A server answers but says it loaded another model: refuse.
            other = FAKE_SERVER.replace('self.reply({"data": [{"id": "candidate"}]})',
                                        'self.reply({"data": [{"id": "candidate", "root": sys.argv[2]}]})')
            (folder / "named.py").write_text(other)
            with self.assertRaises(RuntimeError) as failure:
                with server.serving([sys.executable, str(folder / "named.py"), str(port + 1), "/models/old"], port=port + 1,
                                    log=folder / "b.log", start_seconds=30, model="/models/new"):
                    self.fail("the wrong model was accepted")
            self.assertIn("says it loaded /models/old, not /models/new", str(failure.exception))
            self.assertFalse(server._in_use(port + 1))                        # and it was stopped
            # 3. The right one is accepted.
            with server.serving([sys.executable, str(folder / "named.py"), str(port + 2), "/models/new"], port=port + 2,
                                log=folder / "c.log", start_seconds=30, model="/models/new") as url:
                self.assertEqual(server._serves(url), "/models/new")

    def test_a_server_that_dies_or_a_trainer_that_fails_stops_the_run(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            port = 20100 + (hash(str(folder)) % 500)
            cfg = config.load(None, SMALL + [f"server.port={port}", "server.start_seconds=20"])
            with self.assertRaises(RuntimeError) as failure:
                stages.run(cfg, 1, folder / "dead", launch=lambda model: [sys.executable, "-c", "print('out of memory'); raise SystemExit(3)"],
                           echo=lambda _: None)
            self.assertIn("out of memory", str(failure.exception))
            (folder / "server.py").write_text(FAKE_SERVER)
            with self.assertRaises(RuntimeError) as failure:
                stages.run(cfg, 1, folder / "broken", launch=lambda model: [sys.executable, str(folder / "server.py"), str(port), model],
                           train_command=[sys.executable, "-c", "raise SystemExit(7)"], echo=lambda _: None)
            self.assertIn("exit code 7", str(failure.exception))
            self.assertFalse(server._ready(f"http://127.0.0.1:{port}/v1"))
            self.assertFalse((folder / "broken/summary.json").exists())
            # What was scored before the failure is kept, and a rerun picks up from there.
            self.assertEqual(len((folder / "broken/eval.jsonl").read_text().splitlines()), 2)


if __name__ == "__main__":
    unittest.main()


try:
    import trl
except ImportError:                                    # only the trainer's own environment has it
    trl = None


@unittest.skipIf(trl is None, "trl is not installed in this environment")
class Trainer(unittest.TestCase):
    def test_training_steps_run_end_to_end_with_a_toy_model(self):
        from selfplay.exchange_grpo import trainer
        from selfplay.orderbook_lab.policy import _toy
        tokenizer, model = _toy(0)
        tokenizer.eos_token = "<|im_end|>"                                   # the toy tokenizer has no end-of-text token set
        model.generation_config.eos_token_id = tokenizer.eos_token_id
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        cfg = config.load(None, SMALL + ["model.thinking=false", "model.max_completion_tokens=16",
                                         "train.mask_truncated=false", "train.learning_rate=0.001"])
        lines = []
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            result = trainer.train(cfg, 1, out, model=model, processing_class=tokenizer, use_vllm=False,
                                   extra={"bf16": False, "use_cpu": True, "gradient_checkpointing": False,
                                          "log_completions": False}, echo=lines.append)
            self.assertEqual(result["steps"], 2)
            self.assertTrue((out / "adapter/adapter_config.json").exists())
            history = json.loads((out / "training.json").read_text())
            self.assertEqual([row["step"] for row in history], [1, 2])
            for row in history:
                self.assertIn("rewards/replay/mean", row)
                self.assertIn("answers/unfinished_share", row)
                self.assertEqual(row["reward"], row["reward"])                # not NaN
            self.assertTrue(any(line.startswith("step 2: reward") for line in lines))
            # Every linear layer of the language model gets an adapter, by whatever name, and the output layer none.
            adapters = next(line for line in lines if line.startswith("Adapters on"))
            for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                self.assertIn(name, adapters)
            self.assertNotIn("lm_head", adapters)
            saved = json.loads((out / "adapter/adapter_config.json").read_text())
            self.assertEqual(saved["r"], cfg.model.lora_rank)

    def test_imitation_learns_the_teachers_answers_with_a_toy_model(self):
        import torch
        from selfplay.exchange_grpo import imitation
        from selfplay.orderbook_lab.policy import _toy
        tokenizer, model = _toy(0)
        tokenizer.eos_token = "<|im_end|>"
        cfg = config.load(None, SMALL + ["model.thinking=false", "imitation.steps=30", "imitation.batch=2", "imitation.accumulate=2",
                                         "imitation.games=2", "imitation.per_game=4", "imitation.learning_rate=0.01",
                                         "imitation.warmup_steps=0"])
        self.assertTrue(cfg.imitation.checkpointing)                 # on by default: without it the real model ran out of memory
        # An example is the prompt as the model meets it in play, then the answer and the end-of-turn token;
        # only the answer is learned from.
        row = imitation.examples(cfg, 1)[0]
        item = imitation.encode(tokenizer, row["prompt"], row["answer"])
        opened = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        prompt_ids = tokenizer(opened, add_special_tokens=False)["input_ids"]
        self.assertEqual(item["input_ids"][:len(prompt_ids)], prompt_ids)
        self.assertEqual(item["labels"][:len(prompt_ids)], [-100] * len(prompt_ids))
        self.assertEqual(item["labels"][len(prompt_ids):], item["input_ids"][len(prompt_ids):])
        self.assertEqual(item["input_ids"][-1], tokenizer.eos_token_id)
        self.assertEqual(tokenizer.decode(item["input_ids"][len(prompt_ids):-1]), row["answer"])
        lines = []
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            result = imitation.train(cfg, 1, out, model=model, tokenizer=tokenizer, echo=lines.append,
                                     extra={"bf16": False, "use_cpu": True, "logging_steps": 5})
            self.assertEqual(result["steps"], 30)
            losses = [row["loss"] for row in result["history"]]
            # Adapters on a tiny random model fit slowly, but the loss must fall at every reading.
            self.assertEqual(losses, sorted(losses, reverse=True), losses)
            self.assertLess(losses[-1], losses[0] - 0.2, losses)
            self.assertTrue((out / "imitation/adapter_config.json").exists())
            self.assertEqual(len(json.loads((out / "imitation.json").read_text())), len(losses))
            self.assertTrue(any(line.startswith("8 imitation examples") for line in lines), lines)
            self.assertTrue(any(line.startswith("imitation step 30: loss") for line in lines), lines)
            moved = sum(float(p.detach().abs().sum()) for name, p in result["model"].named_parameters() if "lora_B" in name)
            self.assertGreater(moved, 0.0)
            self.assertTrue(result["model"].base_model.model.is_gradient_checkpointing)
        # A time limit ends the stage early and the adapter is still saved.
        tokenizer, model = _toy(0)
        tokenizer.eos_token = "<|im_end|>"
        hurried = config.load(None, SMALL + ["model.thinking=false", "imitation.steps=30", "imitation.batch=2", "imitation.games=2",
                                             "imitation.per_game=4", "imitation.max_minutes=0.000001"])
        with tempfile.TemporaryDirectory() as folder:
            result = imitation.train(hurried, 1, Path(folder), model=model, tokenizer=tokenizer, echo=lambda _: None,
                                     extra={"bf16": False, "use_cpu": True})
            self.assertEqual(result["steps"], 1)
            self.assertTrue((Path(folder) / "imitation/adapter_config.json").exists())
        del torch

    def test_a_time_limit_stops_training_early_and_still_saves_the_adapter(self):
        from selfplay.exchange_grpo import trainer
        from selfplay.orderbook_lab.policy import _toy
        tokenizer, model = _toy(0)
        tokenizer.eos_token = "<|im_end|>"
        model.generation_config.eos_token_id = tokenizer.eos_token_id
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        cfg = config.load(None, SMALL + ["model.thinking=false", "model.max_completion_tokens=16", "train.steps=3",
                                         "train.mask_truncated=false", "train.max_minutes=0.000001"])
        lines = []
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            result = trainer.train(cfg, 1, out, model=model, processing_class=tokenizer, use_vllm=False,
                                   extra={"bf16": False, "use_cpu": True, "gradient_checkpointing": False,
                                          "log_completions": False, "disable_tqdm": True}, echo=lines.append)
            self.assertEqual(result["steps"], 1)
            self.assertTrue(any(line.startswith("Stopping after 1 of 3 steps") for line in lines), lines)
            self.assertTrue((out / "adapter/adapter_config.json").exists())
            self.assertEqual(len(json.loads((out / "training.json").read_text())), 1)

    def test_answers_that_score_differently_move_the_adapter(self):
        """A random toy model only writes noise, which the game scores like a hold, so every answer to a
        situation ties and nothing should move. With a reward that tells its answers apart, the adapter must."""
        from selfplay.exchange_grpo import trainer
        from selfplay.orderbook_lab.policy import _toy

        def moved(reward):
            tokenizer, model = _toy(0)
            tokenizer.eos_token = "<|im_end|>"
            model.generation_config.eos_token_id = tokenizer.eos_token_id
            model.generation_config.pad_token_id = tokenizer.pad_token_id
            cfg = config.load(None, SMALL + ["model.thinking=false", "model.max_completion_tokens=16",
                                             "train.mask_truncated=false", "train.learning_rate=0.001"])
            with tempfile.TemporaryDirectory() as folder:
                result = trainer.train(cfg, 1, Path(folder), model=model, processing_class=tokenizer, use_vllm=False,
                                       reward=reward, echo=lambda _: None,
                                       extra={"bf16": False, "use_cpu": True, "gradient_checkpointing": False,
                                              "log_completions": False, "disable_tqdm": True})
                return sum(float(p.detach().abs().sum()) for name, p in result["trainer"].model.named_parameters()
                           if "lora_B" in name)

        def vowels(completions, **kwargs):
            return [float(sum(c[-1]["content"].lower().count(v) for v in "aeiou")) for c in completions]

        self.assertEqual(moved(None), 0.0)
        self.assertGreater(moved(vowels), 0.0)
