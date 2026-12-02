import contextlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from selfplay.duel import config, ladder, lang, text

try:
    import trl
except ImportError:                                    # only the trainer's own environment has it
    trl = None


class Language(unittest.TestCase):
    """The tiny language: what it runs prints what Python prints, and everything else is refused."""

    def test_a_program_prints_what_python_prints_for_the_same_text(self):
        for source in ("a = 3\nb = a and 0 or 7\nprint(b if a < b <= 7 else -b)",
                       "print(min(3, 5, 1) + max(2, 9) - abs(-4) + -7 // 2 + -7 % 3)",
                       "x = 9\nn = 0\nwhile x > 1 and not n > 6:\n    x = x // 2 if x % 2 == 0 else x * 3 + 1\n    n += 1\nprint(x * 10 + n)",
                       "t = 0\nfor i in range(10, 0, -3):\n    for j in range(i % 4):\n        t += i * j\n    if t > 20:\n        t -= 7\n    elif t == 0:\n        pass\n    else:\n        t *= 2\nprint(t + True)",
                       *(program.source for _, program in ladder.fixed(6, ladder.TOP)), *(program.source for program in text.SEEDS)):
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                exec(source, {})                                               # our own text, never a model's
            self.assertEqual(lang.check(source).output, int(printed.getvalue()), source)

    def test_a_program_reports_its_size_and_a_key_that_ignores_names_and_layout(self):
        source = "x = 7\ntotal = 0\nfor i in range(1, 5):\n    if (x + i) % 2 == 0:\n        total += i * x   # a comment\n    else:\n        total -= 1\nprint(total)\n"
        program = lang.check(source)
        self.assertEqual((program.output, program.steps, program.statements, program.depth), (26, 16, 7, 2))
        self.assertEqual(program.source, lang.check(program.source).source)                    # one spelling per program
        renamed = "y=7\ns=0\nfor k in range(1,5):\n  if (y+k)%2==0:\n    s+=k*y\n  else:\n    s-=1\nprint(s)"
        self.assertEqual(lang.check(renamed).key, program.key)
        self.assertNotEqual(lang.check(source.replace("x = 7", "x = 8")).key, program.key)

    def test_everything_outside_the_language_is_refused_before_or_while_it_runs(self):
        refused = {"import os\nprint(1)": "not in the language", "def f():\n    return 1\nprint(f())": "not in the language",
                   "print(7 / 2)": "not in the language", "print(2 ** 5)": "not in the language", "x = [1, 2]\nprint(x[0])": "not in the language",
                   "x = 3\nprint(x.real)": "not in the language", "a, b = 1, 2\nprint(a)": "not in the language",
                   "for i in range(3):\n    break\nprint(1)": "not in the language", "x = range(3)\nprint(1)": "not in the language",
                   "print(1, end='')": "not in the language", "print = 3\nprint(print)": "not in the language", "x = 3\nx\nprint(x)": "not in the language",
                   "print(len(3))": "not in the language", "print('a')": "number", "print(1000)": "number", "print(1.5)": "number",
                   "print(1)\nprint(2)": "print", "print(1)\nx = 2": "print", "x = 1": "print", "print(3 > 2)": "print", "print(1, 2)": "print",
                   "if 0:\n    print(1)\nprint(2)": "print",
                   "print(x)": "unknown name", "x += 1\nprint(x)": "unknown name",
                   "x = 1\nwhile x > 0:\n    x += 1\nprint(x)": "runs too long", "x = 99\nfor i in range(9):\n    x *= 99\nprint(x)": "number too large",
                   "print(5 // (3 - 3))": "division by zero", "x = 4\nx %= 0\nprint(x)": "division by zero",
                   "t = 0\nfor i in range(1, 9, 0):\n    t += 1\nprint(t)": "range", "x = = 3": "not Python", "": "empty",
                   "\n".join(f"x{i} = {i}" for i in range(20)) + "\nprint(x1)": "too long", "print(" + "1 + " * 400 + "1)": "too long"}
        for source, reason in refused.items():
            with self.assertRaises(lang.Refused, msg=source) as caught:
                lang.check(source)
            self.assertEqual(caught.exception.reason, reason, source)
        # A branch that is never taken is still checked: nothing unknown hides in dead code.
        with self.assertRaises(lang.Refused):
            lang.check("x = 1\nif x > 5:\n    import os\nprint(x)")


class Ladder(unittest.TestCase):
    def test_the_ladder_is_the_same_every_time_and_its_levels_stay_apart(self):
        rungs = ladder.fixed(12)
        self.assertEqual(rungs, ladder.fixed(12))
        self.assertEqual(rungs[:6], [rung for rung in ladder.fixed(6) if rung[0] == 1])            # a longer ladder extends a shorter one
        self.assertEqual([level for level, _ in rungs], [level for level in range(1, 11) for _ in range(12)])
        self.assertEqual(len({program.key for _, program in rungs}), 120)
        for level, program in rungs:
            low, high = ladder.STEPS[level]
            self.assertTrue(low <= program.steps <= high, (level, program.steps))
        mean_steps = [sum(program.steps for rung, program in rungs if rung == level) / 12 for level in range(1, 11)]
        self.assertEqual(mean_steps[:9], sorted(mean_steps[:9]))                                   # longer to run, level by level, up to the ninth
        self.assertGreater(len({program.output for _, program in rungs}), 60)                      # no answer to guess
        # The upper ladder comes after the first ten levels and leaves them as they were; its programs run longer still.
        upper = ladder.fixed(12, ladder.TOP)
        self.assertEqual(upper[:120], rungs)
        self.assertEqual([level for level, _ in upper[120:]], [level for level in range(11, 16) for _ in range(12)])
        self.assertEqual(len({program.key for _, program in upper}), 180)
        for level, program in upper[120:]:
            low, high = ladder.STEPS[level]
            self.assertTrue(80 <= low <= program.steps <= high <= lang.MAX_STEPS and program.statements <= lang.MAX_STATEMENTS, (level, program.steps))
        avoided = ladder.make(4, random.Random(1), avoid={ladder.make(4, random.Random(1)).key})
        self.assertNotEqual(avoided.key, ladder.make(4, random.Random(1)).key)


class Text(unittest.TestCase):
    def test_the_prompts_show_programs_and_the_replies_are_read_strictly(self):
        asked = text.challenge([text.SEEDS[1].source, text.SEEDS[5].source])
        self.assertIn(text.SEEDS[1].source, asked)
        self.assertIn(text.SEEDS[5].source, asked)
        self.assertIn(f"none above {lang.MAX_LITERAL}", asked)
        self.assertIn(text.SEEDS[2].source, text.solve(text.SEEDS[2].source))
        self.assertEqual(len({program.key for program in text.SEEDS}), len(text.SEEDS))
        self.assertFalse({program.key for program in text.SEEDS} & {program.key for _, program in ladder.fixed(40)})
        self.assertEqual(text.program_of("Here:\n```python\nx = 1\nprint(x)\n```\nDone."), "x = 1\nprint(x)\n")
        self.assertEqual(text.program_of("```\nprint(3)\n```"), "print(3)\n")
        self.assertEqual(text.program_of("```python\nprint(1)\n```\n```python\nprint(2)\n```"), "print(1)\n")
        self.assertIsNone(text.program_of("print(3)"))
        self.assertIsNone(text.program_of("```python\nprint(3)"))                                  # never closed: it ran out of room
        read = {"a\nAnswer: 42": (42, True), "Answer: **-7**": (-7, True), "answer = 1,204.": (1204, True), "Answer: `13`": (13, True),
                "Answer: 3\nno, wait\nAnswer: 5": (5, True), "**Answer:** 9": (9, True), "Answer: twelve": (None, True), "It prints 12.": (None, False)}
        for reply, expected in read.items():
            self.assertEqual(text.answer_of(reply), expected, reply)


class Settings(unittest.TestCase):
    def test_settings_are_checked(self):
        cfg = config.load(None, [])
        self.assertEqual((cfg.train.challenger, config.prompts_per_step(cfg), cfg.model.thinking, cfg.model.max_completion_tokens), ("latest", 20, False, 512))
        self.assertEqual(config.prompts_per_step(config.load(None, ['train.challenger="frozen"'])), 14)
        for bad in ('train.challenger="solver"', "train.answers=1", "train.solver_prompts=0", "train.challenger_prompts=0", "train.solver_samples=1",
                    "train.pool=3", "measure.per_level=0", "measure.levels=16", "model.thinking=true", "train.nonsense=1"):
            with self.assertRaises(ValueError, msg=bad):
                config.load(None, [bad])


class Scoring(unittest.TestCase):
    def test_a_program_is_worth_most_when_it_is_solved_half_the_time_and_practice_goes_there(self):
        from selfplay.duel.run import Pool, frontier, read
        self.assertEqual([frontier(share) for share in (0.0, 0.25, 0.5, 0.75, 1.0)], [0.0, 0.75, 1.0, 0.75, 0.0])
        self.assertEqual(read("```python\nprint(2 + 3)\n```").output, 5)
        self.assertEqual((read("print(2 + 3)"), read("```python\nimport os\nprint(1)\n```")), ("no program block", "not in the language"))
        pool, rng = Pool(keep=30), random.Random(0)
        programs = [lang.check(f"x = {index}\nprint(x + 1)") for index in range(40)]
        for index, program in enumerate(programs):
            pool.add(program, 0.5 if index >= 30 else 1.0, step=index, author="challenger")
        self.assertEqual([entry["key"] for entry in pool.recent()], [program.key for program in programs[10:]])
        drawn = [entry for _ in range(200) for entry in pool.draw(rng, 5)]
        self.assertTrue(all(entry["born"] >= 10 for entry in drawn))                               # only the recent pool
        self.assertGreater(sum(entry["share"] == 0.5 for entry in drawn) / len(drawn), 0.8)        # mostly what is solved some of the time
        self.assertTrue(any(entry["share"] == 1.0 for entry in drawn))                             # and a little of the rest
        self.assertEqual(len({entry["key"] for entry in pool.draw(rng, 30)}), 30)                  # different programs while there are enough
        self.assertEqual(len(pool.draw(rng, 45)), 45)
        pool.mark(programs[35].key, 1.0)
        self.assertEqual((pool.known[programs[35].key]["share"], pool.known[programs[35].key]["asked"]), (0.75, 1))
        self.assertEqual(len(pool.examples(rng)), 2)
        for floor, low, high in ((0.05, 0.0, 0.2), (5.0, 0.35, 0.65)):         # a higher floor: more of the always and never solved
            other = Pool(keep=40, floor=floor)
            for index, program in enumerate(programs):
                other.add(program, 0.5 if index >= 20 else 0.0, step=index, author="challenger")
            drawn = [entry for _ in range(200) for entry in other.draw(rng, 5)]
            self.assertTrue(low <= sum(entry["share"] == 0.0 for entry in drawn) / len(drawn) <= high, floor)
        shown = [source for _ in range(200) for source in pool.examples(rng, at_the_edge=True)]
        self.assertGreater(sum(pool.known[lang.check(source).key]["share"] != 1.0 for source in shown) / len(shown), 0.8)
        # A program always or never solved stays on record, so that it is not written again, and out of practice.
        trivial = lang.check("print(1 + 1)")
        pool.add(trivial, 1.0, step=41, author="challenger", practise=False)
        self.assertIn(trivial.key, pool.known)
        self.assertNotIn(trivial.key, {entry["key"] for entry in pool.recent()})
        self.assertEqual((len(pool.entries), len(pool.practice)), (41, 40))


@unittest.skipIf(trl is None, "trl is not installed in this environment")
class Training(unittest.TestCase):
    def toy(self):
        from selfplay.orderbook_lab.policy import _toy
        tokenizer, model = _toy(0)
        tokenizer.eos_token = "<|im_end|>"
        model.generation_config.eos_token_id = tokenizer.eos_token_id
        model.generation_config.pad_token_id = tokenizer.pad_token_id
        return tokenizer, model

    def duel(self, *settings):
        """A run with the toy model. It writes noise, so reading its replies is stood in for: a challenger reply
        "is" the next program of a stream (or no program), and a solver reply "says" 7 or 8 at random; half of
        the stream's programs print 7. One program of the ladder is in the stream too."""
        from selfplay.duel import run as duel
        tokenizer, model = self.toy()
        chance = random.Random(3)
        rung = ladder.fixed(2)[5][1]

        def programs():
            yield rung
            while True:
                a, b = chance.randint(0, 20), chance.randint(0, 20)
                yield lang.check(f"x = {a}\ny = {b}\nprint(x + y + {chance.choice([7, 30]) - a - b})")
        written = programs()
        cfg = config.load(None, ["model.max_completion_tokens=12", "train.answers=2", "train.challenger_prompts=2", "train.solver_prompts=3",
                                 "train.solver_samples=4", "train.start_pool=6", "train.pool=20", "train.learning_rate=0.01", "measure.every=2",
                                 "measure.per_level=2", "measure.proposals=4", *settings])
        lines: list[str] = []
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(duel, "read", lambda reply: next(written) if chance.random() < 0.75 else "not Python"), \
                mock.patch.object(duel.text, "answer_of", lambda reply: (chance.choice([7, 8]), True)), \
                mock.patch.object(duel, "model_sampler", lambda model, tokenizer: lambda prompts, **_: [
                    {"text": "noise", "tokens": 3, "finished": True} for _ in prompts]):
            out = Path(folder)
            summary = duel.run(cfg, 1, out, model=model, tokenizer=tokenizer, use_vllm=False, echo=lines.append,
                               extra={"bf16": False, "use_cpu": True, "gradient_checkpointing": False})
            files = {path.name for path in out.iterdir()}
            curve = [json.loads(line) for line in (out / "curve.jsonl").read_text().splitlines()]
            steps = json.loads((out / "steps.json").read_text())
            pool = [json.loads(line) for line in (out / "pool.jsonl").read_text().splitlines()]
        return summary, curve, steps, pool, files, lines, rung

    def test_self_play_practises_on_programs_written_during_training(self):
        summary, curve, steps, pool, files, lines, rung = self.duel("train.steps=6")
        self.assertEqual([row["step"] for row in curve], [0, 2, 4, 6])
        self.assertEqual([step["wrote"] for step in steps], [4] * 6)                              # 2 challenger prompts, 2 answers each
        self.assertTrue(all(1 <= step["programs_practised"] <= 3 for step in steps))
        authors = [entry["author"] for entry in pool]
        self.assertEqual((authors.count("seed"), authors.count("start")), (8, 6))
        self.assertEqual(authors.count("challenger"), sum(step["new_programs"] for step in steps))
        self.assertGreater(authors.count("challenger"), 6)
        # The point of the design: a program the challenger wrote during training is later put to the solver as practice.
        self.assertTrue(any(entry["author"] == "challenger" and entry["asked"] for entry in pool), [e["asked"] for e in pool])
        self.assertEqual(len({entry["key"] for entry in pool}), len(pool))                         # no program twice
        self.assertNotIn(rung.key, {entry["key"] for entry in pool})                               # the ladder is never practised on
        self.assertTrue(all(entry["born"] >= 1 for entry in pool if entry["author"] == "challenger"))
        # Only programs solved some of the time are practised on; the ones always or never solved are only kept on record.
        mine = [entry for entry in pool if entry["author"] == "challenger"]
        self.assertTrue(all(entry["practised"] == (0.0 < entry["first_share"] < 1.0) for entry in mine))
        self.assertTrue(all(not entry["asked"] for entry in mine if not entry["practised"]))
        self.assertTrue(any(not entry["practised"] for entry in mine) and any(entry["practised"] for entry in mine))
        self.assertTrue(all(row["pool"]["practised_on"] == 14 + sum(e["practised"] and e["born"] <= row["step"] for e in mine) for row in curve))
        # Programs that print 7 are solved about half the time by the stand-in, the others never; the pool knows which.
        sevens = [entry["first_share"] for entry in pool if entry["output"] == 7 and entry["author"] != "seed"]
        self.assertTrue(all(entry["first_share"] == 0.0 for entry in pool if entry["output"] != 7 and entry["author"] != "seed"))
        self.assertGreater(sum(sevens) / len(sevens), 0.25)
        for row in curve:
            self.assertEqual(set(row["ladder"]["by_level"]), {str(level) for level in range(1, 11)})
            self.assertEqual(len(row["ladder"]["right"]), 20)
            self.assertEqual(row["challenger"]["asked"], 4)
            self.assertEqual(row["pool"]["size"], 14 + row["pool"]["from_the_challenger"])
        self.assertEqual([row["pool"]["from_the_challenger"] for row in curve][0], 0)
        self.assertGreaterEqual(files, {"config.json", "ladder.json", "curve.jsonl", "pool.jsonl", "samples.jsonl", "steps.json", "summary.json",
                                         "adapter", "ladder-replies-0000.jsonl", "ladder-replies-0006.jsonl"})
        self.assertEqual((summary["challenger"], summary["steps"], summary["measurements"]), ("latest", 6, 4))
        self.assertTrue(any(line.startswith("Before training the model wrote 6 new programs") for line in lines), lines)
        self.assertEqual(lines[-1], "Run complete.")

    def test_the_control_practises_only_on_the_pool_written_before_training(self):
        summary, curve, steps, pool, files, lines, rung = self.duel("train.steps=3", 'train.challenger="frozen"', "measure.every=3")
        self.assertEqual([step["wrote"] for step in steps], [0] * 3)
        self.assertEqual({entry["author"] for entry in pool}, {"seed", "start"})
        self.assertEqual([row["pool"]["size"] for row in curve], [14, 14])
        self.assertTrue(any(entry["asked"] for entry in pool))
        self.assertEqual(summary["challenger"], "frozen")

    def test_a_run_with_no_steps_is_one_measurement(self):
        summary, curve, steps, pool, files, lines, rung = None, None, None, None, None, None, None
        from selfplay.duel import run as duel
        tokenizer, model = self.toy()
        cfg = config.load(None, ["model.max_completion_tokens=12", "train.steps=0", "train.answers=2", "train.solver_prompts=3", "train.pool=20",
                                 "train.start_pool=4", "train.solver_samples=2", "measure.per_level=1", "measure.proposals=2"])
        with tempfile.TemporaryDirectory() as folder:
            summary = duel.run(cfg, 1, Path(folder), model=model, tokenizer=tokenizer, use_vllm=False, echo=lambda _: None,
                               extra={"bf16": False, "use_cpu": True, "gradient_checkpointing": False})
            self.assertEqual((summary["steps"], summary["measurements"]), (0, 1))
            self.assertFalse((Path(folder) / "adapter").exists())

    def test_a_saved_adapter_is_measured_again_without_training(self):
        from selfplay.duel import run as duel
        common = ["model.max_completion_tokens=12", "train.answers=2", "train.solver_prompts=3", "train.pool=20", "train.solver_samples=2",
                  "train.learning_rate=0.01", 'train.challenger="frozen"', "measure.per_level=1", "measure.proposals=0"]
        toy_settings = {"bf16": False, "use_cpu": True, "gradient_checkpointing": False}
        asked: list[tuple[bool, str]] = []
        real = duel.battery.ask

        def ask(questions, sample, *, thinking, lead="", **more):
            asked.append((thinking, lead))
            return real(questions, sample, thinking=thinking, lead=lead, **more)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(duel.battery, "ask", ask):
            first, second, lines = Path(folder) / "trained", Path(folder) / "measured", []
            tokenizer, model = self.toy()
            trained = duel.run(config.load(None, common + ["train.steps=1", "train.start_pool=4", "measure.every=1"]), 1, first, model=model,
                               tokenizer=tokenizer, use_vllm=False, echo=lambda _: None, extra=toy_settings)
            # A second run starts from the adapter the first one saved, writes no pool, trains nothing, and measures it once,
            # the battery with the reasoning channel on.
            # The toy model's one step moves nothing (its answers are noise), so the saved file is given B matrices that
            # a fresh adapter cannot have.
            from safetensors.torch import load_file, save_file
            saved = load_file(str(first / "adapter" / "adapter_model.safetensors"))
            saved = {name: value + 0.5 if "lora_B" in name else value for name, value in saved.items()}
            save_file(saved, str(first / "adapter" / "adapter_model.safetensors"))
            tokenizer, model = self.toy()
            start = f"train.init_from={json.dumps(str(first / 'adapter'))}"
            hard = [duel.battery.bbh_question("navigate", "Take 2 steps. Turn around. Take 2 steps. Do you return to the start?", "Yes"),
                    duel.battery.bbh_question("object_counting", "I have a flute and two lamps. How many objects do I have?", "3")]
            measured = duel.run(config.load(None, common + ["train.steps=0", "train.start_pool=0", start, "battery.per_family=1", "battery.bbh=1",
                                                              "measure.battery_thinking=true", "measure.levels=12"]), 2, second, model=model,
                                tokenizer=tokenizer, use_vllm=False, echo=lines.append, extra=toy_settings, hard=hard)
            adapter = lambda run: {name: value.detach() for name, value in run["trainer"].model.named_parameters() if "lora_" in name}   # noqa: E731
            before, after = adapter(trained), adapter(measured)
            self.assertEqual(set(before), set(after))
            self.assertEqual(len(saved), len(after))
            self.assertTrue(all(bool((before[name] + (0.5 if "lora_B" in name else 0.0) == after[name]).all()) for name in before))
            self.assertTrue(any(line.startswith("Starting from the adapter in") for line in lines), lines)
            curve = [json.loads(line) for line in (second / "curve.jsonl").read_text().splitlines()]
            self.assertEqual([row["step"] for row in curve], [0])
            self.assertEqual((measured["steps"], measured["measurements"], curve[0]["pool"]["size"]), (0, 1, 8))   # only the hand-written programs
            self.assertEqual(asked, [(True, "")])
            self.assertEqual(curve[0]["battery"]["questions"], 9 + 2)                                 # one of each generated family, and the two given
            self.assertEqual(set(curve[0]["battery"]["by_group"]), {"bbh", "control", "decisions", "probability"})
            self.assertEqual(set(curve[0]["ladder"]["by_level"]), {str(level) for level in range(1, 13)})   # two levels of the upper ladder too
            self.assertFalse((second / "adapter").exists())

    def test_the_words_before_a_battery_question_can_be_set(self):
        from selfplay.duel import run as duel
        common = ["model.max_completion_tokens=12", "train.steps=0", "train.start_pool=0", "train.answers=2", "train.solver_prompts=3",
                  "train.pool=20", "train.solver_samples=2", "measure.per_level=1", "measure.proposals=0", "battery.per_family=1"]
        asked: list[tuple[bool, str]] = []
        real = duel.battery.ask

        def ask(questions, sample, *, thinking, lead="", **more):
            asked.append((thinking, lead))
            return real(questions, sample, thinking=thinking, lead=lead, **more)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(duel.battery, "ask", ask):
            for name, settings in (("usual", []), ("careful", ['measure.battery_lead="Take your time. "'])):
                tokenizer, model = self.toy()
                duel.run(config.load(None, common + settings), 1, Path(folder) / name, model=model, tokenizer=tokenizer, use_vllm=False,
                         echo=lambda _: None, extra={"bf16": False, "use_cpu": True, "gradient_checkpointing": False})
        self.assertEqual(asked, [(False, duel.battery.BRIEF), (False, "Take your time. ")])

    def test_the_control_can_start_its_pool_from_a_file_of_programs(self):
        rung = ladder.fixed(2)[5][1]
        rows = [{"source": "a = 3\nprint(a + 4)", "output": 7}, {"level": 2, "source": "print(2 + 5)"}, {"source": "b = 10\nprint(b * 3)"},
                {"source": "a = 3\nprint(a + 4)"}, {"source": rung.source}]                  # the last two: a repeat, and a ladder program
        with tempfile.TemporaryDirectory() as folder:
            listed = Path(folder) / "pool.json"
            listed.write_text(json.dumps(rows))
            summary, curve, steps, pool, files, lines, _ = self.duel('train.challenger="frozen"', "train.start_pool=0", "train.steps=4",
                                                                     f"train.pool_from={json.dumps(str(listed))}")
            with self.assertRaises(ValueError):                                # self-play practises only its newest programs
                config.load(None, [f"train.pool_from={json.dumps(str(listed))}"])
        taken = [entry for entry in pool if entry["author"] == "given"]
        self.assertEqual(sorted(entry["output"] for entry in taken), [7, 7, 30])
        self.assertEqual({entry["author"] for entry in pool}, {"seed", "given"})
        self.assertEqual(summary["start_pool"]["given"], {"listed": 5, "added": 3})
        self.assertNotIn(rung.key, {entry["key"] for entry in pool})
        self.assertTrue(all(entry["born"] == 0 and entry["practised"] for entry in taken))
        self.assertEqual({entry["first_share"] for entry in taken if entry["output"] == 30}, {0.0})   # the stand-in never says 30
        self.assertTrue(any(entry["asked"] for entry in taken), [entry["asked"] for entry in taken])   # and they are practised on
        self.assertTrue(any("The pool takes 3 of the 5 programs" in line for line in lines), lines[:6])
        self.assertEqual(len(steps), 4)

    def test_programs_from_a_file_can_be_asked_in_place_of_the_ladder(self):
        from selfplay.duel import run as duel
        common = ["model.max_completion_tokens=12", "train.steps=0", "train.start_pool=0", "train.answers=2", "train.solver_prompts=3",
                  "train.pool=20", "train.solver_samples=2", "measure.proposals=0", "battery.per_family=0", "battery.standard=0"]
        rows = [{"level": 3, "source": "a = 4\nprint(a * 5)", "output": 20}, {"level": 3, "source": "print(7 - 2)"},
                {"level": 21, "source": "t = 0\nfor i in range(3):\n    t += i\nprint(t)", "output": 3}]
        with tempfile.TemporaryDirectory() as folder:
            listed = Path(folder) / "programs.json"
            listed.write_text(json.dumps(rows))
            self.assertEqual([(level, program.output) for level, program in duel.given(listed)], [(3, 20), (3, 5), (21, 3)])
            tokenizer, model = self.toy()
            duel.run(config.load(None, common + [f"measure.programs_from={json.dumps(str(listed))}"]), 1, Path(folder) / "asked", model=model,
                     tokenizer=tokenizer, use_vllm=False, echo=lambda _: None, extra={"bf16": False, "use_cpu": True, "gradient_checkpointing": False})
            asked = json.loads((Path(folder) / "asked" / "ladder.json").read_text())
            self.assertEqual([(row["level"], row["output"]) for row in asked], [(3, 20), (3, 5), (21, 3)])
            curve = [json.loads(line) for line in (Path(folder) / "asked" / "curve.jsonl").read_text().splitlines()]
            self.assertEqual(set(curve[0]["ladder"]["by_level"]), {"3", "21"})
            self.assertEqual(len(curve[0]["ladder"]["right"]), 3)
            listed.write_text(json.dumps([{"level": 1, "source": "print(2 + 2)", "output": 5}]))
            with self.assertRaises(ValueError):
                duel.given(listed)                                             # the file's answer is never taken on trust


if __name__ == "__main__":
    unittest.main()
