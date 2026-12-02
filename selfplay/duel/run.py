"""The duel: one model writes tiny programs and works out what they print, each role training the other.

    python -m selfplay.duel run CONFIG.toml --seed 1

The question this run is built to answer: can self-play keep making a model better at something, where the
something is measured exactly and was never trained on?

One process, one model, two prompts. As **challenger** the model is asked for a program in a tiny language
(``lang.py``); as **solver** it is shown a program and asked what it prints. A program is checked and run
by the language's own interpreter, so every solver answer is marked exactly and nothing a model writes is
executed as code.

At each step the trainer samples answers to some challenger prompts and some solver prompts:

- a solver answer scores 1 when its number is what the program prints, otherwise 0;
- a challenger answer that is a new valid program is put to the solver ``train.solver_samples`` times and
  scores 4p(1-p), where p is the share of those answers that are right: nothing for a program the solver
  always or never gets right, most for one it gets right half the time. One that is no valid program, or
  repeats a known one, scores nothing too (``train.refused_cost`` can put it below zero; that made writing
  trivial programs the safe choice, and the first run collapsed into them: docs/duel.md).

A new program that was solved some of the time, neither always nor never, joins the practice pool, and the
solver's prompts are drawn from the recent pool, mostly from programs it still gets right only some of the
time. The challenger's prompts show it two programs from the same edge. So what the solver practises on is
what the challenger has learned to write, and the challenger is paid to keep that at the edge of what the
solver can do.

``train.challenger = "frozen"`` is the control: no challenger prompts, and practice is drawn only from the
pool that the untrained model wrote before the first step (both settings start by writing that pool). It
separates self-play from practice on a fixed set of problems. With ``train.pool_from`` the control's pool also
takes the programs in a file, for practice on what other runs' challengers wrote.

Every ``measure.every`` steps, and before the first step:

- the ladder (``ladder.py``): fixed programs at ten levels, written by a generator, never trained on;
- what the challenger writes now, from fixed example programs: how often it is a valid program, how long
  the programs run, and how often the solver gets them right;
- the pool; and optionally the battery of unrelated questions (``selfplay/battery``).

``train.init_from`` starts from an adapter an earlier run saved. With ``train.steps = 0`` nothing is trained
and the run is one measurement of that adapter (or, without ``init_from``, of the untrained model): the way
to ask a saved model again with more room for its answers, or with its reasoning channel on
(``measure.battery_thinking``).

Written to the output folder: config.json, ladder.json, curve.jsonl (one line per measurement), pool.jsonl
(every program written, with how often it was solved), samples.jsonl, ladder-replies-NNNN.jsonl, adapter/
and summary.json.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import json
import os
from pathlib import Path
import random
import time
from typing import Any

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")   # see selfplay/exchange_grpo/trainer.py

from selfplay.battery import score as battery  # noqa: E402
from selfplay.battery.sampling import engine_sampler, model_sampler  # noqa: E402

from . import ladder, lang, text  # noqa: E402
from .config import Config, prompts_per_step  # noqa: E402


def frontier(share: float) -> float:
    """What a program is worth to the challenger when the solver gets it right this share of the time: nothing
    at never and at always, 1 at half."""
    return 4.0 * share * (1.0 - share)


def read(reply: str) -> lang.Program | str:
    """The program in a challenger's reply, or the reason it holds none."""
    source = text.program_of(reply)
    if source is None:
        return "no program block"
    try:
        return lang.check(source)
    except lang.Refused as refused:
        return refused.reason


def given(path: str | Path) -> list[tuple[int, lang.Program]]:
    """Programs from a file, to ask in place of the ladder or to start the pool with, each with the level the file
    gives it (0 where it gives none). Every one is parsed and run again by ``lang.check``, so the answer it is
    marked against is ours, not the file's."""
    rungs = []
    for row in json.loads(Path(path).read_text()):
        program = lang.check(row["source"])
        if "output" in row and row["output"] != program.output:
            raise ValueError(f"{path}: a program is recorded as printing {row['output']} and prints {program.output}")
        rungs.append((int(row.get("level", 0)), program))
    if not rungs:
        raise ValueError(f"{path} holds no programs")
    return rungs


class Pool:
    """The programs written so far, each with the share of solver answers that got it right."""

    def __init__(self, keep: int, floor: float = 0.05):
        self.keep = keep                                        # practice is drawn from this many of the newest worth practising
        self.floor = floor                                      # the weight in a draw of a program always or never got right
        self.entries: list[dict[str, Any]] = []                 # every program written, so that none is written twice
        self.known: dict[str, dict[str, Any]] = {}
        self.practice: list[dict[str, Any]] = []                # those worth practising on, oldest first

    def add(self, program: lang.Program, share: float, step: int, author: str, practise: bool = True) -> None:
        """Record a program. ``practise`` says whether it joins the practice pool: a program the solver always or
        never gets right is kept on record (it must not be written again) and left out of practice."""
        entry = {"source": program.source, "output": program.output, "steps": program.steps, "statements": program.statements,
                 "depth": program.depth, "key": program.key, "share": share, "first_share": share, "asked": 0, "born": step,
                 "author": author, "practised": practise}
        self.entries.append(entry)
        self.known[program.key] = entry
        if practise:
            self.practice.append(entry)

    def mark(self, key: str, share: float) -> None:
        """The solver was just practised on this program and got this share right: move its figure halfway there."""
        entry = self.known.get(key)
        if entry is not None:
            entry["share"] += (share - entry["share"]) / 2
            entry["asked"] += 1

    def recent(self) -> list[dict[str, Any]]:
        return self.practice[-self.keep:]

    def draw(self, rng: random.Random, count: int) -> list[dict[str, Any]]:
        """``count`` programs to practise on, different ones while there are enough: mostly those the solver gets
        right some of the time, with a little of everything so that a figure that has gone stale is refreshed."""
        recent = self.recent()
        ranked = sorted(recent, key=lambda entry: rng.random() ** (1.0 / (frontier(entry["share"]) + self.floor)), reverse=True)
        return [ranked[index % len(ranked)] for index in range(count)]

    def examples(self, rng: random.Random, count: int = 2, at_the_edge: bool = False) -> list[str]:
        """Programs to show the challenger: any of the recent pool, or with ``at_the_edge`` drawn as practice is,
        mostly from those the solver now gets right only some of the time."""
        chosen = self.draw(rng, count) if at_the_edge else rng.sample(self.recent(), count)
        return [entry["source"] for entry in chosen]


def run(cfg: Config, seed: int, out: str | Path, *, model: Any = None, tokenizer: Any = None, use_vllm: bool = True,
        extra: dict[str, Any] | None = None, standard: list[Any] | None = None, hard: list[Any] | None = None,
        echo=print) -> dict[str, Any]:
    """Train and measure. ``model`` and ``tokenizer`` replace the configured model (a tiny one, for tests),
    ``extra`` overrides trainer settings, and ``standard`` and ``hard`` the benchmark questions (GSM8K and
    BIG-Bench Hard), so tests need no network."""
    import datasets
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    out, t, m, b = Path(out), cfg.train, cfg.model, cfg.battery
    if (out / "summary.json").exists():
        echo(f"{out} already has a finished run; choose another --out or delete it to rerun.")
        return json.loads((out / "summary.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"config": cfg.to_dict(), "seed": seed}, indent=2, sort_keys=True))
    started = time.time()
    self_play = t.challenger == "latest"
    rng = random.Random(seed)
    rungs = given(cfg.measure.programs_from) if cfg.measure.programs_from else ladder.fixed(cfg.measure.per_level, cfg.measure.levels)
    rung_levels = len({level for level, _ in rungs})
    kept_out = {program.key for _, program in rungs}            # the ladder is the measure: never practised on
    (out / "ladder.json").write_text(json.dumps([{"level": level, "source": program.source, "output": program.output,
                                                  "steps": program.steps} for level, program in rungs], indent=1))
    pool = Pool(t.pool if self_play else 10 ** 9, t.floor)
    for program in text.SEEDS:
        pool.add(program, 0.5, 0, "seed")
    echo(f"The duel, {'self-play: the model writes the programs it practises on' if self_play else 'control: practice only on the pool written before training'}; "
         f"each step {t.challenger_prompts if self_play else 0} challenger and {t.solver_prompts} solver prompts, {t.answers} answers each; "
         f"the ladder has {len(rungs)} programs at {rung_levels} levels"
         + (f", read from {cfg.measure.programs_from}" if cfg.measure.programs_from else ""))

    questions = battery.generate(b.seed, b.per_family, **({"version": b.version} if b.version != 1 else {})) if b.per_family else []
    if b.standard:
        try:
            questions += standard if standard is not None else battery.standard_questions(b.standard)
        except Exception as error:                              # no network, no library: the generated questions still stand
            echo(f"GSM8K could not be loaded ({type(error).__name__}); the battery runs without it")
    if b.bbh:
        try:
            questions += hard if hard is not None else battery.bbh_questions(b.bbh)
        except Exception as error:
            echo(f"BIG-Bench Hard could not be loaded ({type(error).__name__}: {error}); the battery runs without it")
    groups = battery.group_indexes(questions)
    if questions:
        (out / "questions.json").write_text(json.dumps([{"family": q.family, "prompt": q.prompt, "answer": q.answer, "kind": q.kind,
                                                         "template": getattr(q, "template", "")} for q in questions], indent=1))
        echo(f"Battery: {len(questions)} questions (" + ", ".join(f"{len(i)} {g}" for g, i in groups.items()) + ")")

    holder: dict[str, Any] = {"last": {}}
    curve: list[dict[str, Any]] = []
    steps_log: list[dict[str, Any]] = []
    mean = lambda values: sum(values) / len(values) if values else float("nan")   # noqa: E731

    def marks(programs: list[lang.Program], samples: int, *, temperature: float = 1.0,
              answer_seed: int | None = None) -> tuple[list[list[bool]], list[dict[str, Any]]]:
        """Put each program to the solver ``samples`` times. Per program, which answers were right; and every reply."""
        prompts = [text.solve(program.source) for program in programs for _ in range(samples)]
        replies = holder["sample"](prompts, thinking=False, max_tokens=m.max_completion_tokens, temperature=temperature, seed=answer_seed)
        right = [bool(reply["finished"]) and text.answer_of(reply["text"])[0] == programs[index // samples].output
                 for index, reply in enumerate(replies)]
        return [right[index * samples:(index + 1) * samples] for index in range(len(programs))], replies

    def write(prompts: list[str]) -> list[lang.Program | str]:
        """Ask the challenger; per prompt, the program it wrote or the reason there is none."""
        replies = holder["sample"](prompts, thinking=False, max_tokens=m.max_completion_tokens, temperature=t.temperature, seed=None)
        return [read(reply["text"]) if reply["finished"] else "ran out of room" for reply in replies]

    def new(program: lang.Program, among: list[lang.Program]) -> bool:
        return program.key not in pool.known and program.key not in kept_out and all(program.key != other.key for other in among)

    def fill(count: int) -> dict[str, Any]:
        """Before training: the model as it is writes ``count`` programs, and each is put to it as solver."""
        asked, reasons, added = 0, Counter(), 0
        for _ in range(8):
            if added >= count:
                break
            written = write([text.challenge(pool.examples(rng)) for _ in range(max(16, int((count - added) * 1.5)))])
            fresh: list[lang.Program] = []
            for program in written:
                asked += 1
                if isinstance(program, str):
                    reasons[program] += 1
                elif not new(program, fresh):
                    reasons["a repeat"] += 1
                else:
                    fresh.append(program)
            fresh = fresh[:count - added]
            shares, _ = marks(fresh, t.solver_samples) if fresh else ([], [])
            for program, right in zip(fresh, shares):
                pool.add(program, mean(right), 0, "start")
            added += len(fresh)
        return {"asked": asked, "added": added, "refused": dict(reasons)}

    def take(path: str) -> dict[str, Any]:
        """Before training: the programs in a file join the pool, each put to the model as solver like the start
        pool. One that is on the ladder, or in the pool already, is left out."""
        fresh: list[lang.Program] = []
        keys: set[str] = set()
        listed = given(path)
        for _, program in listed:
            if program.key not in pool.known and program.key not in kept_out and program.key not in keys:
                fresh.append(program)
                keys.add(program.key)
        shares, _ = marks(fresh, t.solver_samples) if fresh else ([], [])
        for program, right in zip(fresh, shares):
            pool.add(program, mean(right), 0, "given")
        return {"listed": len(listed), "added": len(fresh)}

    def step_rows() -> list[dict[str, Any]]:
        """The prompts of the next step, decided when the trainer asks for them: the pool has moved on by then."""
        rows = []
        if self_play:
            rows += [{"prompt": [{"role": "user", "content": text.challenge(pool.examples(rng, at_the_edge=True))}], "role": "challenger",
                      "key": "", "answer": ""} for _ in range(t.challenger_prompts)]
        rows += [{"prompt": [{"role": "user", "content": text.solve(entry["source"])}], "role": "solver", "key": entry["key"],
                  "answer": str(entry["output"])} for entry in pool.draw(rng, t.solver_prompts)]
        return rows

    def stream():
        while True:
            yield from step_rows()

    def score(completions: list[Any], role: list[str], key: list[str], answer: list[str], log_metric=None, **_: Any) -> list[float]:
        texts = [completion[-1]["content"] if isinstance(completion, list) else str(completion) for completion in completions]
        rewards = [0.0] * len(texts)
        solved: dict[str, list[bool]] = {}
        for index, (who, name, truth, reply) in enumerate(zip(role, key, answer, texts)):
            if who == "solver":
                value, answered = text.answer_of(reply)
                solved.setdefault(name, []).append(answered and value == int(truth))
                rewards[index] = 1.0 if solved[name][-1] else 0.0
        for name, right in solved.items():
            pool.mark(name, mean(right))
        fresh: list[tuple[int, lang.Program]] = []
        reasons, wrote = Counter(), 0
        for index, (who, reply) in enumerate(zip(role, texts)):
            if who != "challenger":
                continue
            wrote += 1
            program = read(reply)
            if isinstance(program, str):
                rewards[index] = -t.refused_cost
                reasons[program] += 1
            elif not new(program, [other for _, other in fresh]):
                reasons["a repeat"] += 1                        # a valid program, but known: worth nothing
            else:
                fresh.append((index, program))
        shares, _ = marks([program for _, program in fresh], t.solver_samples) if fresh else ([], [])
        for (index, program), right in zip(fresh, shares):
            rewards[index] = frontier(mean(right))
            pool.add(program, mean(right), holder["trainer"].state.global_step + 1, "challenger",   # the step being taken
                     practise=0.0 < mean(right) < 1.0)
        holder["last"] = {"solver_right": mean([value for right in solved.values() for value in right]),
                          "programs_practised": len(solved), "wrote": wrote, "new_programs": len(fresh),
                          "refused": sum(reasons.values()) - reasons["a repeat"], "repeats": reasons["a repeat"],
                          "new_solved": mean([mean(right) for right in shares]), "new_worth": mean([frontier(mean(right)) for right in shares]),
                          "new_steps": mean([program.steps for _, program in fresh])}
        if callable(log_metric):
            log_metric("duel/solver_right", holder["last"]["solver_right"])
            if wrote:
                log_metric("duel/new_programs", len(fresh) / wrote)
        return rewards

    def climb(step: int, whole: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """The ladder: every program asked once, the model's single most likely answer."""
        shares, replies = marks([program for _, program in rungs], 1, temperature=0.0, answer_seed=0)
        right = [share[0] for share in shares]
        levels = sorted({level for level, _ in rungs})
        by_level = {str(level): mean([ok for ok, (rung, _) in zip(right, rungs) if rung == level]) for level in levels}
        if whole:
            (out / f"ladder-replies-{step:04d}.jsonl").write_text("".join(json.dumps(
                {"level": level, "source": program.source, "truth": program.output, "right": ok, **reply}) + "\n"
                for (level, program), ok, reply in zip(rungs, right, replies)))
        first = {level: next(index for index, (rung, _) in enumerate(rungs) if rung == level) for level in levels}
        kept = [{"step": step, "what": "ladder", "level": level, "prompt": text.solve(rungs[index][1].source),
                 "truth": rungs[index][1].output, "right": right[index], **replies[index]} for level, index in first.items()]
        return {"accuracy": mean(right), "by_level": by_level, "levels_passed": sum(share >= 0.5 for share in by_level.values()),
                "finished": mean([bool(reply["finished"]) for reply in replies]),
                "answered": mean([text.answer_of(reply["text"])[1] for reply in replies]),
                "mean_tokens": mean([reply["tokens"] for reply in replies]), "right": "".join("1" if ok else "0" for ok in right)}, kept

    def proposals(step: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """What the challenger writes now, from the same example programs at every measurement and in every run."""
        pairs = list(combinations(range(len(text.SEEDS)), 2))
        written = write([text.challenge([text.SEEDS[i].source, text.SEEDS[j].source])
                         for i, j in (pairs[index % len(pairs)] for index in range(cfg.measure.proposals))])
        valid = [program for program in written if not isinstance(program, str)]
        distinct = list({program.key: program for program in valid}.values())
        shares, _ = marks(distinct, t.solver_samples) if distinct else ([], [])
        solved = [mean(right) for right in shares]
        kept = [{"step": step, "what": "program", "text": program.source, "output": program.output, "steps": program.steps, "solved": share}
                for program, share in list(zip(distinct, solved))[:6]]
        return {"asked": len(written), "valid": len(valid) / len(written), "distinct": len(distinct) / len(written),
                "refused": dict(Counter(program for program in written if isinstance(program, str))),
                "mean_steps": mean([program.steps for program in distinct]), "mean_statements": mean([program.statements for program in distinct]),
                "mean_depth": mean([program.depth for program in distinct]), "solved": mean(solved),
                "at_the_frontier": mean([0.0 < share < 1.0 for share in solved]), "worth": mean([frontier(share) for share in solved])}, kept

    def record(step: int, last: bool = False) -> None:
        began = time.time()
        climbed, kept = climb(step, step == 0 or last or cfg.measure.keep_all)
        row: dict[str, Any] = {"step": step, "minutes": (time.time() - started) / 60, "ladder": climbed}
        line = (f"step {step}: the ladder {climbed['accuracy']:.1%} right, {climbed['levels_passed']} of {rung_levels} levels at least half right ("
                + " ".join(f"{share:.0%}" for share in climbed["by_level"].values()) + f"); {climbed['finished']:.0%} of answers finish, "
                f"{climbed['mean_tokens']:.0f} tokens each")
        if cfg.measure.proposals:
            row["challenger"], more = proposals(step)
            kept += more
            wrote = row["challenger"]
            line += (f"; the challenger writes a valid program {wrote['valid']:.0%} of the time, {wrote['mean_steps']:.0f} steps long, "
                     f"solved {wrote['solved']:.0%} of the time")
        recent = pool.recent()
        newest = [entry for entry in pool.entries if entry["author"] == "challenger"][-50:]
        row["pool"] = {"size": len(pool.entries), "from_the_challenger": sum(entry["author"] == "challenger" for entry in pool.entries),
                       "practised_on": len(pool.practice),
                       "solved": mean([entry["share"] for entry in recent]),
                       "at_the_frontier": mean([0.05 < entry["share"] < 0.95 for entry in recent]),
                       "newest_steps": mean([entry["steps"] for entry in newest]), "newest_solved_when_written": mean([entry["first_share"] for entry in newest])}
        line += f"; {len(pool.entries)} programs written, {len(pool.practice)} practised on, the recent ones solved {row['pool']['solved']:.0%} of the time"
        if questions and (not b.every or step % b.every == 0 or last):
            thinks = cfg.measure.battery_thinking
            asked = battery.ask(questions, holder["sample"], thinking=thinks, max_tokens=b.max_tokens, temperature=b.temperature, seed=b.seed,
                                lead="" if thinks else (cfg.measure.battery_lead or battery.BRIEF), keep=1, whole=step == 0 or last)
            kept += [{"step": step, "what": "battery", **sample} for sample in asked.pop("samples")]
            if "replies" in asked:
                (out / f"battery-replies-{step:04d}.jsonl").write_text("".join(json.dumps(reply) + "\n" for reply in asked.pop("replies")))
            row["battery"] = asked
            line += "; battery " + ", ".join(f"{g} {asked['by_group'][g]:.0%}" for g in groups)
        row["measure_seconds"] = time.time() - began
        with (out / "samples.jsonl").open("a") as stream_:
            for sample in kept:
                stream_.write(json.dumps(sample) + "\n")
        (out / "pool.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in pool.entries))
        curve.append(row)
        with (out / "curve.jsonl").open("a") as stream_:
            stream_.write(json.dumps(row, sort_keys=True) + "\n")
        echo(line)

    class Watch(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "reward" in logs:
                steps_log.append({"step": state.global_step, "seconds": time.time() - started, "reward": float(logs["reward"]),
                                  "mean_length": float(logs.get("completions/mean_length", 0.0)), **holder["last"]})

        def on_step_end(self, args, state, control, **kwargs):
            step = state.global_step
            if t.save_every and step % t.save_every == 0 and step < t.steps:
                trainer.save_model(str(out / f"adapter-{step:04d}"))
            out_of_time = bool(t.max_minutes) and time.time() - started > t.max_minutes * 60 and step < t.steps
            if step % cfg.measure.every == 0 or step >= t.steps or out_of_time:
                record(step, last=step >= t.steps or out_of_time)
            if out_of_time:
                echo(f"Stopping after {step} of {t.steps} steps: the run's {t.max_minutes:g} minutes are used up")
                control.should_training_stop = True

    turn_end: dict[str, Any] = {}
    if m.end_of_turn and tokenizer is None:                    # a base model: answers end at the chat template's end-of-turn token
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(m.name)
        tokenizer.eos_token = m.end_of_turn
        turn_end = {"generation_kwargs": {"stop_token_ids": [tokenizer.eos_token_id]}}
    settings = dict(
        output_dir=str(out / "trainer"), max_steps=max(1, t.steps), seed=seed,
        per_device_train_batch_size=t.answers, gradient_accumulation_steps=prompts_per_step(cfg), num_generations=t.answers,
        max_completion_length=m.max_completion_tokens, learning_rate=t.learning_rate, lr_scheduler_type="constant",
        loss_type=t.loss_type, epsilon=t.epsilon, beta=0.0, scale_rewards="none", temperature=t.temperature,
        mask_truncated_completions=True, chat_template_kwargs={"enable_thinking": False},
        use_vllm=use_vllm, vllm_mode="colocate", vllm_gpu_memory_utilization=t.engine_memory,
        vllm_max_model_length=m.context_tokens, vllm_enable_sleep_mode=t.engine_sleeps,
        logging_steps=1, report_to="none", log_completions=False, save_strategy="no", disable_tqdm=True,
        shuffle_dataset=False)                                  # a step's prompts are the ones written for it
    settings.update(turn_end)
    settings.update(extra or {})
    targets = "all-linear" if list(m.lora_targets) == ["all-linear"] else list(m.lora_targets)
    trainer = GRPOTrainer(
        model=model if model is not None else m.name, reward_funcs=score, args=GRPOConfig(**settings),
        train_dataset=datasets.IterableDataset.from_generator(stream), processing_class=tokenizer, callbacks=[Watch()],
        peft_config=LoraConfig(r=m.lora_rank, lora_alpha=m.lora_alpha, target_modules=targets,
                               exclude_modules=m.lora_exclude or None, task_type="CAUSAL_LM"))
    reader = trainer.processing_class
    reader = getattr(reader, "tokenizer", reader)
    holder["trainer"] = trainer
    holder["sample"] = engine_sampler(trainer, reader) if use_vllm else model_sampler(trainer.model, reader)
    echo(f"Adapters on {sum('.lora_A' in name for name, _ in trainer.model.named_parameters())} layers; answers may run to "
         f"{m.max_completion_tokens} tokens")
    if t.init_from:                                             # the adapter an earlier run saved, in place of the fresh one
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        saved = load_file(str(Path(t.init_from) / "adapter_model.safetensors"))
        loaded = set_peft_model_state_dict(trainer.model, saved)
        mine = {name: value for name, value in trainer.model.named_parameters() if "lora_" in name}
        if getattr(loaded, "unexpected_keys", None) or len(saved) != len(mine):
            raise ValueError(f"The adapter in {t.init_from} does not fit this model: it has {len(saved)} tensors, the model's "
                             f"adapter has {len(mine)}, and {len(getattr(loaded, 'unexpected_keys', None) or [])} were not recognised")
        size = sum(float(value.detach().abs().sum()) for name, value in mine.items() if "lora_B" in name)
        echo(f"Starting from the adapter in {t.init_from}: {len(saved)} tensors (its B matrices sum to {size:.1f} in absolute "
             "value; a fresh adapter's are zero)")
    began = time.time()
    filled = fill(t.start_pool)
    start = [entry for entry in pool.entries if entry["author"] == "start"]
    if start:
        echo(f"Before training the model wrote {filled['added']} new programs in {filled['asked']} tries ({time.time() - began:.0f} seconds); "
             f"refused: {filled['refused'] or 'none'}; as solver it gets them right {mean([entry['share'] for entry in start]):.0%} of the time, "
             f"{mean([0.0 < entry['share'] < 1.0 for entry in start]):.0%} of them some of the time; they run {mean([entry['steps'] for entry in start]):.0f} steps on average")
    elif not t.pool_from:
        echo("No pool was written before training (train.start_pool = 0): this run only measures")
    if t.pool_from:
        began = time.time()
        filled["given"] = take(t.pool_from)
        took = [entry for entry in pool.entries if entry["author"] == "given"]
        echo(f"The pool takes {len(took)} of the {filled['given']['listed']} programs in {t.pool_from} ({time.time() - began:.0f} seconds; the "
             f"rest are on the ladder or in the pool already); as solver the model gets them right {mean([entry['share'] for entry in took]):.0%} "
             f"of the time, {mean([0.0 < entry['share'] < 1.0 for entry in took]):.0%} of them some of the time; they run "
             f"{mean([entry['steps'] for entry in took]):.0f} steps on average")
    record(0)
    echo(f"The first measurement took {curve[0]['measure_seconds']:.0f} seconds")
    if t.steps > 0:
        trainer.train()
        trainer.save_model(str(out / "adapter"))
        (out / "steps.json").write_text(json.dumps(steps_log, indent=1))
        (out / "pool.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in pool.entries))
    first, last = curve[0], curve[-1]
    summary: dict[str, Any] = {"seed": seed, "model": m.name, "challenger": t.challenger, "steps": trainer.state.global_step,
                               "minutes": (time.time() - started) / 60, "measurements": len(curve), "start_pool": filled,
                               "ladder_first": {k: v for k, v in first["ladder"].items() if k != "right"},
                               "ladder_last": {k: v for k, v in last["ladder"].items() if k != "right"},
                               "ladder_change": battery.change(first["ladder"]["right"], last["ladder"]["right"], seed=seed),
                               "pool": last["pool"],
                               "seconds_per_step": (steps_log[-1]["seconds"] - steps_log[0]["seconds"]) / max(1, len(steps_log) - 1)
                               if len(steps_log) > 1 else None}
    if "battery" in first and "battery" in last:
        clusters = {"clusters": [q.template if q.template and q.family != "gsm8k" else f"{q.family} {i}" for i, q in enumerate(questions)]} \
            if b.version == 2 else {}
        summary["battery_change"] = {g: battery.change(first["battery"]["right"], last["battery"]["right"], i, seed=seed, **clusters)
                                     for g, i in groups.items()}
        summary["battery_change"]["all"] = battery.change(first["battery"]["right"], last["battery"]["right"], seed=seed, **clusters)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    change = summary["ladder_change"]
    echo(f"The duel ({t.challenger}), {trainer.state.global_step} steps in {summary['minutes']:.1f} minutes: the ladder "
         f"{first['ladder']['accuracy']:.1%} -> {last['ladder']['accuracy']:.1%} ({change['change_points']:+.1f} points, 95% interval "
         f"{[round(x, 1) for x in change['interval_95']]})")
    echo("Run complete.")
    return {**summary, "trainer": trainer, "pool_entries": pool.entries}
