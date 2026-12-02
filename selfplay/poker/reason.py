"""Self-play in which the model reasons before each move, measured throughout on the game and on unrelated tasks.

    python -m selfplay.poker run CONFIG.toml --seed 1        (a config with train.reasoning = true)

The question this run is built to answer: as a model keeps playing a betting game against itself, does it
get better at other things, and does that follow how good it gets at the game?

One process. At each step the trainer samples reasoned answers at some decision points; each answer's
action is scored exactly against the model's own current strategy (``solve.action_values``). Because a
reasoned answer's action cannot be read from one token, the strategy is read by sampling several answers at
every decision point (``train.table_samples``), again every ``train.refresh`` steps.

``train.rival`` chooses who the scores are computed against. "latest" is self-play. "random" and "solver"
are fixed opponents that never change: the controls that separate self-play from plain practice.

``train.game = "stakes"`` plays a family of games instead of one (``stakes.py``): every step is a new table
with other cards and other stakes, so there is no table of answers to learn. A step covers every decision
point of its table, and the strategy at that table is read from the step's own answers. The game is then
measured at fixed tables that are never trained on, some with deck sizes never trained on, in antes a hand.

Every ``measure.every`` steps, and before the first step:

- the game: the strategy read with more samples, then its exploitability and its winnings against the
  solver's strategy, both exact for the strategy as read;
- the battery (``selfplay/battery``): generated questions about decisions under uncertainty, probability
  and unrelated control tasks, and optionally a slice of GSM8K, asked the same way every time;
- how long the model reasons, in the game and on the battery, and how often it finishes;
- with ``measure.other_games`` and ``measure.retold``, games the run never trains at: other games by name,
  and the stakes tables told as another story with none of a card game's words (``stakes.describe_story``).

``train.init_from`` starts from an adapter an earlier run saved. With ``train.steps = 0`` nothing is trained
and the run is one measurement of that adapter (or, without ``init_from``, of the untrained model).

Written to the output folder: config.json, reference.json, questions.json (the battery), curve.jsonl (one
line per measurement), adapter/ (and adapter-NNNN/ when ``train.save_every`` is set) and summary.json.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")   # see selfplay/exchange_grpo/trainer.py

from selfplay.battery import score as battery  # noqa: E402
from selfplay.battery.sampling import engine_sampler, model_sampler  # noqa: E402

from . import game, solve, stakes  # noqa: E402
from .config import GAMES, Config  # noqa: E402
from .text import action_of, reasoning_words, render  # noqa: E402
from .train import reference  # noqa: E402


def point_name(point: game.Infoset) -> str:
    """A decision point as text, for saved tables: "first, card 0, after -" or "second, card 2, public 1, after cr/c"."""
    player, card, public, history = point
    said = "/".join("".join(action[0] for action in betting) for betting in history) or "-"
    return f"{'first' if player == 0 else 'second'}, card {card}" + (f", public {public}" if public is not None else "") + f", after {said}"


def read_strategy(rules: game.Rules, sample, *, samples: int, max_tokens: int, temperature: float = 1.0,
                  style: str = "think", keep: int = 0, show=None, letters=None) -> tuple[solve.Strategy, dict[str, Any]]:
    """The model's strategy with reasoning on, read by sampling ``samples`` answers at every decision point.

    An answer counts when its reasoning finished and it names an action that is legal there. Half an answer
    is added to every legal action, so that an action never seen is rare and not impossible. ``show`` turns a
    decision point into its prompt (default: the game's own prompt) and ``letters`` reads the answer words of
    another story; ``keep`` returns one whole reply for each of the first that many decision points.
    """
    points = list(game.infosets(rules))
    show = show or (lambda point: render(rules, point, style))
    prompts = [show(point) for point in points for _ in range(samples)]
    replies = sample(prompts, thinking=style == "think", max_tokens=max_tokens, temperature=temperature, seed=None)
    strategy: solve.Strategy = {}
    finished = named = 0
    for index, point in enumerate(points):
        options = game.legal(rules, point[3])
        counts = {action: 0.5 for action in options}
        for reply in replies[index * samples:(index + 1) * samples]:
            action, answered = action_of(reply["text"], style, letters)
            answered = answered and reply["finished"]
            finished += answered
            if answered and action in counts:
                counts[action] += 1
                named += 1
        total = sum(counts.values())
        strategy[point] = {action: count / total for action, count in counts.items()}
    return strategy, {"finished": finished / len(replies), "legal": named / len(replies),
                      "mean_tokens": sum(r["tokens"] for r in replies) / len(replies),
                      "samples": [{"prompt": prompts[i * samples], **replies[i * samples]} for i in range(min(keep, len(points)))]}


def score_answers(rules: game.Rules, texts: list[str], infosets: list[game.Infoset], worth: dict, strategy: solve.Strategy, *,
                  pull: float, illegal_cost: float, style: str = "think", min_reason_words: int = 0) -> tuple[list[float], int, int]:
    """The reward for each reasoned answer, and how many were unfinished or named no legal action.

    A finished answer naming a legal action gets that action's exact value there, plus ``pull`` times how
    surprising the choice is under the strategy as read (a pull toward mixed play). One naming nothing legal
    gets less than the worst legal action, and so does one with fewer than ``min_reason_words`` words of
    reasoning before its action (brief style). One that never got to an answer (it ran out of room while
    reasoning) is given the mean of the other answers at its decision point, so that it neither gains nor
    loses and does not shift their baseline.
    """
    rewards: list[float | None] = []
    illegal = 0
    for text, infoset in zip(texts, infosets):
        values = worth.get(infoset) or {action: 0.0 for action in game.legal(rules, infoset[3])}   # never reached: no signal
        action, answered = action_of(text, style)
        if not answered:
            rewards.append(None)
            continue
        if min_reason_words and reasoning_words(text) < min_reason_words:
            action = None                                       # an action with no reasoning behind it counts as no answer
        if action in values:
            rewards.append(values[action] - pull * math.log(strategy[infoset][action]))
        else:
            illegal += 1
            rewards.append(min(values.values()) - illegal_cost)
    together: dict[game.Infoset, list[float]] = {}
    for reward, infoset in zip(rewards, infosets):
        if reward is not None:
            together.setdefault(infoset, []).append(reward)
    filled = [reward if reward is not None else (sum(together[infoset]) / len(together[infoset]) if together.get(infoset) else 0.0)
              for reward, infoset in zip(rewards, infosets)]
    return filled, sum(reward is None for reward in rewards), illegal


def score_table(board: stakes.Table, texts: list[str], infosets: list[game.Infoset], *, rival: str, pull: float,
                illegal_cost: float, style: str, min_reason_words: int = 0, solver_iterations: int = 300) -> tuple[list[float], int, int]:
    """The rewards for one step's answers at one table of the stakes family (``score_answers`` says what an
    answer earns). The step holds answers at every decision point of the table, so the strategy there is read
    from those same answers; each answer's action is then worth what it wins against ``rival``: that strategy
    itself ("latest": self-play), "random" play or the "solver". Winnings are divided by the table's unit, so
    that a table with big stakes counts like one with small stakes and ``pull`` means the same at both."""
    rules = board.rules
    strategy = stakes.strategy_from_answers(rules, [action_of(text, style)[0] for text in texts], infosets)
    other = {"random": lambda: solve.uniform(rules), "solver": lambda: solve.solve(rules, solver_iterations)}.get(rival, lambda: strategy)()
    worth = {infoset: {action: value / board.unit for action, value in values.items()}
             for infoset, values in solve.action_values(rules, strategy, other).items()}
    return score_answers(rules, texts, infosets, worth, strategy, pull=pull, illegal_cost=illegal_cost, style=style,
                         min_reason_words=min_reason_words)


def run(cfg: Config, seed: int, out: str | Path, *, model: Any = None, tokenizer: Any = None, use_vllm: bool = True,
        extra: dict[str, Any] | None = None, standard: list[Any] | None = None, echo=print) -> dict[str, Any]:
    """Train and measure. ``model`` and ``tokenizer`` replace the configured model (a tiny one, for tests),
    ``extra`` overrides trainer settings and ``standard`` the benchmark questions (so tests need no network)."""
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
    varying = t.game == stakes.NAME
    against = {"latest": "the model's own latest strategy (self-play)", "average": "the average of the model's strategies so far",
               "random": "random play, which never changes (a control)",
               "solver": "the solver's strategy, which never changes (a control)"}[t.rival]
    if varying:
        boards = stakes.evaluation(t.cards, cfg.measure.tables) + [stakes.evaluation(n, 1)[0] for n in cfg.measure.other_cards]
        solved_at, _ = stakes.reference(boards, cfg.measure.solver_iterations)
        scale = {t.game: stakes.reference(boards[:cfg.measure.tables], cfg.measure.solver_iterations)[1]}
        for board in boards[cfg.measure.tables:]:
            scale[f"{len(board.labels)} cards"] = stakes.reference([board], cfg.measure.solver_iterations)[1]
        tables = stakes.training_tables(seed, max(1, t.steps), t.cards, avoid=boards)
        echo(f"{t.game}: a new table of {t.cards} cards at every step ({t.points_per_step} decision points); measured at "
             f"{len(boards)} fixed tables never trained on, where random play is exploitable for "
             f"{scale[t.game]['random_exploitability']:.3f} antes a hand; scores are computed against {against}")
    else:
        rules = GAMES[t.game]
        points = list(game.infosets(rules))
        scale = reference(cfg)
        solved = solve.solve(rules, cfg.measure.solver_iterations)
        uniform = solve.uniform(rules)
        fixed = {"random": solve.uniform(rules), "solver": solved}.get(t.rival)
        echo(f"{t.game}: {len(points)} decision points; random play is exploitable for {scale[t.game]['random_exploitability']:.3f} "
             f"chips a hand; scores are computed against {against}")
    others: dict[str, dict[str, Any]] = {}                      # games never trained at, measured like the game itself
    for name in cfg.measure.other_games:
        there = GAMES[name]
        others[name] = {"rules": there, "solved": solve.solve(there, cfg.measure.solver_iterations), "uniform": solve.uniform(there)}
        scale[name] = {"decision_points": len(game.infosets(there)),
                       "random_exploitability": solve.exploitability(there, others[name]["uniform"]),
                       "solver_exploitability": solve.exploitability(there, others[name]["solved"])}
    (out / "reference.json").write_text(json.dumps(scale, indent=2, sort_keys=True))

    questions = battery.generate(b.seed, b.per_family, **({"version": b.version} if b.version != 1 else {})) if b.per_family else []
    if b.standard:
        try:
            questions += standard if standard is not None else battery.standard_questions(b.standard)
        except Exception as error:                              # no network, no library: the generated questions still stand
            echo(f"GSM8K could not be loaded ({type(error).__name__}); the battery runs without it")
    (out / "questions.json").write_text(json.dumps([{"family": q.family, "prompt": q.prompt, "answer": q.answer, "kind": q.kind,
                                                     "template": getattr(q, "template", "")} for q in questions], indent=1))
    groups = battery.group_indexes(questions)
    if questions:
        echo(f"Battery: {len(questions)} questions (" + ", ".join(f"{len(i)} {g}" for g, i in groups.items()) + ")")

    if varying:                                                 # a step is one table: all of its decision points, in order
        rows = [{"prompt": [{"role": "user", "content": stakes.render(table, point, t.style)}], "table": index, "point": i}
                for index, table in enumerate(tables) for i, point in enumerate(game.infosets(table.rules))]
    else:
        order = random.Random(seed)
        indexes: list[int] = []
        while len(indexes) < max(1, t.steps) * t.points_per_step:
            sweep = list(range(len(points)))
            order.shuffle(sweep)
            indexes += sweep
        rows = [{"prompt": [{"role": "user", "content": render(rules, points[i], t.style)}], "point": i}
                for i in indexes[:max(1, t.steps) * t.points_per_step]]

    holder: dict[str, Any] = {"calls": 0, "average": None, "refreshes": 0}

    def refresh() -> None:
        strategy, stats = read_strategy(rules, holder["sample"], samples=t.table_samples, max_tokens=m.max_completion_tokens,
                                        style=t.style)
        holder["refreshes"] += 1
        n = holder["refreshes"]
        holder["average"] = strategy if holder["average"] is None else {
            i: {a: holder["average"][i][a] + (p - holder["average"][i][a]) / n for a, p in probabilities.items()}
            for i, probabilities in strategy.items()}
        rival = fixed or (strategy if t.rival == "latest" else holder["average"])
        holder.update(strategy=strategy, worth=solve.action_values(rules, strategy, rival), table=stats)

    def at_tables(texts: list[str], table: list[int], point: list[int]) -> tuple[list[float], int, int]:
        """Scores for a step of the stakes family (normally one table; any number works)."""
        rewards, unfinished, illegal = [0.0] * len(texts), 0, 0
        for index in sorted({int(i) for i in table}):
            where = [k for k, i in enumerate(table) if int(i) == index]
            infosets = [game.infosets(tables[index].rules)[int(point[k])] for k in where]
            scored, u, bad = score_table(tables[index], [texts[k] for k in where], infosets, rival=t.rival, pull=t.pull,
                                         illegal_cost=t.illegal_cost, style=t.style, min_reason_words=t.min_reason_words,
                                         solver_iterations=cfg.measure.solver_iterations)
            for k, reward in zip(where, scored):
                rewards[k] = reward
            unfinished, illegal = unfinished + u, illegal + bad
        return rewards, unfinished, illegal

    def exact(completions: list[Any], point: list[int], table: list[int] | None = None, log_metric=None, **_: Any) -> list[float]:
        texts = [completion[-1]["content"] if isinstance(completion, list) else str(completion) for completion in completions]
        if varying:
            rewards, unfinished, illegal = at_tables(texts, table, point)
        else:
            if holder["calls"] % t.refresh == 0:
                refresh()
            rewards, unfinished, illegal = score_answers(rules, texts, [points[int(index)] for index in point], holder["worth"],
                                                         holder["strategy"], pull=t.pull, illegal_cost=t.illegal_cost, style=t.style,
                                                         min_reason_words=t.min_reason_words)
        holder["calls"] += 1
        if callable(log_metric) and rewards:
            log_metric("answers/unfinished_share", unfinished / len(rewards))
            log_metric("answers/illegal_share", illegal / len(rewards))
        return rewards

    turn_end: dict[str, Any] = {}
    if m.end_of_turn and tokenizer is None:                    # a base model: answers end at the chat template's end-of-turn token
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(m.name)
        tokenizer.eos_token = m.end_of_turn
        turn_end = {"generation_kwargs": {"stop_token_ids": [tokenizer.eos_token_id]}}
        echo(f"Answers end at {m.end_of_turn} (token {tokenizer.eos_token_id}), not at the tokenizer's own end-of-text token")
    settings = dict(
        output_dir=str(out / "trainer"), max_steps=max(1, t.steps), seed=seed,
        per_device_train_batch_size=t.answers, gradient_accumulation_steps=t.points_per_step, num_generations=t.answers,
        max_completion_length=m.max_completion_tokens, learning_rate=t.learning_rate, lr_scheduler_type="constant",
        loss_type=t.loss_type, epsilon=t.epsilon, beta=0.0, scale_rewards="none", temperature=t.temperature,
        mask_truncated_completions=True, chat_template_kwargs={"enable_thinking": t.style == "think"},
        use_vllm=use_vllm, vllm_mode="colocate", vllm_gpu_memory_utilization=t.engine_memory,
        vllm_max_model_length=m.context_tokens, vllm_enable_sleep_mode=t.engine_sleeps,
        logging_steps=1, report_to="none", log_completions=False, save_strategy="no", disable_tqdm=True)
    if varying:
        settings["shuffle_dataset"] = False                     # a step's rows are one table's decision points
    settings.update(turn_end)
    settings.update(extra or {})
    curve: list[dict[str, Any]] = []
    steps_log: list[dict[str, Any]] = []

    def entropy(strategy: solve.Strategy) -> float:
        return sum(-sum(p * math.log(p) for p in ps.values()) for ps in strategy.values()) / len(strategy)

    def game_at_tables(step: int, story: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """The stakes family, measured at its fixed tables: per table, and averaged over the tables of the trained
        deck size. Winnings and exploitability are in antes a hand, so that tables with different stakes compare.
        With ``story`` the tables of the trained deck size are told as the other story and answered in its words."""
        per_table, kept = [], []
        for board in (boards[:cfg.measure.tables] if story else boards):
            rules_here = board.rules
            strategy, stats = read_strategy(rules_here, holder["sample"], samples=cfg.measure.table_samples, max_tokens=m.max_completion_tokens,
                                            style=t.style, keep=len(game.infosets(rules_here)) if cfg.measure.keep_all else 1,
                                            show=lambda point, board=board: stakes.render(board, point, t.style, story=story),
                                            letters=stakes.STORY_LETTERS if story else None)
            kept += [{"step": step, "what": "retold" if story else "game", "table": board.name, **sample} for sample in stats.pop("samples")]
            random_here = solve.uniform(rules_here)
            worth = lambda a, b: (solve.value(rules_here, a, b) - solve.value(rules_here, b, a)) / 2 / board.ante   # noqa: E731
            per_table.append({"table": board.name, "cards": len(board.labels), "ante": board.ante, "bet": board.bet,
                              "exploitability": solve.exploitability(rules_here, strategy) / board.ante,
                              "against_solver": worth(strategy, solved_at[board]), "against_random": worth(strategy, random_here),
                              "mean_entropy": entropy(strategy), "by_rank": stakes.by_rank(rules_here, strategy),
                              "strategy": {stakes.point_name(board, point): probabilities for point, probabilities in strategy.items()},
                              **stats})
        trained = [row for row in per_table if row["cards"] == t.cards]
        mean = lambda key, rows=trained: sum(row[key] for row in rows) / len(rows)   # noqa: E731
        summary = {key: mean(key) for key in ("exploitability", "against_solver", "against_random", "mean_entropy", "finished", "legal", "mean_tokens")}
        summary["by_rank"] = {what: [sum(row["by_rank"][what][rank] for row in trained) / len(trained) for rank in range(t.cards)]
                              for what in ("bets", "folds_to_a_bet")}
        summary["other_cards"] = {str(row["cards"]): {key: row[key] for key in ("exploitability", "against_solver")}
                                  for row in per_table if row["cards"] != t.cards}
        summary["tables"] = per_table
        return summary, kept

    def elsewhere(step: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Games this run never trains at: each of ``measure.other_games`` in chips a hand, and with
        ``measure.retold`` the fixed tables told as another story ("retold", in antes a hand). Exact for the
        strategy as read, like the measurement of the game itself."""
        found: dict[str, Any] = {}
        kept: list[dict[str, Any]] = []
        for name, known in others.items():
            there = known["rules"]
            strategy, stats = read_strategy(there, holder["sample"], samples=cfg.measure.table_samples, max_tokens=m.max_completion_tokens,
                                            style=t.style, keep=len(game.infosets(there)) if cfg.measure.keep_all else 1)
            kept += [{"step": step, "what": name, **sample} for sample in stats.pop("samples")]
            worth = lambda a, b, there=there: (solve.value(there, a, b) - solve.value(there, b, a)) / 2   # noqa: E731
            found[name] = {"exploitability": solve.exploitability(there, strategy), "against_solver": worth(strategy, known["solved"]),
                           "against_random": worth(strategy, known["uniform"]), "mean_entropy": entropy(strategy),
                           "strategy": {point_name(point): probabilities for point, probabilities in strategy.items()}, **stats}
        if cfg.measure.retold:
            found["retold"], more = game_at_tables(step, story=True)
            kept += more
        return found, kept

    def record(step: int, last: bool = False) -> None:
        began = time.time()
        if varying:
            played, kept = game_at_tables(step)
        else:
            strategy, stats = read_strategy(rules, holder["sample"], samples=cfg.measure.table_samples, max_tokens=m.max_completion_tokens,
                                            style=t.style, keep=len(points) if cfg.measure.keep_all else 4)
            kept = [{"step": step, "what": "game", **sample} for sample in stats.pop("samples")]
            played = {"exploitability": solve.exploitability(rules, strategy),
                      "against_solver": (solve.value(rules, strategy, solved) - solve.value(rules, solved, strategy)) / 2,
                      "against_random": (solve.value(rules, strategy, uniform) - solve.value(rules, uniform, strategy)) / 2,
                      "mean_entropy": entropy(strategy),
                      "strategy": {point_name(point): probabilities for point, probabilities in strategy.items()},
                      **stats}
        row: dict[str, Any] = {"step": step, "minutes": (time.time() - started) / 60, "game": played}
        line = (f"step {step}: exploitable for {played['exploitability']:.3f} {'antes' if varying else 'chips'} a hand (random "
                f"{scale[t.game]['random_exploitability']:.3f}); against the solver {played['against_solver']:+.3f}; "
                f"{played['finished']:.0%} of game answers finish, {played['mean_tokens']:.0f} tokens each")
        if varying:
            line += ("; folds to a bet, lowest card to highest: " + " ".join(f"{share:.0%}" for share in played["by_rank"]["folds_to_a_bet"])
                     + "".join(f"; {cards} cards {figures['exploitability']:.3f}" for cards, figures in played["other_cards"].items()))
        if others or cfg.measure.retold:
            row["others"], more = elsewhere(step)
            kept += more
            line += "; never trained at: " + ", ".join(f"{name} {figures['exploitability']:.3f}" for name, figures in row["others"].items())
        if questions and (not b.every or step % b.every == 0 or last):
            asked = battery.ask(questions, holder["sample"], thinking=t.style == "think", max_tokens=b.max_tokens,
                                temperature=b.temperature, seed=b.seed, lead="" if t.style == "think" else battery.BRIEF, keep=1,
                                whole=step == 0 or last or cfg.measure.keep_all)
            kept += [{"step": step, "what": "battery", **sample} for sample in asked.pop("samples")]
            if "replies" in asked:                              # every reply, before training and at the end, to read why marks changed
                (out / f"battery-replies-{step:04d}.jsonl").write_text("".join(json.dumps(reply) + "\n" for reply in asked.pop("replies")))
            row["battery"] = asked
            line += ("; battery " + ", ".join(f"{g} {asked['by_group'][g]:.0%}" for g in groups)
                     + f" ({asked['finished']:.0%} finish, {asked['mean_tokens']:.0f} tokens)")
        row["measure_seconds"] = time.time() - began
        with (out / "samples.jsonl").open("a") as stream:           # a few whole replies per measurement, to read
            for sample in kept:
                stream.write(json.dumps(sample) + "\n")
        curve.append(row)
        with (out / "curve.jsonl").open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
        echo(line)

    class Watch(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "reward" in logs:
                steps_log.append({"step": state.global_step, "seconds": time.time() - started, "reward": float(logs["reward"]),
                                  "mean_length": float(logs.get("completions/mean_length", 0.0)),
                                  "unfinished": float(logs.get("answers/unfinished_share", 0.0)),
                                  "illegal": float(logs.get("answers/illegal_share", 0.0))})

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

    targets = "all-linear" if list(m.lora_targets) == ["all-linear"] else list(m.lora_targets)
    trainer = GRPOTrainer(
        model=model if model is not None else m.name, reward_funcs=exact, args=GRPOConfig(**settings),
        train_dataset=datasets.Dataset.from_list(rows), processing_class=tokenizer, callbacks=[Watch()],
        peft_config=LoraConfig(r=m.lora_rank, lora_alpha=m.lora_alpha, target_modules=targets,
                               exclude_modules=m.lora_exclude or None, task_type="CAUSAL_LM"))
    reader = trainer.processing_class
    reader = getattr(reader, "tokenizer", reader)
    holder["sample"] = engine_sampler(trainer, reader) if use_vllm else model_sampler(trainer.model, reader)
    echo(f"Adapters on {sum('.lora_A' in name for name, _ in trainer.model.named_parameters())} layers; "
         f"answers may run to {m.max_completion_tokens} tokens, reasoning included ("
         + {"think": "the model's own reasoning channel", "brief": "brief reasoning asked for in the prompt",
            "steps": "step-by-step reasoning asked for in the prompt"}[t.style] + ")")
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
    record(0)
    echo(f"The first measurement took {curve[0]['measure_seconds']:.0f} seconds")
    if t.steps > 0:
        trainer.train()
        trainer.save_model(str(out / "adapter"))
        (out / "steps.json").write_text(json.dumps(steps_log, indent=1))
    first, last = curve[0], curve[-1]
    summary: dict[str, Any] = {"seed": seed, "model": m.name, "game": t.game, "rival": t.rival, "steps": trainer.state.global_step,
                               "minutes": (time.time() - started) / 60, "reference": scale[t.game], "measurements": len(curve),
                               "game_first": first["game"], "game_last": last["game"],
                               "seconds_per_step": (steps_log[-1]["seconds"] - steps_log[0]["seconds"]) / max(1, len(steps_log) - 1)
                               if len(steps_log) > 1 else None}
    if questions:
        summary["battery_first"] = {k: v for k, v in first["battery"].items() if k != "right"}
        summary["battery_last"] = {k: v for k, v in last["battery"].items() if k != "right"}
        # Version 2 of the battery has several templates per family, and the questions of a template move together:
        # its intervals resample whole templates. A benchmark problem is a template of its own.
        clusters = {"clusters": [q.template if q.template and q.family != "gsm8k" else f"{q.family} {i}" for i, q in enumerate(questions)]} \
            if b.version == 2 else {}
        summary["battery_change"] = {g: battery.change(first["battery"]["right"], last["battery"]["right"], i, seed=seed, **clusters)
                                     for g, i in groups.items()}
        summary["battery_change"]["all"] = battery.change(first["battery"]["right"], last["battery"]["right"], seed=seed, **clusters)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    echo(f"{t.game} against {t.rival}, {trainer.state.global_step} steps in {summary['minutes']:.1f} minutes: exploitability "
         f"{first['game']['exploitability']:.3f} -> {last['game']['exploitability']:.3f}")
    for group, result in summary.get("battery_change", {}).items():
        echo(f"Battery, {group} ({result['questions']} questions): {result['change_points']:+.1f} points, 95% interval "
             f"{[round(x, 1) for x in result['interval_95']]}")
    echo("Run complete.")
    return {**summary, "trainer": trainer}
