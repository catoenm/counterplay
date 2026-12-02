"""Self-play on a new game at every step, measured at games never trained on.

    python -m selfplay.gamekit run CONFIG.toml --seed 1

The question this run is built to answer: when a model keeps playing games it has never seen, each put together
from the kit's parts, does it get better at known games that were kept out of training (Kuhn poker, Leduc
hold'em, liar's dice)?

One process, the method of ``selfplay/poker/reason.py`` for its stakes family. Every training step is one new
game (``family.training``): the model is asked for ``train.answers`` reasoned answers at each of the game's
decision points, its strategy at that game is read from those same answers, and each answer is scored by the
exact value of its action (``solve.action_values``) against ``train.rival``: that strategy itself ("latest":
self-play), or "random" play or the "solver" (fixed opponents: the controls). Scores are in units (half the
most a player can lose in the game), so no game outweighs another.

Measured before the first step, every ``measure.every`` steps and at the end, by reading the strategy with more
samples and scoring it exactly:

- the fixed games (``family.evaluation``): drawn from the same parts, never trained on;
- every ``measure.named_every`` steps, the named games (``named.py``): outside the family altogether.

For each game: exploitability, also as a share of random play's (1.00 is as exploitable as random play, 0 is
unexploitable), and winnings against the solver.

Written to the output folder: config.json, reference.json, curve.jsonl (one line per measurement), samples.jsonl
(whole replies, to read), adapter/ (and adapter-NNNN/ with ``train.save_every``), steps.json and summary.json.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")   # see selfplay/exchange_grpo/trainer.py

from selfplay.battery.sampling import engine_sampler, model_sampler  # noqa: E402
from selfplay.poker.text import reasoning_words  # noqa: E402

from . import engine, family, named, practice, solve  # noqa: E402
from .config import Config  # noqa: E402
from .named import Named  # noqa: E402
from .text import holding_name  # noqa: E402


def point_name(game, point: engine.Infoset) -> str:
    """A decision point for saved tables: "first, holds 47, after cr" or "second, holds 2, shows K, after c1 c2"."""
    player, holding, public, history = point
    short = lambda action: action[0] if action in ("fold", "call", "raise") else "x" if action == "challenge" else f"c{action[5:]}"   # noqa: E731
    said = "/".join(" ".join(short(action) for action in actions) for actions in history).strip() or "-"
    return (f"{'first' if player == 0 else 'second'}, holds {holding_name(game, holding)}"
            + (f", shows {holding_name(game, public)}" if public else "") + f", after {said}")


def read_strategy(table: Named, sample, *, samples: int, max_tokens: int, style: str, keep: int = 0,
                  temperature: float = 1.0) -> tuple[solve.Strategy, dict[str, Any]]:
    """The model's strategy at a game, read by sampling ``samples`` answers at every decision point. An answer
    counts when it finished and names an action that is legal there; half an answer is added to every legal
    action, so that an action never seen is rare and not impossible. ``keep`` returns one whole reply for each
    of the first that many decision points."""
    points = list(engine.infosets(table.game))
    prompts = [table.show(point, style) for point in points for _ in range(samples)]
    replies = sample(prompts, thinking=False, max_tokens=max_tokens, temperature=temperature, seed=None)
    if len(replies) != len(prompts):
        raise ValueError("A strategy reading requires one reply per requested sample")
    actions, finished = [], 0
    for index, reply in enumerate(replies):
        action, answered = table.read(reply["text"], points[index // samples], style)
        answered = answered and reply["finished"]
        finished += answered
        actions.append(action if answered else None)
    strategy = family.strategy_from_answers(table.game, actions, [point for point in points for _ in range(samples)])
    legal = sum(action in strategy[points[index // samples]] for index, action in enumerate(actions))
    counts = {}
    for i, point in enumerate(points):
        local = actions[i * samples:(i + 1) * samples]
        hist = {action: local.count(action) for action in strategy[point]}
        counts[point_name(table.game, point)] = {**hist, "invalid": samples - sum(hist.values())}
    return strategy, {"finished": finished / len(replies), "legal": legal / len(replies),
                      "action_counts": counts,
                      "mean_tokens": sum(reply["tokens"] for reply in replies) / len(replies),
                      "samples": [{"prompt": prompts[i * samples], **replies[i * samples]} for i in range(min(keep, len(points)))]}


def score_game(table: Named, texts: list[str], points: list[engine.Infoset], *, rival: str, pull: float, illegal_cost: float,
               style: str, min_reason_words: int = 0, solver_iterations: int = 300) -> tuple[list[float], int, int]:
    """The reward for each answer of one step at one game, and how many answers were unfinished or named no
    legal action.

    The step holds answers at every decision point of the game, so the strategy there is read from those same
    answers. A finished answer naming a legal action gets that action's exact value against ``rival``, in
    units, plus ``pull`` times how surprising the choice is under the strategy as read (a pull toward mixed
    play). One naming nothing legal, or with fewer than ``min_reason_words`` words of reasoning before its
    action, gets less than the worst legal action. One that never got to an answer is given the mean of the
    other answers at its decision point, so that it neither gains nor loses."""
    game = table.game
    read = [table.read(text, point, style) for text, point in zip(texts, points)]
    actions = [action if answered and (not min_reason_words or reasoning_words(text) >= min_reason_words) else None
               for (action, answered), text in zip(read, texts)]
    strategy = family.strategy_from_answers(game, actions, points)
    other = {"random": lambda: solve.uniform(game), "solver": lambda: solve.solve(game, solver_iterations)}.get(rival, lambda: strategy)()
    unit = engine.unit(game)
    worth = {point: {action: value / unit for action, value in values.items()}
             for point, values in solve.action_values(game, strategy, other).items()}
    rewards: list[float | None] = []
    illegal = 0
    for (_, answered), action, point in zip(read, actions, points):
        values = worth.get(point) or {option: 0.0 for option in engine.legal(game, point[3])}   # never reached: no signal
        if not answered:
            rewards.append(None)
        elif action in values:
            rewards.append(values[action] - pull * math.log(strategy[point][action]))
        else:
            illegal += 1
            rewards.append(min(values.values()) - illegal_cost)
    together: dict[engine.Infoset, list[float]] = {}
    for reward, point in zip(rewards, points):
        if reward is not None:
            together.setdefault(point, []).append(reward)
    filled = [reward if reward is not None else (sum(together[point]) / len(together[point]) if together.get(point) else 0.0)
              for reward, point in zip(rewards, points)]
    return filled, sum(reward is None for reward in rewards), illegal


def step_points(game, count: int) -> list[engine.Infoset]:
    """The decision points one training step asks about: all of the game's, then the first of them again until
    there are ``count`` (every step has the same number of prompts)."""
    points = list(engine.infosets(game))
    return [points[index % len(points)] for index in range(count)]


def entropy(strategy: solve.Strategy) -> float:
    return sum(-sum(p * math.log(p) for p in ps.values() if p) for ps in strategy.values()) / len(strategy)


def run(cfg: Config, seed: int, out: str | Path, *, model: Any = None, tokenizer: Any = None, use_vllm: bool = True,
        extra: dict[str, Any] | None = None, training_games=None, fixed_games_override=None,
        named_tables_override=None, echo=print) -> dict[str, Any]:
    """Train and measure. ``model`` and ``tokenizer`` replace the configured model (a tiny one, for tests) and
    ``extra`` overrides trainer settings."""
    import datasets
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    out, t, m, mc = Path(out), cfg.train, cfg.model, cfg.measure
    if (out / "summary.json").exists():
        echo(f"{out} already has a finished run; choose another --out or delete it to rerun.")
        return json.loads((out / "summary.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"config": cfg.to_dict(), "seed": seed}, indent=2, sort_keys=True))
    started = time.time()
    against = {"latest": "the model's own play at the same game (self-play)", "random": "random play, which never changes (a control)",
               "solver": "the solver's play, which never changes (a control)"}[t.rival]

    fixed_games = family.evaluation(mc.games, cap=t.points_per_step)
    avoid = list(fixed_games)
    if mc.panel != "standard":
        panels = family.practice_panels(t.points_per_step)
        avoid = [game for panel in panels.values() for game in panel]
        fixed_games = panels["skill-screen"] + panels["skill-confirm"] if mc.panel == "skill-screen" else panels["evaluation"]
    if fixed_games_override is not None:
        fixed_games = fixed_games_override
    fixed = [named.family_game(family.name(game), game) for game in fixed_games]
    diagnostic = []
    menus = []
    if t.practice:
        # Exclude every calibration-training game as well as all evaluation panels, in both arms.
        avoid += family.training(4901, 160, avoid=avoid, cap=t.points_per_step)
        checks = family.evaluation(12, panel="practice-diagnostic-v1", avoid=tuple(avoid))
        diagnostic = [named.family_game(family.name(game), game) for game in checks]
        menus = practice.candidate_menus(seed, t.steps, avoid + checks)
    outside = [named.GAMES[name]() for name in mc.named] if named_tables_override is None else named_tables_override
    known: dict[str, dict[str, Any]] = {}
    for table in fixed + outside + diagnostic:
        solved, uniform = solve.solve(table.game, mc.solver_iterations), solve.uniform(table.game)
        known[table.name] = {"solved": solved, "uniform": uniform, "unit": engine.unit(table.game),
                             "random_exploitability": solve.exploitability(table.game, uniform),
                             "solver_exploitability": solve.exploitability(table.game, solved)}
    (out / "reference.json").write_text(json.dumps(
        {name: {"decision_points": len(known[name]["solved"]), "unit": known[name]["unit"],
                "random_exploitability": known[name]["random_exploitability"],
                "solver_exploitability": known[name]["solver_exploitability"]} for name in known}, indent=2))
    if training_games is None:
        games = ([menu[family.KINDS[0]] for menu in menus] if menus else
                 family.training(seed, max(1, t.steps), avoid=avoid, cap=t.points_per_step, shapes=tuple(t.shapes)))
    else:
        games = list(training_games)
        if menus or len(set(games)) != len(games) or len(games) != t.steps:
            raise ValueError("A frozen curriculum requires one unique game per update")
        if set(games).intersection(fixed_games) or any(table.game in games for table in outside):
            raise ValueError("Curriculum overlaps evaluation")
        if any(family.kept_out(game) or len(engine.infosets(game)) > t.points_per_step for game in games):
            raise ValueError("Curriculum includes an excluded or oversized game")
    tables = [named.family_game(family.name(game), game) for game in games]
    echo(f"A new game at every step ({t.points_per_step} decision points asked, {t.answers} answers each), drawn from "
         f"{' and '.join(t.shapes)} games; measured at {len(fixed)} fixed games never trained on"
         + (f" and at {', '.join(mc.named)}" if outside else "") + f"; scores are computed against {against}")

    rows = [{"prompt": [{"role": "user", "content": table.show(point, t.style)}], "game": index, "point": position}
            for index, table in enumerate(tables) for position, point in enumerate(step_points(table.game, t.points_per_step))]
    holder: dict[str, Any] = {}

    def exact(completions: list[Any], game: list[int], point: list[int], log_metric=None, **_: Any) -> list[float]:
        texts = [completion[-1]["content"] if isinstance(completion, list) else str(completion) for completion in completions]
        rewards, unfinished, illegal = [0.0] * len(texts), 0, 0
        for index in sorted({int(i) for i in game}):
            where = [k for k, i in enumerate(game) if int(i) == index]
            asked = step_points(tables[index].game, t.points_per_step)
            scored, u, bad = score_game(tables[index], [texts[k] for k in where], [asked[int(point[k])] for k in where], rival=t.rival,
                                        pull=t.pull, illegal_cost=t.illegal_cost, style=t.style, min_reason_words=t.min_reason_words,
                                        solver_iterations=mc.solver_iterations)
            for k, reward in zip(where, scored):
                rewards[k] = reward
            unfinished, illegal = unfinished + u, illegal + bad
        if callable(log_metric) and rewards:
            log_metric("answers/unfinished_share", unfinished / len(rewards))
            log_metric("answers/illegal_share", illegal / len(rewards))
        return rewards

    settings = dict(
        output_dir=str(out / "trainer"), max_steps=max(1, t.steps), seed=seed,
        per_device_train_batch_size=t.answers, gradient_accumulation_steps=t.points_per_step, num_generations=t.answers,
        max_completion_length=m.max_completion_tokens, learning_rate=t.learning_rate, lr_scheduler_type="constant",
        loss_type=t.loss_type, epsilon=t.epsilon, beta=0.0, scale_rewards="none", temperature=t.temperature,
        mask_truncated_completions=True, chat_template_kwargs={"enable_thinking": False},
        use_vllm=use_vllm, vllm_mode="colocate", vllm_gpu_memory_utilization=t.engine_memory,
        vllm_max_model_length=m.context_tokens, vllm_enable_sleep_mode=t.engine_sleeps,
        logging_steps=1, report_to="none", log_completions=False, save_strategy="no", disable_tqdm=True,
        shuffle_dataset=False)                                  # a step's rows are one game's decision points
    settings.update(extra or {})
    curve: list[dict[str, Any]] = []
    steps_log: list[dict[str, Any]] = []
    latest_weakness: dict[str, float] = {}

    def at(table: Named, samples: int, step: int, what: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """One game, measured exactly for the strategy as read."""
        game, ref = table.game, known[table.name]
        strategy, stats = read_strategy(table, holder["sample"], samples=samples, max_tokens=m.max_completion_tokens, style=t.style,
                                        keep=len(ref["solved"]) if mc.keep_all else 1)
        # An operational sensitivity check: play a uniform legal move on every invalid answer.
        fallback = {}
        for point, probabilities in strategy.items():
            counts = stats["action_counts"][point_name(game, point)]
            fallback[point] = {a: (counts[a] + counts["invalid"] / len(probabilities)) / samples for a in probabilities}
        kept = [{"step": step, "what": what, "game": table.name, **sample} for sample in stats.pop("samples")]
        exploitable = solve.exploitability(game, strategy)
        return {"game": table.name, "kind": family.kind(game) if what in ("family", "diagnostic") else table.name,
                "decision_points": len(strategy), "exploitability": exploitable / ref["unit"],
                "share_of_random": exploitable / ref["random_exploitability"],
                "against_solver": solve.edge(game, strategy, ref["solved"]) / ref["unit"],
                "fallback_against_solver": solve.edge(game, fallback, ref["solved"]) / ref["unit"],
                "against_random": solve.edge(game, strategy, ref["uniform"]) / ref["unit"], "mean_entropy": entropy(strategy),
                "strategy": {point_name(game, point): probabilities for point, probabilities in strategy.items()}, **stats}, kept

    def record(step: int, last: bool = False) -> None:
        began = time.time()
        kept: list[dict[str, Any]] = []
        per_game = []
        for table in fixed:
            row, more = at(table, mc.table_samples, step, "family")
            per_game.append(row)
            kept += more
        mean = lambda key, seen: sum(row[key] for row in seen) / len(seen)   # noqa: E731
        keys = ("exploitability", "share_of_random", "against_solver", "against_random", "mean_entropy", "finished", "legal", "mean_tokens")
        played: dict[str, Any] = {key: mean(key, per_game) for key in keys}
        played["by_kind"] = {kind: {key: mean(key, [row for row in per_game if row["kind"] == kind]) for key in keys[:3]}
                             for kind in sorted({row["kind"] for row in per_game})}
        played["games"] = per_game
        row: dict[str, Any] = {"step": step, "minutes": (time.time() - started) / 60, "family": played}
        line = (f"step {step}: at the fixed games, exploitable for {played['share_of_random']:.2f} of what random play is "
                f"({played['exploitability']:.3f} units); against the solver {played['against_solver']:+.3f}; "
                f"{played['finished']:.0%} of answers finish, {played['legal']:.0%} name a legal action, {played['mean_tokens']:.0f} tokens each")
        if outside and (step % mc.named_every == 0 or last):
            row["named"] = {}
            for table in outside:
                samples = max(mc.named_samples, -(-mc.named_answers // len(known[table.name]["solved"])))
                row["named"][table.name], more = at(table, samples, step, "named")
                kept += more
            line += "; never trained at: " + ", ".join(f"{name} {figures['share_of_random']:.2f}" for name, figures in row["named"].items())
        row["measure_seconds"] = time.time() - began
        with (out / "samples.jsonl").open("a") as stream:
            for sample in kept:
                stream.write(json.dumps(sample) + "\n")
        curve.append(row)
        with (out / "curve.jsonl").open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
        echo(line)

    def diagnose(step: int) -> None:
        # Both arms pay for and log the same diagnostics. The random arm ignores their scores.
        seen = [at(table, 16, step, "diagnostic")[0] for table in diagnostic]
        latest_weakness.update(practice.weaknesses(seen))
        with (out / "practice-diagnostics.jsonl").open("a") as stream:
            stream.write(json.dumps({"step": step, "scores": latest_weakness, "games": seen}) + "\n")

    class PracticeTrainer(GRPOTrainer):
        def _generate_and_score_completions(self, inputs):
            # Choose immediately before generation, after the latest diagnosis. The data loader
            # can prefetch future rows, so choosing when it reads the dataset would use stale scores.
            index = int(self.state.global_step)
            if {int(row["game"]) for row in inputs} != {index} or len(inputs) != t.points_per_step * t.answers:
                raise RuntimeError("Expected exactly one complete game batch per optimizer step")
            kind = practice.choose_kind(t.practice, seed, index, latest_weakness)
            game = menus[index][kind]
            table = named.family_game(family.name(game), game)
            tables[index] = table
            prompts = [table.show(point, t.style) for point in step_points(game, t.points_per_step)]
            batch = [{**row, "prompt": [{"role": "user", "content": prompts[int(row["point"])]}]} for row in inputs]
            with (out / "practice-choices.jsonl").open("a") as stream:
                stream.write(json.dumps({"step": index + 1, "arm": t.practice, "kind": kind, "game": table.name,
                                         "menu": {k: family.name(g) for k, g in menus[index].items()}}) + "\n")
            return super()._generate_and_score_completions(batch)

    class Watch(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "reward" in logs:
                steps_log.append({"step": state.global_step, "seconds": time.time() - started, "reward": float(logs["reward"]),
                                  "game": tables[min(state.global_step, len(tables)) - 1].name,
                                  "mean_length": float(logs.get("completions/mean_length", 0.0)),
                                  "unfinished": float(logs.get("answers/unfinished_share", 0.0)),
                                  "illegal": float(logs.get("answers/illegal_share", 0.0))})

        def on_step_end(self, args, state, control, **kwargs):
            step = state.global_step
            if t.save_every and step % t.save_every == 0 and step < t.steps:
                trainer.save_model(str(out / f"adapter-{step:04d}"))
            out_of_time = bool(t.max_minutes) and time.time() - started > t.max_minutes * 60 and step < t.steps
            if step % mc.every == 0 or step >= t.steps or out_of_time:
                record(step, last=step >= t.steps or out_of_time)
            if diagnostic and step % 24 == 0 and step < t.steps and not out_of_time:
                diagnose(step)
            if out_of_time:
                echo(f"Stopping after {step} of {t.steps} steps: the run's {t.max_minutes:g} minutes are used up")
                control.should_training_stop = True

    targets = "all-linear" if list(m.lora_targets) == ["all-linear"] else list(m.lora_targets)
    trainer_class = PracticeTrainer if t.practice else GRPOTrainer
    trainer = trainer_class(
        model=model if model is not None else m.name, reward_funcs=exact, args=GRPOConfig(**settings),
        train_dataset=datasets.Dataset.from_list(rows), processing_class=tokenizer, callbacks=[Watch()],
        peft_config=LoraConfig(r=m.lora_rank, lora_alpha=m.lora_alpha, target_modules=targets,
                               exclude_modules=m.lora_exclude or None, task_type="CAUSAL_LM"))
    reader = trainer.processing_class
    reader = getattr(reader, "tokenizer", reader)
    holder["sample"] = engine_sampler(trainer, reader) if use_vllm else model_sampler(trainer.model, reader)
    echo(f"Adapters on {sum('.lora_A' in name for name, _ in trainer.model.named_parameters())} layers; "
         f"answers may run to {m.max_completion_tokens} tokens, reasoning included")
    if t.init_from:                                             # the adapter an earlier run saved, in place of the fresh one
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file
        saved = load_file(str(Path(t.init_from) / "adapter_model.safetensors"))
        loaded = set_peft_model_state_dict(trainer.model, saved)
        mine = {name: value for name, value in trainer.model.named_parameters() if "lora_" in name}
        if getattr(loaded, "unexpected_keys", None) or len(saved) != len(mine):
            raise ValueError(f"The adapter in {t.init_from} does not fit this model: it has {len(saved)} tensors, the model's "
                             f"adapter has {len(mine)}, and {len(getattr(loaded, 'unexpected_keys', None) or [])} were not recognised")
        restored = get_peft_model_state_dict(trainer.model)
        if saved.keys() != restored.keys() or any(not restored[k].detach().cpu().equal(v) for k, v in saved.items()):
            raise ValueError("The complete starting adapter was not restored exactly")
        if use_vllm:
            trainer._last_loaded_step = -1  # the first reading must see the restored weights
        echo(f"Starting from the adapter in {t.init_from}: {len(saved)} tensors")
    record(0, last=t.steps == 0)
    if diagnostic:
        diagnose(0)
    echo(f"The first measurement took {curve[0]['measure_seconds']:.0f} seconds")
    if t.steps > 0:
        trainer.train()
        trainer.save_model(str(out / "adapter"))
        (out / "steps.json").write_text(json.dumps(steps_log, indent=1))
    first, last = curve[0], curve[-1]
    brief = lambda row: {key: value for key, value in row["family"].items() if key != "games"}   # noqa: E731
    with_named = [row for row in curve if "named" in row]
    summary: dict[str, Any] = {
        "seed": seed, "model": m.name, "rival": t.rival, "steps": trainer.state.global_step if t.steps else 0,
        "minutes": (time.time() - started) / 60, "measurements": len(curve), "family_first": brief(first), "family_last": brief(last),
        "named_first": {name: {k: v for k, v in figures.items() if k != "strategy"} for name, figures in with_named[0]["named"].items()}
        if with_named else {},
        "named_last": {name: {k: v for k, v in figures.items() if k != "strategy"} for name, figures in with_named[-1]["named"].items()}
        if with_named else {},
        "seconds_per_step": (steps_log[-1]["seconds"] - steps_log[0]["seconds"]) / max(1, len(steps_log) - 1) if len(steps_log) > 1 else None}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    echo(f"Against {t.rival}, {summary['steps']} steps in {summary['minutes']:.1f} minutes: at the fixed games "
         f"{first['family']['share_of_random']:.2f} -> {last['family']['share_of_random']:.2f} of random play's exploitability"
         + "".join(f"; {name} {summary['named_first'][name]['share_of_random']:.2f} -> {figures['share_of_random']:.2f}"
                   for name, figures in summary["named_last"].items()))
    echo("Run complete.")
    return {**summary, "trainer": trainer}
