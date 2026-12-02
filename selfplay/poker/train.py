"""Self-play on a small betting game, with every score and every measurement computed exactly.

    python -m selfplay.poker run CONFIG.toml --seed 1

One process, no generations to restart. At each step:

1. The model's whole strategy is read from its answer probabilities at every decision point (``table.py``).
2. The simulator computes, for every decision point and action, what the action is worth against that
   strategy (the model playing itself), exactly, with no hands dealt (``solve.action_values``).
3. The trainer samples answers at some decision points and is rewarded with those values, less a small
   charge for making an already-likely choice, which pulls the strategy toward mixing its play.

Every few steps the strategy is measured, also exactly: how much the best possible opponent would win from
it (its exploitability), how it does against a near-unexploitable strategy, and the same for games it never
trains on. Written to the output folder: config.json, reference.json (random play and the solver, for
scale), curve.jsonl (one line per measurement), adapter/ and summary.json.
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

from . import game, solve, table  # noqa: E402
from .config import GAMES, Config  # noqa: E402
from .text import parse, render  # noqa: E402


def reference(cfg: Config) -> dict[str, dict[str, float]]:
    """Per game: how exploitable random play is, and how close the solver's strategy gets to unexploitable."""
    out = {}
    for name in (cfg.train.game, *cfg.measure.held_out):
        rules = GAMES[name]
        solved = solve.solve(rules, cfg.measure.solver_iterations)
        out[name] = {"decision_points": len(game.infosets(rules)),
                     "random_exploitability": solve.exploitability(rules, solve.uniform(rules)),
                     "solver_exploitability": solve.exploitability(rules, solved),
                     "first_player_value": solve.value(rules, solved, solved)}
    return out


def measure(cfg: Config, model: Any, tokenizer: Any, ids: dict[str, list[int]], solved: dict[str, solve.Strategy]) -> dict[str, Any]:
    """The model's strategy in the training game and in each game it never trains on, measured exactly."""
    out: dict[str, Any] = {}
    for name in (cfg.train.game, *cfg.measure.held_out):
        rules = GAMES[name]
        strategy, stats = table.policy_table(model, tokenizer, rules, ids=ids)
        entropy = sum(-sum(p * math.log(p) for p in probabilities.values() if p > 0) for probabilities in strategy.values())
        out[name] = {"exploitability": solve.exploitability(rules, strategy),
                     # What it wins a hand against the solver's strategy, averaged over the two seats (never above about 0).
                     "against_solver": (solve.value(rules, strategy, solved[name]) - solve.value(rules, solved[name], strategy)) / 2,
                     "legal_share": stats["legal_share"], "lowest_legal_share": stats["lowest_legal_share"],
                     "mean_entropy": entropy / len(strategy)}
    return out


def run(cfg: Config, seed: int, out: str | Path, *, model: Any = None, tokenizer: Any = None, use_vllm: bool = True,
        extra: dict[str, Any] | None = None, echo=print) -> dict[str, Any]:
    """Train and measure. ``model`` and ``tokenizer`` replace the configured model (a tiny one, for tests) and
    ``extra`` overrides trainer settings."""
    import datasets
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    out, t, m = Path(out), cfg.train, cfg.model
    if (out / "summary.json").exists():
        echo(f"{out} already has a finished run; choose another --out or delete it to rerun.")
        return json.loads((out / "summary.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"config": cfg.to_dict(), "seed": seed}, indent=2, sort_keys=True))
    started = time.time()
    rules = GAMES[t.game]
    points = list(game.infosets(rules))
    scale = reference(cfg)
    (out / "reference.json").write_text(json.dumps(scale, indent=2, sort_keys=True))
    solved = {name: solve.solve(GAMES[name], cfg.measure.solver_iterations) for name in scale}
    echo(f"{t.game}: {len(points)} decision points; random play is exploitable for {scale[t.game]['random_exploitability']:.3f} "
         f"chips a hand, the solver's strategy for {scale[t.game]['solver_exploitability']:.3f}")

    order = random.Random(seed)
    indexes: list[int] = []
    while len(indexes) < max(1, t.steps) * t.points_per_step:        # every decision point equally often, in shuffled passes
        sweep = list(range(len(points)))
        order.shuffle(sweep)
        indexes += sweep
    rows = [{"prompt": [{"role": "user", "content": render(rules, points[i])}], "point": i}
            for i in indexes[:max(1, t.steps) * t.points_per_step]]

    holder: dict[str, Any] = {"calls": 0, "average": None, "refreshes": 0}

    def refresh() -> None:
        strategy, _ = table.policy_table(holder["model"], holder["tokenizer"], rules, ids=holder["ids"])
        holder["refreshes"] += 1
        if holder["average"] is None:
            holder["average"] = {i: dict(p) for i, p in strategy.items()}
        else:
            n = holder["refreshes"]
            holder["average"] = {i: {a: holder["average"][i][a] + (p - holder["average"][i][a]) / n for a, p in probabilities.items()}
                                 for i, probabilities in strategy.items()}
        rival = strategy if t.rival == "latest" else holder["average"]
        holder["strategy"], holder["worth"] = strategy, solve.action_values(rules, strategy, rival)

    def exact(completions: list[Any], point: list[int], log_metric=None, **_: Any) -> list[float]:
        if holder["calls"] % t.refresh == 0:
            refresh()
        holder["calls"] += 1
        rewards, illegal = [], 0
        for completion, index in zip(completions, point):
            text = completion[-1]["content"] if isinstance(completion, list) else str(completion)
            infoset = points[int(index)]
            worth = holder["worth"].get(infoset) or {a: 0.0 for a in game.legal(rules, infoset[3])}   # never reached: no signal
            action = parse(text)
            if action in worth:
                rewards.append(worth[action] - t.pull * math.log(max(holder["strategy"][infoset][action], 1e-6)))
            else:
                illegal += 1
                rewards.append(min(worth.values()) - t.illegal_cost)
        if callable(log_metric) and rewards:
            log_metric("answers/illegal_share", illegal / len(rewards))
        return rewards

    settings = dict(
        output_dir=str(out / "trainer"), max_steps=max(1, t.steps), seed=seed,
        per_device_train_batch_size=t.answers, gradient_accumulation_steps=t.points_per_step, num_generations=t.answers,
        max_completion_length=m.max_completion_tokens, learning_rate=t.learning_rate, lr_scheduler_type="constant",
        loss_type=t.loss_type, epsilon=t.epsilon, beta=0.0,
        # Scores are exact and in chips: leave them unscaled, so that steps shrink as the actions' values even out.
        scale_rewards="none", temperature=t.temperature, mask_truncated_completions=False,
        chat_template_kwargs={"enable_thinking": False},
        use_vllm=use_vllm, vllm_mode="colocate", vllm_gpu_memory_utilization=t.engine_memory,
        vllm_max_model_length=m.context_tokens, vllm_enable_sleep_mode=t.engine_sleeps,
        logging_steps=1, report_to="none", log_completions=False, save_strategy="no", disable_tqdm=True)
    settings.update(extra or {})
    curve: list[dict[str, Any]] = []

    def record(step: int) -> None:
        row = {"step": step, "minutes": (time.time() - started) / 60, **measure(cfg, holder["model"], holder["tokenizer"], holder["ids"], solved)}
        curve.append(row)
        with (out / "curve.jsonl").open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
        here = row[t.game]
        echo(f"step {step}: exploitable for {here['exploitability']:.3f} chips a hand (random {scale[t.game]['random_exploitability']:.3f}); "
             f"against the solver {here['against_solver']:+.3f}; legal answers {here['legal_share']:.0%}; never trained on: "
             + ", ".join(f"{name} {row[name]['exploitability']:.3f} (random {scale[name]['random_exploitability']:.3f})"
                         for name in cfg.measure.held_out))

    class Watch(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step % cfg.measure.every == 0 or state.global_step >= t.steps:
                record(state.global_step)
            if t.max_minutes and time.time() - started > t.max_minutes * 60 and state.global_step < t.steps:
                echo(f"Stopping after {state.global_step} of {t.steps} steps: the run's {t.max_minutes:g} minutes are used up")
                if state.global_step % cfg.measure.every:
                    record(state.global_step)
                control.should_training_stop = True

    targets = "all-linear" if list(m.lora_targets) == ["all-linear"] else list(m.lora_targets)
    trainer = GRPOTrainer(
        model=model if model is not None else m.name, reward_funcs=exact, args=GRPOConfig(**settings),
        train_dataset=datasets.Dataset.from_list(rows), processing_class=tokenizer, callbacks=[Watch()],
        peft_config=LoraConfig(r=m.lora_rank, lora_alpha=m.lora_alpha, target_modules=targets,
                               exclude_modules=m.lora_exclude or None, task_type="CAUSAL_LM"))
    reader = trainer.processing_class
    reader = getattr(reader, "tokenizer", reader)                     # a processor wraps the tokenizer
    holder.update(model=trainer.model, tokenizer=reader, ids=table.action_token_ids(reader))
    echo(f"Adapters on {sum('.lora_A' in name for name, _ in trainer.model.named_parameters())} layers; action words map to "
         + ", ".join(f"{len(tokens)} tokens for {action}" for action, tokens in holder["ids"].items()))
    record(0)
    if t.steps > 0:
        trainer.train()
        trainer.save_model(str(out / "adapter"))
    first, last = curve[0], curve[-1]
    best = min(curve, key=lambda row: row[t.game]["exploitability"])
    summary = {"seed": seed, "model": m.name, "game": t.game, "steps": trainer.state.global_step, "minutes": (time.time() - started) / 60,
               "reference": scale, "first": first, "last": last, "lowest_exploitability": {"step": best["step"], **best[t.game]},
               "measurements": len(curve)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    echo(f"{t.game}, {trainer.state.global_step} steps in {summary['minutes']:.1f} minutes: exploitability "
         f"{first[t.game]['exploitability']:.3f} -> {last[t.game]['exploitability']:.3f} (lowest {best[t.game]['exploitability']:.3f} at "
         f"step {best['step']}); never trained on: "
         + ", ".join(f"{name} {first[name]['exploitability']:.3f} -> {last[name]['exploitability']:.3f}" for name in cfg.measure.held_out))
    echo("Run complete.")
    return {**summary, "trainer": trainer}
