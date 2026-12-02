"""Train and evaluate one experiment on the exchange game.

    python -m selfplay.exchange_lab run CONFIG.toml --seed 1

Writes to the output folder: config.json, reference.json (how the scripted
strategies score on the panels), metrics.jsonl (one line per update), eval.jsonl
(one line per evaluation), checkpoints/ and summary.json.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import random
import time
from typing import Any

import torch

from selfplay.exchange.traders import STRATEGIES

from . import game
from .config import Config
from .policy import TextPolicy, load_checkpoint, save_checkpoint

REFERENCES = ("idle", "taker", "maker", "both")


def sft_examples(games: list[game.Game], cfg: Config, rng: random.Random) -> list[dict[str, Any]]:
    """The teacher's answer at turns the lineup met, as supervised examples."""
    decisions = [d for played in games for d in played.decisions]
    if len(decisions) > cfg.train.examples_per_update:
        decisions = rng.sample(decisions, cfg.train.examples_per_update)
    return [{"observation": d.observation, "last": d.last, "text": d.teacher, "weight": 1.0} for d in decisions]


class Run:
    def __init__(self, cfg: Config, seed: int, out: Path, policy: TextPolicy | None = None):
        self.cfg, self.seed, self.out = cfg, seed, Path(out)
        self.policy = policy or TextPolicy(cfg.model, seed)
        self.optimizer = torch.optim.AdamW(list(self.policy.trainable().values()), lr=cfg.train.learning_rate,
                                           weight_decay=cfg.train.weight_decay)
        self.update = 0

    # ----- persistence -----
    def log(self, name: str, row: dict[str, Any]) -> None:
        with (self.out / name).open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")

    def save(self) -> None:
        save_checkpoint(self.out / "checkpoints" / f"update-{self.update:05d}", self.policy, self.optimizer,
                        {"update": self.update, "seed": self.seed})
        (self.out / "latest.json").write_text(json.dumps({"update": self.update}))

    def restore(self) -> None:
        latest = json.loads((self.out / "latest.json").read_text())["update"]
        self.update = load_checkpoint(self.out / "checkpoints" / f"update-{latest:05d}", self.policy, self.optimizer)["update"]

    # ----- playing -----
    def lineups(self, count: int) -> list[list[str]]:
        return [game.rotate(self.cfg.train.lineup, index if self.cfg.train.rotate_seats else 0) for index in range(count)]

    def evaluate(self, panel: str) -> dict[str, Any]:
        started = time.time()
        result = game.evaluate(self.cfg, "learner", {"learner": self.policy.writer(self.cfg.eval.greedy)}, panel)
        result.update(update=self.update, seconds=time.time() - started)
        self.log("eval.jsonl", result)
        return result

    # ----- learning -----
    def learn(self, examples: list[dict[str, Any]]) -> dict[str, float]:
        """``steps_per_update`` optimizer steps, each on an equal random share of this update's examples."""
        t = self.cfg.train
        steps = min(t.steps_per_update, len(examples))
        if steps > 1:
            examples = list(examples)
            random.Random(game.derive_seed("exchange-minibatch", self.seed, self.update)).shuffle(examples)
        totals: dict[str, float] = defaultdict(float)
        for index in range(steps):
            share = examples[index::steps]
            stats = self.policy.gradient_step(share, self.optimizer, grad_clip=t.grad_clip)
            for key, value in stats.items():   # example-weighted means; token counts are summed
                totals[key] += value if key in ("tokens", "answer_tokens") else value * len(share) / len(examples)
        return {**totals, "steps": float(steps)}

    def step(self) -> dict[str, Any]:
        t = self.cfg.train
        started = time.time()
        seeds = [game.train_seed(self.seed, self.update, g) for g in range(t.games_per_update)]
        games = game.play_games(self.cfg, seeds, self.lineups(len(seeds)), {"learner": self.policy.writer()},
                                sample_seed=game.derive_seed("exchange-sample", self.seed, self.update),
                                record="all", teacher=t.teacher)
        collected = time.time()
        examples = sft_examples(games, self.cfg, random.Random(game.derive_seed("exchange-sft", self.seed, self.update)))
        stats = self.learn(examples)
        finished = time.time()
        self.update += 1
        row = {"update": self.update, "mode": t.mode, "games": len(games), "examples": len(examples), **stats,
               "collect_seconds": collected - started, "learn_seconds": finished - collected,
               "examples_per_second": len(examples) / max(1e-9, finished - started)}
        self.log("metrics.jsonl", row)
        return row


def reference(cfg: Config, panel: str) -> dict[str, Any]:
    """How scripted strategies score as the candidate on a panel: the scale for every result."""
    names = dict.fromkeys((*REFERENCES, cfg.train.teacher))
    return {name: game.evaluate(cfg, name, {}, panel) for name in names if name in STRATEGIES}


def _line(result: dict[str, Any]) -> str:
    return (f"profit ${result['mean_profit']:+.2f} (from trading ${result['mean_trading_profit']:+.2f}), "
            f"same as the teacher on {result['teacher_agreement']:.0%} of turns, "
            f"{result['lines_per_turn']:.1f} lines a turn, {result['refused_line_share']:.0%} refused, "
            f"{result['unreadable_line_share']:.0%} unreadable")


def run(cfg: Config, seed: int, out: str | Path, *, resume: bool = False, policy: TextPolicy | None = None,
        echo=print) -> dict[str, Any]:
    out = Path(out)
    if (out / "summary.json").exists():
        echo(f"{out} already has a finished run; choose another --out or delete it to rerun.")
        return json.loads((out / "summary.json").read_text())
    resuming = resume and (out / "latest.json").exists()
    if out.exists() and any(out.iterdir()) and not resuming:
        raise FileExistsError(f"{out} is not empty. Pass --resume to continue it, or choose another --out.")
    out.mkdir(parents=True, exist_ok=True)
    resolved = {"config": cfg.to_dict(), "seed": seed}
    if resuming and json.loads((out / "config.json").read_text()) != resolved:
        raise ValueError("Config or seed differs from the run being resumed")
    (out / "config.json").write_text(json.dumps(resolved, indent=2, sort_keys=True))
    experiment = Run(cfg, seed, out, policy)
    teacher = cfg.train.teacher
    base_dev = None
    if resuming:
        experiment.restore()
        echo(f"Resumed at update {experiment.update}")
        base_final = json.loads((out / "base-final.json").read_text())
    else:
        if cfg.train.init_from:
            load_checkpoint(Path(cfg.train.init_from), experiment.policy)
        scores = {panel: reference(cfg, panel) for panel in ("dev", "final")}
        (out / "reference.json").write_text(json.dumps(scores, indent=2, sort_keys=True))
        echo("Scripted strategies on the final panel: " + ", ".join(
            f"{name} ${result['mean_profit']:+.2f}" for name, result in scores["final"].items()))
        base_final = experiment.evaluate("final")
        (out / "base-final.json").write_text(json.dumps(base_final, sort_keys=True))
        echo(f"update 0, final panel: {_line(base_final)}")
        base_dev = experiment.evaluate("dev")
        echo(f"update 0, dev panel: {_line(base_dev)}")
        experiment.save()
    while experiment.update < cfg.train.updates:
        row = experiment.step()
        echo(f"update {row['update']}: loss {row['loss']:.4f} per answer token, grad {row['grad_norm']:.3f} "
             f"({row['collect_seconds']:.1f}s play, {row['learn_seconds']:.1f}s learn)")
        last = experiment.update == cfg.train.updates
        if cfg.eval.every and experiment.update % cfg.eval.every == 0 and not last:
            echo(f"  dev panel: {_line(experiment.evaluate('dev'))}")
        if last or (cfg.train.checkpoint_every and experiment.update % cfg.train.checkpoint_every == 0):
            experiment.save()
    if cfg.train.updates == 0 and base_dev is not None:
        dev, final = base_dev, base_final      # nothing was trained: this run only scores the starting checkpoint
    else:
        dev, final = experiment.evaluate("dev"), experiment.evaluate("final")
    scores = json.loads((out / "reference.json").read_text())
    keep = ("mean_profit", "mean_trading_profit", "mean_profit_by_opponent", "mean_parts", "teacher_agreement",
            "lines_per_turn", "refused_line_share", "unreadable_line_share", "silent_turn_share")
    summary = {"seed": seed, "updates": experiment.update, "mode": cfg.train.mode, "teacher": teacher,
               "final_checkpoint": str(out / "checkpoints" / f"update-{experiment.update:05d}"),
               "base": {k: base_final[k] for k in keep}, "final": {k: final[k] for k in keep},
               "dev_final": {k: dev[k] for k in ("mean_profit", "mean_trading_profit", "teacher_agreement")},
               "strategies": {name: result["mean_profit"] for name, result in scores["final"].items()},
               "final_minus_base": game.paired_difference(base_final, final, cfg.eval.bootstrap, seed),
               "final_minus_teacher": game.paired_difference(scores["final"][teacher], final, cfg.eval.bootstrap, seed)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    gap = summary["final_minus_teacher"]
    echo(f"Final panel: {_line(final)}")
    echo(f"Final panel: start ${base_final['mean_profit']:+.2f} -> end ${final['mean_profit']:+.2f}; the teacher "
         f"({teacher}) earns ${summary['strategies'][teacher]:+.2f}; end minus teacher ${gap['mean_difference']:+.2f}, "
         f"95% interval {[round(x, 2) for x in gap['interval_95']]}")
    return summary
