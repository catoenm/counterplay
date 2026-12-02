"""The experiment loop: evaluate, collect fresh games, take one optimizer step, repeat.

A run is resumable: its folder holds the resolved config, a metrics log and
checkpoints, and ``run(..., resume=True)`` continues from the last checkpoint.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean
import time
from typing import Any

import torch

from . import game
from .config import BOTS, Config
from .policy import LabelPolicy, load_checkpoint, save_checkpoint


def returns(round_profit: list[int], cfg: Config) -> list[float]:
    """Per-decision return for one seat's game, before any baseline."""
    t = cfg.train
    if t.credit == "terminal":
        values = [float(sum(round_profit))] * len(round_profit)
    else:   # reward-to-go: a decision is credited only with fills from its own round onward
        values, running = [0.0] * len(round_profit), 0.0
        for index in range(len(round_profit) - 1, -1, -1):
            running = round_profit[index] + t.discount * running
            values[index] = running
    return [v / (128 + abs(v)) if t.reward == "bounded" else v / t.reward_scale for v in values]


def rl_examples(games: list[game.Game], cfg: Config) -> list[dict[str, Any]]:
    """REINFORCE examples for every learner decision: weight = return - baseline."""
    rows = []   # (game index, round, decision, return)
    for index, played in enumerate(games):
        per_seat = {seat: returns(played.round_profit[seat], cfg)
                    for seat, controller in enumerate(played.lineup) if controller == "learner"}
        rows += [(index, d.round, d, per_seat[d.seat]) for d in played.decisions if d.controller == "learner"]
    if cfg.train.baseline == "time":
        # Leave-one-game-out mean at the same round: it never includes the game being
        # credited, so it does not bias the gradient.
        by_round = defaultdict(lambda: defaultdict(list))
        for index, round_index, _, value in rows:
            by_round[round_index][index].append(value[round_index])
        def baseline(index, round_index):
            others = [v for g, values in by_round[round_index].items() if g != index for v in values]
            return mean(others) if others else 0.0
    else:
        def baseline(index, round_index):
            return 0.0
    advantages = [value[round_index] - baseline(index, round_index) for index, round_index, _, value in rows]
    if cfg.train.normalize_advantage and advantages:
        scale = (sum(a * a for a in advantages) / len(advantages)) ** 0.5
        advantages = [a / (scale + 1e-8) for a in advantages]
    return [{"observation": d.observation, "actions": d.actions, "choice": d.choice, "weight": a}
            for (_, _, d, _), a in zip(rows, advantages)]


def sft_examples(games: list[game.Game], cfg: Config, rng: random.Random) -> list[dict[str, Any]]:
    """Cross-entropy examples: the teacher's action in states visited by the lineup."""
    decisions = [d for played in games for d in played.decisions]
    if len(decisions) > cfg.train.examples_per_update:
        decisions = rng.sample(decisions, cfg.train.examples_per_update)
    return [{"observation": d.observation, "actions": d.actions, "choice": d.teacher, "weight": 1.0}
            for d in decisions]


class Run:
    def __init__(self, cfg: Config, seed: int, out: Path, policy: LabelPolicy | None = None):
        self.cfg, self.seed, self.out = cfg, seed, Path(out)
        self.policy = policy or LabelPolicy(cfg.model, cfg.prompt, seed)
        self.optimizer = torch.optim.AdamW(list(self.policy.trainable().values()), lr=cfg.train.learning_rate,
                                           weight_decay=cfg.train.weight_decay)
        self.update = 0
        self.snapshots: list[dict[str, torch.Tensor]] = []

    # ----- persistence -----
    def log(self, name: str, row: dict[str, Any]) -> None:
        with (self.out / name).open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")

    def save(self) -> None:
        save_checkpoint(self.out / "checkpoints" / f"update-{self.update:05d}", self.policy, self.optimizer,
                        {"update": self.update, "seed": self.seed, "snapshots": self.snapshots})
        (self.out / "latest.json").write_text(json.dumps({"update": self.update}))

    def restore(self) -> None:
        latest = json.loads((self.out / "latest.json").read_text())["update"]
        extra = load_checkpoint(self.out / "checkpoints" / f"update-{latest:05d}", self.policy, self.optimizer)
        self.update, self.snapshots = extra["update"], extra["snapshots"]

    # ----- playing -----
    def actors(self, greedy: bool = False) -> dict[str, game.Actor]:
        actors = {"learner": self.policy.actor(greedy)}
        for index, snapshot in enumerate(self.snapshots):
            def past(items, rngs, snapshot=snapshot):
                with self.policy.using(snapshot):
                    return self.policy.act(items, rngs)
            actors[f"past:{index}"] = past
        return actors

    def lineups(self, count: int) -> list[list[str]]:
        rng = random.Random(game.derive_seed("lineup", self.seed, self.update))
        result = []
        for index in range(count):
            lineup = game.rotate(self.cfg.train.lineup, index if self.cfg.train.rotate_seats else 0)
            # A "past" seat plays a uniformly drawn earlier snapshot, or the learner's
            # current weights (without learning from that seat) until one exists.
            result.append([(f"past:{rng.randrange(len(self.snapshots))}" if self.snapshots else "current")
                           if c == "past" else c for c in lineup])
        return result

    def evaluate(self, panel: str) -> dict[str, Any]:
        started = time.time()
        result = game.evaluate(self.cfg, "learner", {"learner": self.policy.actor(self.cfg.eval.greedy)}, panel)
        result.update(update=self.update, seconds=time.time() - started)
        self.log("eval.jsonl", result)
        return result

    # ----- learning -----
    def learn(self, examples: list[dict[str, Any]], entropy_coef: float) -> dict[str, float]:
        """``steps_per_update`` optimizer steps, each on an equal random share of this update's examples."""
        t = self.cfg.train
        steps = min(t.steps_per_update, len(examples))
        if steps > 1:
            examples = list(examples)
            random.Random(game.derive_seed("minibatch", self.seed, self.update)).shuffle(examples)
        totals: dict[str, float] = defaultdict(float)
        for index in range(steps):
            share = examples[index::steps]
            stats = self.policy.gradient_step(share, self.optimizer, entropy_coef=entropy_coef, grad_clip=t.grad_clip)
            for key, value in stats.items():   # example-weighted means; tokens are summed
                totals[key] += value if key == "tokens" else value * len(share) / len(examples)
        return {**totals, "steps": float(steps)}

    def step(self) -> dict[str, Any]:
        t = self.cfg.train
        started = time.time()
        seeds = [game.train_seed(self.seed, self.update, g) for g in range(t.games_per_update)]
        actors = self.actors()
        actors["current"] = actors["learner"]
        games = game.play_games(self.cfg, seeds, self.lineups(len(seeds)), actors,
                                sample_seed=game.derive_seed("sample", self.seed, self.update),
                                record="all" if t.mode == "sft" else "model", teacher=t.teacher)
        collected = time.time()
        if t.mode == "sft":
            examples = sft_examples(games, self.cfg, random.Random(game.derive_seed("sft", self.seed, self.update)))
            entropy_coef = 0.0
        else:
            examples, entropy_coef = rl_examples(games, self.cfg), t.entropy_coef
        stats = self.learn(examples, entropy_coef)
        finished = time.time()
        self.update += 1
        learner = [(played, seat) for played in games for seat, c in enumerate(played.lineup) if c == "learner"]
        decisions = [d for played in games for d in played.decisions if d.controller == "learner"]
        row = {"update": self.update, "mode": t.mode, "games": len(games), "examples": len(examples), **stats,
               "collect_seconds": collected - started, "learn_seconds": finished - collected,
               "examples_per_second": len(examples) / max(1e-9, finished - started)}
        if learner:
            row.update(learner_mean_profit=mean(played.profit[seat] for played, seat in learner),
                       learner_hold_share=mean(d.actions[d.choice]["type"] == "hold" for d in decisions),
                       learner_teacher_agreement=mean(d.choice == d.teacher for d in decisions))
        self.log("metrics.jsonl", row)
        if t.snapshot_every and self.update % t.snapshot_every == 0:
            self.snapshots.append(self.policy.state())
        return row


def bot_reference(cfg: Config, panel: str) -> dict[str, Any]:
    """How the scripted bots score as the candidate on a panel: the scale for every result."""
    return {bot: game.evaluate(cfg, bot, {}, panel) for bot in BOTS}


def run(cfg: Config, seed: int, out: str | Path, *, resume: bool = False, policy: LabelPolicy | None = None,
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
    if resuming:
        experiment.restore()
        echo(f"Resumed at update {experiment.update}")
        base_final = json.loads((out / "base-final.json").read_text())
    else:
        if cfg.train.init_from:
            load_checkpoint(Path(cfg.train.init_from), experiment.policy)
        reference = {panel: bot_reference(cfg, panel) for panel in ("dev", "final")}
        (out / "reference.json").write_text(json.dumps(reference, indent=2, sort_keys=True))
        echo("Scripted bots on the final panel: " + ", ".join(
            f"{bot} {reference['final'][bot]['mean_profit']:+.1f}" for bot in BOTS))
        base_final = experiment.evaluate("final")
        (out / "base-final.json").write_text(json.dumps(base_final, sort_keys=True))
        dev = experiment.evaluate("dev")
        echo(f"update 0: final-panel profit {base_final['mean_profit']:+.2f}, dev profit {dev['mean_profit']:+.2f}, "
             f"teacher agreement {dev['teacher_agreement']:.2f}")
        experiment.save()
    while experiment.update < cfg.train.updates:
        row = experiment.step()
        echo(f"update {row['update']}: loss {row['loss']:+.4f} entropy {row['entropy']:.3f} "
             f"grad {row['grad_norm']:.3f} " + (f"profit {row['learner_mean_profit']:+.1f} "
             f"hold {row['learner_hold_share']:.2f} " if "learner_mean_profit" in row else "")
             + f"match {row['argmax_match']:.2f} ({row['collect_seconds']:.1f}s play, {row['learn_seconds']:.1f}s learn)")
        last = experiment.update == cfg.train.updates
        if cfg.eval.every and experiment.update % cfg.eval.every == 0 and not last:
            dev = experiment.evaluate("dev")
            echo(f"  dev profit {dev['mean_profit']:+.2f}, teacher agreement {dev['teacher_agreement']:.2f}, "
                 f"hold share {dev['action_share']['hold']:.2f}")
        if last or (cfg.train.checkpoint_every and experiment.update % cfg.train.checkpoint_every == 0):
            experiment.save()
    dev, final = experiment.evaluate("dev"), experiment.evaluate("final")
    reference = json.loads((out / "reference.json").read_text())
    summary = {"seed": seed, "updates": experiment.update, "mode": cfg.train.mode,
               "final_checkpoint": str(out / "checkpoints" / f"update-{experiment.update:05d}"),
               "base": {k: base_final[k] for k in ("mean_profit", "mean_profit_by_opponent", "teacher_agreement", "action_share")},
               "final": {k: final[k] for k in ("mean_profit", "mean_profit_by_opponent", "teacher_agreement", "action_share")},
               "dev_final": {k: dev[k] for k in ("mean_profit", "teacher_agreement")},
               "bots": {bot: reference["final"][bot]["mean_profit"] for bot in BOTS},
               "final_minus_base": game.paired_difference(base_final, final, cfg.eval.bootstrap, seed)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    difference = summary["final_minus_base"]
    echo(f"Final panel: base {base_final['mean_profit']:+.2f} -> final {final['mean_profit']:+.2f} "
         f"(change {difference['mean_difference']:+.2f}, 95% interval {difference['interval_95']}); "
         f"signal bot {summary['bots']['signal']:+.2f}, hold 0")
    return summary
