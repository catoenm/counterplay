"""One experiment, in stages: score the untrained model, make the starting model (by imitation, or
from an earlier run's adapter), score it, train on profit, score the result.

Each stage that needs the GPU has it to itself: the server is stopped before
training starts, and training runs in its own process. Results are written as
they arrive, so a run that is cut off keeps what it finished:

    config.json      the settings and seed
    reference.json   how the scripted strategies score on the development panel
    eval.jsonl       one line per scoring of a model (stage, thinking on or off, profit, speed)
    imitation/       the adapter after the imitation stage, when the run has one (imitation.json: its loss)
    training.json    reward and answer statistics per training step
    adapter/         the adapter the profit stage trained (on top of the start, when there is one)
    summary.json     written last
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable

from selfplay.exchange_lab import game
from selfplay.exchange_lab.remote import endpoint_actor

from . import server
from .config import Config

REFERENCES = ("idle", "taker", "maker", "both")
_OURS = re.compile(r"(step \d+: reward|imitation step \d+: loss|Training finished|Imitation finished|Merged model|Adapters on|"
                   r"Stopping after|Stopping imitation|\d+ situations from|\d+ imitation examples|Replay players:).*")


def _line(result: dict[str, Any]) -> str:
    used = result["usage"]
    return (f"profit ${result['mean_profit']:+.2f} (from trading ${result['mean_trading_profit']:+.2f}), "
            f"{result['lines_per_turn']:.1f} lines a turn, {result['refused_line_share']:.0%} refused, "
            f"{result['unreadable_line_share']:.0%} unreadable, {used['unfinished']} of {used['requests']} answers without "
            f"orders; {result['completion_tokens_per_turn']:.0f} tokens a turn, "
            f"{result['completion_tokens_per_second']:.0f} a second, {used['seconds']:.0f}s"
            + (f"; the server refused {used['refused']} requests ({used['first_refusal'][:160]})" if used.get("refused") else ""))


def score(cfg: Config, url: str, mode: str, panel: str, stage: str) -> dict[str, Any]:
    """Score the served model on a panel, reasoning or not."""
    thinking = mode == "thinking"
    actor = endpoint_actor(url, server.SERVED_NAME, thinking=thinking, concurrency=cfg.server.concurrency,
                           max_tokens=cfg.model.max_completion_tokens if thinking else cfg.eval.plain_tokens)
    result = game.evaluate(cfg.lab(), "learner", {"learner": actor}, panel)
    used = dict(actor.usage)
    result.update(stage=stage, mode=mode, usage=used,
                  completion_tokens_per_turn=used["completion_tokens"] / max(1, used["requests"]),
                  completion_tokens_per_second=used["completion_tokens"] / max(1e-9, used["seconds"]))
    return result


def run_stage(out: Path, label: str, command: list[str], log: str, echo=print) -> None:
    """Run one training process, keeping its whole output in a log and relaying the lines that are ours."""
    started = time.time()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (out / log).parent.mkdir(parents=True, exist_ok=True)
    with (out / log).open("a") as stream:
        for line in process.stdout:
            stream.write(line)
            # A progress bar or a table can share a line with ours, so look for our lines anywhere in it.
            shown = _OURS.search(line)
            if shown:
                echo(shown.group(0).rstrip()[:300])
            elif "Error" in line or "Traceback" in line:
                echo(line.rstrip()[:300])
    process.stdout.close()
    if process.wait() != 0:
        raise RuntimeError(f"{label} stopped with exit code {process.returncode}; see {out / log}")
    echo(f"{label} stage took {(time.time() - started) / 60:.1f} minutes")


def run(cfg: Config, seed: int, out: str | Path, *, config_path: str | Path | None = None, overrides: list[str] | None = None,
        merged: Path | None = None, launch: Callable[[str], list[str]] | None = None,
        train_command: list[str] | None = None, start_command: list[str] | None = None, echo=print) -> dict[str, Any]:
    """Run the stages. ``launch`` builds the server command for a model; ``train_command`` replaces the
    profit stage's process and ``start_command`` the one that makes its starting model (all three are for
    tests; the defaults are vLLM and this package's trainers)."""
    out = Path(out)
    # vLLM's default sampler builds a component at start-up with tools a rented pod does not have (the first
    # smoke test stopped there); its built-in one needs nothing. The server and the trainer both inherit this.
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    if (out / "summary.json").exists():
        echo(f"{out} already has a finished run; choose another --out or delete it to rerun.")
        return json.loads((out / "summary.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    resolved = {"config": cfg.to_dict(), "seed": seed}
    if (out / "config.json").exists() and json.loads((out / "config.json").read_text()) != resolved:
        raise ValueError("Config or seed differs from the run already in this folder")
    (out / "config.json").write_text(json.dumps(resolved, indent=2, sort_keys=True))
    merged = merged or Path("/workspace/merged") / out.name
    launch = launch or (lambda model: server.command(model, port=cfg.server.port, memory=cfg.server.memory,
                                                     context_tokens=cfg.model.context_tokens))
    done = [json.loads(line) for line in (out / "eval.jsonl").read_text().splitlines()] if (out / "eval.jsonl").exists() else []

    def scored(stage: str, mode: str, panel: str) -> dict[str, Any] | None:
        return next((r for r in done if (r["stage"], r["mode"], r["panel"]) == (stage, mode, panel)), None)

    def score_all(stage: str, model: str, wanted: list[tuple[str, str]]) -> None:
        missing = [(mode, panel) for mode, panel in wanted if scored(stage, mode, panel) is None]
        if not missing:
            return
        with server.serving(launch(model), port=cfg.server.port, log=out / f"server-{stage}.log",
                            start_seconds=cfg.server.start_seconds, model=model) as url:
            for mode, panel in missing:
                result = score(cfg, url, mode, panel, stage)
                done.append(result)
                with (out / "eval.jsonl").open("a") as stream:
                    stream.write(json.dumps(result, sort_keys=True) + "\n")
                echo(f"{stage}, {panel} panel, {'reasoning' if mode == 'thinking' else 'no reasoning'}: {_line(result)}")

    if not (out / "reference.json").exists():
        reference = {name: game.evaluate(cfg.lab(), name, {}, "dev") for name in REFERENCES}
        (out / "reference.json").write_text(json.dumps(reference, indent=2, sort_keys=True))
    reference = json.loads((out / "reference.json").read_text())
    if cfg.eval.final_panel and not (out / "reference-final.json").exists():
        (out / "reference-final.json").write_text(json.dumps(
            {name: game.evaluate(cfg.lab(), name, {}, "final") for name in REFERENCES}, indent=2, sort_keys=True))
    references = {"dev": reference, **({"final": json.loads((out / "reference-final.json").read_text())}
                                       if cfg.eval.final_panel else {})}
    echo("Scripted strategies on the dev panel: " + ", ".join(
        f"{name} ${result['mean_profit']:+.2f} (trading ${result['mean_trading_profit']:+.2f})" for name, result in reference.items()))

    def stage(label: str, command: list[str], log: str) -> None:
        run_stage(out, label, command, log, echo)

    settings = [str(config_path), *[item for override in overrides or [] for item in ("--set", override)]]
    score_all("before", cfg.model.name, [(mode, "dev") for mode in cfg.eval.before])

    # The model the profit stage starts from, when that is not the untrained model: this run's own
    # imitation stage, or an adapter an earlier run trained (train.init_from).
    panels = [(mode, "dev") for mode in cfg.eval.after] + [(mode, "final") for mode in cfg.eval.after if cfg.eval.final_panel]
    start = Path(str(merged) + "-start") if cfg.imitation.steps > 0 or cfg.train.init_from else None
    if cfg.imitation.steps > 0 and not (out / "imitation").exists():
        echo(f"Imitation: {cfg.imitation.steps} steps of {cfg.imitation.batch * cfg.imitation.accumulate} examples of the "
             f"'{cfg.imitation.teacher}' strategy")
        stage("Imitation", start_command or [sys.executable, "-m", "selfplay.exchange_grpo.imitation", "train", *settings,
                                             "--seed", str(seed), "--out", str(out), "--merged", str(start)], "imitation.log")
    elif start is not None and not start.exists():
        adapter = out / "imitation" if cfg.imitation.steps > 0 else Path(cfg.train.init_from)
        echo(f"Starting model: {cfg.model.name} with the adapter in {adapter}")
        stage("Merge", start_command or [sys.executable, "-m", "selfplay.exchange_grpo.imitation", "merge", *settings,
                                         "--adapter", str(adapter), "--merged", str(start)], "imitation.log")
    if start is not None:
        score_all("start", str(start), panels)

    trained = cfg.train.steps > 0
    if trained and not (out / "adapter").exists():
        echo(f"Training: {cfg.train.steps} steps of {cfg.train.situations_per_step} situations x "
             f"{cfg.train.generations} answers, reasoning {'on' if cfg.model.thinking else 'off'}")
        stage("Training", train_command or [sys.executable, "-m", "selfplay.exchange_grpo.trainer", *settings,
                                            "--seed", str(seed), "--out", str(out), "--merged", str(merged),
                                            *(["--base", str(start)] if start is not None else [])], "training.log")
    if trained:
        score_all("after", str(merged), panels)

    history = json.loads((out / "training.json").read_text()) if (out / "training.json").exists() else []
    fifth = max(1, len(history) // 5)
    keep = ("mean_profit", "mean_trading_profit", "mean_profit_by_opponent", "lines_per_turn", "refused_line_share",
            "unreadable_line_share", "completion_tokens_per_turn", "completion_tokens_per_second", "usage")
    summary = {
        "seed": seed, "model": cfg.model.name,
        # A training stage that ran out of its time limit stops early: "steps" is what it took.
        "steps": (len(history) or cfg.train.steps) if trained else 0, "steps_planned": cfg.train.steps if trained else 0,
        "strategies": {name: {"profit": r["mean_profit"], "trading": r["mean_trading_profit"]} for name, r in reference.items()},
        "evaluations": [{"stage": r["stage"], "mode": r["mode"], "panel": r["panel"], **{k: r[k] for k in keep}} for r in done],
        "training": {"steps_logged": len(history),
                     "first_fifth_reward": sum(h["reward"] for h in history[:fifth]) / fifth if history else None,
                     "last_fifth_reward": sum(h["reward"] for h in history[-fifth:]) / fifth if history else None,
                     "seconds_per_step": (history[-1]["seconds"] / len(history)) if history else None},
    }
    def paired(one: dict[str, Any], two: dict[str, Any], measure: str) -> dict[str, Any]:
        key = f"family_mean_{measure}"
        return game.paired_difference({"family_mean_profit": one[key]}, {"family_mean_profit": two[key]}, 10000, seed)

    # What each trained stage changed, paired game seed by game seed: the untrained model -> the start -> the end.
    # And how far each trained stage is from the scripted strategy the replays continue with (the teacher).
    steps = [("before", "start"), ("start", "after")] if start is not None else [("before", "after")]
    changes, gaps = [], []
    for mode, panel in panels:
        for first, second in steps:
            one, two = scored(first, mode, panel), scored(second, mode, panel)
            if one and two:
                for measure in ("profit", "trading_profit"):
                    summary[f"{panel}_{measure}_change_{first}_to_{second}_{mode}"] = paired(one, two, measure)
                changes.append((first, second, panel, mode, summary[f"{panel}_trading_profit_change_{first}_to_{second}_{mode}"]))
        for stage_name in ("start", "after"):
            result = scored(stage_name, mode, panel)
            if result:
                gap = paired(references[panel][cfg.reward.continuation], result, "trading_profit")
                summary[f"{panel}_trading_profit_{stage_name}_minus_teacher_{mode}"] = gap
                gaps.append((stage_name, panel, mode, result, gap))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    if history:
        echo(f"Training reward: first fifth ${summary['training']['first_fifth_reward']:+.2f}, last fifth "
             f"${summary['training']['last_fifth_reward']:+.2f}; {summary['training']['seconds_per_step']:.0f}s a step")
    names = {"before": "untrained", "start": "start", "after": "end"}
    said = lambda mode: "reasoning" if mode == "thinking" else "no reasoning"   # noqa: E731
    for stage_name, panel, mode, result, gap in gaps:
        echo(f"{panel} panel, {said(mode)}, {names[stage_name]}: trading profit ${result['mean_trading_profit']:+.2f}, the teacher "
             f"({cfg.reward.continuation}) ${references[panel][cfg.reward.continuation]['mean_trading_profit']:+.2f}; minus the "
             f"teacher ${gap['mean_difference']:+.2f}, 95% interval {[round(x, 2) for x in gap['interval_95']]}")
    for first, second, panel, mode, change in changes:
        echo(f"{panel} panel, {said(mode)}, {names[first]} to {names[second]}: trading profit changed by "
             f"${change['mean_difference']:+.2f}, 95% interval {[round(x, 2) for x in change['interval_95']]}")
    echo("Run complete.")
    return summary
