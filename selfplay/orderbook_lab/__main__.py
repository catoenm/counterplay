"""Command line for the order-book lab.

    python -m selfplay.orderbook_lab run CONFIG.toml --seed 1
    python -m selfplay.orderbook_lab bots CONFIG.toml
    python -m selfplay.orderbook_lab report runs/lab/*
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from . import config


def _config_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("config", type=Path, help="TOML experiment file")
    parser.add_argument("--set", action="append", default=[], metavar="section.key=value",
                        help="override one setting (repeatable), e.g. --set train.updates=8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m selfplay.orderbook_lab", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="train and evaluate one experiment")
    _config_arguments(run)
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--out", type=Path, help="output folder (default runs/lab/<config name>-s<seed>)")
    run.add_argument("--resume", action="store_true", help="continue an interrupted run in --out")
    bots = commands.add_parser("bots", help="score the scripted bots on the evaluation panels (no model)")
    _config_arguments(bots)
    report = commands.add_parser("report", help="summarize finished runs")
    report.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args(argv)

    if args.command == "run":
        from .train import run as run_experiment   # imports torch only when training
        cfg = config.load(args.config, args.set)
        out = args.out or Path("runs/lab") / f"{args.config.stem}-s{args.seed}"
        run_experiment(cfg, args.seed, out, resume=args.resume)
    elif args.command == "bots":
        from . import game
        cfg = config.load(args.config, args.set)
        for panel in ("dev", "final"):
            for bot in config.BOTS:
                result = game.evaluate(cfg, bot, {}, panel)
                print(f"{panel:5} {bot:6} profit {result['mean_profit']:+7.2f}  by opponent "
                      + " ".join(f"{k} {v:+.1f}" for k, v in result["mean_profit_by_opponent"].items())
                      + f"  hold share {result['action_share']['hold']:.2f}")
    else:
        rows = []
        for folder in args.runs:
            path = folder / "summary.json"
            if not path.exists():
                print(f"{folder}: not finished")
                continue
            summary = json.loads(path.read_text())
            rows.append(summary)
            change = summary["final_minus_base"]
            interval = change["interval_95"]
            print(f"{folder}: seed {summary['seed']} {summary['mode']} {summary['updates']} updates  "
                  f"base {summary['base']['mean_profit']:+.2f} -> final {summary['final']['mean_profit']:+.2f}  "
                  f"change {change['mean_difference']:+.2f}"
                  + (f" [{interval[0]:+.2f}, {interval[1]:+.2f}]" if interval else "")
                  + f"  teacher agreement {summary['base']['teacher_agreement']:.2f} -> "
                    f"{summary['final']['teacher_agreement']:.2f}  (signal bot {summary['bots']['signal']:+.2f})")
        if len(rows) > 1:
            changes = [r["final_minus_base"]["mean_difference"] for r in rows]
            print(f"{len(rows)} runs: mean change {mean(changes):+.2f}, spread across runs (sd) {stdev(changes):.2f}, "
                  f"{sum(c > 0 for c in changes)} of {len(rows)} positive")


if __name__ == "__main__":
    main()
