"""Command line for single-decision GRPO on the exchange game.

    python -m selfplay.exchange_grpo run CONFIG.toml --seed 1
    python -m selfplay.exchange_grpo situations CONFIG.toml        # show a prompt and how sample answers score (no model)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m selfplay.exchange_grpo", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("run", "score, train and score again"), ("situations", "show situations and sample scores (no model)")):
        command = commands.add_parser(name, help=text)
        command.add_argument("config", type=Path, help="TOML experiment file")
        command.add_argument("--set", action="append", default=[], metavar="section.key=value")
        command.add_argument("--seed", type=int, default=1)
        if name == "run":
            command.add_argument("--out", type=Path, help="output folder (default runs/grpo/<config name>-s<seed>)")
            command.add_argument("--resume", action="store_true", help="accepted for the launcher; a run always resumes")
    args = parser.parse_args(argv)
    cfg = config.load(args.config, args.set)
    if args.command == "run":
        out = args.out or Path("runs/grpo") / f"{args.config.stem}-s{args.seed}"
        if cfg.selfplay.generations:
            from .selfplay import run
        else:
            from .run import run
        run(cfg, args.seed, out, config_path=args.config, overrides=args.set)
    else:
        from .rewards import dataset_rows, make_reward
        rows = dataset_rows(cfg, args.seed)
        print(f"{len(rows)} situations. The first prompt:\n")
        print(rows[0]["prompt"][0]["content"])
        answers = ["HOLD", "nothing useful", "thinking it over</think>\nHOLD"]
        rewards = make_reward(cfg)(completions=answers, situation=[rows[0]["situation"]] * len(answers))
        print("\nSample answers and their rewards:", list(zip(answers, [round(r, 2) for r in rewards])))


if __name__ == "__main__":
    main()
