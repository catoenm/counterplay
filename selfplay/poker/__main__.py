"""Command line for self-play on small betting games.

    python -m selfplay.poker run CONFIG.toml --seed 1      # train and measure (needs the trl environment)
    python -m selfplay.poker games                         # the games, how exploitable random play is in each (no model)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import config, game, solve


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m selfplay.poker", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="train by self-play and measure exactly")
    run.add_argument("config", type=Path)
    run.add_argument("--set", action="append", default=[], metavar="section.key=value")
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--out", type=Path, help="output folder (default runs/poker/<config name>-s<seed>)")
    run.add_argument("--resume", action="store_true", help="accepted for the launcher; a finished run is not redone")
    commands.add_parser("games", help="list the games with their reference figures (no model)")
    args = parser.parse_args(argv)
    if args.command == "games":
        for name, rules in config.GAMES.items():
            print(f"{name:18s} {len(game.infosets(rules)):4d} decision points; random play is exploitable for "
                  f"{solve.exploitability(rules, solve.uniform(rules)):.3f} chips a hand")
        return
    cfg = config.load(args.config, args.set)
    if cfg.train.reasoning:
        from .reason import run as train        # the model reasons before each move; measured on unrelated tasks too
    else:
        from .train import run as train
    summary = train(cfg, args.seed, args.out or Path("runs/poker") / f"{args.config.stem}-s{args.seed}",
                    echo=lambda text: print(text, flush=True))
    summary.pop("trainer", None)


if __name__ == "__main__":
    main()
