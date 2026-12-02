"""Command line for the duel: a challenger and a solver, one model, on tiny programs.

    python -m selfplay.duel run CONFIG.toml --seed 1      # train and measure (needs the trl environment)
    python -m selfplay.duel ladder                        # the ladder's levels, with an example of each (no model)
    python -m selfplay.duel check FILE                    # what a program prints, or why it is refused (no model)
"""
from __future__ import annotations

import argparse
from pathlib import Path
import statistics

from . import config, ladder, lang


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m selfplay.duel", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="train by self-play and measure on the ladder")
    run.add_argument("config", type=Path)
    run.add_argument("--set", action="append", default=[], metavar="section.key=value")
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--out", type=Path, help="output folder (default runs/duel/<config name>-s<seed>)")
    run.add_argument("--resume", action="store_true", help="accepted for the launcher; a finished run is not redone")
    shown = commands.add_parser("ladder", help="list the ladder's levels (no model)")
    shown.add_argument("--per-level", type=int, default=40)
    checked = commands.add_parser("check", help="run one program of the tiny language (no model)")
    checked.add_argument("file", type=Path)
    args = parser.parse_args(argv)
    if args.command == "ladder":
        rungs = ladder.fixed(args.per_level, ladder.TOP)
        for level in range(1, ladder.TOP + 1):
            programs = [program for rung, program in rungs if rung == level]
            print(f"level {level:2d}: {ladder.WHAT[level]}; {len(programs)} programs, {statistics.mean(p.steps for p in programs):.0f} steps on average\n"
                  + "\n".join("    " + line for line in programs[0].source.splitlines()) + f"\n    -> {programs[0].output}")
        return
    if args.command == "check":
        try:
            program = lang.check(args.file.read_text())
        except lang.Refused as refused:
            raise SystemExit(f"Refused: {refused}") from None
        print(f"prints {program.output} after {program.steps} steps ({program.statements} statements, nesting {program.depth})")
        return
    cfg = config.load(args.config, args.set)
    from .run import run as train
    summary = train(cfg, args.seed, args.out or Path("runs/duel") / f"{args.config.stem}-s{args.seed}",
                    echo=lambda text: print(text, flush=True))
    summary.pop("trainer", None)


if __name__ == "__main__":
    main()
