"""Command line for self-play on games put together from the kit.

    python -m selfplay.gamekit run CONFIG.toml --seed 1    # train and measure (needs the trl environment)
    python -m selfplay.gamekit games                       # the fixed and named games with their reference figures (no model)
    python -m selfplay.gamekit show NAME [--point N]       # a prompt of a named game, or of fixed game number NAME (no model)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import config, engine, family, named, solve


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m selfplay.gamekit", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="train by self-play and measure exactly")
    run.add_argument("config", type=Path)
    run.add_argument("--set", action="append", default=[], metavar="section.key=value")
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--out", type=Path, help="output folder (default runs/gamekit/<config name>-s<seed>)")
    run.add_argument("--resume", action="store_true", help="accepted for the launcher; a finished run is not redone")
    commands.add_parser("games", help="list the fixed and named games with their reference figures (no model)")
    show = commands.add_parser("show", help="print one prompt")
    show.add_argument("name")
    show.add_argument("--point", type=int, default=0)
    args = parser.parse_args(argv)
    fixed = [named.family_game(family.name(game), game) for game in family.evaluation(config.MeasureConfig().games)]
    if args.command == "games":
        for table in fixed + [make() for make in named.GAMES.values()]:
            game = table.game
            print(f"{len(engine.infosets(game)):4d} decision points; random play is exploitable for "
                  f"{solve.exploitability(game, solve.uniform(game)) / engine.unit(game):.3f} units; {table.name}")
        return
    if args.command == "show":
        table = fixed[int(args.name)] if args.name.isdigit() else named.GAMES[args.name]()
        print(table.show(engine.infosets(table.game)[args.point], "brief"))
        return
    cfg = config.load(args.config, args.set)
    from .run import run as train
    summary = train(cfg, args.seed, args.out or Path("runs/gamekit") / f"{args.config.stem}-s{args.seed}",
                    echo=lambda text: print(text, flush=True))
    summary.pop("trainer", None)


if __name__ == "__main__":
    main()
