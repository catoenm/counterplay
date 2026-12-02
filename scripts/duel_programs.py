"""Pick programs a self-play run's challenger wrote, by when it wrote them, for asking any saved model about them.

    python scripts/duel_programs.py OUT.json RUN_FOLDER... [--window 40] [--per 50] [--after STEP] [--upto STEP] [--seed 0]
    python scripts/duel_programs.py POOL.json RUN_FOLDER... --any --without TEST.json [--without TEST2.json]   # a pool to practise on

From each run's ``pool.jsonl``: the programs written during training (not the seeds, not the start pool) that the
run's own solver was never practised on (``asked`` is 0), grouped by the ``--window`` steps in which they were
written, and ``--per`` of each group drawn at random. A group is a level in the file: the first run's windows are
levels 1, 2, ..., the second run's follow, and so on. ``--upto`` leaves out programs written after that step (for
runs still going, so that every run has the same windows) and ``--after`` those written at or before that step (for
a second file of only the later windows).

``--any`` takes programs whether or not their own solver practised them, and ``--without FILE`` (as often as
needed) leaves out every program that is in FILE, whichever run wrote it. Together they draw a pool for another
run to practise on (``train.pool_from``) that holds none of the programs kept for asking. With several runs no
program is taken twice.

The file is what ``measure.programs_from`` reads (``selfplay/duel/run.py``): a list of {"level", "source",
"output"}, with "run", "born", "first_share" (the share its own solver got right when the program was new) and
"steps" kept for the reading afterwards. Nothing here runs a program: the runner checks each one again when it
reads the file. Printed: the levels and what each holds.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out")
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--window", type=int, default=40)
    parser.add_argument("--per", type=int, default=50)
    parser.add_argument("--after", type=int, default=0)
    parser.add_argument("--upto", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--any", action="store_true")
    parser.add_argument("--without", action="append", default=[])
    args = parser.parse_args()
    rng = random.Random(args.seed)
    pools = {run: [json.loads(line) for line in (Path(run) / "pool.jsonl").read_text().splitlines() if line] for run in args.runs}
    key_of = {entry["source"]: entry["key"] for pool in pools.values() for entry in pool}
    taken: set[str] = set()                                     # keys left out: those in the --without files, then those drawn
    for path in args.without:
        sources = [row["source"] for row in json.loads(Path(path).read_text())]
        unknown = [source for source in sources if source not in key_of]
        if unknown:
            raise SystemExit(f"{path}: {len(unknown)} of its programs are in none of the runs given, so they cannot be matched")
        taken |= {key_of[source] for source in sources}
    kept_out = len(taken)
    what = "written" if args.any else "never practised"
    rows, level = [], 0
    for run in args.runs:
        pool = pools[run]
        written = [entry for entry in pool if entry["author"] == "challenger" and entry["born"] > args.after
                   and (args.any or entry["asked"] == 0) and (not args.upto or entry["born"] <= args.upto) and entry["key"] not in taken]
        windows: dict[int, list[dict]] = {}
        for entry in written:
            windows.setdefault((entry["born"] - 1) // args.window, []).append(entry)
        for index in sorted(windows):
            level += 1
            chosen = rng.sample(windows[index], min(args.per, len(windows[index])))
            taken |= {entry["key"] for entry in chosen}
            first, last = index * args.window + 1, max(entry["born"] for entry in windows[index])
            mean = lambda key: sum(entry[key] for entry in chosen) / len(chosen)   # noqa: E731
            print(f"level {level:2d}: {Path(run).name} steps {first} to {last}: {len(chosen)} of {len(windows[index])} {what}; "
                  f"they run {mean('steps'):.0f} steps, {mean('statements'):.1f} statements, depth {mean('depth'):.1f}; "
                  f"right when new {mean('first_share'):.0%}")
            rows += [{"level": level, "source": entry["source"], "output": entry["output"], "run": Path(run).name, "born": entry["born"],
                      "first_share": entry["first_share"], "steps": entry["steps"]} for entry in chosen]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} programs at {level} levels written to {args.out}" + (f"; {kept_out} programs kept out" if args.without else ""))


if __name__ == "__main__":
    main()
