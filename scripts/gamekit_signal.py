"""The free check before any GPU: what the kit's random games look like to exact arithmetic.

    python scripts/gamekit_signal.py [--games 200] [--seed 1] [--iterations 300]

For games drawn as a training run draws them, by kind: how exploitable random play is, how close the solver
gets, how much the solver's play depends on what it holds, and how rules of thumb that ignore the holding or the
rule fare. Then the same figures for the fixed games a run is measured at and for the named games. Everything is
in units (half the most a player can lose in the game), so games with different stakes compare. No model.
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from selfplay.gamekit import engine, family, named, solve  # noqa: E402


def spread(game, strategy) -> float:
    """How much play depends on the holding: at each history, the largest gap between two holdings' chances of
    any one action; averaged over histories. 0: the holding is ignored."""
    by_history = defaultdict(list)
    for point, probabilities in strategy.items():
        by_history[point[3]].append(probabilities)
    gaps = [max(max(p[a] for p in seen) - min(p[a] for p in seen) for a in seen[0]) for seen in by_history.values()]
    return sum(gaps) / len(gaps)


def figures(game, iterations: int) -> dict[str, float]:
    unit, solved = engine.unit(game), solve.solve(game, iterations)
    random_play = solve.uniform(game)
    out = {"points": len(engine.infosets(game)), "random": solve.exploitability(game, random_play) / unit,
           "solver": solve.exploitability(game, solved) / unit, "spread": spread(game, solved),
           "random_loses": -solve.edge(game, random_play, solved) / unit}
    for label, habit in family.habits(game).items():
        out[label] = solve.exploitability(game, habit) / unit
        out[label + " | loses"] = -solve.edge(game, habit, solved) / unit
    twin = family.by_the_number(game, iterations)
    if twin is not None:
        out["by the number"] = solve.exploitability(game, twin) / unit
        out["by the number | loses"] = -solve.edge(game, twin, solved) / unit
    return out


def table(rows: dict[str, list[dict[str, float]]]) -> None:
    keys = ["points", "random", "solver", "spread", "random_loses"]
    print(f"{'kind':14s} {'games':>5s} {'points':>6s} {'random':>7s} {'solver':>7s} {'spread':>7s} {'rnd loses':>9s}")
    for kind, seen in sorted(rows.items()):
        mean = lambda key: sum(row[key] for row in seen) / len(seen)   # noqa: E731
        print(f"{kind:14s} {len(seen):5d} " + " ".join(f"{mean(key):{width}.3f}" for key, width in zip(keys, (6, 7, 7, 7, 9))))
    print()
    labels = [key for key in next(iter(rows.values()))[0] if key not in keys and not key.endswith("| loses")] + ["by the number"]
    for label in dict.fromkeys(labels):
        print(f"{label}: exploitable for (and loses to the solver), in units")
        for kind, seen in sorted(rows.items()):
            have = [row for row in seen if label in row]
            if have:
                print(f"  {kind:14s} {sum(r[label] for r in have) / len(have):.3f}  ({sum(r[label + ' | loses'] for r in have) / len(have):.3f})"
                      f"   random play {sum(r['random'] for r in have) / len(have):.3f}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=300)
    args = parser.parse_args()
    fixed = family.evaluation(12)
    rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    for game in family.training(args.seed, args.games, avoid=fixed):
        rows[family.kind(game)].append(figures(game, args.iterations))
    print(f"{args.games} games drawn as training draws them (seed {args.seed}), by kind; figures in units\n")
    table(rows)
    weak = [row for seen in rows.values() for row in seen if row["random"] < 0.1 or row["spread"] < 0.2]
    print(f"{len(weak)} of {args.games} games give little to learn (random play exploitable for under 0.1 units, or the "
          "solver's play nearly the same with every holding)\n")
    print("The fixed games a run is measured at:")
    for game in fixed:
        f = figures(game, args.iterations)
        print(f"  {f['points']:3d} points  random {f['random']:.3f}  solver {f['solver']:.3f}  spread {f['spread']:.2f}  {family.name(game)}")
    print("\nThe named games (never trained at), in chips:")
    for name, make in named.GAMES.items():
        game = make().game
        if len(engine.infosets(game)) > 300:
            continue
        solved = solve.solve(game, args.iterations)
        print(f"  {name:14s} {len(engine.infosets(game)):4d} points  random {solve.exploitability(game, solve.uniform(game)):.3f}  "
              f"solver {solve.exploitability(game, solved):.3f}  spread {spread(game, solved):.2f}  unit {engine.unit(game):g}")


if __name__ == "__main__":
    main()
