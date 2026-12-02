"""How saved models play games they never trained at. No model, no GPU.

    .venv/bin/python scripts/others_report.py runs/poker/others-*

Each folder is one measurement (configs/poker/others-*.toml): the untrained model, or an adapter a stakes run
saved. Per measurement: exploitability at the stakes tables it is always measured at, at the same tables told
as another story ("retold"), and at each other game, as a share of what random play loses there (1.00 is as
exploitable as random play, 0 is unexploitable), with the raw figure beside it. Then how each plays by card:
how often it gives up to a bet with its lowest card through its highest.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import statistics as st
import sys


def load(folder: Path) -> dict | None:
    if not (folder / "curve.jsonl").exists():
        return None
    row = json.loads((folder / "curve.jsonl").read_text().splitlines()[0])
    setup = json.loads((folder / "config.json").read_text())
    start = setup["config"]["train"]["init_from"]
    source = re.search(r"runs/poker/(.+?)-s(\d+)/", start + "/")
    return {"name": folder.name, "row": row, "reference": json.loads((folder / "reference.json").read_text()),
            "arm": "untrained" if not start else source.group(1) if source else start, "start": start}


def folds_by_card(strategy: dict[str, dict[str, float]]) -> dict[str, list[float]]:
    """From a saved strategy of a named game: the chance of folding to a bet by private card, in the first
    round, and in the second round with and without a pair (Leduc)."""
    first: dict[int, list[float]] = {}
    second = {"pair": [], "no pair": []}
    for name, probabilities in strategy.items():
        if "fold" not in probabilities:
            continue
        card = int(re.search(r"card (\d+)", name).group(1))
        public = re.search(r"public (\d+)", name)
        if public is None:
            first.setdefault(card, []).append(probabilities["fold"])
        else:
            second["pair" if int(public.group(1)) == card else "no pair"].append(probabilities["fold"])
    out = {"first round": [st.mean(first[card]) for card in sorted(first)]}
    if second["pair"]:
        out["second round, pair / no pair"] = [st.mean(second["pair"]), st.mean(second["no pair"])]
    return out


def shares(values: list[float]) -> str:
    return " ".join(f"{value:3.0%}" for value in values)


def main() -> None:
    runs = [run for run in (load(Path(a)) for a in sys.argv[1:]) if run]
    if not runs:
        raise SystemExit(__doc__)
    games = [name for name in runs[0]["row"].get("others", {}) if name != "retold"]
    print("Exploitability as a share of random play's (raw figure in brackets: antes a hand at the tables, chips a hand at the games)")
    print(f"{'measurement':26s} {'adapter of':22s} | {'the tables':>14s} {'retold':>14s} {'(legal)':>7s} | " + " ".join(f"{name:>16s}" for name in games))
    rows = []
    for run in runs:
        game, others, reference = run["row"]["game"], run["row"].get("others", {}), run["reference"]
        scale = reference["stakes"]["random_exploitability"]
        cells = {"tables": game["exploitability"] / scale}
        line = f"{run['name']:26s} {run['arm']:22s} | {cells['tables']:6.2f} ({game['exploitability']:.3f})"
        if "retold" in others:
            cells["retold"] = others["retold"]["exploitability"] / scale
            line += f" {cells['retold']:6.2f} ({others['retold']['exploitability']:.3f}) {others['retold']['legal']:6.0%} |"
        for name in games:
            cells[name] = others[name]["exploitability"] / reference[name]["random_exploitability"]
            line += f" {cells[name]:8.2f} ({others[name]['exploitability']:.3f})"
        rows.append((run["arm"], cells))
        print(line)
    print("\nMean over the measurements of each kind")
    for arm in dict.fromkeys(arm for arm, _ in rows):
        mine = [cells for a, cells in rows if a == arm]
        print(f"   {arm:26s} {len(mine)} | " + "  ".join(f"{key} {st.mean(c[key] for c in mine):.2f}" for key in mine[0]))
    print("\nGives up to a bet, lowest card to highest")
    for run in runs:
        game, others = run["row"]["game"], run["row"].get("others", {})
        line = f"{run['name']:26s} tables {shares(game['by_rank']['folds_to_a_bet'])}"
        if "retold" in others:
            line += f" | retold {shares(others['retold']['by_rank']['folds_to_a_bet'])}"
        for name in games:
            for what, values in folds_by_card(others[name]["strategy"]).items():
                line += f" | {name} {what} {shares(values)}"
        print(line)
    print("\nAnswers that finish and name a legal action, and their length in tokens")
    for run in runs:
        game, others = run["row"]["game"], run["row"].get("others", {})
        print(f"{run['name']:26s} tables {game['legal']:.0%} ({game['mean_tokens']:.0f})"
              + "".join(f" | {name} {figures['legal']:.0%} ({figures['mean_tokens']:.0f})" for name, figures in others.items()))


if __name__ == "__main__":
    main()
