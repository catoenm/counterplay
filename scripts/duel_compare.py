"""Two or more measurements of the duel, question by question: a baseline against each of the others. No model, no GPU.

    .venv/bin/python scripts/duel_compare.py runs/duel/room-untrained-s1 runs/duel/room-frozen-100-s1
    .venv/bin/python scripts/duel_compare.py --tasks runs/duel/bbh-untrained-s1 runs/duel/bbh-frozen-100-s1   # also every family or task

The first folder is the baseline. Each folder's last measurement is read (curve.jsonl), so this serves both
measurement-only runs (``train.steps = 0``) and the end of a training run. The folders must have asked the
same ladder and the same battery questions; where one has more, the comparison is over those they share
from the start (a 300-problem GSM8K against the first 300 of 1,319 is not compared: the battery's questions
come in the order generated, GSM8K, BIG-Bench Hard, so only the same settings line up).

Printed: the ladder by level and its change; the battery in its parts (generated questions, GSM8K,
BIG-Bench Hard) with the change and a 95% interval (whole templates of the generated questions are
resampled, single problems of the benchmarks); and with ``--tasks`` every family and task, and how many of
BIG-Bench Hard's tasks went up and down.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from selfplay.battery import score as battery  # noqa: E402


def load(folder: Path) -> dict:
    rows = [json.loads(line) for line in (folder / "curve.jsonl").read_text().splitlines() if line]
    asked = [row for row in rows if "battery" in row]
    questions = json.loads((folder / "questions.json").read_text()) if (folder / "questions.json").exists() else []
    return {"name": folder.name, "step": rows[-1]["step"], "ladder": rows[-1]["ladder"], "battery": asked[-1]["battery"] if asked else None,
            "battery_step": asked[-1]["step"] if asked else None, "questions": questions}


def part_of(family: str) -> str:
    return "GSM8K" if family == "gsm8k" else "BIG-Bench Hard" if family.startswith("bbh/") else "generated"


def moved(before: str, after: str, indexes: list[int], clusters: list[str]) -> str:
    result = battery.change(before, after, indexes, clusters=clusters)
    share = lambda right: sum(right[i] == "1" for i in indexes) / len(indexes)   # noqa: E731
    return (f"{len(indexes):5d} | {share(before):6.1%} -> {share(after):6.1%} | {result['change_points']:+5.1f} "
            f"[{result['interval_95'][0]:+.1f}, {result['interval_95'][1]:+.1f}] | {result['newly_right']} newly right, {result['newly_wrong']} newly wrong")


def main() -> None:
    tasks = "--tasks" in sys.argv
    runs = [load(Path(arg)) for arg in sys.argv[1:] if not arg.startswith("--")]
    if len(runs) < 2:
        raise SystemExit(__doc__)
    base = runs[0]
    for run in runs[1:]:
        print(f"== {base['name']} (step {base['step']})  ->  {run['name']} (step {run['step']})")
        a, b = base["ladder"], run["ladder"]
        levels = sorted(set(a["by_level"]) & set(b["by_level"]), key=int)
        if len(a["right"]) == len(b["right"]):
            result = battery.change(a["right"], b["right"])
            print(f"   the ladder, {len(a['right'])} programs: {a['accuracy']:.1%} -> {b['accuracy']:.1%}, {result['change_points']:+.1f} points "
                  f"[{result['interval_95'][0]:+.1f}, {result['interval_95'][1]:+.1f}]; answers that finish {a['finished']:.0%} -> {b['finished']:.0%}, "
                  f"tokens {a['mean_tokens']:.0f} -> {b['mean_tokens']:.0f}")
        else:
            print(f"   the ladders differ in size ({len(a['right'])} and {len(b['right'])} programs); by level only")
        print("   level  " + " ".join(f"{level:>4s}" for level in levels))
        print("   before " + " ".join(f"{a['by_level'][level]:4.0%}" for level in levels))
        print("   after  " + " ".join(f"{b['by_level'][level]:4.0%}" for level in levels))
        if not (base["battery"] and run["battery"]):
            continue
        qa, qb = base["questions"], run["questions"]
        if [q["prompt"] for q in qa] != [q["prompt"] for q in qb]:
            print(f"   the batteries differ ({len(qa)} and {len(qb)} questions): not compared")
            continue
        before, after = base["battery"]["right"], run["battery"]["right"]
        clusters = [q["template"] if q.get("template") and part_of(q["family"]) == "generated" else f"{q['family']} {i}" for i, q in enumerate(qa)]
        everything = list(range(len(qa)))
        print(f"   the battery; answers that finish {base['battery']['finished']:.0%} -> {run['battery']['finished']:.0%}, "
              f"tokens {base['battery']['mean_tokens']:.0f} -> {run['battery']['mean_tokens']:.0f}")
        print(f"   {'':38s} | questions | right            | change, 95% interval | question by question")
        parts = [("all", everything)] + [(part, [i for i in everything if part_of(qa[i]["family"]) == part])
                                         for part in ("generated", "GSM8K", "BIG-Bench Hard")]
        for name, indexes in parts:
            if indexes and (name == "all" or len(indexes) < len(everything)):
                print(f"   {name:38s} | {moved(before, after, indexes, clusters)}")
        if tasks:
            families = sorted({q["family"] for q in qa})
            up = down = level = 0
            for family in families:
                indexes = [i for i in everything if qa[i]["family"] == family]
                print(f"   {family:38s} | {moved(before, after, indexes, clusters)}")
                if family.startswith("bbh/"):
                    gain = sum(after[i] == "1" for i in indexes) - sum(before[i] == "1" for i in indexes)
                    up, down, level = up + (gain > 0), down + (gain < 0), level + (gain == 0)
            if up + down + level:
                print(f"   BIG-Bench Hard's tasks: {up} up, {down} down, {level} level")


if __name__ == "__main__":
    main()
