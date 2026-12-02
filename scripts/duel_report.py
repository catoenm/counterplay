"""The duel's runs side by side. No model, no GPU.

    .venv/bin/python scripts/duel_report.py runs/duel/selfplay-s1 runs/duel/frozen-s1 ...
    .venv/bin/python scripts/duel_report.py --programs 5 runs/duel/selfplay-s1      # also the newest programs it wrote
    .venv/bin/python scripts/duel_report.py --by-step 20 runs/duel/selfplay-s1      # also what it wrote in training, 20 steps at a time

Reads curve.jsonl (written as a run goes, so this works on a run in progress), steps.json and pool.jsonl.
Per run: the ladder at every measurement, level by level; what the challenger writes at each measurement
from the same example programs (how often it is a valid program, how long the programs run, how often the
solver gets them right); the practice pool; the change on the ladder from the first measurement with an
interval over its programs; and the battery of unrelated questions at every asking, with the change from
the first asking (interval over questions, or over templates where the questions have them). Runs of the
same setting are then averaged, the ladder and the battery.
"""
from __future__ import annotations

import json
from pathlib import Path
import statistics as st
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from selfplay.battery import score as battery  # noqa: E402


def load(folder: Path) -> dict | None:
    if not (folder / "curve.jsonl").exists():
        return None
    rows = [json.loads(line) for line in (folder / "curve.jsonl").read_text().splitlines() if line]
    setup = json.loads((folder / "config.json").read_text())
    read = lambda name, default: json.loads((folder / name).read_text()) if (folder / name).exists() else default   # noqa: E731
    pool = [json.loads(line) for line in (folder / "pool.jsonl").read_text().splitlines()] if (folder / "pool.jsonl").exists() else []
    return {"name": folder.name, "folder": str(folder), "rows": rows, "train": setup["config"]["train"], "seed": setup["seed"], "steps": read("steps.json", []),
            "pool": pool, "done": (folder / "summary.json").exists()}


def number(value: float | None, form: str = ".0%") -> str:
    return "  -" if value is None or value != value else format(value, form)


def main() -> None:
    option = lambda name: int(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else 0   # noqa: E731
    programs, width = option("--programs"), option("--by-step")
    values = {sys.argv[sys.argv.index(name) + 1] for name in ("--programs", "--by-step") if name in sys.argv}
    args = [a for a in sys.argv[1:] if not a.startswith("--") and not (a in values and not Path(a).is_dir())]
    runs = [run for run in (load(Path(a)) for a in args) if run]
    if not runs:
        raise SystemExit(__doc__)
    for run in runs:
        t, rows = run["train"], run["rows"]
        print(f"== {run['name']}: challenger {t['challenger']}, {rows[-1]['step']} of {t['steps']} steps{'' if run['done'] else ' (not finished)'}")
        print("   step | ladder  levels at least half right | level 1 to 10                              | finish tokens | "
              "challenger: valid  steps  solved  some of the time | pool  solved  newest steps")
        for row in rows:
            climbed, wrote, pool = row["ladder"], row.get("challenger", {}), row["pool"]
            print(f"   {row['step']:4d} | {climbed['accuracy']:6.1%}  {climbed['levels_passed']:2d}                         | "
                  + " ".join(f"{share:4.0%}" for _, share in sorted(climbed["by_level"].items(), key=lambda item: int(item[0])))
                  + f" | {climbed['finished']:5.0%} {climbed['mean_tokens']:6.0f} | "
                  f"{number(wrote.get('valid')):>17s} {number(wrote.get('mean_steps'), '.0f'):>6s} {number(wrote.get('solved')):>7s} "
                  f"{number(wrote.get('at_the_frontier')):>17s} | {pool['size']:4d} {number(pool['solved']):>7s} {number(pool['newest_steps'], '.0f'):>13s}")
        first, last = rows[0]["ladder"], rows[-1]["ladder"]
        change = battery.change(first["right"], last["right"])
        print(f"   the ladder {first['accuracy']:.1%} -> {last['accuracy']:.1%}: {change['change_points']:+.1f} points, 95% interval "
              f"[{change['interval_95'][0]:+.1f}, {change['interval_95'][1]:+.1f}] ({change['newly_right']} newly right, {change['newly_wrong']} newly wrong)")
        refused = rows[-1].get("challenger", {}).get("refused")
        if refused:
            print("   refused at the last measurement: " + ", ".join(f"{reason} {count}" for reason, count in sorted(refused.items(), key=lambda kv: -kv[1])))
        if run["steps"]:
            steps = run["steps"]
            tenths = [steps[i * len(steps) // 10:(i + 1) * len(steps) // 10] for i in range(10)] if len(steps) >= 20 else [steps]
            seconds = (steps[-1]["seconds"] - steps[0]["seconds"]) / max(1, len(steps) - 1)
            part = lambda key, chunk: number(st.mean([s[key] for s in chunk if s.get(key) == s.get(key) and s.get(key) is not None] or [float("nan")]))   # noqa: E731
            print(f"   {seconds:.0f} seconds a step. In training, by tenth of the run: practised answers right "
                  + " ".join(part("solver_right", chunk) for chunk in tenths)
                  + (" | new programs solved when written " + " ".join(part("new_solved", chunk) for chunk in tenths) if t["challenger"] == "latest" else ""))
        asked = [row for row in rows if "battery" in row]
        if asked:
            questions = json.loads((Path(run["folder"]) / "questions.json").read_text()) if (Path(run["folder"]) / "questions.json").exists() else []
            clusters = [q["template"] if q.get("template") and q["family"] != "gsm8k" else f"{q['family']} {i}" for i, q in enumerate(questions)]
            public = [i for i, q in enumerate(questions) if q["family"] == "gsm8k"]
            written = [i for i, q in enumerate(questions) if q["family"] != "gsm8k"]
            start = asked[0]["battery"]["right"]
            share = lambda right, indexes: sum(right[i] == "1" for i in indexes) / len(indexes) if indexes else float("nan")   # noqa: E731
            print("   the battery of unrelated questions | all   generated  GSM8K | finish tokens | against the first asking")
            for row in asked:
                answers = row["battery"]
                line = (f"   {row['step']:4d}                               | {answers['accuracy']:5.1%}  {number(share(answers['right'], written), '.1%'):>8s}  "
                        f"{number(share(answers['right'], public), '.1%'):>5s} | {answers['finished']:5.0%} {answers['mean_tokens']:6.0f} |")
                if row is not asked[0]:
                    moved = battery.change(start, answers["right"], **({"clusters": clusters} if len(clusters) == len(start) else {}))
                    line += (f" {moved['change_points']:+5.1f} points [{moved['interval_95'][0]:+.1f}, {moved['interval_95'][1]:+.1f}], "
                             f"{moved['newly_right']} newly right, {moved['newly_wrong']} newly wrong")
                print(line)
        if width and any(entry["author"] == "challenger" for entry in run["pool"]):
            mine = [entry for entry in run["pool"] if entry["author"] == "challenger"]
            print("   what the challenger wrote in training | new programs | steps they run | solved when written | solved some of the time | never solved")
            for low in range(1, max(entry["born"] for entry in mine) + 1, width):
                part = [entry for entry in mine if low <= entry["born"] < low + width]
                if part:
                    print(f"   steps {low:4d} to {low + width - 1:4d}                   | {len(part):12d} | {st.mean(e['steps'] for e in part):14.1f} | "
                          f"{st.mean(e['first_share'] for e in part):19.0%} | {st.mean(0 < e['first_share'] < 1 for e in part):23.0%} | "
                          f"{st.mean(e['first_share'] == 0 for e in part):12.0%}")
        if programs and run["pool"]:
            print("   the newest programs it wrote, with how often the solver got each right when it was written:")
            for entry in [e for e in run["pool"] if e["author"] != "seed"][-programs:]:
                print(f"      step {entry['born']}, {entry['steps']} steps, prints {entry['output']}, solved {entry['first_share']:.0%}:\n"
                      + "\n".join("         " + line for line in entry["source"].splitlines()))
    kinds: dict[str, list[dict]] = {}
    for run in runs:
        kinds.setdefault(run["train"]["challenger"], []).append(run)
    if any(len(members) > 1 for members in kinds.values()) or len(kinds) > 1:
        print("\nBy setting, at each step every run of the setting has measured: the ladder (mean; each seed)")
        for kind, members in kinds.items():
            shared = sorted(set.intersection(*(set(row["step"] for row in run["rows"]) for run in members)))
            for step in shared:
                values = [next(row for row in run["rows"] if row["step"] == step)["ladder"]["accuracy"] for run in members]
                print(f"   {kind:7s} step {step:4d}: {st.mean(values):6.1%}   " + "  ".join(f"{value:.1%}" for value in values))
        if any("battery" in row for run in runs for row in run["rows"]):
            print("\nBy setting, at each step every run of the setting has asked it: the battery (mean; each seed), then its change from the first asking (mean; each seed)")
            for kind, members in kinds.items():
                asked = [{row["step"]: row["battery"]["accuracy"] for row in run["rows"] if "battery" in row} for run in members]
                for step in sorted(set.intersection(*(set(a) for a in asked))) if all(asked) else []:
                    values, moves = [a[step] for a in asked], [a[step] - a[min(a)] for a in asked]
                    print(f"   {kind:7s} step {step:4d}: {st.mean(values):6.1%}   " + "  ".join(f"{value:.1%}" for value in values)
                          + f"   | {100 * st.mean(moves):+5.1f}   " + "  ".join(f"{100 * move:+.1f}" for move in moves))


if __name__ == "__main__":
    main()
