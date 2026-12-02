"""The transfer experiment's runs side by side. No model, no GPU.

    .venv/bin/python scripts/transfer_report.py runs/poker/transfer-kuhn-s1 runs/poker/transfer-kuhn-fixed-s1 ...
    .venv/bin/python scripts/transfer_report.py --curves runs/poker/transfer-kuhn-mixed-s1

Reads curve.jsonl (written as a run goes, so this works on a run in progress) and config.json. Per run: the
game at the first and last checkpoint, and the battery's change question by question, by group and by family.
``--curves`` also prints every checkpoint, and how the strategy plays each card where it was recorded.
``--templates`` prints the battery template by template (version 2 of the battery has several per family).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from selfplay.battery import score as battery  # noqa: E402

GROUPS = ("decisions", "probability", "control", "standard")


def load(folder: Path) -> dict:
    rows = [json.loads(line) for line in (folder / "curve.jsonl").read_text().splitlines() if line]
    setup = json.loads((folder / "config.json").read_text())
    questions = json.loads((folder / "questions.json").read_text())
    return {"folder": folder, "rows": rows, "train": setup["config"]["train"], "seed": setup["seed"],
            "families": [q["family"] for q in questions], "templates": [q.get("template", "") for q in questions],
            "done": (folder / "summary.json").exists()}


def group_of(family: str) -> str:
    return next((g for g, members in battery.GROUPS.items() if family in members), "standard")


def asked(run: dict) -> list[dict]:
    """The checkpoints at which the battery was asked (a run can ask it less often than it measures the game)."""
    return [row for row in run["rows"] if row.get("battery")]


def changes(run: dict) -> dict[str, dict]:
    """The battery's change from the first asking to the last. With templates (version 2 of the battery) the
    intervals resample whole templates, since questions that share a wording are gained or lost together."""
    first, last = asked(run)[0]["battery"]["right"], asked(run)[-1]["battery"]["right"]
    clusters = run["templates"] if any(run["templates"]) else None
    out = {"all": battery.change(first, last, clusters=clusters)}
    for group in GROUPS:
        out[group] = battery.change(first, last, [i for i, f in enumerate(run["families"]) if group_of(f) == group], clusters=clusters)
    far = [i for i, f in enumerate(run["families"]) if group_of(f) in ("control", "standard")]
    out["far"] = battery.change(first, last, far, clusters=clusters)
    for family in sorted(set(run["families"])):
        out[family] = battery.change(first, last, [i for i, f in enumerate(run["families"]) if f == family], clusters=clusters)
    return out


def fold_queen(strategy: dict[str, dict[str, float]]) -> float | None:
    """How often the lowest card is folded to a bet, over the decision points where that can happen."""
    shares = [p["fold"] for name, p in strategy.items() if ", card 0," in name and "fold" in p]
    return sum(shares) / len(shares) if shares else None


def main() -> None:
    args = [a for a in sys.argv[1:] if a not in ("--curves", "--templates")]
    if not args:
        raise SystemExit(__doc__)
    runs = [load(Path(a)) for a in args]
    print(f"{'run':30s} {'opponent':8s} {'pull':>5s} {'floor':>5s} {'steps':>5s} | {'exploitability':>14s} {'against solver':>15s} {'answer tokens':>13s} | "
          f"{'battery at':>10s} {'all questions':>20s} {'decisions':>10s} {'probability':>11s} {'control':>8s} {'GSM8K':>6s} {'far from games':>20s}")
    for run in runs:
        rows, t, c = run["rows"], run["train"], changes(run)
        g0, g1 = rows[0]["game"], rows[-1]["game"]
        print(f"{run['folder'].name:30s} {'itself' if t['rival'] == 'latest' else t['rival']:8s} {t['pull']:5.2f} {t.get('min_reason_words', 0):5d} "
              f"{rows[-1]['step']:4d}{' ' if run['done'] else '*'} | {g0['exploitability']:6.3f} -> {g1['exploitability']:5.3f} "
              f"{g0['against_solver']:+6.3f} -> {g1['against_solver']:+5.3f} {g0['mean_tokens']:5.0f} -> {g1['mean_tokens']:4.0f} | "
              f"{asked(run)[-1]['step']:10d} {c['all']['change_points']:+5.1f} [{c['all']['interval_95'][0]:+5.1f}, {c['all']['interval_95'][1]:+5.1f}] "
              + " ".join(f"{c[g]['change_points']:+{w}.1f}" for g, w in zip(GROUPS, (10, 11, 8, 6)))
              + f" {c['far']['change_points']:+5.1f} [{c['far']['interval_95'][0]:+5.1f}, {c['far']['interval_95'][1]:+5.1f}]")
    if any(not run["done"] for run in runs):
        print("* still running, or cut off: the last checkpoint copied back")
    print("far from games: the control families and GSM8K together. Intervals resample templates where the battery has them.")
    print("\nBattery by family, percent right at the first and last checkpoint (newly right / newly wrong of 60, or of 300 for GSM8K)")
    families = sorted(set(runs[0]["families"]), key=lambda f: (GROUPS.index(group_of(f)), f))
    print(f"{'run':30s} " + " ".join(f"{f[:14]:>17s}" for f in families))
    for run in runs:
        c, b0, b1 = changes(run), asked(run)[0]["battery"]["by_family"], asked(run)[-1]["battery"]["by_family"]
        print(f"{run['folder'].name:30s} " + " ".join(
            f"{f'{b0[f]:.0%}>{b1[f]:.0%}':>9s} {'+%d/-%d' % (c[f]['newly_right'], c[f]['newly_wrong']):>7s}" for f in families))
    if "--curves" in sys.argv:
        for run in runs:
            print(f"\n== {run['folder'].name}: every checkpoint")
            at_tables = "by_rank" in run["rows"][0]["game"]          # the stakes family: measured at fixed tables, in antes
            shares = lambda values: " ".join(f"{v:3.0%}" for v in values)   # noqa: E731
            if at_tables:
                print("   step  exploit  solver  random  tokens | folds to a bet, lowest card to highest | bets, lowest to highest | "
                      "other deck sizes | decisions  probability  control  GSM8K")
            else:
                print("   step  exploit  solver  random  entropy  folds-queen  tokens | decisions  probability  control  GSM8K | "
                      "break-even  mixing  ordering")
            for row in run["rows"]:
                g, b = row["game"], row.get("battery")
                groups = (f"{b['by_group']['decisions']:9.1%}  {b['by_group']['probability']:11.1%}  {b['by_group']['control']:7.1%}  "
                          f"{b['by_group'].get('standard', float('nan')):5.1%}") if b else ""
                if at_tables:
                    other = ", ".join(f"{cards} cards {figures['exploitability']:.3f}" for cards, figures in g["other_cards"].items())
                    print(f"   {row['step']:4d}  {g['exploitability']:7.3f}  {g['against_solver']:+6.3f}  {g['against_random']:+6.3f}  "
                          f"{g['mean_tokens']:6.0f} | {shares(g['by_rank']['folds_to_a_bet']):>37s} | {shares(g['by_rank']['bets']):>23s} | "
                          f"{other:>16s} | {groups}")
                    continue
                fold = fold_queen(g["strategy"]) if "strategy" in g else None
                print(f"   {row['step']:4d}  {g['exploitability']:7.3f}  {g['against_solver']:+6.3f}  "
                      f"{g['against_random'] if 'against_random' in g else float('nan'):+6.3f}  {g['mean_entropy']:7.2f}  "
                      f"{'' if fold is None else format(fold, '.0%'):>11s}  {g['mean_tokens']:6.0f} | {groups} | "
                      f"{b['by_family']['break_even']:10.0%}  {b['by_family']['mixing']:6.0%}  {b['by_family']['ordering']:8.0%}")
            last = run["rows"][-1]["game"]
            if at_tables:
                print("   the strategy at the last checkpoint, table by table:")
                for table in last["tables"]:
                    print(f"      {table['table']}: exploitable for {table['exploitability']:.3f} antes, against the solver "
                          f"{table['against_solver']:+.3f}; folds to a bet {shares(table['by_rank']['folds_to_a_bet'])}; "
                          f"bets {shares(table['by_rank']['bets'])}")
            elif last.get("strategy"):
                print("   the strategy at the last checkpoint, by decision point:")
                for name, probabilities in last["strategy"].items():
                    print(f"      {name:34s} " + "  ".join(f"{action} {p:4.0%}" for action, p in probabilities.items()))
    if "--templates" in sys.argv:
        for run in runs:
            if not any(run["templates"]):
                continue
            first, last = asked(run)[0]["battery"]["right"], asked(run)[-1]["battery"]["right"]
            print(f"\n== {run['folder'].name}: the battery template by template, percent right first > last (newly right / newly wrong)")
            for template in dict.fromkeys(run["templates"]):
                indexes = [i for i, name in enumerate(run["templates"]) if name == template]
                c = battery.change(first, last, indexes)
                before = sum(first[i] == "1" for i in indexes) / len(indexes)
                after = sum(last[i] == "1" for i in indexes) / len(indexes)
                print(f"   {template:34s} {before:4.0%} > {after:4.0%}   +{c['newly_right']}/-{c['newly_wrong']} of {len(indexes)}")

if __name__ == "__main__":
    main()
