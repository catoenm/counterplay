"""The generation-by-generation table of a self-play run. No model, no GPU.

    .venv/bin/python scripts/selfplay_report.py runs/grpo/selfplay-qwen35-2b-s1

Reads generations.jsonl (written as the run goes, so this works on a run in progress or one that
was cut off) and prints, per generation: profit from trading against scripted strategies and on the
changed market, split into resting orders, takes and fees; what four copies earn; and the paired
comparison with the generation before.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    folder = Path(sys.argv[1])
    rows = [json.loads(line) for line in (folder / "generations.jsonl").read_text().splitlines() if line]
    reference = json.loads((folder / "reference.json").read_text())
    teacher = reference["dev"]["both"]
    print(f"{folder}: {len(rows)} generations measured. Dollars a game; 'trading' is profit without the luck of later value moves.")
    print(f"The scripted teacher on the same panel: trading {teacher['mean_trading_profit']:+.2f} "
          f"(resting {teacher['mean_parts']['maker_edge']:+.2f}, taking {teacher['mean_parts']['taker_edge']:+.2f}, "
          f"fees {teacher['mean_parts']['fees']:+.2f})"
          + (f"; on the changed market {reference['shifted']['both']['mean_trading_profit']:+.2f}" if "shifted" in reference else ""))
    print()
    print(f"{'gen':>3} | {'vs scripted':>11} {'resting':>8} {'taking':>8} {'fees':>7} | {'changed mkt':>11} | {'4 copies/seat':>13} | "
          f"{'lines':>5} {'refused':>7} | new seat among three of the generation before (95% interval)")
    for row in rows:
        scripted, parts = row["scripted"], row["scripted"]["mean_parts"]
        line = (f"{row['generation']:>3} | {scripted['mean_trading_profit']:>+11.2f} {parts['maker_edge']:>+8.2f} "
                f"{parts['taker_edge']:>+8.2f} {parts['fees']:>+7.2f} | "
                f"{row['shifted']['mean_trading_profit'] if 'shifted' in row else float('nan'):>+11.2f} | "
                f"{row['copies']['trading_a_seat']:>+13.2f} | {scripted['lines_per_turn']:>5.1f} {scripted['refused_line_share']:>7.0%} | ")
        if "versus_previous" in row:
            versus = row["versus_previous"]
            gain = versus["trading"]
            line += (f"{versus['trading_new']:+.2f} where it earned {versus['trading_old']:+.2f}: {gain['mean_difference']:+.2f} "
                     f"({gain['interval_95'][0]:+.2f} to {gain['interval_95'][1]:+.2f})")
            if row.get("parent", row["generation"] - 1) != row["generation"] - 1 or row.get("promoted") is False:
                line += f" [trained from generation {row.get('parent')}; {'kept' if row.get('promoted') else 'dropped'}]"
        if "versus_self" in row:
            same = row["versus_self"]["trading"]
            line += f"nothing changed: {same['mean_difference']:+.2f} ({same['interval_95'][0]:+.2f} to {same['interval_95'][1]:+.2f})"
        print(line)
        if "versus_first" in row:
            versus, gain = row["versus_first"], row["versus_first"]["trading"]
            print(f"{'':>3}   against the first generation: {versus['trading_new']:+.2f} where it earned {versus['trading_old']:+.2f}: "
                  f"{gain['mean_difference']:+.2f} ({gain['interval_95'][0]:+.2f} to {gain['interval_95'][1]:+.2f})")
    trained = [row for row in rows if row.get("training")]
    if trained:
        print()
        for row in trained:
            t = row["training"]
            print(f"training generation {row['generation'] + 1}: {t['steps']} steps, {t['seconds_per_step']:.0f}s a step with loading, "
                  f"reward first fifth {t['first_fifth_reward']:+.2f}, last fifth {t['last_fifth_reward']:+.2f}; "
                  f"the generation took {row.get('minutes', 0):.0f} minutes, measuring included")


if __name__ == "__main__":
    main()
