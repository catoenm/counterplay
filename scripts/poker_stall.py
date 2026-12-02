"""A table-of-preferences stand-in for the reasoned-answer trainer on Kuhn poker. No model, no GPU.

    .venv/bin/python scripts/poker_stall.py

Does the sampled training rule (8 answers at each of 12 decision points, each scored by its action's exact
value against a strategy read from 16 samples, plus a pull toward mixed play) lose the ability to learn
the one lesson that needs the card, and what pull keeps it?

Preferences are a part shared by every decision point (what a model carries from one prompt to the next)
plus a part of each decision point's own. ``share`` is how much faster the shared part moves. With the
shared part 100 times faster and the pull the first six runs used (0.05), the stand-in does what those runs
did: it settles on betting and calling with any card and never learns to fold a queen to a bet. The table
shows what a stronger pull changes there, and that a learner without a strong shared habit needs none of it.
"""
import math
import random
import statistics as st
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from selfplay.poker import game, solve  # noqa: E402
from selfplay.poker.config import GAMES  # noqa: E402

rules = GAMES["kuhn"]
points = list(game.infosets(rules))
legal = {p: game.legal(rules, p[3]) for p in points}
uniform = solve.uniform(rules)
ACTIONS = ("fold", "call", "raise")


def policy(shared, own):
    out = {}
    for p in points:
        logits = {a: shared[a] + own[p][a] for a in legal[p]}
        top = max(logits.values())
        weights = {a: math.exp(v - top) for a, v in logits.items()}
        total = sum(weights.values())
        out[p] = {a: w / total for a, w in weights.items()}
    return out


def read(strategy, rng, samples):
    out = {}
    for p in points:
        counts = {a: 0.5 for a in legal[p]}
        for _ in range(samples):
            counts[rng.choices(list(strategy[p]), weights=list(strategy[p].values()))[0]] += 1
        total = sum(counts.values())
        out[p] = {a: c / total for a, c in counts.items()}
    return out


def run(*, rival, pull, steps=300, answers=8, table=16, refresh=2, rate=0.25, share=1.0, seed=0, start_call=0.8):
    rng = random.Random(seed)
    shared = {"fold": 0.0, "call": start_call, "raise": 0.0}      # the untrained model mostly checks and calls
    own = {p: {a: 0.0 for a in legal[p]} for p in points}
    curve, silent = [], []
    seen = worth = None
    for step in range(steps + 1):
        now = policy(shared, own)
        if step % 20 == 0:
            fold_queen = st.mean(now[p]["fold"] for p in points if "fold" in legal[p] and p[1] == 0)
            curve.append((step, solve.exploitability(rules, now), fold_queen))
        if step == steps:
            break
        if step % refresh == 0:
            seen = read(now, rng, table)
            worth = solve.action_values(rules, seen, uniform if rival == "random" else seen)
        push_shared = {a: 0.0 for a in ACTIONS}
        quiet = 0
        for p in points:
            values = worth.get(p) or {a: 0.0 for a in legal[p]}
            picks = [rng.choices(list(now[p]), weights=list(now[p].values()))[0] for _ in range(answers)]
            rewards = [values[a] - pull * math.log(seen[p][a]) for a in picks]
            mean = sum(rewards) / answers
            quiet += max(rewards) - min(rewards) < 1e-9
            for a in legal[p]:
                push = sum((r - mean) * ((pick == a) - now[p][a]) for r, pick in zip(rewards, picks)) / answers
                own[p][a] += rate * push
                push_shared[a] += push
        for a in ACTIONS:
            shared[a] += rate * share * push_shared[a] / len(points)
        silent.append(quiet / len(points))
    return curve, silent


if __name__ == "__main__":
    for share, rate in ((3, 0.25), (100, 0.01)):
        for rival in ("latest", "random"):
            print(f"== shared part {share}x faster than a decision point's own; opponent: {'itself' if rival == 'latest' else 'random play'}; five seeds")
            for pull in (0.05, 0.3, 0.5, 1.0):
                paths, quiet = [], []
                for seed in range(5):
                    curve, silent = run(rival=rival, pull=pull, seed=seed, share=share, rate=rate)
                    paths.append(curve)
                    quiet.append(st.mean(silent[-60:]))
                mid = [st.mean(path[i][1] for path in paths) for i in (0, 3, 6, 9, 12, 15)]
                fold = [st.mean(path[i][2] for path in paths) for i in (0, 5, 10, 15)]
                print(f"   pull {pull:4.2f}: exploitability at steps 0, 60, ..., 300: " + ", ".join(f"{m:.2f}" for m in mid)
                      + " | folds a queen to a bet at steps 0, 100, 200, 300: " + ", ".join(f"{f:.0%}" for f in fold)
                      + f" | decision points with no signal in the last 60 steps: {st.mean(quiet):.0%}")
