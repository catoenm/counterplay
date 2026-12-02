"""Is there something to learn at the stakes tables, and where should it end? No model, no GPU.

    .venv/bin/python scripts/stakes_signal.py

Part 1, exact figures for the family (selfplay/poker/stakes.py), in antes a hand over the evaluation tables:
random play, the solver, a player that always bets and calls, and the best reply to random play.

Part 2, a stand-in for the trainer. Its policy is a small formula, not a table, so that what it learns at
one table carries to the next as a model's would: in each of the four situations (first to act, after a
check, facing a bet in either seat) the log-odds of the bolder action are a + b*card + c*price + d*card*price,
where card is the share of the other cards this card beats and price is what a call costs as a share of
the pot after calling. It is trained the way the run trains: a new table every step, 8 sampled answers at
each of its decision points, the strategy read from those same answers, each answer scored by its action's
exact value against that strategy (self-play) or against random play (the fixed opponent), plus the pull.
It answers three things: whether the sampled scores carry a signal, where self-play and the fixed opponent
should end at this pull, and how much the measurement's own sampling inflates exploitability.
"""
from __future__ import annotations

import math
from pathlib import Path
import random
import statistics as st
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from selfplay.poker import game, solve, stakes  # noqa: E402

CARDS, TABLES = 5, 4


def situation(point: game.Infoset) -> int:
    return {(): 0, (game.CALL,): 1, (game.RAISE,): 2, (game.CALL, game.RAISE): 3}[point[3][0]]


def features(table: stakes.Table, point: game.Infoset) -> tuple[float, float, float, float]:
    card = point[1] / (len(table.labels) - 1)
    price = table.bet / (2 * table.ante + 2 * table.bet)
    return 1.0, card, price, card * price


def bolder(point: game.Infoset) -> str:
    return game.CALL if point[3][0] and point[3][0][-1] == game.RAISE else game.RAISE


def policy(weights: list[list[float]], table: stakes.Table) -> solve.Strategy:
    out = {}
    for point in game.infosets(table.rules):
        z = sum(w * f for w, f in zip(weights[situation(point)], features(table, point)))
        p = 1 / (1 + math.exp(-z))
        bold = bolder(point)
        other = next(a for a in game.legal(table.rules, point[3]) if a != bold)
        out[point] = {bold: p, other: 1 - p}
    return out


def sampled(table: stakes.Table, strategy: solve.Strategy, rng: random.Random, samples: int) -> solve.Strategy:
    points = [point for point in strategy for _ in range(samples)]
    actions = [rng.choices(list(strategy[point]), weights=list(strategy[point].values()))[0] for point in points]
    return stakes.strategy_from_answers(table.rules, actions, points)


def measure(weights, tables, solved, rng: random.Random | None = None, samples: int = 0) -> tuple[float, float]:
    """Exploitability and winnings against the solver, in antes a hand, averaged over ``tables``; with
    ``samples`` the strategy is first read from that many sampled answers per decision point, as a run does."""
    exploit, against = [], []
    for table in tables:
        strategy = policy(weights, table)
        if samples:
            strategy = sampled(table, strategy, rng, samples)
        exploit.append(solve.exploitability(table.rules, strategy) / table.ante)
        against.append((solve.value(table.rules, strategy, solved[table]) - solve.value(table.rules, solved[table], strategy)) / 2 / table.ante)
    return st.mean(exploit), st.mean(against)


def train(*, rival: str, pull: float, steps: int, seed: int, rate: float, answers: int = 8, every: int = 100,
          tables=None, solved=None) -> list[tuple[int, float, float]]:
    rng = random.Random(seed)
    weights = [[0.0, 0.0, 0.0, 0.0] for _ in range(4)]
    weights[2][0] = weights[3][0] = 1.2            # the untrained model calls about 77% of the time with any card
    weights[0][0] = weights[1][0] = -1.4           # and bets about 20% of the time
    curve = []
    for step, table in enumerate(stakes.training_tables(seed, steps, CARDS, avoid=tables)):
        if step % every == 0:
            curve.append((step, *measure(weights, tables, solved)))
        now = policy(weights, table)
        points = [point for point in now for _ in range(answers)]
        actions = [rng.choices(list(now[point]), weights=list(now[point].values()))[0] for point in points]
        seen = stakes.strategy_from_answers(table.rules, actions, points)
        worth = solve.action_values(table.rules, seen, solve.uniform(table.rules) if rival == "random" else seen)
        push = [[0.0] * 4 for _ in range(4)]
        for start in range(0, len(points), answers):
            point = points[start]
            values = worth.get(point) or {a: 0.0 for a in now[point]}
            picks = actions[start:start + answers]
            rewards = [values[a] / table.unit - pull * math.log(seen[point][a]) for a in picks]
            mean = sum(rewards) / answers
            bold, f = bolder(point), features(table, point)
            for reward, pick in zip(rewards, picks):
                grad = (pick == bold) - now[point][bold]
                for k in range(4):
                    push[situation(point)][k] += (reward - mean) * grad * f[k] / answers
        for s in range(4):
            for k in range(4):
                weights[s][k] += rate * push[s][k]
    curve.append((steps, *measure(weights, tables, solved)))
    curve.append((-1, *measure(weights, tables, solved, random.Random(seed + 1000), samples=32)))   # as a run would read it
    return curve


def main() -> None:
    tables = stakes.evaluation(CARDS, TABLES)
    solved, scale = stakes.reference(tables, 400)
    print(f"{TABLES} evaluation tables with {CARDS} cards: " + " | ".join(t.name for t in tables))
    print(f"   random play is exploitable for {scale['random_exploitability']:.3f} antes a hand; the solver for {scale['solver_exploitability']:.4f}")
    always, replies = [], []
    for table in tables:
        rules = table.rules
        bold = {point: {a: float(a == bolder(point)) for a in game.legal(rules, point[3])} for point in game.infosets(rules)}
        uniform = solve.uniform(rules)
        always.append((solve.exploitability(rules, bold) / table.ante,
                       (solve.value(rules, bold, solved[table]) - solve.value(rules, solved[table], bold)) / 2 / table.ante))
        reply = uniform
        for _ in range(3):                                                # later choices settle first, then earlier ones
            worth = solve.action_values(rules, reply, uniform)
            reply = {point: {a: float(a == max(worth[point], key=worth[point].get)) for a in worth[point]} for point in worth}
        replies.append((solve.exploitability(rules, reply) / table.ante,
                        (solve.value(rules, reply, uniform) - solve.value(rules, uniform, reply)) / 2 / table.ante))
    print(f"   always bet and call: exploitable for {st.mean(a for a, _ in always):.3f}, against the solver {st.mean(b for _, b in always):+.3f}")
    print(f"   best reply to random play: exploitable for {st.mean(a for a, _ in replies):.3f}, wins {st.mean(b for _, b in replies):+.3f} from random play")
    for rate in (0.3, 0.1):
        for rival in ("latest", "random"):
            for pull in (0.5, 0.25):
                runs = [train(rival=rival, pull=pull, steps=600, seed=seed, rate=rate, tables=tables, solved=solved) for seed in range(4)]
                mean = lambda i, j: st.mean(run[i][j] for run in runs)   # noqa: E731
                print(f"rate {rate}, opponent {'itself' if rival == 'latest' else 'random'}, pull {pull}: exploitability at steps 0, 100, ..., 600: "
                      + ", ".join(f"{mean(i, 1):.2f}" for i in range(7))
                      + f" (seeds at 600: {min(r[6][1] for r in runs):.2f} to {max(r[6][1] for r in runs):.2f}; read from 32 samples {mean(7, 1):.2f})"
                      + f" | against the solver {mean(0, 2):+.3f} -> {mean(6, 2):+.3f}")


if __name__ == "__main__":
    main()
