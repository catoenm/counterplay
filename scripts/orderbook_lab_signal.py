"""Why does learning from profit not improve a policy that already plays like the signal bot?

Two checks of the training signal. CPU only: no model, nothing rented. Explained in
docs/orderbook-lab.md under "Why the RL runs do not gain".

    # From the saved training logs: how often a run tried anything but its top choice
    .venv/bin/python scripts/orderbook_lab_signal.py logs

    # Simulated training batches: how much of the trainer's credit is about the action
    # (about 2.5 minutes)
    .venv/bin/python scripts/orderbook_lab_signal.py simulate

`simulate` plays the batches of rl-fixed-small.toml (16 games per update, one learner
seat against two signal bots and a random bot) with a stand-in learner: the signal bot,
which with a small probability takes a random other action. That is what the trained
policy looks like, since it agrees with the bot on about 98% of decisions and rarely
samples anything but its top choice. For each such off-script action it compares

  credit:  what the trainer assigns, exactly as rl_examples does before scaling: profit
           from this round onward, minus the same-round mean of the other games;
  effect:  what the action changed. The same game is replayed twice from that decision,
           once with the action and once with the bot's action, following the bot
           afterwards. The effect is the difference in final profit;
  short:   the same difference counted only over the next H rounds;
  order:   the profit of the fills of the order this decision created.

One replay is a single draw of the action's effect, not its average, so the correlations
understate how well any credit tracks the average effect.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from statistics import mean, pstdev
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from selfplay.arena.orderbook_v3 import OrderBookEnvV3  # noqa: E402
from selfplay.orderbook_lab import game  # noqa: E402
from selfplay.orderbook_screen import bot_action  # noqa: E402

GAMES, ROUNDS = 16, 32
LINEUP = ["learner", "signal", "random", "signal"]
HORIZONS = (1, 2, 4, 8, 16, 32)


def simulate_game(seed, lineup, forced, epsilon=0.0, explore_rng=None):
    """Play one game. ``forced[round]`` overrides the learner's action; otherwise the learner follows the
    signal bot, exploring when ``explore_rng`` is given. Returns the learner's fill profit per round, its
    decisions, and the profit of the order each decision created."""
    env = OrderBookEnvV3(seed, max_rounds=ROUNDS, background_count=12, regime="train")
    seat = lineup.index("learner")
    rngs = [random.Random(game.derive_seed("seat", 0, seed, s)) for s in range(4)]
    created = {}                                   # order id -> round in which the learner created it
    inner = env._submit

    def submit(owner, side, price, quantity):
        order_id = inner(owner, side, price, quantity)
        if owner == seat:
            created[order_id] = env.turn
        return order_id

    env._submit = submit
    round_profit, order_profit, decisions = [0] * ROUNDS, [0] * ROUNDS, []
    for r in range(ROUNDS):
        actions = {}
        for s in range(4):
            legal = env.legal_actions(s)
            view = {"observation": env.observation(s), "legal_actions": legal}
            if lineup[s] != "learner":
                actions[s] = bot_action(lineup[s], view, rngs[s])
                continue
            script = bot_action("signal", view, rngs[s])
            chosen, explored = script, False
            if r in forced:
                chosen = forced[r]
            elif explore_rng is not None and explore_rng.random() < epsilon:
                others = [a for a in legal if a != script]
                if others:
                    chosen, explored = explore_rng.choice(others), True
            actions[s] = chosen
            decisions.append({"round": r, "script": script, "chosen": chosen, "explored": explored})
        before = len(env._trades)
        env.step(actions)
        for trade in env._trades[before:]:
            for who, sign in ((trade["buyer"], 1), (trade["seller"], -1)):
                if who != seat:
                    continue
                edge = sign * (env._terminal_value - trade["price"]) * trade["quantity"]
                round_profit[r] += edge
                mine = trade["incoming_order_id"] if trade["incoming_order_id"] in created else trade["resting_order_id"]
                if mine in created:
                    order_profit[created[mine]] += edge
    if sum(round_profit) != env.metrics()["absolute_pnl"][seat]:
        raise AssertionError("Per-round fill accounting disagrees with settlement profit")
    return round_profit, decisions, order_profit


def correlation(x, y):
    sx, sy = pstdev(x), pstdev(y)
    if not sx or not sy:
        return 0.0
    mx, my = mean(x), mean(y)
    return mean((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def simulate(updates: int, epsilon: float, seed: int) -> None:
    started = time.time()
    credit, effect, order, every_credit = [], [], [], []
    short = {h: [] for h in HORIZONS}
    for update in range(updates):
        batch = []
        for g in range(GAMES):
            game_seed = game.train_seed(seed, update, g)
            lineup = game.rotate(LINEUP, g)
            profit, decisions, order_profit = simulate_game(
                game_seed, lineup, {}, epsilon, random.Random(game.derive_seed("explore", game_seed)))
            to_go, running = [0.0] * ROUNDS, 0.0
            for r in range(ROUNDS - 1, -1, -1):
                running += profit[r]
                to_go[r] = running
            batch.append((game_seed, lineup, decisions, to_go, order_profit))
        for g, (game_seed, lineup, decisions, to_go, order_profit) in enumerate(batch):
            for d in decisions:
                r = d["round"]
                advantage = to_go[r] - mean(other[3][r] for h, other in enumerate(batch) if h != g)
                every_credit.append(advantage)
                if not d["explored"]:
                    continue
                prefix = {x["round"]: x["chosen"] for x in decisions if x["round"] < r}
                with_action = simulate_game(game_seed, lineup, {**prefix, r: d["chosen"]})[0]
                with_script = simulate_game(game_seed, lineup, {**prefix, r: d["script"]})[0]
                for horizon in HORIZONS:
                    short[horizon].append(sum(with_action[r:r + horizon]) - sum(with_script[r:r + horizon]))
                credit.append(advantage)
                effect.append(sum(with_action) - sum(with_script))
                order.append(order_profit[r])
    count = len(credit)
    changed = [(c, e) for c, e in zip(credit, effect) if e != 0]
    print(f"{updates} updates of {GAMES} games, exploration {epsilon:.1%}: {len(every_credit)} decisions, "
          f"{count} off-script ({count / updates:.1f} per update), {time.time() - started:.0f}s")
    print(f"trainer's credit over all decisions: sd {pstdev(every_credit):.1f} profit units")
    print(f"off-script actions, effect on final profit: mean {mean(effect):+.2f}, sd {pstdev(effect):.1f}; "
          f"better than the bot's action in {mean(e > 0 for e in effect):.0%}, "
          f"same in {mean(e == 0 for e in effect):.0%}, worse in {mean(e < 0 for e in effect):.0%}")
    print(f"  trainer's credit for them: mean {mean(credit):+.2f}, sd {pstdev(credit):.1f}; "
          f"correlation with the effect {correlation(credit, effect):+.2f} "
          f"(share of its variance: {correlation(credit, effect) ** 2:.1%}); "
          f"right sign in {mean((c > 0) == (e > 0) for c, e in changed):.0%} of the {len(changed)} that changed anything")
    print(f"  profit of the action's own order: mean {mean(order):+.2f}, sd {pstdev(order):.1f}; "
          f"correlation with the effect {correlation(order, effect):+.2f}")
    print("  effect counted only over the next H rounds:")
    for horizon in HORIZONS:
        values = short[horizon]
        print(f"    H={horizon:2d}: mean {mean(values):+.2f}, sd {pstdev(values):4.1f}, mean/sd {abs(mean(values)) / pstdev(values):.2f}")


def logs(runs: list[str]) -> None:
    folders = [ROOT / "runs/lab" / name for name in runs] if runs else sorted(
        p.parent for p in (ROOT / "runs/lab").glob("rl-*/metrics.jsonl"))
    for folder in folders:
        rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
        print(f"{folder.name}: {len(rows)} updates of {rows[0]['examples']} decisions ({rows[0]['games']} games)")
        quarter = max(1, len(rows) // 4)
        for start in range(0, len(rows), quarter):
            part = rows[start:start + quarter]
            off_script = mean(r["examples"] * (1 - r["argmax_match"]) for r in part)
            profits = [r["learner_mean_profit"] for r in part]
            print(f"  updates {part[0]['update']:3d}-{part[-1]['update']:3d}: sampled something other than the top choice "
                  f"in {off_script:4.1f} decisions per update; entropy {mean(r['entropy'] for r in part):.3f}; "
                  f"agrees with the bot {mean(r['learner_teacher_agreement'] for r in part):.2f}; "
                  f"profit {mean(profits):+5.1f} (sd across updates {pstdev(profits):.1f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("simulate", help="compare the trainer's credit with what each action changed")
    one.add_argument("--updates", type=int, default=48)
    one.add_argument("--exploration", type=float, default=0.02, help="chance of an off-script action per decision")
    one.add_argument("--seed", type=int, default=12345)
    two = commands.add_parser("logs", help="exploration and profit noise in finished RL runs")
    two.add_argument("runs", nargs="*", help="run folder names under runs/lab (default: every rl-* run)")
    args = parser.parse_args()
    if args.command == "simulate":
        simulate(args.updates, args.exploration, args.seed)
    else:
        logs(args.runs)


if __name__ == "__main__":
    main()
