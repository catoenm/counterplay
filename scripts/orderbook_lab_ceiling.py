"""How much profit does the four-seat order-book game hold?

Scores scripted traders that know more than any real trader on the lab's evaluation
panel, to bracket what a learner could earn. CPU only: no model, nothing rented.
Results are written to runs/lab/ceiling/ and explained in docs/orderbook-lab-ceiling.md.

    # The signal bot's rule with the true value in place of its noisy signal (about 3 minutes)
    .venv/bin/python scripts/orderbook_lab_ceiling.py rules

    # All-knowing planner: also knows what the other seats are about to do and how
    # chance will fall (about 7 minutes on 8 cores)
    .venv/bin/python scripts/orderbook_lab_ceiling.py plan

    # Planner that knows the value and how every trader behaves, but not luck
    # (about 20 minutes on 10 cores)
    .venv/bin/python scripts/orderbook_lab_ceiling.py plan --futures 3 --workers 10

    # A quick look at the first two scenario families only
    .venv/bin/python scripts/orderbook_lab_ceiling.py plan --families 2

The planner tries every legal action at each decision on a copy of the game, plays the
copy to the end with the value-seeing rule, and takes the action whose copy ends richest.
That is one step of improvement over the rule, so its profit is a floor on what such a
trader can earn, not the maximum. With --futures N the copies no longer share the real
game's luck: from the current round on the order of events is reshuffled and the random
traders draw from fresh streams, and each action is scored by its average over N such
futures. Few futures make the averages noisy, which makes that estimate conservative.

Games, seats, opponents and random streams match selfplay.orderbook_lab.game.evaluate,
so every result pairs scenario by scenario with the lab's panel numbers. Each run first
proves that, by reproducing the lab's signal bot exactly.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import json
from multiprocessing import Pool
from pathlib import Path
import random
from statistics import mean
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from selfplay.arena.orderbook_v3 import OrderBookEnvV3  # noqa: E402
from selfplay.orderbook_lab import config, game  # noqa: E402
from selfplay.orderbook_screen import bot_action  # noqa: E402


def rule(obs, actions, estimate, *, passive=0.1, cancel=True):
    """The signal bot's rule (selfplay/orderbook_screen.py) with the value estimate passed in.

    ``passive`` is the weight on an order that would rest in the book instead of trading at once.
    Returns the index of the chosen action; index 0 is hold.
    """
    fee = obs["rules"]["fee_per_unit_per_side"]
    if cancel and any((estimate - o["price"] if o["side"] == "buy" else o["price"] - estimate) <= fee
                      for o in obs["own_orders"]):
        return actions.index({"type": "cancel"})
    best, best_score = 0, 0.0
    for index, action in enumerate(actions):
        if action["type"] != "limit":
            continue
        side, price, quantity = action["side"], action["price"], action["quantity"]
        edge = (estimate - price if side == "buy" else price - estimate) - fee
        opposite = obs["book"]["asks" if side == "buy" else "bids"]
        executable = sum(level["quantity"] for level in opposite
                         if (level["price"] <= price if side == "buy" else level["price"] >= price))
        score = edge * min(quantity, executable) if executable else passive * edge * quantity
        if score > best_score:
            best, best_score = index, score
    return best


def signal_estimate(obs):
    low, high = obs["rules"]["value_prior"]
    return max(low, min(high, obs["private_signal"]))


# ---------------------------------------------------------------- rules: one trader per rule

@contextmanager
def hidden_value_visible():
    """Add the hidden value to observations, in this process only, so the lab's evaluate() can be reused."""
    original = OrderBookEnvV3.observation

    def observation(self, player):
        obs = original(self, player)
        obs["_hidden_value"] = self._terminal_value
        return obs

    OrderBookEnvV3.observation = observation
    try:
        yield
    finally:
        OrderBookEnvV3.observation = original


def _actor(estimate, **options):
    def decide(items, rngs):
        return [(rule(item["observation"], item["actions"], estimate(item["observation"]), **options), None)
                for item in items]
    return decide


def _hidden(obs):
    return obs["_hidden_value"]


RULES = {
    "signal-check": _actor(signal_estimate),          # must reproduce the lab's signal bot exactly
    "value": _actor(_hidden),                          # the same rule with the true value
    "value-nocancel": _actor(_hidden, cancel=False),
    "value-passive0": _actor(_hidden, passive=0.0),    # only takes what can trade at once
    "value-passive.5": _actor(_hidden, passive=0.5),
    "value-passive1": _actor(_hidden, passive=1.0),    # values a resting order like an immediate fill
    "value-passive3": _actor(_hidden, passive=3.0),    # prefers resting at the better price
}


def run_rules(cfg, panel, out):
    start = time.time()
    with hidden_value_visible():
        reference = game.evaluate(cfg, "signal", {}, panel)
        print(f"panel {panel}: {reference['games']} games, about {time.time() - start:.0f}s per trader", flush=True)
        print(_rule_line("signal bot", reference), flush=True)
        results = {"signal": reference}
        for name in RULES:
            results[name] = game.evaluate(cfg, name, RULES, panel)
            print(_rule_line(name, results[name], reference, cfg.eval.bootstrap), flush=True)
    if results["signal-check"]["family_mean_profit"] != reference["family_mean_profit"]:
        raise SystemExit("The rule in this file does not reproduce the lab's signal bot; do not trust the rows above.")
    print("check passed: the rule in this file reproduces the lab's signal bot exactly")
    _save(out / f"rules-{panel}.json", results)


def _rule_line(name, result, reference=None, replicates=0):
    text = (f"{name:15} profit {result['mean_profit']:+7.2f}"
            + "".join(f"  vs {k} {v:+6.2f}" for k, v in result["mean_profit_by_opponent"].items())
            + f"  from background {result['mean_profit_by_counterparty']['background']:+6.2f}"
            f"  from seats {result['mean_profit_by_counterparty']['strategic']:+6.2f}"
            f"  fills {result['mean_filled_units']:5.1f}  hold {result['action_share']['hold']:.2f}"
            f"  profitable {result['positive_profit_fraction']:.2f}")
    if reference is not None:
        change = game.paired_difference(reference, result, replicates)
        low, high = change["interval_95"]
        text += f"  minus signal bot {change['mean_difference']:+6.2f} [{low:+.2f}, {high:+.2f}]"
    return text


# ---------------------------------------------------------------- plan: lookahead on copies of the game

def new_game(seed, panel, settings):
    max_rounds, background_count, regime = settings
    env = OrderBookEnvV3(seed, max_rounds=max_rounds, background_count=background_count, regime=regime)
    sample_seed = game.derive_seed("eval", panel)
    rngs = [random.Random(game.derive_seed("seat", sample_seed, seed, seat)) for seat in range(4)]
    return env, rngs


def others_act(env, lineup, rngs, me):
    return {seat: bot_action(lineup[seat], {"observation": env.observation(seat),
                                            "legal_actions": env.legal_actions(seat)}, rngs[seat])
            for seat in range(4) if seat != me}


def finish(env, lineup, rngs, me):
    """Play to the end with the value-seeing rule in seat ``me``; return that seat's profit."""
    while not env.done:
        actions = others_act(env, lineup, rngs, me)
        legal = env.legal_actions(me)
        actions[me] = legal[rule(env.observation(me), legal, env._terminal_value)]
        env.step(actions)
    return env._pnl(me)


def clone(env):
    history, env._rounds = env._rounds, []      # the round log is evidence only; copying it is the slow part
    try:
        return copy.deepcopy(env)
    finally:
        env._rounds = history


def reshuffle(env, rng):
    for turn in range(env.turn, env.max_rounds):
        order = list(env._schedule[turn]["priority"])
        rng.shuffle(order)
        env._schedule[turn] = {"priority": order}


def play(task):
    """One game. mode: "signal" (the bot's own rule), "value" (the rule with the true value) or "plan"."""
    seed, opponent, me, panel, settings, mode, futures = task
    lineup = [opponent] * 4
    lineup[me] = "candidate"
    env, rngs = new_game(seed, panel, settings)
    changes, first_value = [], None
    while not env.done:
        actions = others_act(env, lineup, rngs, me)          # what really happens this round
        legal = env.legal_actions(me)
        obs = env.observation(me)
        if mode == "signal":
            choice = rule(obs, legal, signal_estimate(obs))
        else:
            default = choice = rule(obs, legal, env._terminal_value)
        if mode == "plan":
            totals = [0] * len(legal)
            for sample in range(max(1, futures)):
                for index, action in enumerate(legal):
                    trial = clone(env)
                    if futures:
                        # The same imagined future for every action, and never the real one.
                        luck = random.Random(game.derive_seed("noluck", seed, opponent, me, env.turn, sample))
                        reshuffle(trial, luck)
                        trial_rngs = [random.Random(luck.getrandbits(64)) for _ in range(4)]
                        now = others_act(trial, lineup, trial_rngs, me)
                    else:
                        trial_rngs, now = copy.deepcopy(rngs), actions
                    trial.step({**now, me: action})
                    totals[index] += finish(trial, lineup, trial_rngs, me)
            if first_value is None:
                first_value = totals[default]
            if max(totals) > totals[default]:
                choice = totals.index(max(totals))
                bids, asks = obs["book"]["bids"], obs["book"]["asks"]
                changes.append({"round": env.turn, "value": env._terminal_value,
                                "from": legal[default], "to": legal[choice],
                                "bid": bids[0]["price"] if bids else None, "ask": asks[0]["price"] if asks else None,
                                "inventory": obs["account"]["inventory"], "cash": obs["account"]["cash"],
                                "gain": (totals[choice] - totals[default]) / max(1, futures)})
        actions[me] = legal[choice]
        env.step(actions)
    # Who paid: each fill marked at the settlement value, by the kind of trader on the other side.
    paid_by = {}
    for trade in env._trades:
        if me in (trade["buyer"], trade["seller"]):
            sign = 1 if trade["buyer"] == me else -1
            other = trade["seller"] if sign == 1 else trade["buyer"]
            kind = "seat" if other in env.strategic_ids else env._background_profiles[other]["strategy"]
            edge = (sign * (env._terminal_value - trade["price"]) - env.fee) * trade["quantity"]
            paid_by[kind] = paid_by.get(kind, 0) + edge
    if sum(paid_by.values()) != env._pnl(me):
        raise AssertionError("Fill accounting disagrees with settlement profit")
    return {"seed": seed, "opponent": opponent, "seat": me, "profit": env._pnl(me),
            "fills": env.metrics()["filled_units"][me], "changed": len(changes),
            "first_value": first_value, "paid_by": paid_by, "changes": changes}


def summarize(rows):
    by_family, by_opponent, paid_by = {}, {}, {}
    for row in rows:
        by_family.setdefault(str(row["seed"]), []).append(row["profit"])
        by_opponent.setdefault(row["opponent"], []).append(row["profit"])
        for kind, edge in row["paid_by"].items():
            paid_by[kind] = paid_by.get(kind, 0) + edge
    return {"games": len(rows), "mean_profit": mean(row["profit"] for row in rows),
            "mean_profit_by_opponent": {k: mean(v) for k, v in by_opponent.items()},
            "mean_profit_paid_by": {k: paid_by[k] / len(rows) for k in sorted(paid_by)},
            "family_mean_profit": {k: mean(v) for k, v in by_family.items()},
            "mean_filled_units": mean(row["fills"] for row in rows),
            "positive_profit_fraction": mean(row["profit"] > 0 for row in rows),
            "changed_decisions_per_game": mean(row["changed"] for row in rows)}


def run_plan(cfg, panel, out, *, workers, futures, families):
    seeds = game.panel_seeds(panel, cfg.eval.dev_families if panel == "dev" else cfg.eval.final_families)
    seeds = seeds[:families] if families else seeds
    settings = (cfg.env.max_rounds, cfg.env.background_count, cfg.env.regime)

    def tasks(mode):
        return [(seed, opponent, seat, panel, settings, mode, futures if mode == "plan" else 0)
                for seed in seeds for opponent in cfg.eval.opponents for seat in cfg.eval.candidate_seats]

    start = time.time()
    lab = game.evaluate(cfg, "signal", {}, panel)["family_mean_profit"]
    reference = {"family_mean_profit": {str(seed): lab[str(seed)] for seed in seeds}}
    with Pool(workers) as pool:
        signal = summarize(pool.map(play, tasks("signal"), chunksize=4))
        if signal["family_mean_profit"] != reference["family_mean_profit"]:
            raise SystemExit("This loop does not reproduce the lab's signal bot on the panel; stopping.")
        print(f"check passed: the signal rule here equals the lab's signal bot, {signal['mean_profit']:+.2f} "
              f"over {signal['games']} games ({time.time() - start:.0f}s)", flush=True)
        value_rows = pool.map(play, tasks("value"), chunksize=4)
        print(_plan_line("rule with the true value", summarize(value_rows), reference, cfg.eval.bootstrap), flush=True)
        start = time.time()
        rows = pool.map(play, tasks("plan"), chunksize=1)
    if not futures:
        # A copy of the game must behave like the game: at the first decision, the simulated
        # ending of the rule's own action has to equal what the rule really earned.
        wrong = [(a["seed"], a["opponent"], a["seat"]) for a, b in zip(value_rows, rows)
                 if b["first_value"] != a["profit"]]
        if wrong:
            raise SystemExit(f"Copies of the game diverge from the game in {len(wrong)} games, e.g. {wrong[:3]}")
        print(f"check passed: copies behave like the game in all {len(rows)} games")
    below = sum(b["profit"] < a["profit"] for a, b in zip(value_rows, rows))
    name = f"planner without luck ({futures} futures per action)" if futures else "all-knowing planner"
    result = summarize(rows)
    print(_plan_line(name, result, reference, cfg.eval.bootstrap)
          + f"  decisions changed per game {result['changed_decisions_per_game']:.1f}"
          f"  below the rule in {below} of {len(rows)} games  ({time.time() - start:.0f}s)")
    label = f"futures{futures}" if futures else "all-knowing"
    subset = f"-first{families}" if families else ""
    _save(out / f"plan-{panel}-{label}{subset}.json",
          {"planner": name, "panel": panel, "families": len(seeds), "futures": futures,
           "env": dict(zip(("max_rounds", "background_count", "regime"), settings)),
           "summary": result, "games_below_the_rule": below,
           "signal_bot": signal, "rule_with_true_value": summarize(value_rows), "games": rows})


def _plan_line(name, result, reference, replicates):
    change = game.paired_difference(reference, result, replicates)
    low, high = change["interval_95"]
    return (f"{name}: profit {result['mean_profit']:+.2f}"
            + "".join(f"  vs {k} {v:+.2f}" for k, v in result["mean_profit_by_opponent"].items())
            + f"  fills {result['mean_filled_units']:.1f}  profitable {result['positive_profit_fraction']:.2f}"
            f"  minus signal bot {change['mean_difference']:+.2f} [{low:+.2f}, {high:+.2f}]")


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))
    print(f"Saved {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("rules", "plan"))
    parser.add_argument("--config", type=Path, help="lab config for the game and panel settings (default: lab defaults)")
    parser.add_argument("--panel", choices=("final", "dev"), default="final")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/lab/ceiling")
    parser.add_argument("--workers", type=int, default=8, help="plan: CPU processes")
    parser.add_argument("--futures", type=int, default=0,
                        help="plan: 0 knows how chance will fall; N scores each action over N reshuffled futures")
    parser.add_argument("--families", type=int, default=0, help="plan: only the first N scenario families (0 = all)")
    args = parser.parse_args(argv)
    cfg = config.load(args.config)
    if args.command == "rules":
        run_rules(cfg, args.panel, args.out)
    else:
        run_plan(cfg, args.panel, args.out, workers=args.workers, futures=args.futures, families=args.families)


if __name__ == "__main__":
    main()
