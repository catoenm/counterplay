"""CPU-only checks of the new blind-flow exchange; no model or provider calls.

These are scripted baselines, not neural training or evidence of self-play
learning. Policies receive only the same public/private view a learner would.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import random
from statistics import mean

from .arena.orderbook_v2 import OrderBookEnvV2


def canonical(value):
    value = json.loads(json.dumps(value, allow_nan=False))
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def policy_view(env, player):
    return {"observation": deepcopy(env.observation(player)),
            "legal_actions": deepcopy(env.legal_actions(player))}


def scenario_fingerprint(initial):
    # Labels are not scenario content. Different seed labels must not conceal
    # identical settlement/signals/flow. Actual regime parameters stay included.
    state = deepcopy(initial)
    state.pop("seed", None)
    state["configuration"].pop("regime", None)
    state["metrics"].pop("regime", None)
    return hashlib.sha256(canonical(state).encode()).hexdigest()


def bot_action(name, view, rng):
    """All decisions depend on policy-visible inputs, never replay state."""
    obs, choices = view["observation"], view["legal_actions"]
    if name == "hold":
        return {"type": "hold"}
    if name == "random":
        return deepcopy(rng.choice(choices))
    if name != "signal":
        raise ValueError("Unknown CPU baseline")
    lower, upper = obs["rules"]["value_prior"]
    estimate = max(lower, min(upper, obs["private_signal"]))
    fee = obs["rules"]["fee_per_unit_per_side"]
    if any((estimate - o["price"] if o["side"] == "buy" else o["price"] - estimate) <= fee
           for o in obs["own_orders"]):
        return {"type": "cancel"}
    best, best_score = choices[0], 0.0
    for action in choices:
        if action["type"] != "limit":
            continue
        side, price, quantity = action["side"], action["price"], action["quantity"]
        edge = (estimate - price if side == "buy" else price - estimate) - fee
        opposite = obs["book"]["asks" if side == "buy" else "bids"]
        executable = sum(level["quantity"] for level in opposite
                         if (level["price"] <= price if side == "buy" else level["price"] >= price))
        score = edge * min(quantity, executable) if executable else .1 * edge * quantity
        if score > best_score:
            best, best_score = action, score
    return deepcopy(best)


def play(seed, policies, *, max_rounds=8, background_count=8, keep_trace=False):
    env = OrderBookEnvV2(seed, max_rounds=max_rounds, background_count=background_count)
    initial = env.snapshot()
    # A player's random stream is independent of its opponent's choices.
    rngs = [random.Random(f"orderbook-v2:{seed}:{p}") for p in (0, 1)]
    traces, peak_view_bytes, exposure = [], 0, [0, 0]
    for _ in range(max_rounds):
        views = [policy_view(env, p) for p in (0, 1)]
        peak_view_bytes = max(peak_view_bytes, *(len(canonical(v).encode()) for v in views))
        actions = {p: bot_action(policies[p], views[p], rngs[p]) for p in (0, 1)}
        if any(actions[p] not in views[p]["legal_actions"] for p in (0, 1)):
            raise ValueError("CPU policy selected an illegal action")
        env.step(actions)
        env._assert_invariants()
        for p in (0, 1):
            exposure[p] = max(exposure[p], abs(env._accounts[p].inventory - env.INITIAL_INVENTORY))
        if keep_trace:
            traces.append({"views": views, "actions": actions, "after": env.snapshot()})
    metrics = env.metrics()
    # Account for every unit at the common terminal value. This uses replay
    # information only after settlement and never feeds it into a policy.
    attribution = [{"background": 0, "other_player": 0} for _ in (0, 1)]
    agent_trades = background_trades = 0
    for trade in env._trades:
        participants = (trade["buyer"], trade["seller"])
        strategic = [p for p in participants if p in (0, 1)]
        if len(strategic) == 2:
            agent_trades += 1
        elif strategic:
            background_trades += 1
        for p in strategic:
            other = trade["seller"] if p == trade["buyer"] else trade["buyer"]
            signed_edge = (env._terminal_value - trade["price"] if p == trade["buyer"]
                           else trade["price"] - env._terminal_value)
            category = "other_player" if other in (0, 1) else "background"
            attribution[p][category] += (signed_edge - env.fee) * trade["quantity"]
    if [sum(v.values()) for v in attribution] != metrics["absolute_pnl"]:
        raise ValueError("Trade attribution disagrees with terminal cash/inventory accounting")
    return {"seed": seed, "policies": list(policies), "metrics": metrics,
            "pnl_by_counterparty": attribution, "strategic_trade_count": agent_trades,
            "background_trade_count": background_trades,
            "max_round_boundary_inventory_change": exposure, "peak_policy_view_utf8_bytes": peak_view_bytes,
            "scenario_sha256": scenario_fingerprint(initial),
            "trace": traces}


def screen(seed_start=91000000, scenarios=128, *, max_rounds=8, background_count=8):
    if type(scenarios) is not int or not 1 <= scenarios <= 4096:
        raise ValueError("CPU screen must contain 1..4096 scenarios")
    if type(seed_start) is not int or seed_start < 0:
        raise ValueError("Expected a nonnegative scenario seed")
    pairs = [("hold", "hold"), ("random", "random"), ("signal", "random"),
             ("signal", "hold"), ("signal", "signal")]
    records, summaries, examples, fingerprints = [], {}, [], {}
    for a, b in pairs:
        rows = []
        for seed in range(seed_start, seed_start + scenarios):
            for seat in (0, 1):
                policies = (a, b) if seat == 0 else (b, a)
                result = play(seed, policies, max_rounds=max_rounds,
                              background_count=background_count,
                              keep_trace=(seed == seed_start and seat == 0))
                prior = fingerprints.setdefault(seed, result["scenario_sha256"])
                if prior != result["scenario_sha256"]:
                    raise ValueError("Counterfactual policy pair changed the initial scenario")
                if result["trace"]:
                    examples.append(result)
                row = {k: v for k, v in result.items() if k != "trace"}
                row.update(pair=f"{a}_vs_{b}", candidate_seat=seat)
                records.append(row); rows.append(row)
        # The scenario, not each swapped seat, is the independent sampling unit.
        scenario_pnl = [mean(rows[2*i+j]["metrics"]["absolute_pnl"][rows[2*i+j]["candidate_seat"]]
                             for j in (0, 1)) for i in range(scenarios)]
        summaries[f"{a}_vs_{b}"] = {
            "scenario_count": scenarios, "episodes": len(rows),
            "candidate_mean_pnl": mean(scenario_pnl),
            "candidate_mean_pnl_by_scenario": scenario_pnl,
            "opponent_mean_pnl": mean(x["metrics"]["absolute_pnl"][1-x["candidate_seat"]] for x in rows),
            "candidate_positive_pnl_fraction": mean(x["metrics"]["absolute_pnl"][x["candidate_seat"]] > 0 for x in rows),
            "candidate_background_pnl": mean(x["pnl_by_counterparty"][x["candidate_seat"]]["background"] for x in rows),
            "candidate_other_player_pnl": mean(x["pnl_by_counterparty"][x["candidate_seat"]]["other_player"] for x in rows),
            "strategic_trade_count": sum(x["strategic_trade_count"] for x in rows),
            "background_trade_count": sum(x["background_trade_count"] for x in rows),
            "peak_policy_view_utf8_bytes": max(x["peak_policy_view_utf8_bytes"] for x in rows)}
    if len(set(fingerprints.values())) != scenarios:
        raise ValueError("Screen contains duplicate initial scenarios")
    return {"kind": "orderbook_v2_cpu_scripted_screen", "neural_model_calls": 0,
            "optimizer_updates": 0, "provider_calls": 0,
            "configuration": {"seed_start": seed_start, "scenarios": scenarios,
                              "environment": OrderBookEnvV2(seed_start, max_rounds=max_rounds,
                                                           background_count=background_count).configuration()},
            "interpretation": "Scripted simulator checks only; not evidence of neural learning or self-play improvement.",
            "sampling_unit": "scenario with both candidate seats paired; symmetric matchups are not independent seat replicates",
            "summaries": summaries, "records": records, "replay_examples": examples}
