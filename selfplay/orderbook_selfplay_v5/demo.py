"""Render-free CPU example of the new market, with explicitly scripted seats.

Example: python -m selfplay.orderbook_selfplay_v5.demo --output /tmp/v5-game.json
No model is loaded, no weights are updated, and no provider is contacted.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import random

from selfplay.arena.orderbook_v3 import OrderBookEnvV3
from selfplay.orderbook_screen import bot_action
from selfplay.arena_mixed_scalar.runner import exclusive_json
from .schedule import ROUNDS
from .experiment import replay_snapshot


def play(seed=550_000_001, rounds=ROUNDS):
    env = OrderBookEnvV3(seed, max_rounds=rounds)
    initial = env.snapshot()
    turns = []
    while not env.done:
        views = {seat: {"observation": deepcopy(env.observation(seat)),
                        "legal_actions": deepcopy(env.legal_actions(seat))} for seat in range(4)}
        actions = {seat: bot_action("signal" if seat % 2 else "random", views[seat],
                                   random.Random(f"v5-local-demo:{seed}:{env.turn}:{seat}"))
                   for seat in range(4)}
        turn = env.turn
        env.step(actions)
        turns.append({"round": turn, "public_decision_views": views,
                      "actions": actions, "after": replay_snapshot(env)})
    return {"kind": "orderbook_selfplay_v5_scripted_environment_demo", "seed": seed,
            "language_model_executed": False, "retained_training_updates": 0,
            "learning_improvement_claim": False,
            "seat_controllers": ["random", "signal", "random", "signal"],
            "note": "Four strategic slots exercised by CPU scripts. Hidden snapshot fields are replay-only, never policy inputs.",
            "initial_state": initial, "turns": turns, "final_state": env.snapshot(),
            "returns": env.returns(), "metrics": env.metrics()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=550_000_001)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a fresh output; saved examples are not overwritten")
    result = play(args.seed, args.rounds)
    exclusive_json(args.output, result)
    print(json.dumps({"output": str(args.output), "rounds": len(result["turns"]),
                      "strategic_seats": 4, "background_traders": 12,
                      "seat_profit": result["metrics"]["absolute_pnl"],
                      "language_model_executed": False}))


if __name__ == "__main__":
    main()
