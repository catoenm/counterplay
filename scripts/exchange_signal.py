"""Does replay scoring of single decisions tell good answers from bad ones? CPU only, no model.

    .venv/bin/python scripts/exchange_signal.py                 # about a minute
    .venv/bin/python scripts/exchange_signal.py --situations 800 --reward profit

Before paying for training on this signal, check it with answers whose quality is known.
For many situations taken from scripted games, each of these answers is scored by replay
(selfplay/exchange_lab/decisions.py):

  teacher     what the "both" strategy writes there
  hold        nothing
  taker, maker, sniper   what those strategies write there
  nudged      the teacher's answer with every price moved one tick against itself
  reckless    buy 500 shares five ticks through the best ask, at once

A useful signal ranks them sensibly on average and, more to the point for training, tells
them apart within one situation, where the luck of the game is the same for every answer.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import random
from statistics import mean, pstdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from selfplay.exchange.market import MarketConfig  # noqa: E402
from selfplay.exchange.text import parse, to_text  # noqa: E402
from selfplay.exchange.traders import STRATEGIES  # noqa: E402
from selfplay.exchange_lab import decisions  # noqa: E402


def nudged(text: str) -> str:
    """The same orders, each priced one tick worse for the trader."""
    moved = []
    for instruction in parse(text):
        if instruction["type"] == "limit":
            instruction = dict(instruction, price=instruction["price"] + (1 if instruction["side"] == "buy" else -1))
        moved.append(instruction)
    return to_text(moved)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--situations", type=int, default=400)
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("--reward", choices=("trading", "profit"), default="trading")
    parser.add_argument("--horizon", type=int, default=None, help="rounds replayed after the decision (default: to the end)")
    parser.add_argument("--continuation", default="both")
    parser.add_argument("--futures", type=int, default=1, help="alternative futures each answer is averaged over")
    parser.add_argument("--redraw-round", action="store_true",
                        help="alternative futures also redraw the scripted turns left in the current round")
    args = parser.parse_args()
    cfg = MarketConfig(rounds=args.rounds)
    games = max(1, args.situations // 8)
    situations = decisions.collect(cfg, decisions.training_seeds(0, games), ["both", "taker", "maker", "sniper"],
                                   per_game=8, rng=random.Random(0))
    names = ("teacher", "hold", "taker", "maker", "sniper", "nudged", "reckless")
    rewards = {name: [] for name in names}
    for situation in situations:
        market, _ = situation.rebuild()
        seen = market.observation(situation.seat)
        teacher = to_text(STRATEGIES["both"](seen))
        ask = seen["book"]["asks"][0]["price"] if seen["book"]["asks"] else market.cfg.reference_price
        answers = {"teacher": teacher, "hold": "HOLD", "nudged": nudged(teacher),
                   "reckless": f"BUY 500 @ {ask + 5} IOC",
                   **{name: to_text(STRATEGIES[name](seen)) for name in ("taker", "maker", "sniper")}}
        scored = decisions.score(situation, [answers[name] for name in names], continuation=args.continuation,
                                 reward=args.reward, horizon=args.horizon, futures=args.futures,
                                 redraw_round=args.redraw_round)
        for name, result in zip(names, scored):
            rewards[name].append(result["reward"])
    count = len(situations)
    print(f"{count} situations from {games} scripted games of {args.rounds} rounds; reward = {args.reward}, "
          f"horizon = {'end of game' if args.horizon is None else args.horizon}, futures = {args.futures}, "
          f"seat continued by '{args.continuation}'" + (", rest of the round redrawn" if args.redraw_round else ""))
    print("answer      mean reward   minus hold (± 95%)   better than hold   same   worse   spread of the difference")
    hold = rewards["hold"]
    for name in names:
        gap = [a - b for a, b in zip(rewards[name], hold)]
        error = 1.96 * pstdev(gap) / count ** 0.5
        print(f"{name:10s}  ${mean(rewards[name]):9.2f}   {mean(gap):+8.2f} ± {error:5.2f}      "
              f"{mean(g > 0 for g in gap):6.0%}        {mean(g == 0 for g in gap):4.0%}   {mean(g < 0 for g in gap):4.0%}     {pstdev(gap):8.2f}")
    gap = [a - b for a, b in zip(rewards["teacher"], rewards["nudged"])]
    print(f"teacher minus nudged: {mean(gap):+.2f} ± {1.96 * pstdev(gap) / count ** 0.5:.2f}; teacher is better in "
          f"{mean(g > 0 for g in gap):.0%} of situations and worse in {mean(g < 0 for g in gap):.0%}")
    across = pstdev(rewards["teacher"])
    within = pstdev([a - b for a, b in zip(rewards["teacher"], hold)])
    print(f"spread of the teacher's reward across situations {across:.2f}; spread of (teacher minus hold) within a situation {within:.2f}")


if __name__ == "__main__":
    main()
