"""How much profit is there above the scripted teacher on the exchange game? CPU only, no model.

    .venv/bin/python scripts/exchange_ceiling.py                  # both tables, a few minutes
    .venv/bin/python scripts/exchange_ceiling.py tuned --panel final
    .venv/bin/python scripts/exchange_ceiling.py planner --futures 8

Training from the teacher's level can only gain what exists above it. Two bounds:

  tuned     The best retuned version of the teacher: the same "both" strategy with other spreads,
            sizes and margins, each played as the candidate on a panel. A floor on what is above
            the teacher, since any of these is a strategy a learner could reach.

  planner   A seat that, every turn, writes down what each of those versions (and doing nothing)
            would send, scores every candidate by replay exactly as training does, and sends the
            best. This is one step of improvement on the teacher under the training signal: the
            replays continue with the teacher. It knows the stock's hidden value (the replay's
            score uses it), which no trader in the game does, so it is a ceiling and not a target.
            With --honest-luck it does not see how the rest of the round or the game will go;
            without it, it does.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from selfplay.exchange.market import DOLLAR, Market, MarketConfig  # noqa: E402
from selfplay.exchange.text import to_text  # noqa: E402
from selfplay.exchange.traders import STRATEGIES, both, maker, taker  # noqa: E402
from selfplay.exchange_lab import decisions, game  # noqa: E402

OPPONENTS = ("both", "taker", "maker")
CANDIDATE_SEATS = (0, 2)
# The teacher is both(margin=1, half_spread=2, size=300, levels=2, skew=800).
FAMILY = {
    "teacher": both(),
    "tighter": both(half_spread=1.0),
    "wider": both(half_spread=3.0),
    "smaller": both(size=150),
    "larger": both(size=600),
    "much larger": both(size=1200),
    "eager taker": both(margin=0.5),
    "patient taker": both(margin=2.0),
    "leans harder": both(skew=400),
    "leans less": both(skew=1600),
    "three levels": both(levels=3),
    "tight and large": both(half_spread=1.0, size=600),
    "wide and large": both(half_spread=3.0, size=600),
    "maker only": maker(),
    "taker only": taker(),
}


def panel(name: str, families: int) -> list[tuple[int, str, int]]:
    """(game seed, opponent, candidate seat) for every game of a panel, as the lab's evaluation plays them."""
    return [(seed, opponent, seat) for seed in game.panel_seeds(name, families) for opponent in OPPONENTS
            for seat in CANDIDATE_SEATS]


def play(cfg: MarketConfig, seed: int, opponent: str, seat: int, choose) -> tuple[float, float]:
    """One game with ``choose(market, history, lineup) -> instructions`` in the candidate seat. Returns the
    seat's profit and its profit from trading alone, in dollars."""
    market, history = Market(seed, cfg), []
    lineup = [opponent] * cfg.agents
    lineup[seat] = "both"                                  # the candidate's stand-in when a replay continues the game
    while not market.done:
        agent = market.to_act()
        if agent == seat:
            instructions = choose(market, history, lineup)
        else:
            instructions = STRATEGIES[opponent](market.observation(agent))
        market.act(agent, instructions)
        history.append([agent, instructions])
    parts = market.breakdown(seat)
    return market.profit(seat) / DOLLAR, (market.profit(seat) - parts["drift"]) / DOLLAR


def fixed(strategy):
    return lambda market, history, lineup: strategy(market.observation(market.to_act()))


def planner(cfg: MarketConfig, names: list[str], *, horizon: int, futures: int, honest: bool, picks: dict[str, int]):
    settings = decisions.json.loads(decisions.json.dumps(decisions.asdict(cfg)))

    def choose(market: Market, history: list, lineup: list[str]):
        seat = market.to_act()
        seen = market.observation(seat)
        options = {name: FAMILY[name](seen) for name in names}
        options["nothing"] = []
        texts = {name: to_text(instructions) for name, instructions in options.items()}
        distinct = list(dict.fromkeys(texts.values()))        # many versions write the same thing on a quiet turn
        situation = decisions.Situation(market.seed, settings, list(lineup), seat, market.round, list(history))
        scored = decisions.score(situation, distinct, continuation="both", reward="trading", horizon=horizon,
                                 futures=futures, redraw_round=honest, include_real=not honest)
        best = max(range(len(distinct)), key=lambda i: (scored[i]["reward"], distinct[i] == texts["teacher"]))
        chosen = next(name for name, text in texts.items() if text == distinct[best])
        picks[chosen] = picks.get(chosen, 0) + 1
        return options[chosen]
    return choose


def table(rows: list[tuple[str, list[tuple[float, float]]]], base: str) -> None:
    reference = dict(rows)[base]
    print(f"{'candidate':18s} {'profit':>9s} {'from trading':>13s} {'trading, minus teacher (± 95%)':>32s}")
    for name, results in rows:
        gaps = [a[1] - b[1] for a, b in zip(results, reference)]
        spread = (sum((g - mean(gaps)) ** 2 for g in gaps) / max(1, len(gaps) - 1)) ** 0.5
        print(f"{name:18s} {mean(r[0] for r in results):+9.2f} {mean(r[1] for r in results):+13.2f} "
              f"{mean(gaps):+18.2f} ± {1.96 * spread / len(gaps) ** 0.5:5.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tables", nargs="*", default=["tuned", "planner"], choices=["tuned", "planner"])
    parser.add_argument("--panel", choices=("dev", "final"), default="final")
    parser.add_argument("--families", type=int, default=16, help="game seeds; each is played against 3 opponents from 2 seats")
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("--horizon", type=int, default=2)
    parser.add_argument("--futures", type=int, default=4)
    args = parser.parse_args()
    cfg = MarketConfig(rounds=args.rounds)
    games = panel(args.panel, args.families)
    print(f"{args.panel} panel: {len(games)} games of {args.rounds} rounds ({args.families} seeds x {len(OPPONENTS)} opponents x "
          f"{len(CANDIDATE_SEATS)} seats). Profit in dollars a game.")
    if "tuned" in args.tables:
        started = time.time()
        rows = [(name, [play(cfg, *g, fixed(strategy)) for g in games]) for name, strategy in FAMILY.items()]
        rows.append(("nothing", [play(cfg, *g, lambda *_: []) for g in games]))
        print(f"\nRetuned versions of the teacher, each played all game ({time.time() - started:.0f}s)")
        table(sorted(rows, key=lambda row: -mean(r[1] for r in row[1])), "teacher")
    if "planner" in args.tables:
        names = list(FAMILY)
        rows = [("teacher", [play(cfg, *g, fixed(FAMILY["teacher"])) for g in games])]
        for label, honest in (("planner, sees luck", False), ("planner, no luck", True)):
            started, picks = time.time(), {}
            choose = planner(cfg, names, horizon=args.horizon, futures=args.futures, honest=honest, picks=picks)
            rows.append((label, [play(cfg, *g, choose) for g in games]))
            total = sum(picks.values())
            print(f"\n{label}: {time.time() - started:.0f}s; what it sent: " + ", ".join(
                f"{name} {count / total:.0%}" for name, count in sorted(picks.items(), key=lambda item: -item[1])[:8]))
        print(f"\nPicking each turn's answer by replay score ({args.futures} futures, {args.horizon} rounds ahead, "
              "continued by the teacher); both planners know the hidden value")
        table(rows, "teacher")


if __name__ == "__main__":
    main()
