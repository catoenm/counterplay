"""Is the exchange game worth playing? Scripted strategies only. CPU only, nothing rented.

    .venv/bin/python scripts/exchange_interest.py                 # every table (about a minute)
    .venv/bin/python scripts/exchange_interest.py alone crowding  # chosen tables
    .venv/bin/python scripts/exchange_interest.py --games 400 --set jump_probability=0.1

A game is interesting to learn in if (1) there is money to be made, (2) more than one
style of trading makes it, (3) what pays depends on what the other agents do, (4) profit
shrinks when others chase the same thing, and (5) skill shows through the luck. The
tables below measure those with the scripted strategies in selfplay/exchange/traders.py.

Profit is in dollars per game for one seat. Seats rotate between games, and every table
uses the same game seeds, so rows can be compared game by game. A profit is split into
edge when making (price advantage on fills of resting orders, against the value at that
moment), edge when taking, fees (rebates received minus fees paid) and drift (what the
value did afterwards to shares held: luck, on average zero).
"""
from __future__ import annotations

import argparse
from dataclasses import fields, replace
from pathlib import Path
from statistics import mean, pstdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from selfplay.exchange.market import DOLLAR, Market, MarketConfig  # noqa: E402
from selfplay.exchange.traders import STRATEGIES, both, play  # noqa: E402

PARTS = ("maker_edge", "taker_edge", "fees", "drift")
STYLES = ("taker", "sniper", "maker", "tight", "both")


def run(lineup: list[str], games: int, cfg: MarketConfig) -> list[dict]:
    """Play ``games`` games. Returns, for each entry of the lineup, its results over the games."""
    seats = len(lineup)
    out = [{"name": name, "profit": [], "volume": [], "maker_share": [], **{p: [] for p in PARTS}} for name in lineup]
    for seed in range(games):
        market = Market(seed, cfg)
        who = [(seat + seed) % seats for seat in range(seats)]          # lineup entry sitting in each seat
        play(market, [STRATEGIES[lineup[entry]] for entry in who])
        market.book.check()
        for seat, entry in enumerate(who):
            account = market.book.accounts[seat]
            row = out[entry]
            row["profit"].append(market.profit(seat) / DOLLAR)
            traded = account.maker_volume + account.taker_volume
            row["volume"].append(traded)
            row["maker_share"].append(account.maker_volume / traded if traded else 0.0)
            for part, mils in market.breakdown(seat).items():
                row[part].append(mils / DOLLAR)
    return out


def line(row: dict, label: str | None = None) -> str:
    profit = row["profit"]
    error = pstdev(profit) / len(profit) ** 0.5
    return (f"  {label or row['name']:22s} ${mean(profit):8.2f} ±{1.96 * error:6.2f}   sd {pstdev(profit):7.2f}   "
            + "  ".join(f"{part.replace('_edge', '')} {mean(row[part]):+8.2f}" for part in PARTS)
            + f"   shares {mean(row['volume']):6.0f}  resting {mean(row['maker_share']):4.0%}")


def alone(games: int, cfg: MarketConfig) -> None:
    print("\nAlone: one seat plays the style, the other three do nothing (profit per game, ± is a 95% interval)")
    for style in STYLES:
        print(line(run([style, "idle", "idle", "idle"], games, cfg)[0]))


def crowding(games: int, cfg: MarketConfig) -> None:
    print("\nCrowding: profit per seat as more seats play the same style")
    for style in STYLES:
        cells = []
        for copies in range(1, 5):
            rows = run([style] * copies + ["idle"] * (4 - copies), games, cfg)[:copies]
            each = mean(mean(r["profit"]) for r in rows)
            cells.append(f"{copies}: ${each:7.2f} (all ${each * copies:8.2f})")
        print(f"  {style:8s} " + "   ".join(cells))


def matrix(games: int, cfg: MarketConfig) -> None:
    print("\nWho you play against: profit of one seat (row) when the other three seats all play the column style")
    print("  " + " " * 10 + "".join(f"{name:>12s}" for name in ("idle", *STYLES)))
    for mine in STYLES:
        cells = [mean(run([mine, theirs, theirs, theirs], games, cfg)[0]["profit"]) for theirs in ("idle", *STYLES)]
        print(f"  {mine:10s}" + "".join(f"{value:12.2f}" for value in cells))
    print("  and the three opponents' profit per seat, same layout")
    for mine in STYLES:
        cells = []
        for theirs in ("idle", *STYLES):
            rows = run([mine, theirs, theirs, theirs], games, cfg)[1:]
            cells.append(mean(mean(r["profit"]) for r in rows))
        print(f"  {mine:10s}" + "".join(f"{value:12.2f}" for value in cells))


def fees(games: int, cfg: MarketConfig) -> None:
    print("\nFees: one taker, one maker, one that does both and one sniper in the same games (profit per game)")
    for taker_fee, rebate in ((0, 0), (30, 0), (30, 20), (30, 30), (100, 60), (300, 200)):
        rows = run(["taker", "maker", "both", "sniper"], games, replace(cfg, taker_fee=taker_fee, maker_rebate=rebate))
        print(f"  taker pays {taker_fee:3d} mils, resting orders get {rebate:3d}:  "
              + "   ".join(f"{r['name']} ${mean(r['profit']):7.2f} (fees {mean(r['fees']):+7.2f}, resting {mean(r['maker_share']):3.0%})"
                           for r in rows))


def luck(games: int, cfg: MarketConfig) -> None:
    print("\nLuck and skill: how much of the game-to-game spread in profit is luck (drift) and how much is trading")
    for style in STYLES:
        row = run([style, "taker", "maker", "both"], games, cfg)[0]
        skill = [a + b + c for a, b, c in zip(row["maker_edge"], row["taker_edge"], row["fees"])]
        print(f"  {style:8s} profit ${mean(row['profit']):8.2f}, sd {pstdev(row['profit']):7.2f};  "
              f"trading part ${mean(skill):8.2f}, sd {pstdev(skill):7.2f};  drift ${mean(row['drift']):7.2f}, sd {pstdev(row['drift']):7.2f};  "
              f"games needed to tell this style from doing nothing: about {max(1, round((1.96 * pstdev(row['profit']) / max(1e-9, abs(mean(row['profit'])))) ** 2))}")


def market_stats(games: int, cfg: MarketConfig) -> None:
    print("\nThe market itself, with four idle agents (per game)")
    spread, volume, moves, news, makers, informed = [], [], [], [], [], []
    for seed in range(games):
        market = Market(seed, cfg)
        play(market, [STRATEGIES["idle"]] * cfg.agents)
        quotes = [h for h in market.history if h["bid"] is not None and h["ask"] is not None]
        spread.append(mean(h["ask"] - h["bid"] for h in quotes))
        volume.append(market.metrics()["volume"])
        moves.append(abs(market.settlement - market.values[0]))
        news.append(sum(1 for jump in market.news if jump))
        makers.append(sum(market.profit(m) for m in market.maker_ids) / DOLLAR)
        informed.append(sum(market.profit(i) for i in market.informed_ids) / DOLLAR)
    print(f"  closing spread {mean(spread):.1f} ticks; shares traded {mean(volume):.0f}; value moves {mean(moves):.1f} ticks start to end; "
          f"news events {mean(news):.1f}")
    print(f"  scripted market makers together ${mean(makers):.2f}; scripted informed trader ${mean(informed):.2f}")


def tuning(games: int, cfg: MarketConfig) -> None:
    print("\nChoices inside a style: one seat plays a changed 'both' against three default copies (± is a 95% interval)")
    variants = {"default": both(), "takes at half a tick": both(margin=0.5), "takes at 2 ticks": both(margin=2.0),
                "quotes at 1 tick": both(half_spread=1.0), "quotes at 1.5 ticks": both(half_spread=1.5),
                "quotes at 3 ticks": both(half_spread=3.0), "600 shares a level": both(size=600),
                "1,200 shares a level": both(size=1200), "1 level": both(levels=1), "4 levels": both(levels=4),
                "leans hard against inventory": both(skew=300), "leans little against inventory": both(skew=2500)}
    results = {}
    for name, strategy in variants.items():
        profits = []
        for seed in range(games):
            market = Market(seed, cfg)
            seat = seed % cfg.agents
            strategies = [STRATEGIES["both"]] * cfg.agents
            strategies[seat] = strategy
            play(market, strategies)
            profits.append(market.profit(seat) / DOLLAR)
        results[name] = profits
    base = results["default"]
    for name, profits in sorted(results.items(), key=lambda item: -mean(item[1])):
        gap = [a - b for a, b in zip(profits, base)]
        print(f"  {name:32s} ${mean(profits):8.2f}   against the default {mean(gap):+8.2f} ±{1.96 * pstdev(gap) / len(gap) ** 0.5:6.2f}")


TABLES = {"market": market_stats, "alone": alone, "crowding": crowding, "matrix": matrix, "fees": fees, "luck": luck,
          "tuning": tuning}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tables", nargs="*", choices=[*TABLES, []], help="which tables (default: all)")
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="change a MarketConfig setting")
    args = parser.parse_args()
    kinds = {f.name: f.type for f in fields(MarketConfig)}
    changes = {}
    for item in args.set:
        name, _, text = item.partition("=")
        if name not in kinds:
            parser.error(f"Unknown setting {name}")
        current = getattr(MarketConfig(), name)
        changes[name] = (tuple(int(x) for x in text.split(",")) if isinstance(current, tuple)
                         else type(current)(float(text)) if isinstance(current, int) else type(current)(text))
    cfg = replace(MarketConfig(), **changes)
    print(f"{args.games} games each; settings changed: {changes or 'none'}")
    for name in args.tables or TABLES:
        TABLES[name](args.games, cfg)


if __name__ == "__main__":
    main()
