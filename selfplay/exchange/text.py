"""The exchange game as text: a prompt for one turn, and orders written one per line.

A model plays the game by reading ``render(observation)`` and writing lines such as

    CANCEL ALL
    BUY 300 @ 2497 IOC
    SELL 150 @ 2503 POST
    BUY 200 @ 2495

``parse`` turns that text into the game's instructions and ``to_text`` does the
reverse, so a scripted strategy's instructions can be shown to a model as the
text it should have written. Prices are whole cents (ticks) throughout: 2497 is
$24.97.

Anything that is not a valid line becomes an instruction the game refuses, so a
malformed answer costs the turn's intent but never stops a game.
"""
from __future__ import annotations

import re
from typing import Any

HOLD = "HOLD"
_SUFFIX = {"gtc": "", "ioc": " IOC", "fok": " FOK", "post_only": " POST"}
_TIF = {"": "gtc", "IOC": "ioc", "FOK": "fok", "POST": "post_only"}
_ORDER = re.compile(r"^(BUY|SELL)\s+(\d{1,9})\s*@\s*(\d{1,9})(?:\s+(IOC|FOK|POST))?$")
_CANCEL = re.compile(r"^CANCEL\s+(\d{1,12})$")
_ORDINAL = {1: "1st", 2: "2nd", 3: "3rd"}
# A prompt must stay a bounded size whatever a trader does: a seat that piles up dozens of resting orders, or
# writes a page of lines, is shown the first of them and a count of the rest.
SHOWN_ORDERS, SHOWN_FILLS, SHOWN_RESULTS, SHOWN_TEXT = 12, 8, 16, 40

FORMAT = """Write your orders, one per line, and nothing else. Each line is one of:
BUY <shares> @ <price>         rests in the book if it cannot trade at once
BUY <shares> @ <price> IOC     trades what it can at once and drops the rest
BUY <shares> @ <price> POST    rests only; refused if any of it would trade at once
SELL in the same three forms
CANCEL <id>                    removes one of your resting orders
CANCEL ALL                     removes all of them
HOLD                           does nothing
Lines are carried out in order."""


def to_text(instructions: list[dict[str, Any]]) -> str:
    """The lines a model would write for these instructions. No instructions is ``HOLD``."""
    lines = []
    for instruction in instructions:
        kind = instruction["type"]
        if kind == "cancel_all":
            lines.append("CANCEL ALL")
        elif kind == "cancel":
            lines.append(f"CANCEL {instruction['id']}")
        elif kind == "limit":
            lines.append(f"{instruction['side'].upper()} {instruction['quantity']} @ {instruction['price']}"
                         f"{_SUFFIX[instruction.get('tif', 'gtc')]}")
        else:
            raise ValueError(f"Cannot write instruction {instruction!r} as text")
    return "\n".join(lines) or HOLD


def parse(text: str) -> list[dict[str, Any]]:
    """Instructions for the lines of ``text``. Unreadable lines become instructions the game will refuse."""
    instructions: list[dict[str, Any]] = []
    for raw in text.strip().splitlines():
        line = " ".join(raw.strip().upper().split())
        if not line or line == HOLD:
            continue
        if line == "CANCEL ALL":
            instructions.append({"type": "cancel_all"})
            continue
        match = _CANCEL.match(line)
        if match:
            instructions.append({"type": "cancel", "id": int(match.group(1))})
            continue
        match = _ORDER.match(line)
        if match:
            side, quantity, price, suffix = match.groups()
            instructions.append({"type": "limit", "side": side.lower(), "price": int(price),
                                 "quantity": int(quantity), "tif": _TIF[suffix or ""]})
            continue
        instructions.append({"type": "unreadable", "text": raw.strip()[:SHOWN_TEXT]})
    return instructions


def _shown(items: list[str], limit: int, rest) -> str:
    """The first ``limit`` items, then a note counting the others."""
    return "; ".join(items[:limit] + ([rest(len(items) - limit)] if len(items) > limit else []))


def _levels(levels: list[dict[str, int]]) -> str:
    return ", ".join(f"{level['price']} x {level['quantity']}" for level in levels) or "none"


def _dollars(mils: int) -> str:
    return f"${mils / 10_000:,.2f}"


def _result(instruction: dict[str, Any], result: dict[str, Any]) -> str:
    """One past instruction and what the exchange did with it."""
    try:
        wrote = to_text([instruction])
    except (ValueError, KeyError, TypeError, AttributeError):
        wrote = str(instruction.get("text", "?")) if isinstance(instruction, dict) else "?"
    status = result.get("status")
    if status == "rejected":
        return f"{wrote} -> refused ({result.get('reason')})"
    if status == "cancelled":
        return f"{wrote} -> cancelled {result.get('quantity', 0)}"
    parts = []
    if result.get("filled"):
        parts.append(f"traded {result['filled']} at {result['paid'] / result['filled']:.2f}")
    if result.get("resting"):
        parts.append(f"{result['resting']} resting as order {result['id']}")
    if result.get("cancelled"):
        parts.append(f"{result['cancelled']} dropped")
    return f"{wrote} -> {', '.join(parts) or 'nothing'}"


def render(observation: dict[str, Any], last_instructions: list[dict[str, Any]] | None = None) -> str:
    """The prompt for one turn. It is a function of the agent's observation only.

    ``last_instructions`` are the instructions the agent sent on its previous
    turn; with them, the results in the observation can be shown next to what
    was asked for.
    """
    obs, rules, account = observation, observation["rules"], observation["account"]
    total = obs["round"] + obs["rounds_remaining"]
    place = obs["turn"]["place"]
    noise = rules["signal_noise_ticks"]
    lines = [
        f"You are one of {obs['turn']['of']} competing traders in one stock on an exchange that also has automated "
        "traders. Maximize your own profit.",
        "Prices are in cents. When the session ends your position is settled at the stock's hidden value, so buying "
        "below the value or selling above it earns the difference, and you may hold a negative position.",
        f"Each round you get a private signal: the value plus or minus up to {noise} cents.",
        f"An order that trades at once pays a fee of {rules['taker_fee_mils'] / 100:.2f} cents a share. An order of "
        f"yours that was resting when it traded earns {rules['maker_rebate_mils'] / 100:.2f} cents a share. Orders "
        "trade best price first, then earliest, at the resting order's price.",
        f"Your position, counting your open orders, must stay within {rules['position_limit']} shares long or short.",
        "",
        f"Round {obs['round'] + 1} of {total}. You act {_ORDINAL.get(place, f'{place}th')} of {obs['turn']['of']} this "
        "round, and you see the book as it is now.",
        "Your signals, oldest first: " + " ".join(str(s) for s in obs["signal_history"]),
        f"Position: {account['position']} shares. Open buy orders: {account['open_buy']} shares. "
        f"Open sell orders: {account['open_sell']} shares. Fees paid {_dollars(account['fees_mils'])}, "
        f"rebates earned {_dollars(account['rebates_mils'])}.",
        "",
        f"Asks (price x shares, best first): {_levels(obs['book']['asks'])}",
        f"Bids (price x shares, best first): {_levels(obs['book']['bids'])}",
        "Your resting orders: " + (_shown(
            [f"id {o['id']} {o['side']} {o['quantity']} @ {o['price']} ({o['ahead']} ahead)" for o in obs["orders"]],
            SHOWN_ORDERS, lambda more: f"and {more} more, {sum(o['quantity'] for o in obs['orders'][SHOWN_ORDERS:])} shares") or "none"),
        "Trades of your resting orders since your last turn: " + (_shown(
            [f"{'bought' if f['side'] == 'buy' else 'sold'} {f['quantity']} @ {f['price']}" for f in obs["fills"]][::-1],
            SHOWN_FILLS, lambda more: f"and {more} earlier") or "none"),
    ]
    results = obs["last_results"]
    if results:
        asked = last_instructions if last_instructions is not None and len(last_instructions) == len(results) else None
        lines.append("Your last turn: " + _shown(
            [_result(asked[i], r) if asked else _result({"text": f"line {i + 1}"}, r) for i, r in enumerate(results)],
            SHOWN_RESULTS, lambda more: f"and {more} more lines, "
            f"{sum(r.get('status') == 'rejected' for r in results[SHOWN_RESULTS:])} of them refused"))
    else:
        lines.append("Your last turn: nothing sent")
    lines.append("Latest trades (shares @ price, with the side that traded at once): " + (", ".join(
        f"{t['quantity']} @ {t['price']} {t['taker_side']}" for t in obs["tape"]) or "none"))
    lines.append("Closing bid/ask of earlier rounds: " + (", ".join(
        f"{h['bid'] if h['bid'] is not None else '-'}/{h['ask'] if h['ask'] is not None else '-'}" for h in obs["history"]) or "none"))
    lines += ["", FORMAT, f"Write at most {rules['max_instructions']} lines."]
    return "\n".join(lines)
