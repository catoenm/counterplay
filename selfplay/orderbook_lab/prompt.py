"""Turn one seat's observation and legal actions into a short text prompt.

The prompt is a function of the policy-visible observation only. ``compact``
shows the book, the seat's own state and recent trades. ``full`` also shows the
per-trader public tables (open orders, identified trades, activity, memory), so
switching between the two is the history-withheld comparison.
"""
from __future__ import annotations

from typing import Any

LABELS = "ABCDEFGHIJKLMN"   # at most hold + cancel + 12 limit orders


def describe_action(action: dict[str, Any]) -> str:
    if action["type"] == "hold":
        return "hold (do nothing)"
    if action["type"] == "cancel":
        return "cancel all your resting orders"
    return f"{action['side']} {action['quantity']} @ {action['price']}"


def _levels(levels: list[dict[str, int]]) -> str:
    return ", ".join(f"{row['price']}x{row['quantity']}" for row in levels) or "empty"


def _table(title: str, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> str:
    if not rows:
        return f"{title}: none"
    body = "\n".join(" ".join(str(row[c]) for c in columns) for row in rows)
    return f"{title} ({' '.join(columns)}):\n{body}"


def render(observation: dict[str, Any], actions: list[dict[str, Any]], detail: str = "compact") -> str:
    if not 1 <= len(actions) <= len(LABELS):
        raise ValueError("Between 1 and 14 legal actions are required")
    obs, rules, account = observation, observation["rules"], observation["account"]
    low, high = rules["value_prior"]
    total = obs["round"] + obs["rounds_remaining"]
    lines = [
        f"You are trader {obs['self_pseudonym']}, one of four competing traders in a limit-order market "
        "that also has scripted background traders. Maximize your own profit.",
        f"{rules['settlement']} The hidden value is an integer from {low} to {high}. {rules['signal']}",
        "Profit is final cash plus final inventory times the hidden value, minus what you started with: "
        "buying below the value or selling above it earns the difference, and holding earns nothing.",
        f"{rules['execution']} Fee per unit: {rules['fee_per_unit_per_side']}.",
        "",
        f"This is round {obs['round']} (rounds run 0 to {total - 1}); {obs['rounds_remaining']} decisions remain, "
        f"including this one. Your private signal: {obs['private_signal']}.",
        f"Cash {account['cash']} ({account['reserved_cash']} reserved). "
        f"Inventory {account['inventory']} ({account['reserved_inventory']} reserved).",
        f"Bids (price x quantity): {_levels(obs['book']['bids'])}",
        f"Asks (price x quantity): {_levels(obs['book']['asks'])}",
        "Your resting orders: " + (", ".join(f"{o['side']} {o['quantity']} @ {o['price']}"
                                             for o in obs["own_orders"]) or "none"),
    ]
    if detail == "full":
        lines += [
            rules["background"],
            _table("Open orders", ("trader", "side", "quantity", "price"), obs["public_orders"]),
            _table("Trades in the last four rounds", ("round", "buyer", "seller", "quantity", "price"),
                   obs["public_trades"]),
            _table("Activity in the last four rounds",
                   ("trader", "buy_submitted", "sell_submitted", "canceled", "bought", "sold"),
                   obs["public_activity"]),
            _table("Whole-game totals",
                   ("trader", "buy_submitted", "sell_submitted", "canceled", "bought", "sold",
                    "submission_rounds", "last_submission_round", "last_trade_round",
                    "buy_notional", "sell_notional"), obs["public_memory"]),
        ]
    else:
        lines.append("Recent trades (round: quantity @ price): " + (", ".join(
            f"r{t['round']}: {t['quantity']} @ {t['price']}" for t in obs["recent_trades"]) or "none"))
    lines += ["", "Actions:"]
    lines += [f"{LABELS[i]}: {describe_action(action)}" for i, action in enumerate(actions)]
    lines.append("Reply with the letter of one action and nothing else.")
    return "\n".join(lines)
