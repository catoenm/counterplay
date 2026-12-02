"""Pack finished runs into one small JSON file for the demo page. No model, no GPU.

    .venv/bin/python scripts/demo_data.py OUT.json self:runs/poker/transfer-kuhn-mixed-s1 fixed:runs/poker/transfer-kuhn-fixed-mixed-s1 ...

Each argument is ARM:FOLDER, ARM being "self" (self-play) or "fixed" (the fixed opponent). Works for the Kuhn
runs (one board: the game itself) and for the stakes runs (one board per fixed table). Per run and
checkpoint it keeps the measured figures, how each card is played in each of the four situations (the
chance of the bolder action: betting when there is no bet, calling when there is one), and one written
answer per kept decision point.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from selfplay.poker import game, solve, stakes  # noqa: E402
from selfplay.poker.config import GAMES  # noqa: E402

SITUATIONS = [("-", "first", "First to act", "bet"), ("c", "second", "After the other player checks", "bet"),
              ("r", "second", "Facing a bet", "call"), ("cr", "first", "Facing a bet after checking", "call")]


def bold_share(probabilities: dict[str, float]) -> float:
    return probabilities.get("raise", probabilities.get("call", 0.0)) if "fold" not in probabilities else probabilities["call"]


def solver_board(rules: game.Rules, iterations: int = 2000) -> list[list[float]]:
    solved = solve.solve(rules, iterations)
    out = []
    for said, seat, _, _ in SITUATIONS:
        history = (tuple({"c": game.CALL, "r": game.RAISE}[letter] for letter in said.replace("-", "")),)
        out.append([round(bold_share(solved[(0 if seat == "first" else 1, rank, None, history)]), 3) for rank in range(rules.ranks)])
    return out


def kuhn_checkpoint(played: dict) -> list[list[float]]:
    return [[round(bold_share(played["strategy"][f"{seat}, card {rank}, after {said}"]), 3) for rank in range(3)]
            for said, seat, _, _ in SITUATIONS]


def table_checkpoint(table: dict) -> list[list[float]]:
    by_point = {}
    for name, probabilities in table["strategy"].items():
        seat, rank, said = re.match(r"(first|second), card \d+ \((\d+) of \d+\), after (\S+)", name).groups()
        by_point[(said, seat, int(rank) - 1)] = bold_share(probabilities)
    return [[round(by_point[(said, seat, rank)], 3) for rank in range(table["cards"])] for said, seat, _, _ in SITUATIONS]


def situation_of(prompt: str) -> tuple[int, str] | None:
    """Which situation and card a kept game prompt is about."""
    card = re.search(r"Your card: (\w+)\.", prompt)
    first = "You act first" in prompt
    so_far = re.search(r"So far: (.+)\.", prompt)
    if not card or not so_far:
        return None
    said = {"no one has acted": "-", "the other player checked": "c", "the other player bet": "r",
            "you checked, then the other player bet": "cr"}.get(so_far[1])
    index = next((i for i, (key, seat, _, _) in enumerate(SITUATIONS) if key == said and (seat == "first") == first), None)
    return None if index is None else (index, card[1])


def pack(arm: str, folder: Path) -> dict:
    setup = json.loads((folder / "config.json").read_text())
    rows = [json.loads(line) for line in (folder / "curve.jsonl").read_text().splitlines() if line]
    kept = [json.loads(line) for line in (folder / "samples.jsonl").read_text().splitlines() if line] if (folder / "samples.jsonl").exists() else []
    varying = "tables" in rows[0]["game"]
    if varying:
        boards = [{"name": t["table"], "cards": [str(x) for x in re.findall(r"\d+", t["table"].split(";")[0])], "ante": t["ante"], "bet": t["bet"]}
                  for t in rows[0]["game"]["tables"]]
    else:
        rules = GAMES[setup["config"]["train"]["game"]]
        boards = [{"name": "Kuhn poker", "cards": [rules.rank_name(rank) for rank in range(rules.ranks)], "ante": rules.ante, "bet": rules.bets[0]}]
    checkpoints = []
    for row in rows:
        played, asked = row["game"], row.get("battery")
        replies = {}
        for sample in kept:
            if sample["step"] != row["step"] or sample["what"] != "game":
                continue
            where = situation_of(sample["prompt"])
            board = next((i for i, b in enumerate(boards) if b["name"] == sample.get("table", boards[0]["name"])), 0)
            if where and sample.get("finished", True):
                replies[f"{board}|{where[0]}|{where[1]}"] = sample["text"].strip()[-900:]
        checkpoints.append({
            "step": row["step"], "exploit": round(played["exploitability"], 4), "solver": round(played["against_solver"], 4),
            "tokens": round(played["mean_tokens"]),
            "battery": None if not asked else {"all": round(asked["accuracy"], 4), **{k: round(v, 4) for k, v in asked["by_group"].items()}},
            "boards": [table_checkpoint(t) for t in played["tables"]] if varying else [kuhn_checkpoint(played)],
            "board_exploit": [round(t["exploitability"], 4) for t in played["tables"]] if varying else [round(played["exploitability"], 4)],
            "replies": replies})
    return {"arm": arm, "seed": setup["seed"], "folder": folder.name, "rate": setup["config"]["train"]["learning_rate"],
            "boards": boards, "checkpoints": checkpoints}


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    runs = [pack(*argument.split(":", 1)[:1], Path(argument.split(":", 1)[1])) for argument in sys.argv[2:]]
    boards = runs[0]["boards"]
    reference = []
    for board in boards:
        rules = game.Rules(ranks=len(board["cards"]), suits=1, ante=board["ante"], bets=(board["bet"],), raises=1)
        reference.append({"solver": solver_board(rules),
                          "random_exploit": round(solve.exploitability(rules, solve.uniform(rules)) / board["ante"], 4)})
    data = {"situations": [{"label": label, "bold": bold, "seat": seat} for _, seat, label, bold in SITUATIONS],
            "boards": boards, "reference": reference, "unit": "antes" if len(boards) > 1 else "chips",
            "runs": [{k: v for k, v in run.items() if k != "boards"} for run in runs]}
    Path(sys.argv[1]).write_text(json.dumps(data, separators=(",", ":")))
    print(f"{sys.argv[1]}: {len(runs)} runs, {sum(len(r['checkpoints']) for r in runs)} checkpoints, {Path(sys.argv[1]).stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
