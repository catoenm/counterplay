"""A family of one-round betting games whose cards and stakes change at every table.

A table is Kuhn poker with other numbers: a handful of cards with distinct numbers on them, an ante and a
bet size. The best move depends on how many of the listed cards a card beats and on what a bet costs
against what it can win, so it has to be worked out at each table; answers learned at one table are wrong
at the next. To the solver a table is an ordinary small game (``game.Rules``), so a strategy at a table is
still scored and measured exactly.

    Table((12, 31, 47, 68, 90), ante=4, bet=6)     five cards, each player puts in 4, a bet is 6
    draw(rng, cards=5)                             a random table
    training_tables(seed, steps, cards)            one new table per training step
    evaluation(cards, count)                       fixed tables, the same for every run, never trained on
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import random

from . import game, solve
from .game import CALL, FOLD, RAISE, Infoset, Rules
from .text import _said, closing

NAME = "stakes"                              # train.game for this family
LOWEST, HIGHEST = 2, 99                      # the numbers a card can carry
MAX_ANTE, MAX_BET_PER_ANTE = 10, 3
RATIOS = (Fraction(1, 2), Fraction(1), Fraction(2), Fraction(3), Fraction(1, 4), Fraction(3, 2))   # evaluation tables: bet / ante
# The same game told as another story, with none of the words of a card game, to measure whether what was
# learned at the tables is tied to their wording. YIELD is FOLD, MATCH is CALL (or a check), PUSH is RAISE.
STORY_WORDS = {FOLD: "YIELD", CALL: "MATCH", RAISE: "PUSH"}
STORY_LETTERS = {"Y": FOLD, "M": CALL, "P": RAISE}


@dataclass(frozen=True)
class Table:
    labels: tuple[int, ...]                  # the numbers on the cards, lowest first
    ante: int
    bet: int

    def __post_init__(self) -> None:
        if list(self.labels) != sorted(set(self.labels)) or not 3 <= len(self.labels) <= 13:
            raise ValueError("A table needs 3 to 13 cards with different numbers, lowest first")
        if self.ante < 1 or self.bet < 1:
            raise ValueError("The ante and the bet must be at least 1 chip")

    @property
    def rules(self) -> Rules:
        return Rules(ranks=len(self.labels), suits=1, ante=self.ante, bets=(self.bet,), raises=1)

    @property
    def unit(self) -> float:
        """Half the most a player can lose here (1 chip in Kuhn poker). Training scores are divided by it, so
        that a table with big stakes does not count for more than one with small stakes."""
        return (self.ante + self.bet) / 2

    @property
    def name(self) -> str:
        return f"cards {' '.join(map(str, self.labels))}; ante {self.ante}; bet {self.bet}"


def draw(rng: random.Random, cards: int = 5) -> Table:
    ante = rng.randint(1, MAX_ANTE)
    return Table(tuple(sorted(rng.sample(range(LOWEST, HIGHEST + 1), cards))), ante, rng.randint(1, MAX_BET_PER_ANTE * ante))


def evaluation(cards: int, count: int) -> list[Table]:
    """``count`` fixed tables with ``cards`` cards. They depend on nothing else, so every run is measured at
    the same tables. Their bets run from a quarter of the ante to three times it, in the order of ``RATIOS``."""
    rng, tables = random.Random(f"stakes-evaluation-{cards}"), []
    for index in range(count):
        ratio = RATIOS[index % len(RATIOS)]
        ante = ratio.denominator * rng.randint(1, MAX_ANTE // ratio.denominator)
        tables.append(Table(tuple(sorted(rng.sample(range(LOWEST, HIGHEST + 1), cards))), ante, int(ante * ratio)))
    return tables


def training_tables(seed: int, steps: int, cards: int, avoid: list[Table] | None = None) -> list[Table]:
    """One table per training step, the same for the same seed, none of them among ``avoid``."""
    rng, taken, tables = random.Random(f"stakes-training-{seed}-{cards}"), set(avoid or []), []
    while len(tables) < steps:
        table = draw(rng, cards)
        if table not in taken:
            tables.append(table)
    return tables


def describe(table: Table) -> str:
    numbers = ", ".join(map(str, table.labels[:-1])) + f" and {table.labels[-1]}"
    chips = lambda n: f"{n} chip{'s' if n != 1 else ''}"   # noqa: E731
    return (f"You are playing a two-player betting game for chips. The deck has {len(table.labels)} cards, numbered {numbers}, "
            f"one of each. Each player puts {chips(table.ante)} in the pot and gets one private card. There is one betting round. "
            f"A bet is {chips(table.bet)}, and only one bet can be made in the round. At the end the higher card wins the pot. "
            "On your turn: FOLD gives up the pot (only when there is a bet to you), CALL matches the bet to you or checks when "
            "there is none, RAISE bets.")


def describe_story(table: Table) -> str:
    """The rules of ``describe`` as a contest between two traders: the same numbers, the same moves, other words."""
    numbers = ", ".join(map(str, table.labels[:-1])) + f" and {table.labels[-1]}"
    coins = lambda n: f"{n} coin{'s' if n != 1 else ''}"   # noqa: E731
    return (f"Two traders are competing for a salvage lot. There are {len(table.labels)} sealed tokens, numbered {numbers}, "
            f"one of each. Each trader pays {coins(table.ante)} into the prize fund and is handed one token that only they can see. "
            f"There is one round of moves. A push adds {coins(table.bet)} to the prize fund, and only one push can be made in the round. "
            "At the end the higher token takes the prize fund. "
            "On your turn: YIELD gives up the prize fund (only when there is a push to you), MATCH matches the push to you or "
            "waits when there is none, PUSH makes the push.")


def _told(actions: tuple[str, ...], you: int) -> str:
    """``text._said`` in the words of the story."""
    if not actions:
        return "no one has moved"
    words, facing = [], False
    for index, action in enumerate(actions):
        who = "you" if index % 2 == you else "the other trader"
        words.append(f"{who} {({FOLD: 'yielded', RAISE: 'pushed', CALL: 'matched' if facing else 'waited'})[action]}")
        facing = action == RAISE
    return ", then ".join(words)


def render(table: Table, infoset: Infoset, style: str = "brief", story: bool = False) -> str:
    """The prompt for one decision point at a table: the rules with this table's numbers, what the player
    knows, and the answer wanted (see ``text.closing`` for the styles). With ``story`` the same decision
    point is told as the traders' contest of ``describe_story``, answered in ``STORY_WORDS``."""
    player, rank, _, history = infoset
    rules = table.rules
    paid = game.committed(rules, history)
    to_call = max(paid) - paid[player]
    if story:
        return "\n".join([
            describe_story(table), "",
            f"Your token: {table.labels[rank]}. You move {'first' if player == 0 else 'second'}.",
            f"So far: {_told(history[0], player)}.",
            f"The prize fund holds {sum(paid)} coins, {paid[player]} of them yours. "
            + (f"It costs you {to_call} to match." if to_call else "There is no push to you."),
            closing(game.legal(rules, history), style, STORY_WORDS)])
    return "\n".join([
        describe(table), "",
        f"Your card: {table.labels[rank]}. You act {'first' if player == 0 else 'second'}.",
        f"So far: {_said(history[0], player)}.",
        f"The pot holds {sum(paid)} chips, {paid[player]} of them yours. "
        + (f"It costs you {to_call} to call." if to_call else "There is no bet to you."),
        closing(game.legal(rules, history), style)])


def point_name(table: Table, point: Infoset) -> str:
    """A decision point for saved tables: "first, card 47 (3 of 5), after cr"."""
    player, rank, _, history = point
    said = "".join(action[0] for action in history[0]) or "-"
    return f"{'first' if player == 0 else 'second'}, card {table.labels[rank]} ({rank + 1} of {len(table.labels)}), after {said}"


def strategy_from_answers(rules: Rules, actions: list[str | None], infosets: list[Infoset]) -> solve.Strategy:
    """A strategy for the whole table from the actions that answers named, one entry of ``actions`` per answer
    (None when the answer named no action). As in ``reason.read_strategy``, half an answer is added to every
    legal action, so that a decision point with no usable answer is played at random and no action is impossible."""
    counts = {point: {action: 0.5 for action in game.legal(rules, point[3])} for point in game.infosets(rules)}
    for action, infoset in zip(actions, infosets):
        if action in counts[infoset]:
            counts[infoset][action] += 1
    return {point: {action: count / sum(seen.values()) for action, count in seen.items()} for point, seen in counts.items()}


def by_rank(rules: Rules, strategy: solve.Strategy) -> dict[str, list[float]]:
    """How the strategy treats each card, lowest first: how often it bets when there is no bet to it, and how
    often it folds to a bet, each averaged over the two seats. A strategy that ignores its card is flat."""
    bets = [[] for _ in range(rules.ranks)]
    folds = [[] for _ in range(rules.ranks)]
    for (player, rank, _, history), probabilities in strategy.items():
        (folds if game.FOLD in probabilities else bets)[rank].append(probabilities.get(game.FOLD, probabilities.get(game.RAISE, 0.0)))
    return {"bets": [sum(x) / len(x) for x in bets], "folds_to_a_bet": [sum(x) / len(x) for x in folds]}


def reference(tables: list[Table], iterations: int) -> tuple[dict[Table, solve.Strategy], dict[str, float]]:
    """The solver's strategy at each table, and the figures a model's play is compared with, in antes a hand
    and averaged over the tables: how exploitable random play is, and how exploitable the solver's play."""
    solved = {table: solve.solve(table.rules, iterations) for table in tables}
    return solved, {
        "tables": len(tables), "decision_points": sum(len(game.infosets(t.rules)) for t in tables) / len(tables),
        "random_exploitability": sum(solve.exploitability(t.rules, solve.uniform(t.rules)) / t.ante for t in tables) / len(tables),
        "solver_exploitability": sum(solve.exploitability(t.rules, solved[t]) / t.ante for t in tables) / len(tables)}
