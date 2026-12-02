"""The rules of a small betting game, as a tree that can be walked exhaustively.

Two players each put in an ante and are dealt one private card. They bet in turn; a second betting
round, when there is one, follows a public card. A player may fold (give up the pot), call (match the
bet, or check when there is none) or raise (bet, or raise a bet) while raises remain in the round. At
showdown a private card that pairs the public card wins, then the higher rank; equal hands split.

    Rules()                                    Leduc hold'em: 3 ranks x 2 suits, bets of 2 then 4, two raises a round
    Rules(suits=1, bets=(1,), raises=1)        Kuhn poker: 3 cards, one round, one bet

Nothing here is random: chance is enumerated with its probabilities.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations

FOLD, CALL, RAISE = "fold", "call", "raise"
ACTIONS = (FOLD, CALL, RAISE)
RANK_NAMES = "23456789TJQKA"


@dataclass(frozen=True)
class Rules:
    ranks: int = 3                     # distinct ranks, lowest first (3: J, Q, K)
    suits: int = 2                     # copies of each rank in the deck
    ante: int = 1
    bets: tuple[int, ...] = (2, 4)     # the size of a bet or raise in each betting round; one entry per round
    raises: int = 2                    # bets and raises allowed in a round, by both players together

    def __post_init__(self) -> None:
        if not 2 <= self.ranks <= len(RANK_NAMES) or self.suits < 1 or self.ranks * self.suits < 3:
            raise ValueError("The deck needs at least three cards and at most thirteen ranks")
        if not 1 <= len(self.bets) <= 2 or self.ante < 1 or min(self.bets) < 1 or self.raises < 1:
            raise ValueError("One or two betting rounds, with positive ante, bets and raises")

    def rank_name(self, rank: int) -> str:
        return RANK_NAMES[len(RANK_NAMES) - self.ranks + rank]


# A betting history is a tuple of rounds, each a tuple of actions: ((RAISE, CALL), (CALL,)).
History = tuple[tuple[str, ...], ...]


def to_act(history: History) -> int:
    """Whose turn it is (0 acts first in every round)."""
    return len(history[-1]) % 2


def _round_over(actions: tuple[str, ...]) -> bool:
    return bool(actions) and (actions[-1] == FOLD or (actions[-1] == CALL and len(actions) >= 2) or actions == (CALL, CALL))


def legal(rules: Rules, history: History) -> tuple[str, ...]:
    """The actions open to the player to act. Folding is only offered when there is a bet to face."""
    actions = history[-1]
    facing = bool(actions) and actions[-1] == RAISE
    options = [CALL]
    if facing:
        options.insert(0, FOLD)
    if actions.count(RAISE) < rules.raises:
        options.append(RAISE)
    return tuple(options)


def step(rules: Rules, history: History, action: str) -> History:
    """The history after an action; a finished first round opens the second."""
    if action not in legal(rules, history):
        raise ValueError(f"{action} is not legal after {history}")
    rounds = history[:-1] + (history[-1] + (action,),)
    if _round_over(rounds[-1]) and action != FOLD and len(rounds) < len(rules.bets):
        rounds += ((),)
    return rounds


def finished(rules: Rules, history: History) -> bool:
    last = history[-1]
    return bool(last) and (last[-1] == FOLD or (_round_over(last) and len(history) == len(rules.bets)))


def needs_public_card(rules: Rules, history: History) -> bool:
    """True from the moment the second round opens: its turns are played with the public card showing."""
    return len(history) == 2


def committed(rules: Rules, history: History) -> tuple[int, int]:
    """What each player has put in the pot."""
    paid = [rules.ante, rules.ante]
    for size, actions in zip(rules.bets, history):
        level = [0, 0]                                    # what each has put in during this round
        for index, action in enumerate(actions):
            player = index % 2
            if action == RAISE:
                level[player] = max(level) + size
            elif action == CALL:
                level[player] = max(level)
        paid[0] += level[0]
        paid[1] += level[1]
    return paid[0], paid[1]


def payoff(rules: Rules, history: History, cards: tuple[int, int], public: int | None) -> float:
    """What player 0 wins at the end of a hand (player 1 wins the negative). ``cards`` are ranks."""
    paid = committed(rules, history)
    if history[-1][-1] == FOLD:
        folder = (len(history[-1]) - 1) % 2
        return float(-paid[0] if folder == 0 else paid[1])
    strength = [(card == public, card) for card in cards]
    if strength[0] == strength[1]:
        return 0.0
    return float(paid[1] if strength[0] > strength[1] else -paid[0])


@lru_cache(maxsize=None)
def deals(rules: Rules) -> tuple[tuple[tuple[int, int], int | None, float], ...]:
    """Every way the cards can fall: (private ranks, public rank or None, probability), merged by rank."""
    deck = [rank for rank in range(rules.ranks) for _ in range(rules.suits)]
    drawn = 3 if len(rules.bets) == 2 else 2
    counts: dict[tuple[tuple[int, int], int | None], int] = {}
    total = 0
    for picked in permutations(range(len(deck)), drawn):
        key = ((deck[picked[0]], deck[picked[1]]), deck[picked[2]] if drawn == 3 else None)
        counts[key] = counts.get(key, 0) + 1
        total += 1
    return tuple((cards, public, count / total) for (cards, public), count in sorted(counts.items(), key=str))


@lru_cache(maxsize=None)
def histories(rules: Rules) -> tuple[History, ...]:
    """Every betting history at which a player must act, in the order play reaches them."""
    found: list[History] = []

    def walk(history: History) -> None:
        if finished(rules, history):
            return
        found.append(history)
        for action in legal(rules, history):
            walk(step(rules, history, action))
    walk(((),))
    return tuple(found)


# What a player knows when it acts: (player, own rank, public rank or None, betting history).
Infoset = tuple[int, int, "int | None", History]


@lru_cache(maxsize=None)
def infosets(rules: Rules) -> tuple[Infoset, ...]:
    """Every decision point as the player sees it."""
    publics = sorted({public for _, public, _ in deals(rules)}, key=str)
    out = []
    for history in histories(rules):
        shown = publics if needs_public_card(rules, history) else [None]
        for public in shown:
            for rank in range(rules.ranks):
                if public == rank and rules.suits < 2:
                    continue                                   # the only copy of the rank cannot be in two places
                out.append((to_act(history), rank, public, history))
    return tuple(out)
