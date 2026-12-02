"""The rules of any game put together from the parts in ``spec.py``, as a tree that can be walked exhaustively.

Everything is dealt before the first move and every move is public, so a game is its deals (with their
probabilities) and one tree of moves that all deals share. A history is a tuple with one tuple of actions per
phase in which players act, as in ``selfplay/poker/game.py``; a betting round's actions are ``fold``, ``call``
and ``raise``, a ladder's are ``claim0``, ``claim1``, ... (a place in the phase's levels) and ``challenge``.
Player 0 acts first in every phase. Nothing here is random.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import permutations, product

from .spec import CALL, CHALLENGE, FOLD, RAISE, Bet, Claims, Game, Reveal

History = tuple[tuple[str, ...], ...]
Deal = tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]   # each player's holding, then the public cards: places in source.values
Infoset = tuple[int, tuple[int, ...], tuple[int, ...], History]   # what a player knows: seat, own holding, public cards showing, history
START: History = ((),)


def claim(index: int) -> str:
    return f"claim{index}"


def claim_index(action: str) -> int:
    return int(action[5:])


@lru_cache(maxsize=None)
def acting(game: Game) -> tuple[Bet | Claims, ...]:
    """The phases in which players act, in order."""
    return tuple(phase for phase in game.phases if not isinstance(phase, Reveal))


@lru_cache(maxsize=None)
def _showing(game: Game) -> tuple[int, ...]:
    """How many public cards are face up during each acting phase."""
    out, seen = [], 0
    for phase in game.phases:
        if isinstance(phase, Reveal):
            seen += 1
        else:
            out.append(seen)
    return tuple(out)


def showing(game: Game, history: History) -> int:
    return _showing(game)[len(history) - 1]


def phase_at(game: Game, history: History) -> Bet | Claims:
    return acting(game)[len(history) - 1]


def to_act(history: History) -> int:
    return len(history[-1]) % 2


def _over(phase: Bet | Claims, actions: tuple[str, ...]) -> bool:
    if not actions:
        return False
    if isinstance(phase, Claims):
        return actions[-1] in (CHALLENGE, claim(len(phase.levels) - 1))   # the highest claim is challenged at once
    return actions[-1] == FOLD or (actions[-1] == CALL and len(actions) >= 2)


@lru_cache(maxsize=None)
def legal(game: Game, history: History) -> tuple[str, ...]:
    """The actions open to the player to act. Every decision point has at least two."""
    phase, actions = phase_at(game, history), history[-1]
    if isinstance(phase, Claims):
        last = max((claim_index(action) for action in actions), default=-1)
        return tuple(claim(index) for index in range(last + 1, len(phase.levels))) + ((CHALLENGE,) if actions else ())
    options = [CALL]
    if actions and actions[-1] == RAISE:
        options.insert(0, FOLD)                            # folding is only offered when there is a bet to face
    if actions.count(RAISE) < phase.raises:
        options.append(RAISE)
    return tuple(options)


@lru_cache(maxsize=None)
def step(game: Game, history: History, action: str) -> History:
    """The history after an action; a betting round that ends without a fold opens the next phase."""
    if action not in legal(game, history):
        raise ValueError(f"{action} is not legal after {history}")
    rounds = history[:-1] + (history[-1] + (action,),)
    if _over(phase_at(game, history), rounds[-1]) and action != FOLD and len(rounds) < len(acting(game)):
        rounds += ((),)
    return rounds


@lru_cache(maxsize=None)
def finished(game: Game, history: History) -> bool:
    last = history[-1]
    return bool(last) and (last[-1] == FOLD or (_over(phase_at(game, history), last) and len(history) == len(acting(game))))


@lru_cache(maxsize=None)
def committed(game: Game, history: History) -> tuple[int, int]:
    """What each player has put in the pot."""
    paid = [game.ante, game.ante]
    for phase, actions in zip(acting(game), history):
        if not isinstance(phase, Bet):
            continue
        level = [0, 0]                                     # what each has put in during this round
        for index, action in enumerate(actions):
            player = index % 2
            if action == RAISE:
                level[player] = max(level) + phase.size
            elif action == CALL:
                level[player] = max(level)
        paid[0] += level[0]
        paid[1] += level[1]
    return paid[0], paid[1]


def numbers(game: Game, cards: tuple[int, ...]) -> list[int]:
    return [game.source.values[card] for card in cards]


def strength(game: Game, holding: tuple[int, ...], public: tuple[int, ...]) -> tuple:
    """A holding's rank at the showdown: the greater wins, equal ones split the pot."""
    rule, target = game.showdown.rule, game.showdown.target
    total = sum(numbers(game, holding))
    if rule == "low":
        return (-total,)
    if rule == "near":
        return (-abs(total - target),)
    if rule == "wild":
        return (target in numbers(game, holding), total)
    if rule == "pair":
        return (holding[0] in public, total)
    return (total,)


def holds(game: Game, phase: Claims, level: tuple[int, ...], deal: Deal, shown: int) -> bool:
    """Whether a claim is true of everything hidden, and of the public cards face up."""
    pool = numbers(game, deal[0] + deal[1] + deal[2][:shown])
    if phase.kind == "total":
        return sum(pool) >= level[0]
    if phase.kind == "high":
        return max(pool) >= level[0]
    return pool.count(level[1]) >= level[0]


def challenged(game: Game, history: History) -> tuple[int, tuple[int, ...], int]:
    """At the end of a ladder: who made the last claim, the claim, and how many claims were made."""
    made = [(index % 2, claim_index(action)) for index, action in enumerate(history[-1]) if action != CHALLENGE]
    return made[-1][0], phase_at(game, history).levels[made[-1][1]], len(made)


def payoff(game: Game, history: History, deal: Deal) -> float:
    """What player 0 wins at the end of a game (player 1 wins the negative)."""
    paid, last = committed(game, history), history[-1]
    if last[-1] == FOLD:
        folder = (len(last) - 1) % 2
        return float(-paid[0] if folder == 0 else paid[1])
    phase = phase_at(game, history)
    if isinstance(phase, Claims):
        claimant, level, made = challenged(game, history)
        winner = claimant if holds(game, phase, level, deal, showing(game, history)) else 1 - claimant
        amount = paid[1 - winner] + phase.stake + phase.step * (made - 1)
        return float(amount if winner == 0 else -amount)
    public = deal[2][:showing(game, history)]
    first, second = strength(game, deal[0], public), strength(game, deal[1], public)
    if first == second:
        return 0.0
    return float(paid[1] if first > second else -paid[0])


@lru_cache(maxsize=None)
def deals(game: Game) -> tuple[tuple[Deal, float], ...]:
    """Every way the cards or dice can fall, with its probability. Holdings are sorted: their order in the hand
    means nothing."""
    source = game.source
    reveals = sum(isinstance(phase, Reveal) for phase in game.phases)
    drawn = 2 * source.hand + reveals
    if source.copies:
        deck = [index for index in range(len(source.values)) for _ in range(source.copies)]
        draws = (tuple(deck[i] for i in picked) for picked in permutations(range(len(deck)), drawn))
    else:
        draws = product(range(len(source.values)), repeat=drawn)
    counts: dict[Deal, int] = {}
    total = 0
    for draw in draws:
        key = (tuple(sorted(draw[:source.hand])), tuple(sorted(draw[source.hand:2 * source.hand])), tuple(draw[2 * source.hand:]))
        counts[key] = counts.get(key, 0) + 1
        total += 1
    return tuple((deal, count / total) for deal, count in sorted(counts.items()))


@lru_cache(maxsize=None)
def histories(game: Game) -> tuple[History, ...]:
    """Every history at which a player must act, in the order play reaches them."""
    found: list[History] = []

    def walk(history: History) -> None:
        if finished(game, history):
            return
        found.append(history)
        for action in legal(game, history):
            walk(step(game, history, action))
    walk(START)
    return tuple(found)


def infoset(game: Game, deal: Deal, history: History) -> Infoset:
    """What the player to act knows."""
    player = to_act(history)
    return (player, deal[player], deal[2][:showing(game, history)], history)


@lru_cache(maxsize=None)
def infosets(game: Game) -> tuple[Infoset, ...]:
    """Every decision point as the player sees it."""
    out: list[Infoset] = []
    for history in histories(game):
        seen = {infoset(game, deal, history) for deal, _ in deals(game)}
        out += sorted(seen, key=lambda point: (point[2], point[1]))
    return tuple(out)


@lru_cache(maxsize=None)
def unit(game: Game) -> float:
    """Half the most a player can lose (1 chip in Kuhn poker). Training scores are divided by it, so that a game
    with big stakes does not count for more than one with small stakes."""
    most = 0.0

    def walk(history: History) -> None:
        nonlocal most
        if finished(game, history):
            most = max(most, max(abs(payoff(game, history, deal)) for deal, _ in deals(game)))
            return
        for action in legal(game, history):
            walk(step(game, history, action))
    walk(START)
    return most / 2
