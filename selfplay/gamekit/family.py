"""Random games put together from the kit's parts: one for every training step, and fixed ones to measure at.

Two shapes are drawn. A betting game: a deal, one betting round, and a rule for who wins at the end that
changes from game to game (the higher holding, the lower, the one closest to a number, or a wild card). A claims
game: a deal and a ladder of claims about everything hidden (its total, or its highest number). What is dealt
(cards with numbers or letters, or dice; one or two each), the stakes, the number of raises, the claims allowed
and the words of the rules all vary. The right play depends on all of them, so it has to be worked out at each
game.

What is kept out, so that the named games (``named.py``) are never trained at: Kuhn poker's exact game (three
cards, one of each, higher wins, a bet equal to the ante), the card names of poker, a second betting round, a
public card, and claims that count how many dice show a face (liar's dice).

    draw(rng)                      a random game with at most ``cap`` decision points
    evaluation(count)              fixed games, the same for every run, never trained on
    training(seed, steps, avoid)   one new game per training step
"""
from __future__ import annotations

import random

from . import engine, solve
from .engine import Infoset
from .spec import CALL, CHALLENGE, FOLD, RAISE, Bet, Claims, Game, Showdown, Source

SHAPES = ("bet", "claims")
KINDS = ("bet/high", "claims/total", "bet/low", "claims/high", "bet/near", "bet/wild")   # see ``kind``
SKINS = ("cards", "tiles", "tokens")
LETTERS = "BCDEFGHLMNPRSUVWXYZ"                # never A, J, K, Q or T: poker's card names belong to the named games
CAP = 24                                     # the most decision points a game may have: a training step covers them all


def _fits(source: Source) -> bool:
    """Whether a deck holds enough for both hands."""
    return not source.copies or len(source.values) * source.copies >= 2 * source.hand


def _totals(source: Source, both: bool = True) -> list[int]:
    """Every total that everything hidden can come to (or, without ``both``, one player's holding), lowest first."""
    probe = Game(source, (Claims("total", ((0,),)),), ante=0)
    return sorted({sum(engine.numbers(probe, deal[0] + (deal[1] if both else ()))) for deal, _ in engine.deals(probe)})


def _bet(rng: random.Random) -> Game | None:
    hand = 2 if rng.random() < 0.2 else 1
    rules = ["high", "high", "low", "near", "wild"]
    kinds = rng.randint(3, 6) if hand == 1 else rng.choice((3, 4))
    if rng.random() < 0.3:
        source = Source(tuple(range(1, kinds + 1)), copies=0, hand=hand)
    elif hand == 1 and rng.random() < 0.25:
        source = Source(tuple(range(1, kinds + 1)), names=tuple(sorted(rng.sample(LETTERS, kinds))), copies=rng.choice((1, 1, 2)))
        rules.remove("near")                                  # a letter is not close to a number
    else:
        numbers = range(2, 100) if hand == 1 else range(1, 21)
        source = Source(tuple(sorted(rng.sample(numbers, kinds))), copies=rng.choice((1, 1, 2)), hand=hand)
    if not _fits(source):
        return None
    ante = rng.randint(1, 10)
    rule = rng.choice(rules)
    reach = _totals(source, both=False)                       # what one holding can come to
    target = {"near": rng.randint(reach[0], reach[-1]), "wild": rng.choice(source.values[:-1])}.get(rule, 0)
    return Game(source, (Bet(rng.randint(1, 3 * ante), 2 if rng.random() < 0.3 else 1),), Showdown(rule, target), ante=ante,
                skin=rng.choice(SKINS))


def _claims(rng: random.Random) -> Game | None:
    hand = 2 if rng.random() < 0.15 else 1
    kinds = rng.randint(3, 6) if hand == 1 else rng.choice((3, 4))
    if rng.random() < 0.5:
        source = Source(tuple(range(1, kinds + 1)), copies=0, hand=hand)
    else:
        source = Source(tuple(sorted(rng.sample(range(1, 13), kinds))), copies=rng.choice((1, 1, 2)), hand=hand)
    if not _fits(source):
        return None
    kind, count = rng.choice(("total", "high")), rng.choice((3, 3, 4))
    options = _totals(source)[1:] if kind == "total" else list(source.values[1:])   # the lowest is true whatever is dealt
    if len(options) < count:
        return None
    stake = rng.randint(1, 10)
    return Game(source, (Claims(kind, tuple((n,) for n in sorted(rng.sample(options, count))), stake=stake,
                                step=rng.choice((0, 0, rng.randint(1, stake)))),), ante=0, skin=rng.choice(SKINS))


def kept_out(game: Game) -> bool:
    """True for a game the family must not hold: one of the named games, or one that shares what marks them out."""
    source, last = game.source, game.phases[-1]
    if len(game.phases) != 1 or any(name in ("A", "J", "K", "Q", "T") for name in source.names):
        return True                                           # a second round, a public card, or poker's card names
    if isinstance(last, Claims):
        return last.kind == "count"                           # liar's dice
    return (len(source.values) == 3 and source.copies == 1 and source.hand == 1 and last.raises == 1
            and game.showdown.rule == "high" and last.size == game.ante)   # Kuhn poker with other numbers


def draw(rng: random.Random, shape: str | None = None, cap: int = CAP) -> Game:
    """A random game of the given shape (either, when None) with at most ``cap`` decision points."""
    while True:
        game = (_bet if (shape or rng.choice(SHAPES)) == "bet" else _claims)(rng)
        if game is not None and not kept_out(game) and len(engine.infosets(game)) <= cap:
            return game


def evaluation(count: int, cap: int = CAP, *, panel: str = "evaluation", avoid: tuple[Game, ...] = ()) -> list[Game]:
    """``count`` fixed games, one of each kind in turn (``KINDS``). They depend on nothing else, so every run is
    measured at the same games."""
    rng, games = random.Random(f"gamekit-{panel}"), []
    while len(games) < count:
        wanted = KINDS[len(games) % len(KINDS)]
        game = draw(rng, wanted.split("/")[0], cap)
        if kind(game) == wanted and game not in games and game not in avoid:
            games.append(game)
    return games


def practice_panels(cap: int = CAP) -> dict[str, list[Game]]:
    """Disjoint, balanced panels for checkpoint ranking, confirmation and the untouched kit endpoint."""
    panels = {}
    reserved: list[Game] = []
    for label in ("evaluation", "skill-screen", "skill-confirm"):
        panels[label] = evaluation(12, cap, panel=label, avoid=tuple(reserved))
        reserved.extend(panels[label])
    return panels


def training(seed: int, steps: int, avoid: list[Game] | None = None, cap: int = CAP, shapes: tuple[str, ...] = SHAPES) -> list[Game]:
    """One game per training step, the same for the same seed, none of them among ``avoid``."""
    rng, taken, games = random.Random(f"gamekit-training-{seed}"), set(avoid or []), []
    while len(games) < steps:
        game = draw(rng, rng.choice(shapes), cap)
        if game not in taken:
            games.append(game)
    return games


def kind(game: Game) -> str:
    """A game's shape and its deciding rule: "bet/low", "claims/total"."""
    last = game.phases[-1]
    return f"claims/{last.kind}" if isinstance(last, Claims) else f"bet/{game.showdown.rule}"


def name(game: Game) -> str:
    """A game in one line, for saved tables."""
    source, last = game.source, game.phases[-1]
    dealt = (f"{'dice' if not source.copies else game.skin} {' '.join(source.name(i) for i in range(len(source.values)))}"
             + (f" x{source.copies}" if source.copies > 1 else "") + (", two each" if source.hand == 2 else "")
             + ("" if source.copies else f", in the words of {game.skin}"))
    if isinstance(last, Claims):
        levels = " ".join(str(level[0]) if len(level) == 1 else f"{level[0]}x{level[1]}" for level in last.levels)
        return f"{kind(game)}: {dealt}; claims {levels}; stake {last.stake}" + (f" +{last.step}" if last.step else "")
    target = f" {game.showdown.target}" if game.showdown.rule in ("near", "wild") else ""
    return f"{kind(game)}{target}: {dealt}; ante {game.ante}; bet {last.size}" + (f"; {last.raises} raises" if last.raises > 1 else "")


def strategy_from_answers(game: Game, actions: list[str | None], points: list[Infoset]) -> solve.Strategy:
    """A strategy for the whole game from the actions that answers named, one entry of ``actions`` per answer
    (None when the answer named no legal action). Half an answer is added to every legal action, so that a
    decision point with no usable answer is played at random and no action is impossible."""
    counts = {point: {action: 0.5 for action in engine.legal(game, point[3])} for point in engine.infosets(game)}
    for action, point in zip(actions, points):
        if action in counts[point]:
            counts[point][action] += 1
    return {point: {action: count / sum(seen.values()) for action, count in seen.items()} for point, seen in counts.items()}


def habits(game: Game) -> dict[str, solve.Strategy]:
    """Ways of playing that ignore what is held: the rules of thumb a learner could fall into."""
    lowest = lambda options: next(a for a in options if a != CHALLENGE)   # noqa: E731  (the lowest claim open)
    return {
        "always the mild move (check or call; the lowest claim)":
            solve.pure(game, lambda options: CALL if CALL in options else lowest(options)),
        "always the bold move (bet or raise; challenge)":
            solve.pure(game, lambda options: RAISE if RAISE in options else CALL if CALL in options
                       else CHALLENGE if CHALLENGE in options else options[-1]),
        "always gives way (fold to a bet; challenge)":
            solve.pure(game, lambda options: FOLD if FOLD in options else CALL if CALL in options
                       else CHALLENGE if CHALLENGE in options else options[0]),
    }


def by_the_number(game: Game, iterations: int = 300) -> solve.Strategy | None:
    """For a betting game whose winner is not simply the higher holding: the solver's play for the same game
    with "higher wins", used in the real game. A player who has learned "a high number is strong" and does not
    read the rule plays like this. None for other games."""
    if game.showdown is None or game.showdown.rule == "high":
        return None
    twin = Game(game.source, game.phases, Showdown("high"), ante=game.ante, skin=game.skin)
    return solve.solve(twin, iterations)
