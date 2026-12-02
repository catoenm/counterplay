"""Known games put together from the kit's parts. No training game is one of them (``family.draw`` sees to it).

    kuhn, leduc-1-raise, leduc     shown in the words of ``selfplay/poker/text.py``, so a model is asked exactly
                                   what the earlier poker measurements asked
    liars-dice                     one die each, three faces, shown in the game's usual words (bids and "liar")
    liars-dice-4                   the same with four faces

A named game is its parts, how a decision point is shown, and how a reply is read.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from selfplay.poker import config as poker_config
from selfplay.poker import text as poker_text

from . import text
from .engine import Infoset
from .spec import Bet, Claims, Game, Reveal, Showdown, Source


@dataclass(frozen=True)
class Named:
    name: str
    game: Game
    show: Callable[[Infoset, str], str]                       # (decision point, style) -> prompt
    read: Callable[[str, Infoset, str], tuple[str | None, bool]]   # (reply, decision point, style) -> (action, answered)


def _poker(name: str, rules=None) -> Named:
    """A game of ``selfplay/poker`` as kit parts. Its ranks, histories and actions are written the same way in
    both, so a kit decision point is a poker decision point with the holding and public card unwrapped."""
    rules = poker_config.GAMES[name] if rules is None else rules
    names = tuple(rules.rank_name(rank) for rank in range(rules.ranks))
    phases: list = []
    for size in rules.bets:
        phases += [Reveal()] if phases else []
        phases.append(Bet(size, rules.raises))
    game = Game(Source(tuple(range(1, rules.ranks + 1)), names=names, copies=rules.suits), tuple(phases),
                Showdown("pair" if len(rules.bets) == 2 else "high"), ante=rules.ante)
    there = lambda point: (point[0], point[1][0], point[2][0] if point[2] else None, point[3])   # noqa: E731
    return Named(name, game, lambda point, style: poker_text.render(rules, there(point), style),
                 lambda reply, point, style: poker_text.action_of(reply, style))


def _liars_dice(name: str, faces: int, *, increment: int = 0) -> Named:
    levels = tuple((count, face) for count in (1, 2) for face in range(1, faces + 1))
    game = Game(Source(tuple(range(1, faces + 1)), copies=0), (Claims("count", levels, stake=1, step=increment),), ante=0, skin="liar")

    def show(point: Infoset, style: str) -> str:
        return text.render(game, point, style).replace("You are playing a two-player game for chips.",
                                                       "You are playing liar's dice against one other player, for chips.", 1)
    return Named(name, game, show, lambda reply, point, style: text.action_of(game, point, reply, style))


def family_game(name: str, game: Game) -> Named:
    """A game drawn from the family, shown and read by ``text.py``."""
    return Named(name, game, lambda point, style: text.render(game, point, style),
                 lambda reply, point, style: text.action_of(game, point, reply, style))


GAMES: dict[str, Callable[[], Named]] = {
    "kuhn": lambda: _poker("kuhn"),
    "leduc-1-raise": lambda: _poker("leduc-1-raise"),
    "leduc": lambda: _poker("leduc"),
    "liars-dice": lambda: _liars_dice("liars-dice", 3),
    "liars-dice-4": lambda: _liars_dice("liars-dice-4", 4),
}
