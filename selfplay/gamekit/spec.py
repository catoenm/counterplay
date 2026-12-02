"""The parts a game is put together from.

A game is something dealt (``Source``), phases played in order (``Bet``, ``Reveal``, ``Claims``) and, when the
last phase is a betting round, a rule for who wins at the end (``Showdown``). Two players, zero sum: what one
wins the other loses. Every move is made in the open; what is hidden is what each player holds.

    Game(Source((1, 2, 3), names=("Q", "K", "A")), (Bet(1),), Showdown("high"))                          Kuhn poker
    Game(Source((1, 2, 3), names=("Q", "K", "A"), copies=2), (Bet(2, 2), Reveal(), Bet(4, 2)), Showdown("pair"))
                                                                                                         Leduc hold'em
    Game(Source((1, 2, 3), copies=0), (Claims("count", ((1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3))),), ante=0)
                                                                                                         liar's dice
"""
from __future__ import annotations

from dataclasses import dataclass

FOLD, CALL, RAISE, CHALLENGE = "fold", "call", "raise", "challenge"
SHOWDOWNS = ("high", "low", "near", "wild", "pair")
CLAIMS = ("total", "high", "count")


@dataclass(frozen=True)
class Source:
    """What is dealt: a deck of cards, or dice."""
    values: tuple[int, ...]            # the number on each kind of card or face, lowest first
    names: tuple[str, ...] = ()        # what each is called in the rules (default: its number)
    copies: int = 1                    # how many of each the deck holds; 0: every draw is independent (dice)
    hand: int = 1                      # how many each player holds, hidden from the other

    def name(self, index: int) -> str:
        return self.names[index] if self.names else str(self.values[index])


@dataclass(frozen=True)
class Bet:
    """A betting round: check or bet, then fold, call or raise, until a bet is called or both check."""
    size: int                          # what a bet or raise adds
    raises: int = 1                    # bets and raises allowed in the round, by both players together


@dataclass(frozen=True)
class Reveal:
    """One more is drawn and shown to both players before the next phase."""


@dataclass(frozen=True)
class Claims:
    """A ladder of claims about everything hidden. A player makes a higher claim than the last or challenges
    the last one; a challenge ends the game and the claim is checked. The highest claim is challenged at once."""
    kind: str                          # "total": everything hidden adds up to at least n. "high": something hidden is
                                       # n or more. "count": at least k of what is hidden show the number v
    levels: tuple[tuple[int, ...], ...]   # the claims allowed, lowest first: (n,) for total and high, (k, v) for count
    stake: int = 1                     # what the loser of a challenge pays the winner, besides the pot
    step: int = 0                      # added to that for every claim made after the first


@dataclass(frozen=True)
class Showdown:
    """Who wins when the last betting round ends without a fold. A holding of several counts by its total."""
    rule: str = "high"                 # "high" or "low": the higher or lower holding. "near": the one closest to
                                       # ``target``. "wild": the card numbered ``target`` beats everything, otherwise
                                       # higher. "pair": a card matching the public card, otherwise higher
    target: int = 0


@dataclass(frozen=True)
class Game:
    source: Source
    phases: tuple[Bet | Reveal | Claims, ...]
    showdown: Showdown | None = None   # None exactly when the last phase is a ladder of claims
    ante: int = 1                      # what each player puts in the pot before the deal
    skin: str = "cards"                # the words the rules are told in (text.SKINS)

    def __post_init__(self) -> None:
        s, phases = self.source, self.phases
        if not 2 <= len(s.values) <= 13 or list(s.values) != sorted(set(s.values)) or min(s.values) < 0:
            raise ValueError("A source needs 2 to 13 different numbers, lowest first")
        if s.names and (len(s.names) != len(s.values) or len(set(s.names)) != len(s.names)):
            raise ValueError("A source's names are one per number, all different")
        if s.copies < 0 or s.hand not in (1, 2) or self.ante < 0:
            raise ValueError("Copies and the ante cannot be negative; a hand is one or two")
        reveals = sum(isinstance(phase, Reveal) for phase in phases)
        if s.copies and len(s.values) * s.copies < 2 * s.hand + reveals:
            raise ValueError("The deck is too small for the hands and the public cards")
        if not phases or isinstance(phases[-1], Reveal) or any(isinstance(phase, Claims) for phase in phases[:-1]):
            raise ValueError("A game ends in a betting round or a ladder of claims; a ladder can only come last")
        for phase in phases:
            if isinstance(phase, Bet) and (phase.size < 1 or phase.raises < 1 or self.ante < 1):
                raise ValueError("A betting round needs a positive bet, at least one raise and a positive ante")
            if isinstance(phase, Claims):
                width = {"total": 1, "high": 1, "count": 2}.get(phase.kind)
                if width is None or not phase.levels or list(phase.levels) != sorted(set(phase.levels)) \
                        or any(len(level) != width for level in phase.levels):
                    raise ValueError("Claims are \"total\", \"high\" or \"count\", with their levels lowest first")
                if phase.kind == "count" and any(level[1] not in s.values or level[0] < 1 for level in phase.levels):
                    raise ValueError("A count claim is (how many, which number), the number one of the source's")
                if phase.stake < 0 or phase.step < 0 or phase.stake + self.ante < 1:
                    raise ValueError("A challenge must be worth something: a positive stake or a positive ante")
        if isinstance(phases[-1], Claims) != (self.showdown is None):
            raise ValueError("A showdown rule is needed exactly when the game ends in a betting round")
        if self.showdown is not None:
            rule, target = self.showdown.rule, self.showdown.target
            if rule not in SHOWDOWNS or (rule == "wild" and target not in s.values) \
                    or (rule == "pair" and (not reveals or s.hand != 1)):
                raise ValueError("Unknown showdown rule, a wild card that is not in the deck, or pairs without a public card")
