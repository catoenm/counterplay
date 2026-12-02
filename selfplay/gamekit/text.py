"""A game's rules and one of its decision points as a prompt, and an answer as an action.

The rules are written from the game's parts, so any game the kit can put together can be shown to a model.
A skin (``SKINS``) is the vocabulary: what is dealt, what is played for and the words of the moves. The same
game in two skins is the same game to the solver.
"""
from __future__ import annotations

import re

from selfplay.poker.text import closing

from . import engine
from .engine import History, Infoset
from .spec import CALL, CHALLENGE, FOLD, RAISE, Bet, Claims, Game, Reveal

SKINS: dict[str, dict[str, str]] = {
    "cards": {"one": "card", "many": "cards", "pile": "deck", "unit": "chip", "pot": "pot", "round": "betting round",
              "fold": "FOLD", "call": "CALL", "up": "RAISE", "bet": "bet", "bets": "bets", "folded": "folded", "checked": "checked",
              "called": "called", "opened": "bet", "raised": "raised", "checks": "checks", "to_call": "call",
              "claim": "CLAIM", "doubt": "CHALLENGE", "a_claim": "a claim", "claims": "claims", "claimed": "claimed",
              "doubted": "challenged", "to_doubt": "challenge the last claim", "is_doubted": "is challenged",
              "doubter": "challenger", "claimer": "player who made it"},
    "tiles": {"one": "tile", "many": "tiles", "pile": "bag", "unit": "coin", "pot": "kitty", "round": "round of moves",
              "fold": "DROP", "call": "MATCH", "up": "PUSH", "bet": "push", "bets": "pushes", "folded": "dropped out", "checked": "passed",
              "called": "matched", "opened": "pushed", "raised": "pushed again", "checks": "passes", "to_call": "match",
              "claim": "DECLARE", "doubt": "DOUBT", "a_claim": "a declaration", "claims": "declarations", "claimed": "declared",
              "doubted": "doubted it", "to_doubt": "doubt the last declaration", "is_doubted": "is doubted",
              "doubter": "doubter", "claimer": "player who made it"},
    "tokens": {"one": "token", "many": "tokens", "pile": "pouch", "unit": "point", "pot": "pool", "round": "round of moves",
               "fold": "QUIT", "call": "STAY", "up": "BOOST", "bet": "boost", "bets": "boosts", "folded": "quit", "checked": "stayed",
               "called": "stayed in", "opened": "boosted", "raised": "boosted again", "checks": "stays", "to_call": "stay in",
               "claim": "STATE", "doubt": "CONTEST", "a_claim": "a statement", "claims": "statements", "claimed": "stated",
               "doubted": "contested it", "to_doubt": "contest the last statement", "is_doubted": "is contested",
               "doubter": "contester", "claimer": "player who made it"},
    # The words liar's dice is usually told in. Only named.py uses this skin: no training game does.
    "liar": {"one": "die", "many": "dice", "pile": "cup", "unit": "chip", "pot": "pot", "round": "betting round",
             "fold": "FOLD", "call": "CALL", "up": "RAISE", "bet": "bet", "bets": "bets", "folded": "folded", "checked": "checked",
             "called": "called", "opened": "bet", "raised": "raised", "checks": "checks", "to_call": "call",
             "claim": "BID", "doubt": "LIAR", "a_claim": "a bid", "claims": "bids", "claimed": "bid",
             "doubted": "called liar", "to_doubt": "call the last bid a lie", "is_doubted": "is called a lie",
             "doubter": "caller", "claimer": "bidder"},
}
# Other words a skin's rules or its game's custom use for a move: a check reads as a call and a bet as a raise in the
# card skin, and "pass" (the rules' own word for matching when there is nothing to match) as a match in the tile skin.
ALIASES = {"cards": {"CHECK": CALL, "BET": RAISE}, "liar": {"CHECK": CALL, "BET": RAISE}, "tiles": {"PASS": CALL, "WAIT": CALL}}
NUMBER_WORDS = {word: str(number) for number, word in enumerate(
    "ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE".split())}
ORDINALS = ("First", "Second", "Third")


def _join(words: list[str], last: str = "and") -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + f" {last} {words[-1]}"


def _nouns(game: Game) -> tuple[str, str]:
    """What a player holds, in the singular and the plural: dice when every draw is independent."""
    skin = SKINS[game.skin]
    return ("die", "dice") if not game.source.copies else (skin["one"], skin["many"])


def _amount(game: Game, count: int) -> str:
    return f"{count} {SKINS[game.skin]['unit']}{'s' if count != 1 else ''}"


def level_name(phase: Claims, level: tuple[int, ...]) -> str:
    return f"{level[0]}x{level[1]}" if phase.kind == "count" else str(level[0])


def word(game: Game, history: History, action: str) -> str:
    """The answer that names an action at this point of the game."""
    skin = SKINS[game.skin]
    if action in (FOLD, CALL, RAISE):
        return skin[{FOLD: "fold", CALL: "call", RAISE: "up"}[action]]
    if action == CHALLENGE:
        return skin["doubt"]
    phase = engine.phase_at(game, history)
    return f"{skin['claim']} {level_name(phase, phase.levels[engine.claim_index(action)])}"


def _showdown(game: Game) -> str:
    skin, (one, many), rule, target = SKINS[game.skin], _nouns(game), game.showdown.rule, game.showdown.target
    pot, single = skin["pot"], game.source.hand == 1
    what, whats = (one, many) if single else ("total", "totals")
    ties = game.source.copies != 1 or not single or rule == "near"
    split = f"; equal {whats} split it" if ties else ""
    lead = "At the end" if single else f"At the end each player adds up their two {many}, and"
    if rule == "low":
        return f"{lead} the lower {what} wins the {pot}{split}."
    if rule == "near":
        return f"{lead} the {what} closest to {target} wins the {pot}, whether it is above or below {target}; {whats} equally close split it."
    if rule == "wild":
        name = game.source.name(game.source.values.index(target))
        if single:
            return f"The {name} is the best {one}: it beats every other. Otherwise the higher {one} wins the {pot}{split}."
        return f"A hand that holds the {name} beats any hand without it. Otherwise the higher total of the two {many} wins the {pot}{split}."
    if rule == "pair":
        return (f"At the end a private {one} that matches the public {one} wins the {pot}; otherwise the higher private {one} "
                f"wins, and equal {many} split it.")
    return f"{lead} the higher {what} wins the {pot}{split}."


def _hidden(game: Game) -> str:
    one, many = _nouns(game)
    count = 2 * game.source.hand
    return f"the {NUMBER_WORDS_BACK[count]} hidden {many}"


NUMBER_WORDS_BACK = {int(number): word.lower() for word, number in NUMBER_WORDS.items()}


def _claims(game: Game, phase: Claims) -> str:
    skin, (one, many), hidden = SKINS[game.skin], _nouns(game), _hidden(game)
    names = [level_name(phase, level) for level in phase.levels]
    a_claim, claims, top = skin["a_claim"], skin["claims"], names[-1]
    lines = [f"Players take turns. On your turn you either make {a_claim} about {hidden} or {skin['to_doubt']}; "
             f"the first player must make {a_claim}."]
    if phase.kind == "count":
        count, face = phase.levels[-1]
        lines.append(f"{a_claim.capitalize()} is a count and a face, written like {top}, which says \"at least {count} of {hidden} "
                     f"show a {face}\". The {claims} allowed, from lowest to highest, are {_join(names)}, and each {a_claim.split()[-1]} must be higher than the last.")
    else:
        says = (f"{hidden} add up to at least N" if phase.kind == "total" else f"at least one of {hidden} is N or higher")
        lines.append(f"{a_claim.capitalize()} is a number N and says \"{says}\". N can be {_join(names, 'or')}, and each {a_claim.split()[-1]} must be higher than the last.")
    pays = []
    if game.ante:
        pays.append(f"the winner takes the {skin['pot']}")
    if phase.stake:
        pays.append(f"the loser pays the winner {_amount(game, phase.stake)}" + (" more" if game.ante else ""))
    outcome = _join(pays).capitalize()
    if phase.step:
        outcome += f", plus {_amount(game, phase.step)} for every {a_claim.split()[-1]} made after the first"
    lines.append(f"When {a_claim} {skin['is_doubted']}, the {many} are shown: if it is true the {skin['claimer']} wins, and if it is "
                 f"false the {skin['doubter']} wins. {outcome}. {a_claim.capitalize()} of {top}, the highest, counts as "
                 f"{skin['doubted'].replace(' it', '')} at once.")
    return " ".join(lines)


def describe(game: Game) -> str:
    """The rules of the game, written from its parts."""
    skin, source, (one, many) = SKINS[game.skin], game.source, _nouns(game)
    names = [source.name(index) for index in range(len(source.values))]
    hand = {1: f"one {one}", 2: f"two {many}"}[source.hand]
    lines = [f"You are playing a two-player game for {skin['unit']}s."]
    if source.copies:
        copies = {1: "one of each", 2: "two of each", 3: "three of each", 4: "four of each"}.get(source.copies, f"{source.copies} of each")
        listed = f": {_join(names)}, {copies}, lowest to highest" if source.names else f", numbered {_join(names)}, {copies}"
        lines.append(f"The {skin['pile']} has {len(names) * source.copies} {many}{listed}.")
        dealt = f"gets {hand} that only they can see"
    else:
        dealt = f"rolls {hand} with faces {_join(names)}, keeping {'it' if source.hand == 1 else 'them'} hidden from the other"
    lines.append(f"Each player puts {_amount(game, game.ante)} in the {skin['pot']} and {dealt}." if game.ante
                 else f"Each player {dealt}.")
    bets = [phase for phase in game.phases if isinstance(phase, Bet)]
    told = False
    for phase in game.phases:
        if isinstance(phase, Reveal):
            lines.append(f"{'Then one' if told else 'One'} more {one} is {'drawn' if source.copies else 'rolled'} and shown to both players.")
        elif isinstance(phase, Bet):
            index = bets.index(phase)
            which = "one" if len(bets) == 1 else ("a first", "a second", "a third")[index]
            size, bet = _amount(game, phase.size), skin["bet"]
            if phase.raises == 1:
                rule = f"A {bet} is {size}, and only one {bet} can be made in the round."
            elif game.skin in ("cards", "liar"):
                rule = f"A bet or raise is {size}, with at most {phase.raises} bets and raises in the round."
            else:
                rule = (f"A {bet} adds {size} beyond matching what the other player has put in, and at most {phase.raises} "
                        f"{skin['bets']} can be made in the round.")
            lines.append(f"{'Then there' if told else 'There'} is {which} {skin['round']}. {rule}")
        else:
            lines.append(_claims(game, phase))
        told = True
    if game.showdown is not None:
        lines.append(_showdown(game))
    moves = []
    if bets:
        bet = skin["bet"]
        again = " or raises" if game.skin in ("cards", "liar") and max(phase.raises for phase in bets) > 1 else ""
        makes = f"{'bets' if game.skin in ('cards', 'liar') else 'makes a ' + bet}{again}"
        moves += [f"{skin['fold']} gives up the {skin['pot']} (only when there is a {bet} to you)",
                  f"{skin['call']} matches the {bet} to you or {skin['checks']} when there is none", f"{skin['up']} {makes}"]
    for phase in game.phases:
        if isinstance(phase, Claims):
            example = level_name(phase, phase.levels[-1]) if phase.kind == "count" else "N"
            moves += [f"{skin['claim']} {example} makes {skin['a_claim']}" + (" (with your own count and face)" if phase.kind == "count" else " of N"),
                      f"{skin['doubt']} is how you {skin['to_doubt']}"]
    lines.append("On your turn: " + ", ".join(moves) + ".")
    return " ".join(lines)


def _said(game: Game, phase: Bet | Claims, actions: tuple[str, ...], you: int) -> str:
    skin = SKINS[game.skin]
    if not actions:
        return "no one has acted"
    told, facing = [], False
    for index, action in enumerate(actions):
        who = "you" if index % 2 == you else "the other player"
        if action == CHALLENGE:
            did = skin["doubted"]
        elif isinstance(phase, Claims):
            did = f"{skin['claimed']} {level_name(phase, phase.levels[engine.claim_index(action)])}"
        else:
            did = {FOLD: skin["folded"], RAISE: skin["raised"] if facing else skin["opened"],
                   CALL: skin["called"] if facing else skin["checked"]}[action]
            facing = action == RAISE
        told.append(f"{who} {did}")
    return ", then ".join(told)


def holding_name(game: Game, cards: tuple[int, ...]) -> str:
    return _join([game.source.name(card) for card in cards])


def render(game: Game, point: Infoset, style: str = "brief") -> str:
    """The prompt for one decision point: the rules, what this player knows, and the answer wanted (see
    ``selfplay.poker.text.closing`` for the styles)."""
    player, holding, public, history = point
    skin, (one, many) = SKINS[game.skin], _nouns(game)
    phases = engine.acting(game)
    several = len(phases) > 1
    lines = [describe(game), "",
             f"Your {one if len(holding) == 1 else many}: {holding_name(game, holding)}. "
             f"You act {'first' if player == 0 else 'second'}{' in each round' if several else ''}."]
    shown = 0
    for index, actions in enumerate(history):
        showing = engine._showing(game)[index]
        if showing > shown:
            lines.append(f"Public {one if showing - shown == 1 else many}: {holding_name(game, public[shown:showing])}.")
            shown = showing
        label = f"{ORDINALS[index]} round" if several else "So far"
        lines.append(f"{label}: {_said(game, phases[index], actions, player)}.")
    phase = phases[len(history) - 1]
    paid = engine.committed(game, history)
    if isinstance(phase, Bet):
        to_call = max(paid) - paid[player]
        lines.append(f"The {skin['pot']} holds {_amount(game, sum(paid))}, {paid[player]} of them yours. "
                     + (f"It costs you {to_call} to {skin['to_call']}." if to_call else f"There is no {skin['bet']} to you."))
    elif phase.step and history[-1]:
        made = sum(action != CHALLENGE for action in history[-1])
        lines.append(f"If the last {skin['a_claim'].split()[-1]} {skin['is_doubted']} now, the loser pays "
                     f"{_amount(game, phase.stake + phase.step * (made - 1))}" + (f" and loses the {skin['pot']}." if game.ante else "."))
    options = engine.legal(game, history)
    lines.append(closing(options, style, {action: word(game, history, action) for action in options}))
    return "\n".join(lines)


def _tokens(text: str) -> list[str]:
    lines = text.strip().splitlines()
    return [NUMBER_WORDS.get(token, token) for token in re.findall(r"[A-Z]+|\d+", lines[0].upper())] if lines else []


def parse(game: Game, history: History, text: str) -> str | None:
    """The legal action an answer names at this point of the game; None when it names none. A claim is read
    from its word and its numbers ("CLAIM 14", "claim at least 14", "BID two 3s"), or from the numbers alone."""
    skin, tokens = SKINS[game.skin], _tokens(text)
    if not tokens:
        return None
    options = engine.legal(game, history)
    said = [token for token in tokens if token.isdigit()]
    for action in options:
        answer = word(game, history, action).upper().replace("X", " ").split()
        if len(answer) == 1:
            if tokens[0] == answer[0] or ALIASES.get(game.skin, {}).get(tokens[0]) == action:
                return action
        elif (tokens[0] == answer[0] or tokens[0].isdigit()) and said[:len(answer) - 1] == answer[1:]:
            return action
    return None


def action_of(game: Game, point: Infoset, reply: str, style: str = "brief") -> tuple[str | None, bool]:
    """The action a reasoned reply names, and whether the reply got as far as an answer at all: the action is
    what follows the last "Action:" (with the "think" style, what follows the closed reasoning)."""
    if style == "think":
        if "</think>" not in reply:
            return None, False
        return parse(game, point[3], reply.split("</think>")[-1]), True
    marks = list(re.finditer(r"action\s*[:=]\s*", reply, re.IGNORECASE))
    if not marks:
        return None, False
    return parse(game, point[3], reply[marks[-1].end():]), True
