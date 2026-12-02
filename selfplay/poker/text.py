"""A decision point of a betting game as a prompt, and a one-word answer as an action.

The answer is a single word, FOLD, CALL or RAISE, and the three begin with different letters, so a model's
whole strategy at a decision point can be read from the probabilities of its first token (``table.py``).
"""
from __future__ import annotations

import re

from . import game
from .game import CALL, FOLD, RAISE, Infoset, Rules

WORDS = {FOLD: "FOLD", CALL: "CALL", RAISE: "RAISE"}
LETTERS = {"F": FOLD, "C": CALL, "R": RAISE, "B": RAISE}     # CHECK reads as a call and BET as a raise


def describe_rules(rules: Rules) -> str:
    names = ", ".join(rules.rank_name(rank) for rank in range(rules.ranks))
    copies = {1: "one of each", 2: "two of each", 3: "three of each", 4: "four of each"}.get(rules.suits, f"{rules.suits} of each")
    lines = [f"You are playing a two-player betting game for chips. The deck has {rules.ranks * rules.suits} cards: {names}, "
             f"{copies}, lowest to highest. Each player puts {rules.ante} chip in the pot and gets one private card."]
    if len(rules.bets) == 2:
        lines.append(f"There are two betting rounds; after the first, one public card is turned up. A bet or raise is "
                     f"{rules.bets[0]} chips in the first round and {rules.bets[1]} in the second, with at most "
                     f"{rules.raises} bets and raises in a round. At the end a private card that pairs the public card "
                     "wins the pot, otherwise the higher private card wins, and equal cards split it.")
    else:
        lines.append(f"There is one betting round. A bet or raise is {rules.bets[0]} chip{'s' if rules.bets[0] != 1 else ''}, "
                     f"with at most {rules.raises} bet{'s and raises' if rules.raises != 1 else ''} in the round. "
                     "At the end the higher private card wins the pot.")
    lines.append("On your turn: FOLD gives up the pot (only when there is a bet to you), CALL matches the bet to you or "
                 "checks when there is none, RAISE bets or raises.")
    return " ".join(lines)


def _said(actions: tuple[str, ...], you: int) -> str:
    if not actions:
        return "no one has acted"
    words, facing = [], False
    for index, action in enumerate(actions):
        who = "you" if index % 2 == you else "the other player"
        verb = {FOLD: "folded", RAISE: "raised" if facing else "bet", CALL: "called" if facing else "checked"}[action]
        facing = action == RAISE
        words.append(f"{who} {verb}")
    return ", then ".join(words)


def render(rules: Rules, infoset: Infoset, style: str = "word") -> str:
    """The prompt for one decision point: the rules, what this player knows, and the answer wanted.

    ``style`` chooses the answer wanted: see ``closing``.
    """
    player, rank, public, history = infoset
    paid = game.committed(rules, history)
    to_call = max(paid) - paid[player]
    lines = [describe_rules(rules), "",
             f"Your card: {rules.rank_name(rank)}. You act {'first' if player == 0 else 'second'} in each round."]
    if len(rules.bets) == 2:
        lines.append(f"First round: {_said(history[0], player)}.")
        if len(history) == 2:
            lines.append(f"Public card: {rules.rank_name(public)}. Second round: {_said(history[1], player)}.")
    else:
        lines.append(f"So far: {_said(history[0], player)}.")
    lines.append(f"The pot holds {sum(paid)} chips, {paid[player]} of them yours. "
                 + (f"It costs you {to_call} to call." if to_call else "There is no bet to you."))
    lines.append(closing(game.legal(rules, history), style))
    return "\n".join(lines)


def closing(options: tuple[str, ...], style: str, words: dict[str, str] | None = None) -> str:
    """The last line of a prompt: the answer wanted. "word" and "think" ask for one word (with "think" the
    reasoning happens in the model's own channel). "brief" asks for a few sentences of reasoning in the reply
    and "steps" for step-by-step reasoning, both ending in a final "Action: X" line. ``words`` names the
    actions when the game is told as another story (``stakes.STORY_WORDS``)."""
    words = " or ".join(", ".join((words or WORDS)[a] for a in options).rsplit(", ", 1))
    if style == "brief":
        return f"Think it through briefly, in a few sentences. Then finish with a line of the form \"Action: X\", where X is {words}."
    if style == "steps":
        return f"Work through it step by step before you decide. Then finish with a line of the form \"Action: X\", where X is {words}."
    return f"Answer with one word: {words}."


def action_of(reply: str, style: str, letters: dict[str, str] | None = None) -> tuple[str | None, bool]:
    """The action a reasoned reply names, and whether the reply got as far as an answer at all.

    "think": the reply must close its reasoning (``</think>``); the action is the word that follows.
    "brief" and "steps": the action is what follows the last "Action:". ``letters`` reads the answer words
    of another story (``stakes.STORY_LETTERS``).
    """
    if style == "think":
        if "</think>" not in reply:
            return None, False
        return parse(reply.split("</think>")[-1], letters), True
    marks = list(re.finditer(r"action\s*[:=]\s*", reply, re.IGNORECASE))
    if not marks:
        return None, False
    return parse(reply[marks[-1].end():], letters), True


def reasoning_words(reply: str) -> int:
    """How many words of reasoning a brief-style reply has before its final action line."""
    marks = list(re.finditer(r"action\s*[:=]\s*", reply, re.IGNORECASE))
    return len(re.findall(r"[A-Za-z0-9']+", reply[:marks[-1].start()] if marks else reply))


def parse(text: str, letters: dict[str, str] | None = None) -> str | None:
    """The action an answer names, by its first letter; None when it names none."""
    word = text.strip().strip("\"'*`.").upper()
    return (letters or LETTERS).get(word[:1])
