"""The question battery: version 1 must stay as it was, and version 2 is checked template by template.

Every version-2 template has a check here that works its answers out again from the prompt alone, by another
route than the maker's formula. The quantities are read back out of the prompt's own words (``WORDINGS`` gives
each template's wording with a named gap for every figure, written here a second time rather than taken from the
maker), so a figure printed in the wrong place is noticed as well as a wrong formula. Then: for the chance
families every equally likely case is counted; for break-even and mixing the profit, or what each choice is worth
to the other side, is written down, solved for the point where the two sides balance, and the solution put back
in; for arithmetic the printed expression is evaluated; for ordering and logic the clues are read back and every
arrangement is tried, which also shows that exactly one answer fits.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
import hashlib
from itertools import combinations, permutations, product
import json
import math
import re
import sys
import types
import unittest
from unittest import mock

from selfplay.battery import questions as q, score

FORBIDDEN = re.compile(r"\b(card|cards|poker|pot|ante|bluff|fold|raise|deck|dealer|chips)\b", re.IGNORECASE)
VERSION_ONE = "c6dee19f0ee312a4f819b992fd9247530ee17e7c2cb84ae53a0db7eac79cf2e7"       # generate(1, 60) before version 2 existed
VERSION_TWO = "ddd18e79f3915a996c3348e49273f3038696d447324e6d2d157b0c5471402294"       # generate(1, 60, version=2) as first written
CHECKED = 24                                      # instances of every template whose answers are worked out again
DIE = range(1, 7)
ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh"]


def digest(questions, templates: bool = False) -> str:
    rows = [[x.family, x.prompt, x.answer, x.kind] + [x.template] * templates for x in questions]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


# ---- tools for the checks -------------------------------------------------------------------------------------------

def mean(values) -> Fraction:
    values = [Fraction(value) for value in values]
    return sum(values) / len(values)


def lots(*weighted) -> list:
    """Equally likely cases: each value as many times as its weight, given as (weight, value) pairs."""
    return [value for weight, value in weighted for _ in range(weight)]


def chance(cases, event, given=lambda case: True) -> Fraction:
    """The share of the equally likely ``cases`` allowed by ``given`` in which ``event`` holds."""
    kept = [case for case in cases if given(case)]
    return Fraction(sum(1 for case in kept if event(case)), len(kept))


def zero(f) -> Fraction:
    """Where a function that is a straight line in its argument is zero, confirmed by putting the value back in."""
    at_0, at_1 = Fraction(f(Fraction(0))), Fraction(f(Fraction(1)))
    assert at_0 != at_1, "it is flat, so nothing balances"
    x = -at_0 / (at_1 - at_0)
    assert f(x) == 0 and f(x + 1) != 0
    return x


def threshold(profit, rising: bool, a_chance: bool = True) -> Fraction:
    """Where the average profit is zero; ``rising`` says whether it is made above that point or below it."""
    x, step = zero(profit), Fraction(1, 1000)
    assert (profit(x + step) > 0) == rising and (profit(x - step) < 0) == rising
    assert 0 < x < 1 or not a_chance
    return x


def nothing_to_gain(first, second) -> Fraction:
    """The probability at which the other side's two choices, worth ``first(x)`` and ``second(x)``, are worth the same."""
    x = zero(lambda x: first(x) - second(x))
    assert 0 < x < 1 and first(x) == second(x)
    return x


def best(values: dict, lowest: bool = False) -> str:
    """The one name with the highest (or lowest) value; a tie is a broken question."""
    target = (min if lowest else max)(values.values())
    return only(name for name, value in values.items() if value == target)


def only(items):
    items = list(items)
    assert len(items) == 1, f"expected exactly one, found {len(items)}: {items[:5]}"
    return items[0]


def dice(sides: int, count: int = 2) -> list[tuple[int, ...]]:
    return list(product(range(1, sides + 1), repeat=count))


def names_in(listed: str) -> list[str]:
    return re.split(r", | and | or ", listed)


def value_of(expression: str) -> Fraction:
    """The value of a printed expression, by the usual rules, in exact fractions."""
    code = re.sub(r"\d+", lambda found: f"Fraction({found.group()})", expression)
    code = code.replace("×", "*").replace("÷", "/").replace("−", "-")
    assert set(re.sub(r"Fraction\(\d+\)", "", code)) <= set(" +-*/()"), expression
    return eval(code, {"__builtins__": {}, "Fraction": Fraction})


def meaning(phrase: str, kinds: dict):
    """What a phrase of a prompt says: ``kinds`` maps each wording, as a pattern, to a function of the pattern's
    groups, and exactly one wording must fit."""
    make, found = only((make, found) for pattern, make in kinds.items() if (found := re.fullmatch(pattern, phrase)))
    return make(*found.groups())


def clue_tests(text: str, kinds: dict) -> list:
    """One test per sentence of ``text``."""
    return [meaning(sentence.strip(), kinds) for sentence in re.findall(r"[^.]+\.", text)]


def event(p, kinds: dict, start: str = "What is the probability that ", end: str = "?"):
    """The test of an outcome that a prompt asks the probability of, read from the prompt's own words."""
    return meaning(between(p["prompt"], start, end), kinds)


def between(prompt: str, start: str, end: str) -> str:
    return re.search(re.escape(start) + r"(.*?)" + re.escape(end), prompt, re.DOTALL).group(1)


def shape(wording: str) -> re.Pattern:
    """A wording with named gaps, as a pattern: "{pay}" stands for a figure, "{head:word}" for a number written as
    a word, and " ... " for anything at all. A gap named twice must hold the same figure both times."""
    parts, named = [], set()
    for piece in re.split(r"(\{\w+(?::word)?\}| \.\.\. )", wording):
        if piece == " ... ":
            parts.append(".*?")
        elif gap := re.fullmatch(r"\{(\w+)(:word)?\}", piece):
            name, word = gap.groups()
            parts.append(f"(?P={name})" if name in named else f"(?P<{name}>[A-Za-z]+)" if word else rf"(?P<{name}>\d+(?:/\d+)?)")
            named.add(name)
        else:
            parts.append(re.escape(piece))
    return re.compile("".join(parts), re.DOTALL)


def figure(written: str) -> Fraction | int:
    if written.isdigit():
        return int(written)
    return Fraction(written) if "/" in written else {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}[written.lower()]


def stated(template: str, prompt: str) -> dict:
    """The quantities a prompt states, under the names its check uses, read from the prompt's own words."""
    if template not in WORDINGS:
        return {}
    found = shape(WORDINGS[template]).search(prompt)
    assert found, f"the wording of {template} is not in: {prompt}"
    return {name: figure(written) for name, written in found.groupdict().items()}


# ---- expected value: the average over every equally likely case -------------------------------------------------------

def ev_raffle(p):
    prizes = lots((1, p["top"]), (p["seconds"], p["second"]), (p["thirds"], p["third"]))
    prizes += [0] * (p["tickets"] - len(prizes))
    return mean(prize - p["price"] for prize in prizes)


def ev_two_dice(p):
    def paid(a, b):
        return p["double"] if a == b else p["high"] if a + b >= p["target"] else 0
    return mean(paid(a, b) - p["cost"] for a in DIE for b in DIE)


def ev_scenarios(p):
    days = lots((p["bad"], -p["loss"]), (p["usual"], p["mid"]), (p["good"], p["high"]))
    assert len(days) == 100
    return mean(days)


def ev_quiz(p):
    def won(i, j):                                # the first is right in p1's share of the i, the second in p2's share of the j
        if i >= p["p1"].numerator:
            return 0
        return p["first"] + p["second"] if j < p["p2"].numerator else Fraction(p["first"], 2)
    return mean(won(i, j) for i in range(p["p1"].denominator) for j in range(p["p2"].denominator))


def ev_insurer(p):
    quiet = 100 - p["minor"] - p["major"]
    return mean(lots((p["minor"], p["premium"] - p["small"]), (p["major"], p["premium"] - p["large"]), (quiet, p["premium"])))


def ev_fair_price(p):
    paying = [(int(count), int(prize)) for count, prize in re.findall(r"(\d+) pays? \$(\d+)", p["prompt"])]
    assert len(paying) == 3
    wheel = lots(*paying)
    wheel += [0] * (p["sectors"] - len(wheel))
    return zero(lambda price: mean(prize - price for prize in wheel))


# ---- better gamble: every option's average, and a single best one ------------------------------------------------------

def bg_entry_fees(p):
    games = re.findall(r"Game ([ABC]) costs \$(\d+) and pays \$(\d+) with probability (\d+)%\.", p["prompt"])
    assert [game[0] for game in games] == ["A", "B", "C"]
    return best({letter: mean(lots((int(percent), int(prize)), (100 - int(percent), 0))) - int(cost) for letter, cost, prize, percent in games})


def bg_sure_or_risky(p):
    risky = re.findall(r"Offer ([BC]): win \$(\d+) with probability (\d+)/(\d+), otherwise lose \$(\d+)\.", p["prompt"])
    assert [offer[0] for offer in risky] == ["B", "C"]
    values = {"A": Fraction(p["sure"])}
    for letter, win, top, bottom, loss in risky:                     # it wins in ``top`` of ``bottom`` equally likely cases
        values[letter] = mean(lots((int(top), int(win)), (int(bottom) - int(top), -int(loss))))
    return best(values)


def bg_couriers(p):
    firm, flat = only(re.findall(r"(\w+) charges \$(\d+) every time\.", p["prompt"]))
    extras = re.findall(r"(\w+) charges \$(\d+), but on (\d+)% of deliveries adds a surcharge of \$(\d+)\.", p["prompt"])
    costs = {firm: Fraction(int(flat))}
    for firm, price, percent, extra in extras:
        costs[firm] = mean(lots((int(percent), int(price) + int(extra)), (100 - int(percent), int(price))))
    assert len(costs) == 3
    return best(costs, lowest=True)


SHOWS = {"a six": lambda face: face == 6, "a one or a two": lambda face: face in (1, 2), "a five or a six": lambda face: face in (5, 6),
         "a multiple of three": lambda face: face in (3, 6), "an even number": lambda face: face in (2, 4, 6),
         "an odd number": lambda face: face in (1, 3, 5), "a prime number": lambda face: face in (2, 3, 5),
         "three or more": lambda face: face >= 3, "four or less": lambda face: face <= 4,
         "anything except a one": lambda face: face != 1, "five or less": lambda face: face <= 5}


def bg_die_bets(p):
    bets = re.findall(r"Bet ([ABC]) pays \$(\d+) if (?:the die|it) shows ([^.]+)\.", p["prompt"])
    assert [bet[0] for bet in bets] == ["A", "B", "C"]
    return best({letter: mean(int(pay) if SHOWS[shown](face) else 0 for face in DIE) for letter, pay, shown in bets})


def bg_investors(p):
    ventures = re.findall(r"(\w+)'s venture has a (\d+)% chance of gaining \$(\d+) and otherwise loses \$(\d+)\.", p["prompt"])
    assert len({name for name, *_ in ventures}) == 3
    return best({name: mean(lots((int(percent), int(gain)), (100 - int(percent), -int(loss)))) for name, percent, gain, loss in ventures})


def bg_crops(p):
    seasons, profits = [p["dry"], p["normal"], p["wet"]], {}
    assert sum(seasons) == 100
    for row in between(p["prompt"], "in that order, is: ", ". A negative number is a loss.").split("; "):
        crop, amounts = row.split(" ", 1)
        profits[crop] = [int(amount.replace("−$", "-").replace("$", "")) for amount in amounts.split(", ")]
    assert len(profits) == 3 and all(len(row) == 3 for row in profits.values())
    return best({crop: mean(lots(*zip(seasons, row))) for crop, row in profits.items()})


# ---- break-even: write down the average profit, find where it is zero, and confirm which side of that makes money --------

def be_stake_back(p):
    return threshold(lambda win: win * p["win"] - (1 - win) * p["pay"], rising=True)


def be_gross_prize(p):
    return threshold(lambda win: win * (p["prize"] - p["fee"]) - (1 - win) * p["fee"], rising=True)


def be_risk_to_win(p):
    return threshold(lambda lose: (1 - lose) * p["gain"] - lose * p["risk"], rising=False)


def be_warranty(p):                               # what the warranty saves: the cost without it less the cost with it
    return threshold(lambda breaks: breaks * p["repair"] - (p["price"] + breaks * p["excess"]), rising=True)


def be_highest_price(p):
    boxes = lots((p["chance"], p["rare"]), (100 - p["chance"], p["plain"]))
    return threshold(lambda price: mean(worth - price for worth in boxes), rising=False, a_chance=False)


def be_smallest_prize(p):
    return threshold(lambda prize: p["chance"] * prize - (1 - p["chance"]) * p["fee"], rising=True, a_chance=False)


def be_court(p):                                  # going to court less settling
    return threshold(lambda win: win * p["award"] - p["fees"] - p["settle"], rising=True)


def be_sales_visit(p):
    return threshold(lambda sale: sale * Fraction(p["order"] * p["margin"], 100) - p["cost"], rising=True)


# ---- mixing: what each of the other side's choices is worth, and the probability at which they are worth the same -------

def mx_penalty(p):                                # x: the keeper dives left. Goals from a shot to the left, and to the right.
    return nothing_to_gain(lambda x: x * p["ll"] + (1 - x) * p["lr"], lambda x: x * p["rl"] + (1 - x) * p["rr"])


def mx_patrol(p):                                 # x: the patrol watches north. Catches on the north road, and on the south.
    return nothing_to_gain(lambda x: x * p["north"], lambda x: (1 - x) * p["south"])


def mx_inspector(p):                              # x: corners are cut uptown. The fine from a visit uptown, and at the harbour.
    return nothing_to_gain(lambda x: x * p["up"] + (1 - x) * p["small"], lambda x: x * p["small"] + (1 - x) * p["harbour"])


def mx_serve(p):                                  # x: the serve goes down the middle. Points won against a guess of wide, and of middle.
    return nothing_to_gain(lambda x: (1 - x) * p["ww"] + x * p["mw"], lambda x: (1 - x) * p["wm"] + x * p["mm"])


def mx_pricing(p):                                # x: Birch prices high. Alder's takings from a high price, and from a low one.
    assert max(p["hh"], p["hl"], p["lh"], p["ll"]) <= p["total"]
    return nothing_to_gain(lambda x: x * p["hh"] + (1 - x) * p["hl"], lambda x: x * p["lh"] + (1 - x) * p["ll"])


def mx_revision(p):                               # x: algebra is revised. The mark on an algebra paper, and on a geometry paper.
    return nothing_to_gain(lambda x: x * p["aa"] + (1 - x) * p["ga"], lambda x: x * p["ag"] + (1 - x) * p["gg"])


def mx_raid(p):                                   # x: the bridge is struck. Damage when the bridge is protected, and when the depot is.
    return nothing_to_gain(lambda x: (1 - x) * p["depot"], lambda x: x * p["bridge"])


# ---- dice and coins: count the outcomes that the prompt's own words describe -------------------------------------------

COMPARE = {"exactly": lambda value, limit: value == limit, "at least": lambda value, limit: value >= limit,
           "at most": lambda value, limit: value <= limit}


def dc_three_sum(p):
    plain = "Three fair six-sided dice are rolled." in p["prompt"]
    sides = 6 if plain else shape("Three fair {sides}-sided dice, each numbered 1 to {sides}, are rolled.").search(p["prompt"])["sides"]
    wanted = event(p, {r"the three numbers add up to (exactly|at least|at most) (\d+)": lambda how, n: lambda roll: COMPARE[how](sum(roll), int(n))})
    return chance(dice(int(sides), 3), wanted)


def dc_highest(p):
    wanted = event(p, {r"the (highest|lowest) number showing is (exactly|at most|at least) (\d+)":
                       lambda end, how, n: lambda roll: COMPARE[how]({"highest": max, "lowest": min}[end](roll), int(n))})
    return chance(dice(p["sides"]), wanted)


def dc_product(p):
    wanted = event(p, {"the product is even": lambda: lambda roll: math.prod(roll) % 2 == 0,
                       "the product is odd": lambda: lambda roll: math.prod(roll) % 2 == 1,
                       r"the product is a multiple of (\d+)": lambda n: lambda roll: math.prod(roll) % int(n) == 0,
                       r"the product is not a multiple of (\d+)": lambda n: lambda roll: math.prod(roll) % int(n) != 0})
    return chance(dice(p["sides"], p["count"]), wanted)


def dc_coins(p):
    wanted = event(p, {r"at least (\d+) heads": lambda n: lambda flips: flips.count("H") >= int(n),
                       "more heads than tails": lambda: lambda flips: flips.count("H") > flips.count("T"),
                       "as many heads as tails": lambda: lambda flips: flips.count("H") == flips.count("T"),
                       "no two heads in a row": lambda: lambda flips: "HH" not in "".join(flips)}, start="What is the probability of getting ")
    return chance(list(product("HT", repeat=p["flips"])), wanted)


def dc_unequal(p):
    small, large = p["small"], p["large"]             # a roll is (the smaller die, the larger die)
    wanted = event(p, {"the two dice show the same number": lambda: lambda roll: roll[0] == roll[1],
                       f"the {small}-sided die shows a higher number than the {large}-sided die": lambda: lambda roll: roll[0] > roll[1],
                       f"the {large}-sided die shows a higher number than the {small}-sided die": lambda: lambda roll: roll[1] > roll[0],
                       r"the two numbers add up to (exactly|at least|at most) (\d+)": lambda how, n: lambda roll: COMPARE[how](sum(roll), int(n))})
    return chance([(a, b) for a in range(1, small + 1) for b in range(1, large + 1)], wanted)


def dc_given(p):
    kinds = {r"the two numbers add up to (exactly|at least) (\d+)": lambda how, n: lambda roll: COMPARE[how](sum(roll), int(n)),
             "the two dice show different numbers": lambda: lambda roll: roll[0] != roll[1],
             "both dice show the same number": lambda: lambda roll: roll[0] == roll[1],
             "at least one die shows a six": lambda: lambda roll: 6 in roll,
             r"at least one die shows a (\d)": lambda face: lambda roll: int(face) in roll}
    told = event(p, kinds, start="you are told only that ", end=". Given this")
    return chance(dice(6), event(p, kinds, start="what is the probability that "), given=told)


def dc_all_different(p):
    wanted = event(p, {"all of them show different numbers": lambda: lambda roll: len(set(roll)) == len(roll),
                       "at least two of them show the same number": lambda: lambda roll: len(set(roll)) < len(roll),
                       "exactly two of them show the same number and the third shows a different one": lambda: lambda roll: len(set(roll)) == 2})
    return chance(dice(p["sides"], p["count"]), wanted)


# ---- draws: every way of taking the things out, each thing counted separately -------------------------------------------

def dr_marbles(p):
    wanted = event(p, {"all three are the same colour": lambda: lambda drawn: len(set(drawn)) == 1,
                       "all three are different colours": lambda: lambda drawn: len(set(drawn)) == 3,
                       "exactly two of them are red": lambda: lambda drawn: drawn.count("R") == 2,
                       "at least one of them is green": lambda: lambda drawn: "G" in drawn})
    return chance(list(combinations("R" * p["red"] + "B" * p["blue"] + "G" * p["green"], 3)), wanted)


def dr_committee(p):
    wanted = event(p, {r"the committee has exactly (\d+) wom[ae]n": lambda n: lambda chosen: chosen.count("W") == int(n),
                       "the committee has more women than men": lambda: lambda chosen: chosen.count("W") > chosen.count("M")})
    return chance(list(combinations("W" * p["women"] + "M" * p["men"], p["size"])), wanted)


def dr_inspection(p):
    limit = {"none": 0, "at most one": 1}[between(p["prompt"], "accepted only if ", " of the tested bulbs is faulty")]
    return chance(list(combinations("F" * p["faulty"] + "G" * (p["bulbs"] - p["faulty"]), p["tested"])), lambda tested: tested.count("F") <= limit)


def dr_socks(p):
    wanted = event(p, {"they are the same colour": lambda: lambda pair: pair[0] == pair[1],
                       "they are different colours": lambda: lambda pair: pair[0] != pair[1]})
    return chance(list(combinations("B" * p["black"] + "G" * p["grey"] + "W" * p["white"] + "N" * p["navy"], 2)), wanted)


def dr_put_back(p, put_back: bool = True):
    wanted = event(p, {rf"(exactly|at least) (\d+) of the {p['draws']} draws (?:is|are) red":
                       lambda how, n: lambda drawn: COMPARE[how](drawn.count("R"), int(n))})
    jar = "R" * p["red"] + "W" * p["white"]
    return chance(list(product(jar, repeat=p["draws"]) if put_back else permutations(jar, p["draws"])), wanted)


def dr_turn_order(p):                             # the slips are drawn in order, as far as the place that is asked about
    place = ORDINALS.index(only(re.findall(r"the (\w+) name drawn", p["prompt"]))) + 1
    wanted = event(p, {r"the first choir member's name to come out is exactly the \w+ name drawn":
                       lambda: lambda drawn: "".join(drawn) == "O" * (place - 1) + "C",
                       r"the \w+ name drawn belongs to a choir member": lambda: lambda drawn: drawn[-1] == "C"})
    return chance(list(permutations("C" * p["choir"] + "O" * (p["students"] - p["choir"]), place)), wanted)


# ---- evidence: lay out every case in a grid, keep those that fit what was seen, and count ---------------------------------

def vd_screening(p):                              # (has the condition, is flagged)
    people = [(person == 0, score < (p["hit"] if person == 0 else p["false"])) for person in range(p["one_in"]) for score in range(100)]
    return chance(people, lambda person: person[0], given=lambda person: person[1])


def vd_factory(p):                                # (the machine, is faulty)
    made = {"A": (p["a"], p["fault_a"]), "B": (p["b"], p["fault_b"]), "C": (100 - p["a"] - p["b"], p["fault_c"])}
    items = [(machine, score < fault) for machine, (share, fault) in made.items() for _ in range(share) for score in range(100)]
    asked = between(p["prompt"], "it was made by machine ", "?")
    assert asked in made and len(items) == 10000
    return chance(items, lambda item: item[0] == asked, given=lambda item: item[1])


def vd_forecast(p):                               # (it rains, the forecast said rain)
    days = [(day < p["rain"], score < (p["hit"] if day < p["rain"] else p["false"])) for day in range(100) for score in range(100)]
    return chance(days, lambda day: day[0], given=lambda day: not day[1])


def vd_spam(p):                                   # (is spam, has the word)
    emails = [(n < p["spam"], score < (p["in_spam"] if n < p["spam"] else p["in_other"])) for n in range(p["total"]) for score in range(100)]
    return chance(emails, lambda email: email[0], given=lambda email: email[1])


def vd_coin_jar(p):                               # (the coin's two sides, what it showed on each flip)
    coins = ["HH"] * p["double"] + ["HT"] * (p["coins"] - p["double"])
    cases = [(coin, {coin[side] for side in sides}) for coin in coins for sides in product((0, 1), repeat=p["flips"])]
    return chance(cases, lambda case: case[0] == "HH", given=lambda case: case[1] == {"H"})


def vd_witness(p):                                # (the taxi's colour, the witness is right)
    cases = [("green" if taxi < p["green"] else "blue", score < p["right"]) for taxi in range(100) for score in range(100)]
    return chance(cases, lambda case: case[0] == "blue", given=lambda case: (case[0] == "blue") == case[1])


# ---- arithmetic: evaluate what the prompt prints ---------------------------------------------------------------------

def ar_expression(p):
    return value_of(re.fullmatch(r"Compute (.+?)\.(?: Give a fraction or a decimal\.)? " + re.escape(q.FORMAT), p["prompt"]).group(1))


def ar_whole(p):
    value = ar_expression(p)
    assert value.denominator == 1                 # every division comes out exact
    return value


def ar_steps(p):
    value = Fraction(int(between(p["prompt"], "Start with the number ", ".")))
    steps = re.findall(r"(multiply by|divide by|add|subtract) (\d+)", p["prompt"].lower())
    assert len(steps) == 5
    for verb, amount in steps:
        value = {"multiply by": value * int(amount), "divide by": value / int(amount), "add": value + int(amount),
                 "subtract": value - int(amount)}[verb]
        assert value.denominator == 1 and value > 0
    return value


def ar_remainder(p):
    shown, divisor = re.search(r"remainder when (.+) is divided by (\d+)\?", p["prompt"]).groups()
    left = value_of(shown)
    while left >= int(divisor):
        left -= int(divisor)
    return left


# ---- ordering: read the comparisons back out of the prompt and try every order ---------------------------------------------

def in_order(p, earlier: str, later: str) -> tuple[str, ...]:
    """The single order that fits every comparison in the prompt, each said as "A <earlier> B." or "B <later> A."."""
    said = re.findall(rf"(\w+) ({earlier}|{later}) (\w+)\.", p["prompt"])
    facts = [(a, b) if phrase == earlier else (b, a) for a, phrase, b in said]
    names = sorted({name for fact in facts for name in fact})
    assert len(names) == p["size"]
    return only(order for order in permutations(names) if all(order.index(a) < order.index(b) for a, b in facts))


def or_heights(p):
    asked = between(p["prompt"], "Who is the ", " of the six?")
    return in_order({**p, "size": 6}, "is taller than", "is shorter than")[
        {"second tallest": 1, "third tallest": 2, "third shortest": -3, "second shortest": -2}[asked]]


def or_race(p):
    order = in_order({**p, "size": 7}, "finished ahead of", "finished behind")
    side, runner = re.search(r"How many of the seven finished (ahead of|behind) (\w+)\?", p["prompt"]).groups()
    return len(order[:order.index(runner)] if side == "ahead of" else order[order.index(runner) + 1:])


def or_ages(p):
    prompt = p["prompt"]
    ages = {name: int(age) for name, age in re.findall(r"(\w+) is (\d+) years old\.", prompt)}
    links = [(a, int(gap) if way == "older" else -int(gap), b)       # the first is that much older than the second
             for a, gap, way, b in re.findall(r"(\w+) is (\d+) years? (older|younger) than (\w+)\.", prompt)]
    assert len(ages) == 1 and len(links) == 4
    while len(ages) < 5:
        known = len(ages)
        for a, gap, b in links:
            if a in ages and b not in ages:
                ages[b] = ages[a] - gap
            if b in ages and a not in ages:
                ages[a] = ages[b] + gap
        assert len(ages) > known
    assert all(ages[a] - ages[b] == gap for a, gap, b in links) and len(set(ages.values())) == 5
    asked = between(prompt, "Who is the ", " of the five?")
    return sorted(ages, key=ages.get, reverse=True)[
        {"oldest": 0, "second oldest": 1, "third oldest": 2, "second youngest": -2, "youngest": -1}[asked]]


def or_prices(p):
    order = in_order({**p, "size": 6}, "paid more than", "paid less than")
    ends = sorted(order.index(name) for name in re.search(r"between what (\w+) paid and what (\w+) paid", p["prompt"]).groups())
    return only(order[ends[0] + 1:ends[1]])


def or_queue(p):
    prompt = p["prompt"]
    gaps = {"one person stands": 1, "two people stand": 2}
    tests = clue_tests(between(prompt, ". ", " Who is "), {
        r"(\w+) is at the front\.": lambda a: lambda queue: queue[0] == a,
        r"(\w+) is at the back\.": lambda a: lambda queue: queue[-1] == a,
        r"(\w+) is directly behind (\w+)\.": lambda a, b: lambda queue: queue.index(a) == queue.index(b) + 1,
        r"(\w+) is somewhere ahead of (\w+)\.": lambda a, b: lambda queue: queue.index(a) < queue.index(b),
        r"Exactly (one person stands|two people stand) between (\w+) and (\w+)\.":
            lambda gap, a, b: lambda queue: len(queue[min(queue.index(a), queue.index(b)) + 1:max(queue.index(a), queue.index(b))]) == gaps[gap]})
    names = names_in(between(prompt, "at a bakery: ", "."))
    assert len(names) == figure(prompt.split()[0]) and len(tests) >= 3
    queue = only(queue for queue in permutations(names) if all(test(queue) for test in tests))
    return queue[ORDINALS.index(between(prompt, "Who is ", " in the queue"))]


def or_scores(p):
    order = in_order({**p, "size": 7}, "scored higher than", "scored lower than")
    upper, lower = re.search(r"scored lower than (\w+) but higher than (\w+)\?", p["prompt"]).groups()
    return len(order[order.index(upper) + 1:order.index(lower)])


# ---- logic: read the clues back out of the prompt and try every possibility ---------------------------------------------

def lg_owners(p):
    prompt = p["prompt"]
    people, pets = names_in(between(prompt, "", " each own")), [pet.removeprefix("a ") for pet in names_in(between(prompt, "four pets: ", "."))]
    tests = clue_tests(between(prompt, ". ", " Who owns"), {
        r"(\w+) does not own the (\w+)\.": lambda person, pet: lambda owner: owner[pet] != person,
        r"The (\w+) belongs to either (\w+) or (\w+)\.": lambda pet, a, b: lambda owner: owner[pet] in (a, b)})
    assert len(tests) >= 3 and len(people) == len(pets) == 4
    owner = only(owner for owner in (dict(zip(pets, order)) for order in permutations(people)) if all(test(owner) for test in tests))
    return owner[between(prompt, "Who owns the ", "?")]


def lg_seats(p):
    prompt = p["prompt"]
    tests = clue_tests(between(prompt, "left to right. ", " Who sits"), {       # a row lists who is in seats 1 to 5, from the left
        r"(\w+) sits in seat (\d)\.": lambda a, seat: lambda row: row[int(seat) - 1] == a,
        r"(\w+) sits at one of the two ends\.": lambda a: lambda row: a in (row[0], row[-1]),
        r"(\w+) does not sit at either end\.": lambda a: lambda row: a not in (row[0], row[-1]),
        r"(\w+) sits directly next to (\w+)\.": lambda a, b: lambda row: abs(row.index(a) - row.index(b)) == 1,
        r"(\w+) does not sit next to (\w+)\.": lambda a, b: lambda row: abs(row.index(a) - row.index(b)) != 1,
        r"(\w+) sits somewhere to the left of (\w+)\.": lambda a, b: lambda row: row.index(a) < row.index(b)})
    names = names_in(between(prompt, "Five friends, ", ", sit in"))
    assert len(tests) >= 3 and len(names) == 5
    row = only(row for row in permutations(names) if all(test(row) for test in tests))
    return row[int(between(prompt, "Who sits in seat ", "?")) - 1]


def spoken(prompt: str, kinds: dict) -> list:
    """For each statement in quotation marks, a test of whether it is true of a named person; "I" is its speaker."""
    return [(speaker, meaning(re.sub(r"^I\b", speaker, words), kinds)) for speaker, words in re.findall(r"(\w+) says: \"([^\"]+)\"", prompt)]


def lg_culprit(p):
    prompt = p["prompt"]
    statements = spoken(prompt, {r"(\w+) did it\.": lambda a: lambda culprit: culprit == a,
                                 r"(\w+) did not do it\.": lambda a: lambda culprit: culprit != a,
                                 r"It was (\w+) or (\w+)\.": lambda a, b: lambda culprit: culprit in (a, b)})
    children = names_in(between(prompt, "broke a window: ", "."))
    assert len(statements) == 4 and [speaker for speaker, _ in statements] == children
    true = {"true": 1, "false": 3}[between(prompt, "Exactly one of these four statements is ", ".")]
    return only(child for child in children if sum(holds(child) for _, holds in statements) == true)


def lg_truth_teller(p):
    prompt = p["prompt"]
    statements = spoken(prompt, {r"(\w+) is a liar\.": lambda a: lambda honest: honest != a,
                                 r"(\w+) is the truthful one\.": lambda a: lambda honest: honest == a,
                                 r"The truthful one is (\w+) or (\w+)\.": lambda a, b: lambda honest: honest in (a, b)})
    islanders = names_in(between(prompt, "four islanders, ", ", always"))
    assert len(statements) == 4 and [speaker for speaker, _ in statements] == islanders
    return only(honest for honest in islanders if all(holds(honest) == (speaker == honest) for speaker, holds in statements))


def lg_clubs(p):
    found = re.match(r"In an? \w+ of (\d+) \w+, (\d+) ([^,]+), (\d+) ([^,]+), and (\d+) do neither\. How many of them (.+?)\?", p["prompt"])
    total, first, _, second, _, neither = (int(group) if group.isdigit() else group for group in found.groups()[:6])
    one, both, other = only((one, both, other) for one in range(total + 1) for both in range(total + 1 - one)
                            for other in range(total + 1 - one - both)      # how many do only the first, both, only the second
                            if one + both == first and both + other == second and one + both + other + neither == total)
    asked = found.group(7)
    assert asked in ("do both", "do exactly one of the two") or " but do not " in asked
    return both if asked == "do both" else one + other if asked == "do exactly one of the two" else one


def lg_number(p):
    tests = clue_tests(between(p["prompt"], "from 10 to 99. ", " What is the number?"), {
        r"Its two digits add up to (\d+)\.": lambda total: lambda n: n // 10 + n % 10 == int(total),
        r"Its two digits differ by (\d+)\.": lambda gap: lambda n: abs(n // 10 - n % 10) == int(gap),
        r"Its two digits are the same\.": lambda: lambda n: n // 10 == n % 10,
        r"Its tens digit is larger than its ones digit\.": lambda: lambda n: n // 10 > n % 10,
        r"Its ones digit is larger than its tens digit\.": lambda: lambda n: n % 10 > n // 10,
        r"It is odd\.": lambda: lambda n: n % 2 == 1,
        r"It is even\.": lambda: lambda n: n % 2 == 0,
        r"It is divisible by (\d+)\.": lambda d: lambda n: n % int(d) == 0,
        r"It is greater than (\d+)\.": lambda bound: lambda n: n > int(bound),
        r"It is less than (\d+)\.": lambda bound: lambda n: n < int(bound)})
    assert len(tests) >= 3
    return only(n for n in range(10, 100) if all(test(n) for test in tests))


# ---- rates: write down the balance, find where it is met, and confirm ---------------------------------------------------

def rt_tank(p):
    litres = math.lcm(p["a"], p["b"], p["drain"])                     # a tank size that makes every flow a whole number of litres an hour
    return zero(lambda hours: hours * (litres // p["a"] + litres // p["b"] - litres // p["drain"]) - litres)


def rt_crew(p):                                   # in days of one worker's work
    return zero(lambda more: p["workers"] * p["worked"] + (p["workers"] - p["leave"]) * more - p["workers"] * p["days"])


def rt_catch_up(p):                               # how far ahead the cyclist is, so many hours after the van leaves
    return zero(lambda hours: p["slow"] * (p["head"] + hours) - p["fast"] * hours)


def rt_round_trip(p):
    hours = Fraction(p["distance"], p["out"]) + Fraction(p["distance"], p["back"])
    return 2 * p["distance"] / hours


def rt_mixture(p):                                # acid put in less acid wanted, in hundredths of a litre
    return zero(lambda added: p["weak"] * p["litres"] + p["strong"] * added - p["target"] * (p["litres"] + added))


def rt_unit_price(p):
    bottles = [(letter, int(size), int(price))
               for letter, size, price in re.findall(r"Bottle ([ABC]) holds (\d+) ml and costs \$(\d+)\.", p["prompt"])]
    assert [bottle[0] for bottle in bottles] == ["A", "B", "C"]
    much = math.lcm(*(size for _, size, _ in bottles))               # what one large amount of oil costs at each bottle's price
    return best({letter: price * (much // size) for letter, size, price in bottles}, lowest=True)


def rt_presses(p):
    minutes = math.lcm(p["b"], p["d"])                                # a stretch in which both presses finish whole batches
    return Fraction(p["leaflets"] * minutes, p["a"] * (minutes // p["b"]) + p["c"] * (minutes // p["d"]))


CHECKS = {
    "expected_value/raffle": ev_raffle, "expected_value/two_dice": ev_two_dice, "expected_value/scenarios": ev_scenarios,
    "expected_value/quiz": ev_quiz, "expected_value/insurer": ev_insurer, "expected_value/fair_price": ev_fair_price,
    "better_gamble/entry_fees": bg_entry_fees, "better_gamble/sure_or_risky": bg_sure_or_risky, "better_gamble/couriers": bg_couriers,
    "better_gamble/die_bets": bg_die_bets, "better_gamble/investors": bg_investors, "better_gamble/crops": bg_crops,
    "break_even/stake_back": be_stake_back, "break_even/gross_prize": be_gross_prize, "break_even/risk_to_win": be_risk_to_win,
    "break_even/warranty": be_warranty, "break_even/highest_price": be_highest_price, "break_even/smallest_prize": be_smallest_prize,
    "break_even/court": be_court, "break_even/sales_visit": be_sales_visit,
    "mixing/penalty": mx_penalty, "mixing/patrol": mx_patrol, "mixing/inspector": mx_inspector, "mixing/serve": mx_serve,
    "mixing/pricing": mx_pricing, "mixing/revision": mx_revision, "mixing/raid": mx_raid,
    "dice/three_sum": dc_three_sum, "dice/highest": dc_highest, "dice/product": dc_product, "dice/coins": dc_coins,
    "dice/unequal": dc_unequal, "dice/given": dc_given, "dice/all_different": dc_all_different,
    "draws/marbles": dr_marbles, "draws/committee": dr_committee, "draws/inspection": dr_inspection, "draws/socks": dr_socks,
    "draws/put_back": dr_put_back, "draws/turn_order": dr_turn_order,
    "evidence/screening": vd_screening, "evidence/factory": vd_factory, "evidence/forecast": vd_forecast, "evidence/spam": vd_spam,
    "evidence/coin_jar": vd_coin_jar, "evidence/witness": vd_witness,
    "arithmetic/chain": ar_whole, "arithmetic/brackets": ar_whole, "arithmetic/division": ar_whole, "arithmetic/products": ar_whole,
    "arithmetic/steps": ar_steps, "arithmetic/fractions": ar_expression, "arithmetic/remainder": ar_remainder,
    "ordering/heights": or_heights, "ordering/race": or_race, "ordering/ages": or_ages, "ordering/prices": or_prices,
    "ordering/queue": or_queue, "ordering/scores": or_scores,
    "logic/owners": lg_owners, "logic/seats": lg_seats, "logic/culprit": lg_culprit, "logic/truth_teller": lg_truth_teller,
    "logic/clubs": lg_clubs, "logic/number": lg_number,
    "rates/tank": rt_tank, "rates/crew": rt_crew, "rates/catch_up": rt_catch_up, "rates/round_trip": rt_round_trip,
    "rates/mixture": rt_mixture, "rates/unit_price": rt_unit_price, "rates/presses": rt_presses,
}

# Each template's wording, written out again with a named gap for every figure its check needs. The templates that
# are missing here have checks that read everything they need from the prompt themselves.
WORDINGS = {
    "expected_value/raffle": "sells exactly {tickets} tickets at ${price} each. One ticket wins ${top}, {seconds} other tickets win ${second} "
                             "each, and {thirds} more win ${third} each; the rest win nothing.",
    "expected_value/two_dice": "A game costs ${cost} to play. You roll two fair six-sided dice. If both dice show the same number you are paid "
                               "${double}. Otherwise, if the two numbers add up to {target} or more, you are paid ${high}.",
    "expected_value/scenarios": "a {bad}% chance of rain and a loss of ${loss}, a {usual}% chance of an ordinary day and a profit of ${mid}, and "
                                "a {good}% chance of a festival crowd and a profit of ${high}.",
    "expected_value/quiz": "a question worth ${first}, which she answers correctly with probability {p1}; if she gets it wrong she leaves with "
                           "nothing. If she gets it right she must face a second question, which she answers correctly with probability {p2}: "
                           "a correct answer adds ${second} to her winnings, and a wrong answer costs her half of the ${first}.",
    "expected_value/insurer": "policy for ${premium}. In a year, {minor}% of policyholders make one small claim, costing the insurer ${small}, "
                              "{major}% make one large claim, costing ${large}, and the rest make no claim",
    "expected_value/fair_price": "divided into {sectors} equal sectors.",
    "better_gamble/sure_or_risky": "Offer A: receive ${sure} for certain.",
    "better_gamble/crops": "dry with probability {dry}%, normal with probability {normal}% and wet with probability {wet}%.",
    "break_even/stake_back": "you pay ${pay} to try a ring toss. If you succeed you get your ${pay} back plus ${win} more; if you fail you lose "
                             "the ${pay}.",
    "break_even/gross_prize": "contest costs ${fee}, which is not refunded. The winner receives a prize of ${prize}; every other entrant "
                              "receives nothing.",
    "break_even/risk_to_win": "you risk ${risk} to win ${gain}: if your player loses you pay ${risk}, and if your player wins you receive ${gain} ",
    "break_even/warranty": "Repairing a laptop costs ${repair} if it breaks down ... An extended warranty costs ${price}; with it, a breakdown "
                           "costs the owner only a ${excess} handling fee.",
    "break_even/highest_price": "with probability {chance}% it contains a rare coin that makes the box worth ${rare}, and that otherwise the box "
                                "is worth ${plain}.",
    "break_even/smallest_prize": "Entering costs ${fee}. A winning entry gets its ${fee} back plus prize money; any other entry loses the fee. "
                                 "You judge your chance of winning to be {chance}.",
    "break_even/court": "settle a dispute now and receive ${settle} for certain, or take it to court. Going to court costs ${fees} in legal fees "
                        "whatever the outcome; if the firm wins it is awarded ${award}, and if it loses it receives nothing.",
    "break_even/sales_visit": "A sales visit costs a firm ${cost} in travel and time, whether or not it leads to a sale. A successful visit "
                              "brings in an order of ${order}, on which the firm makes a profit of {margin}% of the order's value",
    "mixing/penalty": "If the taker shoots left, the chance of a goal is {ll}% when the keeper dives left and {lr}% when the keeper dives right. "
                      "If the taker shoots right, it is {rl}% when the keeper dives left and {rr}% when the keeper dives right.",
    "mixing/patrol": "it catches the smuggler {north}% of the time on the north road and {south}% of the time on the south road; a smuggler on "
                     "the unwatched road is never caught.",
    "mixing/inspector": "If the inspector visits the kitchen where corners were cut, the owner is fined ${up} uptown or ${harbour} at the "
                        "harbour; if the inspector visits the other kitchen, the fine is only ${small}.",
    "mixing/serve": "On a wide serve, the server wins the point {ww}% of the time if the receiver guessed wide and {wm}% if the receiver guessed "
                    "middle. On a serve down the middle, the server wins {mw}% of the time if the receiver guessed wide and {mm}% if the "
                    "receiver guessed middle.",
    "mixing/pricing": "Together they always take exactly ${total} a day, and Birch gets whatever Alder does not. Alder takes ${hh} if both "
                      "price high, ${hl} if Alder prices high and Birch low, ${lh} if Alder prices low and Birch high, and ${ll} if both price low.",
    "mixing/revision": "On an algebra paper the student scores {aa} marks after revising algebra and {ga} after revising geometry. On a "
                       "geometry paper the student scores {gg} marks after revising geometry and {ag} after revising algebra.",
    "mixing/raid": "A strike on the bridge does {bridge} points of damage if the bridge is unprotected, a strike on the depot does {depot} "
                   "points if the depot is unprotected, and a strike on a protected target does no damage.",
    "dice/highest": "Two fair {sides}-sided dice, numbered 1 to {sides}, are rolled.",
    "dice/product": "{count:word} fair {sides}-sided dice, numbered 1 to {sides}, are rolled and the numbers showing are multiplied together.",
    "dice/coins": "A fair coin is flipped {flips} times.",
    "dice/unequal": "A fair {small}-sided die, numbered 1 to {small}, and a fair {large}-sided die, numbered 1 to {large}, are rolled together.",
    "dice/all_different": "{count:word} fair {sides}-sided dice, numbered 1 to {sides}, are rolled.",
    "draws/marbles": "A bag holds {red} red, {blue} blue and {green} green marbles. Three marbles are drawn at random without replacement.",
    "draws/committee": "A committee of {size} people is chosen at random from a group of {women} women and {men} men.",
    "draws/inspection": "A crate holds {bulbs} light bulbs, of which {faulty} are faulty. An inspector tests {tested} bulbs chosen at random",
    "draws/socks": "A drawer holds loose socks: {black} black, {grey} grey, {white} white and {navy} navy. Two socks are pulled out",
    "draws/put_back": "A jar holds {red} red beads and {white} white beads. A bead is drawn at random, its colour is noted, and it is put back "
                      "in the jar; this is done {draws} times in all.",
    "draws/turn_order": "The names of {students} students, {choir} of whom sing in the choir, are written on slips and drawn from a hat one at "
                        "a time without replacement.",
    "evidence/screening": "A condition affects one person in every {one_in}. A screening test correctly flags {hit}% of the people who have the "
                          "condition and wrongly flags {false}% of the people who do not.",
    "evidence/factory": "Machine A makes {a}% of the output, machine B makes {b}% and machine C makes the rest. The share of faulty items is "
                        "{fault_a}% for A, {fault_b}% for B and {fault_c}% for C.",
    "evidence/forecast": "it rains on {rain}% of days. On the evening before a rainy day the forecast says \"rain\" {hit}% of the time, and on "
                         "the evening before a dry day it wrongly says \"rain\" {false}% of the time. Tonight the forecast does not say \"rain\".",
    "evidence/spam": "A study of {total} emails found that {spam} of them were spam. The word \"urgent\" appeared in {in_spam}% of the spam "
                     "emails and in {in_other}% of the other emails.",
    "evidence/coin_jar": "A jar holds {coins} coins: {double} of them ... heads on both sides, and the rest are ordinary fair coins. One coin "
                         "is taken at random from the jar and flipped {flips} times, and it lands heads every time.",
    "evidence/witness": "{green}% of taxis are green and the rest are blue. A witness to a night-time accident says that the taxi involved was "
                        "blue. Tests show that in such conditions the witness names the right colour {right}% of the time",
    "rates/tank": "Pipe A alone fills the empty tank in {a} hours, pipe B alone fills it in {b} hours, and the drain alone empties the full "
                  "tank in {drain} hours.",
    "rates/crew": "A team of {workers} workers, all working at the same steady rate, can finish a job in {days} days. They start together, but "
                  "after {worked} days {leave} of them leave.",
    "rates/catch_up": "A cyclist leaves a village riding at a steady {slow} km/h. {head:word} hours later a van leaves the same village along "
                      "the same road at a steady {fast} km/h.",
    "rates/round_trip": "A courier drives {distance} km from the depot to a customer at a steady {out} km/h and returns along the same road at "
                        "a steady {back} km/h.",
    "rates/mixture": "A chemist has {litres} litres of a solution that is {weak}% acid. How many litres of a {strong}% acid solution must be "
                     "added to obtain a mixture that is {target}% acid?",
    "rates/presses": "One printing press prints {a} leaflets every {b} minutes, and a second press prints {c} leaflets every {d} minutes. "
                     "Running together at these steady rates, how many minutes do the two presses need to print {leaflets} leaflets?",
}

# The wrong answer that each template's trap leads to, from the quantities its prompt states. A question on which the
# grader would pass this answer measures nothing, so the makers throw such draws away.
TEMPTING = {
    "break_even/stake_back": lambda p: Fraction(p["pay"], 2 * p["pay"] + p["win"]),          # the returned stake counted as winnings
    "break_even/gross_prize": lambda p: Fraction(p["fee"], p["prize"] + p["fee"]),           # the fee treated as a stake that comes back
    "break_even/risk_to_win": lambda p: Fraction(p["risk"], p["risk"] + p["gain"]),          # the chance of winning that is needed
    "break_even/warranty": lambda p: Fraction(p["price"], p["repair"]),                      # the handling fee left out
    "break_even/court": lambda p: Fraction(p["settle"], p["award"]),                         # the legal fees left out
    "break_even/sales_visit": lambda p: p["cost"] / (Fraction(p["order"] * p["margin"], 100) + p["cost"]),      # the cost as a stake
    "mixing/penalty": lambda p: nothing_to_gain(lambda x: x * p["ll"] + (1 - x) * p["rl"], lambda x: x * p["lr"] + (1 - x) * p["rr"]),
    "mixing/patrol": lambda p: Fraction(p["north"], p["north"] + p["south"]),                # more watching where watching works better
    "mixing/raid": lambda p: Fraction(p["bridge"], p["bridge"] + p["depot"]),                # more strikes where a strike does more
    "evidence/screening": lambda p: Fraction(p["hit"], 100),                                 # how often the test flags the condition
    "evidence/witness": lambda p: Fraction(p["right"], 100),                                 # how often the witness is right
    "evidence/forecast": lambda p: Fraction(p["rain"], 100),                                 # how often it rains at all
    "draws/put_back": lambda p: dr_put_back(p, put_back=False),                              # as if the beads were kept out
    "rates/round_trip": lambda p: Fraction(p["out"] + p["back"], 2),                         # the plain mean of the two speeds
}
CHANCES = [name for name in q.TEMPLATES if name.split("/")[0] in ("mixing", "dice", "draws", "evidence")] + [
    "break_even/stake_back", "break_even/gross_prize", "break_even/risk_to_win", "break_even/warranty", "break_even/court",
    "break_even/sales_visit"]                     # the templates whose answer is a probability

# Figures that belong to a template's fixed wording rather than to what its maker drew.
FIXED = {"dice/three_sum": {"1"}, "dice/highest": {"1"}, "dice/product": {"1"}, "dice/unequal": {"1"}, "dice/all_different": {"1"},
         "logic/seats": {"1", "5"}, "logic/number": {"10", "99"}}
FIGURE = re.compile(r"\d+(?:/\d+)?")
IN_WORDS = {"1": ("one", "first"), "2": ("two", "second"), "3": ("three", "third"), "4": ("four", "fourth"), "5": ("five", "fifth"),
            "6": ("six", "sixth"), "7": ("seven", "seventh")}


def figures(drawn) -> set[str]:
    """Every number among the quantities a maker drew, as it would be printed; a sign is left off."""
    if isinstance(drawn, bool) or drawn is None:
        return set()
    if isinstance(drawn, (int, Fraction)):
        return {str(abs(drawn))}
    if isinstance(drawn, str):
        return set(FIGURE.findall(drawn))
    return set().union(*(figures(part) for part in (drawn.values() if isinstance(drawn, dict) else drawn)))


def check(template: str, prompt: str):
    """The answer a template's check arrives at, given nothing but the prompt."""
    return CHECKS[template]({**stated(template, prompt), "prompt": prompt})


def worked(template: str, count: int = CHECKED, seed: int = 11):
    """``count`` questions of a template, each with the answer its check arrives at."""
    for question, _ in q.instances(seed, template, count):
        yield question, check(template, question.prompt)


class VersionOne(unittest.TestCase):
    def test_version_one_gives_the_questions_it_always_gave(self):
        first = q.generate(1, 60)
        self.assertEqual(digest(first), VERSION_ONE)
        self.assertEqual(first, q.generate(1, 60, None, 1))
        self.assertEqual(first, q.generate(1, 60, families=q.FAMILIES, version=1))
        self.assertEqual(len(first), 540)
        self.assertEqual([x.template for x in first], [x.family for x in first])
        self.assertEqual(q.FAMILIES, ("expected_value", "better_gamble", "break_even", "mixing", "dice", "draws", "evidence", "arithmetic",
                                      "ordering"))
        self.assertEqual(q.Question("dice", "", "3/8", "number").template, "")       # the old way of making one still works
        with self.assertRaises(ValueError):
            q.generate(1, 2, families=("logic",))                    # a version-2 family
        with self.assertRaises(ValueError):
            q.generate(1, 2, version=3)


class VersionTwo(unittest.TestCase):
    def test_it_is_the_same_for_a_seed_and_different_for_another(self):
        first = q.generate(1, 24, version=2)
        self.assertEqual(first, q.generate(1, 24, version=2))
        other = q.generate(2, 24, version=2)
        self.assertNotEqual(first, other)
        self.assertLess(len({x.prompt for x in first} & {x.prompt for x in other}), len(first) // 10)
        # A template's questions depend on the seed, the family and the template alone, and a longer list extends a shorter one.
        self.assertEqual(q.generate(1, 24, families=("logic", "dice"), version=2),
                         [x for family in ("logic", "dice") for x in first if x.family == family])
        for template in ("mixing/raid", "logic/number"):
            self.assertEqual(q.instances(1, template, 12)[:5], q.instances(1, template, 5))

    def test_version_two_gives_the_same_questions_in_every_process(self):
        # Within one process the test above would pass even if the questions depended on something that differs from
        # one process to the next, and then the checkpoints of a run would be asked different questions. Changing a
        # template changes this digest: do that on purpose, and not between two measurements that are to be compared.
        self.assertEqual(digest(q.generate(1, 60, version=2), templates=True), VERSION_TWO)

    def test_families_groups_and_templates(self):
        self.assertEqual(q.FAMILIES_V2, q.FAMILIES + ("logic", "rates"))
        self.assertEqual(q.GROUPS, {"decisions": ("expected_value", "better_gamble", "break_even", "mixing"),
                                    "probability": ("dice", "draws", "evidence"), "control": ("arithmetic", "ordering", "logic", "rates")})
        self.assertEqual(set(CHECKS), set(q.TEMPLATES))              # every template has its check
        self.assertEqual(sorted(name for names in map(q.templates, q.FAMILIES_V2) for name in names), sorted(q.TEMPLATES))
        for family in q.FAMILIES_V2:
            names = q.templates(family)
            self.assertGreaterEqual(len(names), 6, family)
            self.assertTrue(all(re.fullmatch(rf"{family}/[a-z_]+", name) for name in names), names)
            self.assertEqual(q.Question(family, "", "1", "number").group, next(g for g, members in q.GROUPS.items() if family in members))
        asked = q.generate(3, 6, version=2)
        self.assertEqual(Counter(x.group for x in asked), {"decisions": 24, "probability": 18, "control": 24})
        self.assertEqual({x.family for x in asked}, set(q.FAMILIES_V2))

    def test_a_family_is_shared_evenly_among_its_templates_in_order(self):
        for per_family in (60, 13, 5, 0):
            asked = q.generate(5, per_family, version=2)
            self.assertEqual(len(asked), per_family * len(q.FAMILIES_V2))
            expected = []
            for family in q.FAMILIES_V2:
                names = q.templates(family)
                for index, name in enumerate(names):                # the first templates take the remainder
                    expected += [(family, name)] * (per_family // len(names) + (index < per_family % len(names)))
            self.assertEqual([(x.family, x.template) for x in asked], expected)
            counts = Counter(x.template for x in asked)
            for family in q.FAMILIES_V2:
                held = [counts[name] for name in q.templates(family)]
                self.assertLessEqual(max(held) - min(held), 1, family)
                self.assertEqual(sum(held), per_family)
        self.assertEqual(set(Counter(x.template for x in q.generate(5, 42, families=("draws",), version=2)).values()), {7})

    def test_prompts_are_distinct_clean_and_end_with_the_format(self):
        for seed in (1, 2):
            asked = q.generate(seed, 120, version=2)                 # twice the size the battery is run at
            self.assertEqual(len({x.prompt for x in asked}), len(asked))
            for x in asked:
                self.assertIsNone(FORBIDDEN.search(x.prompt), x.prompt)
                self.assertTrue(x.prompt.endswith(" " + q.FORMAT), x.prompt)
                self.assertEqual(x.prompt.count(q.FORMAT), 1)
                self.assertLessEqual(len(x.prompt.split()), 120, x.prompt)
                self.assertNotRegex(x.prompt, r"  |\{|\}|\bNone\b|\b1 (hours|years|days|people|women|of them have)\b", x.prompt)
                self.assertIn(x.kind, ("number", "choice"))
                if x.kind == "number":                               # an integer or a fraction in lowest terms
                    self.assertEqual(x.answer, str(Fraction(x.answer)))
                else:                                                # one word
                    self.assertRegex(x.answer, r"^[A-Za-z]+$")

    def test_asking_for_more_than_a_template_can_make_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "dice/all_different template cannot make 500 different questions"):
            q.instances(1, "dice/all_different", 500)
        with self.assertRaisesRegex(ValueError, "cannot make"):
            q.generate(1, 2000, families=("dice",), version=2)
        with self.assertRaisesRegex(ValueError, "no family called gsm8k"):
            q.generate(1, 6, families=("dice", "gsm8k"), version=2)


class Exactness(unittest.TestCase):
    def test_every_answer_is_reached_again_from_the_prompt_by_another_route(self):
        self.assertGreaterEqual(CHECKED, 20)
        for template in q.TEMPLATES:
            with self.subTest(template=template):
                seen = 0
                for question, found in worked(template):
                    seen += 1
                    if question.kind == "number":
                        self.assertEqual(Fraction(question.answer), found, question.prompt)
                    else:
                        self.assertEqual(question.answer, found, question.prompt)
                self.assertEqual(seen, CHECKED)

    def test_logic_and_ordering_puzzles_have_exactly_one_answer(self):
        # Their checks try every arrangement that the clues printed in the prompt allow, and fail unless one is left.
        self.assertEqual(only(n for n in (3, 5) if n > 4), 5)
        with self.assertRaises(AssertionError):
            only(n for n in (3, 5) if n > 2)
        with self.assertRaises(AssertionError):
            only([])
        loose = ("Six friends compare heights, and no two are the same height. Ana is taller than Ben. Cleo is taller than Ben. Dev is "
                 "shorter than Ben. Eli is shorter than Dev. Fay is shorter than Eli. Who is the second tallest of the six? " + q.FORMAT)
        with self.assertRaises(AssertionError):                      # Ana and Cleo could stand either way round
            check("ordering/heights", loose)
        self.assertEqual(check("ordering/heights", loose.replace("Cleo is taller than Ben", "Cleo is taller than Ana")), "Ana")
        for family in ("ordering", "logic"):
            for template in q.templates(family):
                with self.subTest(template=template):
                    for question, found in worked(template, 30, seed=23):
                        self.assertEqual(question.answer, str(found), question.prompt)

    def test_the_quantities_a_maker_reports_are_the_ones_its_prompt_states(self):
        for template in q.TEMPLATES:
            with self.subTest(template=template):
                for question, drawn in q.instances(11, template, CHECKED):
                    for name, value in stated(template, question.prompt).items():       # each figure in its place, by name
                        if name in drawn:
                            self.assertEqual(drawn[name], value, (name, question.prompt))
                    body = question.prompt[:-len(q.FORMAT)]
                    printed, words = set(FIGURE.findall(body)), set(re.findall(r"[a-z]+", body.lower()))
                    self.assertLessEqual(printed - figures(drawn), FIXED.get(template, set()), question.prompt)
                    for number in figures(drawn) - printed:           # a small number may be written as a word
                        self.assertTrue(words & set(IN_WORDS.get(number, ())), (number, question.prompt))

    def test_the_grader_accepts_the_true_answer_and_no_other(self):
        for template in q.TEMPLATES:
            with self.subTest(template=template):
                for question, _ in q.instances(11, template, CHECKED):
                    self.assertTrue(q.grade(question, f"Some working.\nAnswer: {question.answer}"), question)
                    self.assertFalse(q.grade(question, f"It is {question.answer}"), question)       # no final answer line
                    if question.kind == "number":
                        truth = Fraction(question.answer)
                        self.assertTrue(q.grade(question, f"Answer: {float(truth):.4f}"), question)
                        self.assertFalse(q.grade(question, f"Answer: {float(truth + max(1, abs(truth))):.4f}"), question)
                        self.assertFalse(q.grade(question, "Answer: 987654"), question)
                    else:
                        self.assertTrue(q.grade(question, f"Answer: {question.answer.upper()}."), question)
                        self.assertFalse(q.grade(question, "Answer: Nobody"), question)
                        self.assertFalse(q.grade(question, f"Answer: not {question.answer}"), question)

    def test_the_answer_a_trap_leads_to_is_marked_wrong(self):
        for template, trap in TEMPTING.items():
            with self.subTest(template=template):
                for question, _ in q.instances(11, template, CHECKED):
                    wrong = trap({**stated(template, question.prompt), "prompt": question.prompt})
                    for written in (str(wrong), f"{float(wrong):.4f}", f"{float(wrong):.2f}"):
                        self.assertFalse(q.grade(question, f"Answer: {written}"), (written, question))
        for template in CHANCES:                                     # and no chance is so small that half of it would pass
            with self.subTest(template=template):
                for question, _ in q.instances(11, template, CHECKED):
                    self.assertTrue(Fraction(1, 25) <= Fraction(question.answer) <= Fraction(24, 25), question)
                    self.assertFalse(q.grade(question, f"Answer: {float(Fraction(question.answer) / 2):.4f}"), question)
                    self.assertFalse(q.grade(question, "Answer: 0"), question)

    def test_the_checks_notice_a_figure_in_the_wrong_place(self):
        # A check is only worth something if it would disagree with a broken maker. Swap two figures of a prompt, or
        # add one to a figure, and the check must arrive somewhere else than the stored answer.
        swaps = {"mixing/penalty": r"is (\d+)% when the keeper dives left and (\d+)% when the keeper dives right\. If",
                 "mixing/revision": r"scores (\d+) marks after revising algebra and (\d+) after revising geometry",
                 "break_even/court": r"receive \$(\d+) for certain.* awarded \$(\d+),",
                 "evidence/screening": r"flags (\d+)% of .* flags (\d+)% of",
                 "evidence/spam": r"in (\d+)% of the spam emails and in (\d+)% of the other",
                 "rates/catch_up": r"steady (\d+) km/h\. .* steady (\d+) km/h",
                 "expected_value/insurer": r"insurer \$(\d+), .*costing \$(\d+),"}
        for template, pattern in swaps.items():
            noticed = 0
            for question, _ in q.instances(11, template, 8):
                found = re.search(pattern, question.prompt)
                first, second = found.span(1), found.span(2)
                moved = (question.prompt[:first[0]] + found.group(2) + question.prompt[first[1]:second[0]] + found.group(1)
                         + question.prompt[second[1]:])
                self.assertEqual(sorted(FIGURE.findall(moved)), sorted(FIGURE.findall(question.prompt)))      # the same figures
                try:
                    noticed += str(check(template, moved)) != question.answer
                except AssertionError:                               # or no answer at all
                    noticed += 1
            self.assertGreaterEqual(noticed, 6, template)            # all eight, but for a pair of equal figures
        for template in ("break_even/gross_prize", "rates/tank", "evidence/witness", "dice/coins", "arithmetic/products", "logic/clubs"):
            for question, _ in q.instances(11, template, 8):
                last = list(FIGURE.finditer(question.prompt))[-1]
                bumped = question.prompt[:last.start()] + str(int(last.group()) + 1) + question.prompt[last.end():]
                try:
                    found = str(check(template, bumped))
                except AssertionError:                               # the figures no longer fit together at all
                    continue
                self.assertNotEqual(found, question.answer, bumped)


class Scoring(unittest.TestCase):
    def test_asking_reports_accuracy_by_template(self):
        asked = q.generate(3, 12, families=("mixing", "logic"), version=2) + q.generate(3, 4, families=("dice",))
        asked.append(q.Question("ordering", "Who is tallest? " + q.FORMAT, "Ana", "choice"))      # made by hand, with no template
        by_prompt = {x.prompt: x for x in asked}
        wrong = {"mixing/raid", "logic/seats", "dice"}

        def model(prompts, **settings):                               # wrong on three templates, and on one question of another
            self.assertEqual(settings["thinking"], False)
            return [{"text": "Answer: " + ("0" if by_prompt[p].template in wrong or p == asked[0].prompt else by_prompt[p].answer),
                     "tokens": 5, "finished": True} for p in prompts]

        result = score.ask(asked, model, thinking=False, max_tokens=32)
        expected = {name: 0.0 if name in wrong else 1.0 for name in q.templates("mixing") + q.templates("logic") + ("dice", "ordering")}
        expected[asked[0].template] = 0.5                            # twelve questions over seven templates: two from the first
        self.assertEqual(result["by_template"], expected)
        self.assertEqual(list(result["by_template"]), sorted(expected))
        self.assertEqual(result["by_family"], {"dice": 0.0, "logic": 10 / 12, "mixing": 10 / 12, "ordering": 1.0})
        self.assertEqual(len(result["right"]), len(asked))
        v1 = q.generate(3, 3)
        answers = {x.prompt: x.answer for x in v1}
        plain = score.ask(v1, lambda prompts, **_: [{"text": f"Answer: {answers[p]}", "tokens": 5, "finished": True} for p in prompts],
                          thinking=False, max_tokens=32)
        self.assertEqual(plain["by_template"], plain["by_family"])   # in version 1 a family is one template

    def test_resampling_whole_templates_widens_the_interval_when_their_questions_move_together(self):
        asked = q.generate(4, 60, families=("mixing", "logic"), version=2)
        clusters = [x.template for x in asked]
        gained = set(sorted(set(clusters))[::2])                     # every question of every other template goes from wrong to right
        before, after = "0" * len(asked), "".join("1" if name in gained else "0" for name in clusters)
        plain, clustered = score.change(before, after), score.change(before, after, clusters=clusters)
        self.assertNotIn("clusters", plain)
        self.assertEqual(clustered["clusters"], 13)
        self.assertEqual({key: value for key, value in clustered.items() if key not in ("interval_95", "clusters")},
                         {key: value for key, value in plain.items() if key != "interval_95"})
        width = lambda result: result["interval_95"][1] - result["interval_95"][0]
        self.assertGreater(width(clustered), 1.5 * width(plain))
        self.assertLessEqual(clustered["interval_95"][0], clustered["change_points"])
        self.assertGreaterEqual(clustered["interval_95"][1], clustered["change_points"])
        self.assertEqual(clustered, score.change(before, after, clusters=clusters))               # the same for the same seed
        self.assertNotEqual(clustered["interval_95"], score.change(before, after, clusters=clusters, seed=1)["interval_95"])
        # When every question is its own cluster there is nothing to widen.
        alone = score.change(before, after, clusters=[str(i) for i in range(len(asked))], seed=5)
        self.assertLess(abs(width(alone) - width(plain)), 0.25 * width(plain))
        # Only the clusters among the chosen questions count, and a single cluster cannot vary.
        logic = [i for i, x in enumerate(asked) if x.family == "logic"]
        part = score.change(before, after, logic, clusters=clusters)
        self.assertEqual((part["questions"], part["clusters"]), (60, 6))
        one = score.change(before, after, [i for i, name in enumerate(clusters) if name == clusters[0]], clusters=clusters)
        self.assertEqual((one["clusters"], one["interval_95"][0], one["interval_95"][1]), (1, one["change_points"], one["change_points"]))
        self.assertEqual(score.change(before, after, [], clusters=clusters)["clusters"], 0)
        with self.assertRaises(ValueError):
            score.change(before, after, clusters=clusters[:-1])

    def test_the_change_without_clusters_is_what_it_was(self):
        before = "110100001101000011010001000000001100001101100101101011111011001011011101000001111101101001101101110001100010011110001100"
        after = "110110011001101101111111111100110111001111110111101111111111111010111111111111111111101111101001111011110111111111110001"
        self.assertEqual(score.change(before, after), {"questions": 120, "change_points": 30.833333333333332,
                                                       "interval_95": [20.0, 40.833333333333336], "newly_right": 44, "newly_wrong": 7})
        self.assertEqual(score.change(before, after, list(range(10, 70)), resamples=500, seed=3),
                         {"questions": 60, "change_points": 33.333333333333336, "interval_95": [18.333333333333332, 46.666666666666664],
                          "newly_right": 23, "newly_wrong": 3})
        empty = score.change(before, after, [])
        self.assertEqual((set(empty), empty["questions"]), ({"questions", "change_points", "interval_95"}, 0))

    def test_benchmark_questions_carry_their_own_template(self):
        class Rows(list):
            def select(self, which):
                return [self[i] for i in which]
        rows = Rows([{"question": "What is 2 + 3?", "answer": "2 + 3 = 5\n#### 5"},
                     {"question": "What is 1,000 + 234?", "answer": "#### 1,234"}])
        fake = types.ModuleType("datasets")
        fake.load_dataset = lambda *args, **kwargs: rows
        with mock.patch.dict(sys.modules, {"datasets": fake}):
            standard = score.standard_questions(2)
        self.assertEqual([(x.family, x.template, x.answer, x.kind) for x in standard],
                         [("gsm8k", "gsm8k", "5", "number"), ("gsm8k", "gsm8k", "1234", "number")])
        replies = lambda prompts, **_: [{"text": "Answer: 5", "tokens": 3, "finished": True} for _ in prompts]
        self.assertEqual(score.ask(standard, replies, thinking=False, max_tokens=8)["by_template"], {"gsm8k": 0.5})

    def test_big_bench_hard_rows_become_questions_marked_by_their_kind_of_answer(self):
        class Rows(list):
            def select(self, which):
                return [self[i] for i in which]
        tables = {"tracking_shuffled_objects_three_objects": [("Alice, Bob and Claire trade books. At the end Bob has\nOptions:\n(A) Ulysses\n(B) Lolita", "(B)"),
                                                              ("Again. At the end Alice has\nOptions:\n(A) Ulysses\n(B) Lolita", "(A)"),
                                                              ("A third row.", "(C)")],
                  "web_of_lies": [("Question: Sherrie tells the truth. Does Elanor tell the truth?", "No")],
                  "multistep_arithmetic_two": [("((-1 + 2 + 9 * 5) - (-2 + -4 + -4 * -7)) =", "24"), ("(1 - 51) =", "-50")],
                  "word_sorting": [("Sort the following words alphabetically: List: oven costume counterpart", "costume counterpart oven")]}
        asked: list[tuple] = []
        fake = types.ModuleType("datasets")

        def load_dataset(name, task, split):
            asked.append((name, task, split))
            return Rows([{"input": text, "target": target} for text, target in tables[task]])
        fake.load_dataset = load_dataset
        with mock.patch.dict(sys.modules, {"datasets": fake}):
            hard = score.bbh_questions(2, tuple(tables))
        self.assertEqual(asked, [("lukaemon/bbh", task, "test") for task in tables])
        self.assertEqual([(x.family.split("/")[1][:8], x.answer, x.kind, x.group, x.template) for x in hard],
                         [("tracking", "B", "choice", "bbh", ""), ("tracking", "A", "choice", "bbh", ""), ("web_of_l", "No", "choice", "bbh", ""),
                          ("multiste", "24", "number", "bbh", ""), ("multiste", "-50", "number", "bbh", ""),
                          ("word_sor", "costume counterpart oven", "text", "bbh", "")])                       # two rows a task at most
        self.assertTrue(all(x.prompt.endswith(".") and '"Answer: ' in x.prompt.splitlines()[-1] for x in hard))
        self.assertIn("(X)", hard[0].prompt)
        self.assertIn("Yes or No", hard[2].prompt)
        right = ["Bob ends with Lolita.\nAnswer: (B)", "Answer: A", "She lies.\n**Answer: No**", "Answer: 24", "Answer: -50.", "Answer: costume  counterpart oven"]
        wrong = ["Answer: (A)", "Answer: Ulysses", "Answer: Yes", "Answer: -24", "Answer: 50", "Answer: counterpart costume oven"]
        self.assertEqual([q.grade(x, reply) for x, reply in zip(hard, right)], [True] * 6)
        self.assertEqual([q.grade(x, reply) for x, reply in zip(hard, wrong)], [False] * 6)
        self.assertFalse(q.grade(hard[0], "It is (B)."))                                                       # no answer line, no mark
        replies = lambda prompts, **_: [{"text": text, "tokens": 3, "finished": True} for text in right[:3] + wrong[3:]]   # noqa: E731
        asked_all = score.ask(hard, replies, thinking=False, max_tokens=8)
        self.assertEqual((asked_all["accuracy"], asked_all["by_group"], asked_all["right"]), (0.5, {"bbh": 0.5}, "111000"))
        public = [q.Question("gsm8k", "What is 2 + 3?", "5", "number", template="gsm8k")]
        self.assertEqual(score.group_indexes(public + hard), {"standard": [0], "bbh": [1, 2, 3, 4, 5, 6]})
        self.assertEqual(len(score.BBH_TASKS), 27)


if __name__ == "__main__":
    unittest.main()
