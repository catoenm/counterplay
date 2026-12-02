"""Generated questions with exact answers, in families that sit at different distances from a betting game.

None of them mentions cards, pots or betting. They are grouped by how far they are from what a betting game
teaches:

    decisions     choosing under uncertainty: expected value, which gamble is better, break-even odds,
                  unexploitable mixing in a two-choice game
    probability   computing a probability: dice, draws without replacement, updating on evidence
    control       nothing to do with chance: multi-step arithmetic, ordering puzzles, and in version 2 small
                  deduction puzzles and rate problems

``generate(seed, per_family)`` is deterministic, so the same questions can be asked at every checkpoint of a
run and across runs. ``grade`` reads the last "Answer:" line of a reply.

Version 1 has one wording per family, so the questions of a family share one trap, a model's answers to them
move together, and the family behaves like a single measurement. Version 2 (``generate(..., version=2)``) gives
every family several templates that differ in story, in what is asked for and in the trap; ``Question.template``
says which one a question came from, so that a comparison can resample templates rather than questions.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import permutations
import math
import random
import re

FAMILIES = ("expected_value", "better_gamble", "break_even", "mixing", "dice", "draws", "evidence", "arithmetic", "ordering")
FAMILIES_V2 = FAMILIES + ("logic", "rates")
GROUPS = {"decisions": ("expected_value", "better_gamble", "break_even", "mixing"),
          "probability": ("dice", "draws", "evidence"),
          "control": ("arithmetic", "ordering", "logic", "rates")}
FORMAT = 'Finish with a line of the form "Answer: X".'


@dataclass(frozen=True)
class Question:
    family: str
    prompt: str
    answer: str            # a number as a fraction "3/8" or integer "42", or a word for choices
    kind: str              # "number", "choice" (the answer's first word is what counts) or "text" (the whole answer, as written)
    template: str = ""     # the wording it came from: the family in version 1, "family/name" in version 2

    @property
    def group(self) -> str:
        if self.family == "gsm8k":
            return "standard"
        if self.family.startswith("bbh/"):
            return "bbh"
        return next(group for group, names in GROUPS.items() if self.family in names)


def _number(value: Fraction | int) -> str:
    value = Fraction(value)
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def _expected_value(rng: random.Random) -> Question:
    weights = rng.sample([(1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 10)], 2)
    p1, p2 = Fraction(*weights[0]), Fraction(*weights[1])
    prizes = [rng.choice([6, 10, 12, 20, 30, 60]), rng.choice([3, 5, 15, 24, 40])]
    cost = rng.choice([2, 3, 4, 5, 6])
    value = p1 * prizes[0] + p2 * prizes[1] - cost
    return Question("expected_value",
                    f"A raffle ticket costs ${cost}. With probability {p1} it pays ${prizes[0]}, with probability {p2} it pays "
                    f"${prizes[1]}, and otherwise it pays nothing (the two prizes cannot both happen). What is the expected "
                    f"profit, in dollars, from buying one ticket? Give a fraction or a decimal; a loss is negative. {FORMAT}",
                    _number(value), "number")


def _better_gamble(rng: random.Random) -> Question:
    while True:
        a = (Fraction(rng.randint(1, 9), 10), rng.choice([10, 20, 30, 40, 50, 80, 100]))
        b = (Fraction(rng.randint(1, 9), 10), rng.choice([10, 20, 30, 40, 50, 80, 100]))
        if a[0] * a[1] != b[0] * b[1] and a != b and (a[0] - b[0]) * (a[1] - b[1]) < 0:      # neither is better on both counts
            break
    best = "A" if a[0] * a[1] > b[0] * b[1] else "B"
    return Question("better_gamble",
                    f"Option A pays ${a[1]} with probability {float(a[0]):.1f} and nothing otherwise. Option B pays ${b[1]} with "
                    f"probability {float(b[0]):.1f} and nothing otherwise. Which option has the higher expected payout, A or B? {FORMAT}",
                    best, "choice")


def _break_even(rng: random.Random) -> Question:
    pay, win = rng.randint(1, 12), rng.randint(2, 24)
    return Question("break_even",
                    f"A stall offers this deal: you pay ${pay} to try a challenge. If you succeed you get your ${pay} back plus "
                    f"${win} more; if you fail you lose the ${pay}. What is the smallest probability of success at which taking "
                    f"the deal does not lose money on average? Give a fraction or a decimal. {FORMAT}",
                    _number(Fraction(pay, pay + win)), "number")


def _mixing(rng: random.Random) -> Question:
    # A kicker scores with probability a if the keeper guesses wrong on the left, b on the right, and c, d when guessed right.
    while True:
        wrong_left, wrong_right = rng.choice([80, 90, 100]), rng.choice([70, 80, 90, 100])
        right_left, right_right = rng.choice([20, 30, 40, 50]), rng.choice([10, 20, 30, 40, 50])
        # Kicker's left probability p makes the keeper indifferent: p*right_left + (1-p)*wrong_right = p*wrong_left + (1-p)*right_right
        denominator = (wrong_left - right_left) + (wrong_right - right_right)
        p = Fraction(wrong_right - right_right, denominator)
        if 0 < p < 1 and p != Fraction(1, 2):
            break
    return Question("mixing",
                    "A penalty taker shoots left or right, and the goalkeeper dives left or right at the same moment. "
                    f"If the taker shoots left, the chance of a goal is {right_left}% when the keeper dives left and {wrong_left}% when "
                    f"the keeper dives right. If the taker shoots right, it is {wrong_right}% when the keeper dives left and "
                    f"{right_right}% when the keeper dives right. The taker wants a fixed probability of shooting left such that the "
                    "keeper gains nothing by favouring either side. What probability of shooting left achieves that? "
                    f"Give a fraction or a decimal. {FORMAT}",
                    _number(p), "number")


def _dice(rng: random.Random) -> Question:
    shape = rng.randrange(4)
    if shape == 0:
        target, how = rng.randint(4, 11), rng.choice(["at least", "at most", "exactly"])
        test = {"at least": lambda t: t >= target, "at most": lambda t: t <= target, "exactly": lambda t: t == target}[how]
        ways = sum(1 for a in range(1, 7) for b in range(1, 7) if test(a + b))
        return Question("dice", f"Two fair six-sided dice are rolled. What is the probability that their sum is {how} {target}? "
                                f"Give a fraction or a decimal. {FORMAT}", _number(Fraction(ways, 36)), "number")
    if shape == 1:
        rolls, face = rng.randint(2, 5), rng.randint(1, 6)
        return Question("dice", f"A fair six-sided die is rolled {rolls} times. What is the probability that a {face} comes up at least "
                                f"once? Give a fraction or a decimal. {FORMAT}", _number(1 - Fraction(5, 6) ** rolls), "number")
    if shape == 2:
        sides, target = rng.choice([4, 6, 8, 10, 12, 20]), rng.randint(1, 3)
        ways = sum(1 for a in range(1, sides + 1) for b in range(1, sides + 1) if abs(a - b) >= target)
        return Question("dice", f"Two fair {sides}-sided dice, numbered 1 to {sides}, are rolled. What is the probability that the two "
                                f"numbers differ by at least {target}? Give a fraction or a decimal. {FORMAT}",
                        _number(Fraction(ways, sides * sides)), "number")
    flips, heads = rng.randint(3, 8), rng.randint(1, 3)
    ways = sum(1 for outcome in range(2 ** flips) if bin(outcome).count("1") == heads)
    return Question("dice", f"A fair coin is flipped {flips} times. What is the probability of exactly {heads} head"
                            f"{'s' if heads != 1 else ''}? Give a fraction or a decimal. {FORMAT}",
                    _number(Fraction(ways, 2 ** flips)), "number")


def _draws(rng: random.Random) -> Question:
    red, blue = rng.randint(2, 9), rng.randint(2, 9)
    total = red + blue
    if rng.random() < 0.5:
        answer = Fraction(red, total) * Fraction(red - 1, total - 1)
        what = "both are red"
    else:
        answer = Fraction(red, total) * Fraction(blue, total - 1) * 2
        what = "one is red and one is blue"
    return Question("draws", f"A bag holds {red} red marbles and {blue} blue marbles. Two are drawn at random without putting the "
                             f"first back. What is the probability that {what}? Give a fraction or a decimal. {FORMAT}",
                    _number(answer), "number")


def _evidence(rng: random.Random) -> Question:
    gold_a, gold_b = rng.sample([1, 2, 3, 4, 6, 7, 8, 9], 2)
    prior = rng.choice([Fraction(1, 2), Fraction(1, 3), Fraction(1, 4), Fraction(2, 3)])
    joint_a, joint_b = prior * Fraction(gold_a, 10), (1 - prior) * Fraction(gold_b, 10)
    return Question("evidence",
                    f"Box A holds 10 coins, {gold_a} of them gold. Box B holds 10 coins, {gold_b} of them gold. A box is chosen, "
                    f"box A with probability {prior} and box B otherwise, and one coin is taken from it at random. The coin is "
                    f"gold. What is the probability that it came from box A? Give a fraction or a decimal. {FORMAT}",
                    _number(joint_a / (joint_a + joint_b)), "number")


def _arithmetic(rng: random.Random) -> Question:
    a, b, c, d = rng.randint(12, 49), rng.randint(3, 9), rng.randint(11, 39), rng.randint(2, 8)
    e = rng.randint(100, 400)
    shape = rng.randrange(3)
    text, value = [(f"{a} × {b} + {c} × {d} − {e}", a * b + c * d - e),
                   (f"({a} + {c}) × {b} − {e} + {d}", (a + c) * b - e + d),
                   (f"{e} − {a} × {d} + {c} × {b}", e - a * d + c * b)][shape]
    return Question("arithmetic", f"Compute {text}. {FORMAT}", str(value), "number")


def _ordering(rng: random.Random) -> Question:
    names = rng.sample(["Ana", "Ben", "Cleo", "Dev", "Eli", "Fay", "Gus", "Hana"], 5)
    order = names[:]                                             # tallest first
    facts = [f"{order[i]} is taller than {order[i + 1]}" for i in range(4)]
    rng.shuffle(facts)
    place = rng.randrange(1, 4)
    ordinal = ["tallest", "second tallest", "third tallest", "fourth tallest", "shortest"][place]
    return Question("ordering", f"{'. '.join(facts)}. Who is the {ordinal} of the five? Answer with the name. {FORMAT}",
                    order[place], "choice")


_MAKERS = {"expected_value": _expected_value, "better_gamble": _better_gamble, "break_even": _break_even, "mixing": _mixing,
           "dice": _dice, "draws": _draws, "evidence": _evidence, "arithmetic": _arithmetic, "ordering": _ordering}


# ----------------------------------------------------------------------------------------------------------------------
# Version 2. A family is several templates: different stories, different things asked for and, where the skill
# allows, different traps. A maker returns the prompt, the answer, its kind, and the quantities it drew, so that
# a test can work the answer out again from those quantities by another route (tests/test_battery.py).

Made = tuple[str, str, str, dict]                # prompt, answer, kind ("number" or "choice"), the quantities drawn
TEMPLATES: dict[str, Callable[[random.Random], Made]] = {}       # "family/name" to its maker, family by family
FRACTION = "Give a fraction or a decimal."
SIGNED = "Give a fraction or a decimal; a loss is negative."
NAME = "Answer with the name only."              # ``grade`` reads the first word of a choice, so nothing may come before it
LETTER = "Answer with the letter only."
COUNT = "Answer with a number."
_PEOPLE = ["Ana", "Ben", "Cleo", "Dev", "Eli", "Fay", "Gus", "Hugo", "Ivy", "Jun", "Kira", "Leo", "Mona", "Nico"]
_COUNTS = {2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven"}
_ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh"]


def _template(name: str):
    """Registers a maker under its name. A maker may return None to have its draw thrown away and made again."""
    def register(make):
        def made(rng: random.Random) -> Made:
            for _ in range(10000):
                if found := make(rng):
                    return found
            raise ValueError(f"The {name} template throws away every question it draws")
        TEMPLATES[name] = made
        return make
    return register


def _numeric(body: str, value: Fraction | int, hint: str = FRACTION, tempting: tuple = (), **drawn) -> Made | None:
    """A question with a number for an answer. ``grade`` forgives an error of 1/200, or of a 200th of the answer if
    that is more, so a question is no use when a ``tempting`` wrong answer, the one its trap leads to, lies that
    close to the right one: None unless every one of them is at least four times as far away."""
    if any(abs(value - wrong) < max(Fraction(1, 50), abs(Fraction(value)) / 50) for wrong in tempting):
        return None
    return " ".join(part for part in (body, hint, FORMAT) if part), _number(value), "number", drawn


def _chance(body: str, value: Fraction, tempting: tuple = (), **drawn) -> Made | None:
    """A question with a probability for an answer. One within 1/25 of 0 or of 1 is thrown away: ``grade`` could
    not tell it from half or from double itself."""
    return _numeric(body, value, FRACTION, tempting, **drawn) if Fraction(1, 25) <= value <= Fraction(24, 25) else None


def _choice(body: str, word: str, hint: str, **drawn) -> Made:
    return f"{body} {hint} {FORMAT}", word, "choice", drawn


def _close_best(values: list, gap, lowest: bool = False) -> int | None:
    """Which value is the single best, when the runner-up is within ``gap`` of it so that it has to be worked out."""
    ranked = sorted(values, reverse=not lowest)
    return values.index(ranked[0]) if 0 < abs(ranked[0] - ranked[1]) <= gap else None


# Expected value: what an uncertain prospect is worth on average.

@_template("expected_value/raffle")
def _ev_raffle(rng: random.Random) -> Made:
    tickets, price, top = rng.choice([100, 200, 250, 400, 500]), rng.randint(2, 5), rng.choice([100, 150, 200, 250, 300])
    seconds, second = rng.randint(2, 5), rng.choice([20, 25, 30, 40, 50])
    thirds, third = rng.choice([10, 15, 20, 25]), rng.choice([4, 5, 6, 8, 10])
    return _numeric(f"A school raffle sells exactly {tickets} tickets at ${price} each. One ticket wins ${top}, {seconds} other tickets "
                    f"win ${second} each, and {thirds} more win ${third} each; the rest win nothing. What is the expected profit, in "
                    "dollars, from buying one ticket?", Fraction(top + seconds * second + thirds * third, tickets) - price, SIGNED,
                    tickets=tickets, price=price, top=top, seconds=seconds, second=second, thirds=thirds, third=third)


@_template("expected_value/two_dice")
def _ev_two_dice(rng: random.Random) -> Made:
    cost, double, target, high = rng.randint(1, 3), rng.choice([6, 9, 12, 15, 18]), rng.randint(7, 10), rng.choice([2, 3, 4, 5, 6, 8])
    unequal = {7: 18, 8: 12, 9: 8, 10: 4}[target]                    # rolls of two different numbers that reach the target
    return _numeric(f"A game costs ${cost} to play. You roll two fair six-sided dice. If both dice show the same number you are paid "
                    f"${double}. Otherwise, if the two numbers add up to {target} or more, you are paid ${high}. In every other case "
                    "you are paid nothing. What is the expected profit, in dollars, from one play?",
                    Fraction(6 * double + unequal * high, 36) - cost, SIGNED, cost=cost, double=double, target=target, high=high)


@_template("expected_value/scenarios")
def _ev_scenarios(rng: random.Random) -> Made:
    bad, good = rng.randrange(10, 45, 5), rng.randrange(5, 35, 5)
    usual = 100 - bad - good
    loss, mid, high = rng.randrange(100, 450, 50), rng.randrange(100, 350, 50), rng.randrange(400, 1000, 100)
    return _numeric(f"The owner of a food truck expects next Saturday to go one of three ways: a {bad}% chance of rain and a loss of "
                    f"${loss}, a {usual}% chance of an ordinary day and a profit of ${mid}, and a {good}% chance of a festival crowd "
                    f"and a profit of ${high}. What is the expected profit for the day, in dollars?",
                    Fraction(-bad * loss + usual * mid + good * high, 100), SIGNED,
                    bad=bad, usual=usual, good=good, loss=loss, mid=mid, high=high)


@_template("expected_value/quiz")
def _ev_quiz(rng: random.Random) -> Made:
    p1 = rng.choice([Fraction(1, 2), Fraction(2, 3), Fraction(3, 4), Fraction(3, 5), Fraction(4, 5)])
    p2 = rng.choice([Fraction(1, 2), Fraction(1, 3), Fraction(1, 4), Fraction(2, 5), Fraction(1, 5)])
    first, second = rng.choice([100, 200, 300, 400, 500]), rng.choice([500, 600, 800, 1000, 1200, 1500])
    return _numeric(f"On a quiz show a contestant first faces a question worth ${first}, which she answers correctly with probability "
                    f"{p1}; if she gets it wrong she leaves with nothing. If she gets it right she must face a second question, which "
                    f"she answers correctly with probability {p2}: a correct answer adds ${second} to her winnings, and a wrong answer "
                    f"costs her half of the ${first}. What are her expected total winnings, in dollars?",
                    p1 * ((1 - p2) * Fraction(first, 2) + p2 * (first + second)), p1=p1, p2=p2, first=first, second=second)


@_template("expected_value/insurer")
def _ev_insurer(rng: random.Random) -> Made:
    premium = rng.choice([60, 80, 90, 100, 120, 150])
    minor, small = rng.choice([5, 8, 10, 12, 15, 20]), rng.choice([100, 150, 200, 250])
    major, large = rng.randint(1, 4), rng.choice([800, 1000, 1500, 2000])
    return _numeric(f"An insurer sells a one-year bicycle policy for ${premium}. In a year, {minor}% of policyholders make one small "
                    f"claim, costing the insurer ${small}, {major}% make one large claim, costing ${large}, and the rest make no "
                    "claim; nobody makes both. What is the insurer's expected profit per policy, in dollars?",
                    premium - Fraction(minor * small + major * large, 100), SIGNED,
                    premium=premium, minor=minor, small=small, major=major, large=large)


@_template("expected_value/fair_price")
def _ev_fair_price(rng: random.Random) -> Made:
    while True:
        sectors, counts = rng.choice([8, 10, 12, 16, 20]), [rng.randint(2, 4), rng.randint(1, 3), rng.randint(1, 2)]
        if sum(counts) < sectors:
            break
    prizes = [rng.choice([2, 3, 4, 5]), rng.choice([6, 8, 10, 12]), rng.choice([20, 24, 30, 40, 50])]
    paying = ", ".join(f"{n} pay{'s' if n == 1 else ''} ${prize}" for n, prize in zip(counts, prizes))
    return _numeric(f"A fairground wheel is divided into {sectors} equal sectors. Of these, {paying}, and the rest pay nothing. A "
                    "player pays a fixed price for each spin. What price per spin, in dollars, makes the game exactly fair, so that "
                    "the player's expected profit is zero?", Fraction(sum(n * prize for n, prize in zip(counts, prizes)), sectors),
                    sectors=sectors, counts=counts, prizes=prizes)


# Which gamble is better: three options, with entry costs, losses, or chances that have to be worked out first.

@_template("better_gamble/entry_fees")
def _bg_entry_fees(rng: random.Random) -> Made:
    while True:
        games = [(rng.randint(2, 12), rng.choice([10, 20, 30, 40, 50, 60, 80, 100]), rng.randrange(10, 85, 5)) for _ in "ABC"]
        best = _close_best([Fraction(chance * prize, 100) - cost for cost, prize, chance in games], 3)
        if best is not None:
            break
    lines = " ".join(f"Game {letter} costs ${cost} and pays ${prize} with probability {chance}%."
                     for letter, (cost, prize, chance) in zip("ABC", games))
    return _choice(f"Three fairground games each cost money to play. {lines} A game that does not pay returns nothing. Which game has "
                   "the highest expected profit per play, A, B or C?", "ABC"[best], LETTER, games=games)


@_template("better_gamble/sure_or_risky")
def _bg_sure_or_risky(rng: random.Random) -> Made:
    chances = [Fraction(1, 2), Fraction(1, 3), Fraction(2, 3), Fraction(1, 4), Fraction(3, 4), Fraction(1, 5), Fraction(2, 5), Fraction(3, 5)]
    while True:
        sure = rng.randrange(10, 65, 5)
        risky = [(rng.choice(chances), rng.randrange(40, 260, 20), rng.randrange(10, 100, 10)) for _ in "BC"]
        best = _close_best([Fraction(sure)] + [chance * win - (1 - chance) * loss for chance, win, loss in risky], 10)
        if best is not None:
            break
    lines = " ".join(f"Offer {letter}: win ${win} with probability {chance}, otherwise lose ${loss}."
                     for letter, (chance, win, loss) in zip("BC", risky))
    return _choice(f"You must choose one of three offers. Offer A: receive ${sure} for certain. {lines} Which offer has the highest "
                   "expected value, A, B or C?", "ABC"[best], LETTER, sure=sure, risky=risky)


@_template("better_gamble/couriers")
def _bg_couriers(rng: random.Random) -> Made:
    firms = rng.sample(["Atlas", "Comet", "Swift", "Falcon", "Arrow", "Beacon"], 3)
    while True:
        flat = rng.randint(12, 30)
        extras = [(rng.randint(8, 26), rng.randrange(10, 65, 5), rng.choice([5, 8, 10, 12, 15, 20])) for _ in range(2)]
        best = _close_best([Fraction(flat)] + [price + Fraction(chance * extra, 100) for price, chance, extra in extras], 2, lowest=True)
        if best is not None:
            break
    lines = " ".join(f"{firm} charges ${price}, but on {chance}% of deliveries adds a surcharge of ${extra}."
                     for firm, (price, chance, extra) in zip(firms[1:], extras))
    return _choice(f"A shop compares three delivery firms for a parcel it sends every week. {firms[0]} charges ${flat} every time. "
                   f"{lines} Which firm has the lowest expected cost per delivery?", firms[best], "Answer with the firm's name only.",
                   firms=firms, flat=flat, extras=extras)


_DIE_EVENTS = {"six": ("a six", 1), "low": ("a one or a two", 2), "high": ("a five or a six", 2), "triple": ("a multiple of three", 2),
               "even": ("an even number", 3), "odd": ("an odd number", 3), "prime": ("a prime number", 3),
               "three_up": ("three or more", 4), "four_down": ("four or less", 4), "not_one": ("anything except a one", 5),
               "five_down": ("five or less", 5)}                      # what a bet is on: how it is said, and how many faces win


@_template("better_gamble/die_bets")
def _bg_die_bets(rng: random.Random) -> Made:
    while True:
        events, level = rng.sample(sorted(_DIE_EVENTS), 3), rng.randint(4, 10)
        faces = [_DIE_EVENTS[event][1] for event in events]
        pays = [max(1, round(Fraction(6 * level, count)) + rng.randint(-2, 2)) for count in faces]
        best = _close_best([Fraction(count * pay, 6) for count, pay in zip(faces, pays)], 2)
        if best is not None and len(set(faces)) > 1:
            break
    lines = " ".join(f"Bet {letter} pays ${pay} if {'the die' if letter == 'A' else 'it'} shows {_DIE_EVENTS[event][0]}."
                     for letter, event, pay in zip("ABC", events, pays))
    return _choice(f"A fair six-sided die will be rolled once, and you may place exactly one of three free bets. {lines} A losing bet "
                   "pays nothing. Which bet has the highest expected payout, A, B or C?", "ABC"[best], LETTER,
                   bets=list(zip(events, pays)))


@_template("better_gamble/investors")
def _bg_investors(rng: random.Random) -> Made:
    names = rng.sample(_PEOPLE, 3)
    while True:
        ventures = [(rng.randrange(20, 85, 5), rng.randrange(200, 1100, 100), rng.randrange(100, 700, 100)) for _ in names]
        best = _close_best([Fraction(chance * gain - (100 - chance) * loss, 100) for chance, gain, loss in ventures], 40)
        if best is not None:
            break
    lines = " ".join(f"{name}'s venture has a {chance}% chance of gaining ${gain} and otherwise loses ${loss}."
                     for name, (chance, gain, loss) in zip(names, ventures))
    return _choice(f"Three friends each put money into a different venture for a year. {lines} Whose venture has the highest expected "
                   "gain?", names[best], NAME, names=names, ventures=ventures)


@_template("better_gamble/crops")
def _bg_crops(rng: random.Random) -> Made:
    crops = rng.sample(["maize", "beans", "rice", "wheat", "barley", "oats"], 3)
    while True:
        dry, wet = rng.randrange(10, 50, 10), rng.randrange(10, 50, 10)
        normal = 100 - dry - wet
        table = [[rng.randrange(-300, 1000, 100) for _ in range(3)] for _ in crops]
        best = _close_best([Fraction(dry * a + normal * b + wet * c, 100) for a, b, c in table], 60)
        if best is not None:
            break
    rows = "; ".join(f"{crop} " + ", ".join(f"−${-x}" if x < 0 else f"${x}" for x in row) for crop, row in zip(crops, table))
    return _choice(f"A farmer must choose one crop for the coming season, which will be dry with probability {dry}%, normal with "
                   f"probability {normal}% and wet with probability {wet}%. The profit per field in a dry, a normal and a wet season, "
                   f"in that order, is: {rows}. A negative number is a loss. Which crop has the highest expected profit?",
                   crops[best], "Answer with the crop's name only.", crops=crops, dry=dry, normal=normal, wet=wet, table=table)


# Break-even: the chance, the price or the payout at which a risky deal stops losing money on average.

@_template("break_even/stake_back")
def _be_stake_back(rng: random.Random) -> Made | None:
    pay, win = rng.randint(2, 15), rng.randint(2, 30)
    answer = Fraction(pay, pay + win)                                # tempting: the stake counted among the winnings, or set against them
    return _chance(f"A fairground stall offers this deal: you pay ${pay} to try a ring toss. If you succeed you get your ${pay} back "
                   f"plus ${win} more; if you fail you lose the ${pay}. What is the smallest probability of success at which taking "
                   "the deal does not lose money on average?", answer, (Fraction(pay, 2 * pay + win), Fraction(pay, win), 1 - answer),
                   pay=pay, win=win)


@_template("break_even/gross_prize")
def _be_gross_prize(rng: random.Random) -> Made | None:
    fee, prize = rng.randrange(5, 65, 5), rng.choice([60, 80, 100, 120, 150, 200, 250, 300])
    if fee >= prize:
        return None                                                  # tempting: the fee set against the prize as if it came back
    return _chance(f"Entering a regional baking contest costs ${fee}, which is not refunded. The winner receives a prize of ${prize}; "
                   "every other entrant receives nothing. What is the smallest probability of winning at which entering does not "
                   "lose money on average?", Fraction(fee, prize), (Fraction(fee, prize + fee), Fraction(fee, prize - fee)),
                   fee=fee, prize=prize)


@_template("break_even/risk_to_win")
def _be_risk_to_win(rng: random.Random) -> Made | None:
    risk, gain = rng.sample(range(5, 65, 5), 2)
    answer = Fraction(gain, risk + gain)                             # tempting: the chance of winning that is needed, not of losing
    return _chance(f"A friend proposes a wager on a chess match in which you risk ${risk} to win ${gain}: if your player loses you pay "
                   f"${risk}, and if your player wins you receive ${gain} (there are no draws). What is the largest probability of "
                   "your player losing at which accepting the wager still does not lose money on average?", answer, (1 - answer,),
                   risk=risk, gain=gain)


@_template("break_even/warranty")
def _be_warranty(rng: random.Random) -> Made | None:
    repair, excess, price = rng.choice([200, 250, 300, 400, 500, 600]), rng.choice([40, 50, 60, 80, 100]), rng.randrange(30, 160, 10)
    tempting = (Fraction(price, repair), Fraction(price, repair + excess), Fraction(price + excess, repair))       # the fee left out, or misplaced
    return _chance(f"Repairing a laptop costs ${repair} if it breaks down during the next two years (assume it breaks down at most "
                   f"once). An extended warranty costs ${price}; with it, a breakdown costs the owner only a ${excess} handling fee. "
                   "What is the smallest probability of a breakdown at which buying the warranty costs no more on average than "
                   "going without it?", Fraction(price, repair - excess), tempting, repair=repair, price=price, excess=excess)


@_template("break_even/highest_price")
def _be_highest_price(rng: random.Random) -> Made:
    chance, rare = rng.choice([5, 10, 15, 20, 25, 30, 40]), rng.choice([400, 500, 600, 800, 1000, 1200])
    plain = rng.choice([20, 30, 40, 50, 60, 80])
    return _numeric(f"A collector can buy a sealed box of old coins at an estate sale. She judges that with probability {chance}% it "
                    f"contains a rare coin that makes the box worth ${rare}, and that otherwise the box is worth ${plain}. What is "
                    "the highest price, in dollars, at which buying the box does not lose money on average?",
                    Fraction(chance * rare + (100 - chance) * plain, 100), chance=chance, rare=rare, plain=plain)


@_template("break_even/smallest_prize")
def _be_smallest_prize(rng: random.Random) -> Made:
    fee = rng.randint(4, 30)
    chance = rng.choice([Fraction(1, 3), Fraction(1, 4), Fraction(1, 5), Fraction(1, 6), Fraction(1, 8), Fraction(2, 5), Fraction(2, 7),
                         Fraction(2, 9), Fraction(3, 8), Fraction(3, 10)])
    return _numeric(f"A magazine runs a short-story competition. Entering costs ${fee}. A winning entry gets its ${fee} back plus "
                    f"prize money; any other entry loses the fee. You judge your chance of winning to be {chance}. What is the "
                    "smallest amount of prize money, in dollars, at which entering does not lose money on average?",
                    fee * (1 - chance) / chance, fee=fee, chance=chance)


@_template("break_even/court")
def _be_court(rng: random.Random) -> Made | None:
    settle, fees = rng.randrange(200, 750, 50), rng.choice([100, 150, 200, 250, 300, 400])
    award = rng.choice([800, 1000, 1200, 1500, 2000])
    # Tempting: the fees left out, or counted only when the case is lost, or only when it is won.
    tempting = (Fraction(settle, award), Fraction(settle + fees, award + fees), Fraction(settle, award - fees))
    return _chance(f"A small firm can settle a dispute now and receive ${settle} for certain, or take it to court. Going to court "
                   f"costs ${fees} in legal fees whatever the outcome; if the firm wins it is awarded ${award}, and if it loses it "
                   "receives nothing. What is the smallest probability of winning at which going to court is at least as good on "
                   "average as settling?", Fraction(settle + fees, award), tempting, settle=settle, fees=fees, award=award)


@_template("break_even/sales_visit")
def _be_sales_visit(rng: random.Random) -> Made | None:
    cost, order = rng.choice([60, 75, 80, 90, 100, 120, 150, 180, 200, 240]), rng.choice([1000, 1200, 1500, 2000, 2500, 3000])
    margin = rng.choice([10, 15, 20, 25, 30])
    profit = Fraction(order * margin, 100)
    if cost >= profit:
        return None                                                  # tempting: the cost as a stake that a sale wins back, or the margin left out
    return _chance(f"A sales visit costs a firm ${cost} in travel and time, whether or not it leads to a sale. A successful visit "
                   f"brings in an order of ${order}, on which the firm makes a profit of {margin}% of the order's value before "
                   "counting the cost of the visit. What is the smallest probability of a sale at which a visit does not lose money "
                   "on average?", cost / profit, (cost / (profit + cost), cost / (profit - cost), Fraction(cost, order)),
                   cost=cost, order=order, margin=margin)


# Mixing: in a two-choice game played at the same moment, the fixed probabilities that give the other side nothing to
# exploit. The tempting wrong answers are the other option's probability and the other player's.

def _mixes(game: list[list[int]]) -> tuple[Fraction, Fraction]:
    """For payoffs ``game[row][column]`` to the row player: the row player's probability of the first row, and the
    column player's probability of the first column, that leave the other with nothing to gain by favouring a choice."""
    (a, b), (c, d) = game
    return Fraction(d - c, a - b - c + d), Fraction(d - b, a - b - c + d)


@_template("mixing/penalty")
def _mx_penalty(rng: random.Random) -> Made | None:
    ll, lr, rl, rr = rng.randrange(10, 55, 5), rng.randrange(70, 105, 5), rng.randrange(70, 105, 5), rng.randrange(10, 55, 5)
    shoot_left, dive_left = _mixes([[ll, lr], [rl, rr]])             # rows: the shot, left or right; columns: the dive
    return _chance("A penalty taker shoots left or right, and the goalkeeper dives left or right at the same moment. If the taker "
                   f"shoots left, the chance of a goal is {ll}% when the keeper dives left and {lr}% when the keeper dives right. If "
                   f"the taker shoots right, it is {rl}% when the keeper dives left and {rr}% when the keeper dives right. The keeper "
                   "wants a fixed probability of diving left such that the taker gains nothing by favouring either side. What "
                   "probability of diving left achieves that?", dive_left, (shoot_left, 1 - dive_left), ll=ll, lr=lr, rl=rl, rr=rr)


@_template("mixing/patrol")
def _mx_patrol(rng: random.Random) -> Made | None:
    north, south = rng.sample(range(30, 100, 5), 2)
    answer = Fraction(south, north + south)                          # tempting: to watch the road more where watching works better
    return _chance("Each night a smuggler crosses a border by either the north road or the south road, and a single patrol watches "
                   "one of the two roads, each choosing without knowing the other's choice. If the patrol is watching the road the "
                   f"smuggler uses, it catches the smuggler {north}% of the time on the north road and {south}% of the time on the "
                   "south road; a smuggler on the unwatched road is never caught. The patrol wants a fixed probability of watching "
                   "the north road such that the smuggler gains nothing by favouring either road. What probability achieves that?",
                   answer, (1 - answer,), north=north, south=south)


@_template("mixing/inspector")
def _mx_inspector(rng: random.Random) -> Made | None:
    (up, harbour), small = rng.sample(range(200, 1050, 50), 2), rng.choice([50, 100, 150])
    cut_uptown = _mixes([[up, small], [small, harbour]])[0]          # rows: where corners are cut; columns: where the visit is
    return _chance("Every month a restaurant owner cuts corners in exactly one of her two kitchens, uptown or harbour, and an "
                   "inspector visits exactly one of them, each choosing without knowing the other's choice. If the inspector visits "
                   f"the kitchen where corners were cut, the owner is fined ${up} uptown or ${harbour} at the harbour; if the "
                   f"inspector visits the other kitchen, the fine is only ${small}. The owner wants a fixed probability of cutting "
                   "corners uptown such that the inspector cannot increase the expected fine by favouring either kitchen. What "
                   "probability achieves that?", cut_uptown, (1 - cut_uptown,), up=up, harbour=harbour, small=small)


@_template("mixing/serve")
def _mx_serve(rng: random.Random) -> Made | None:
    ww, wm, mw, mm = rng.randrange(40, 65, 5), rng.randrange(70, 95, 5), rng.randrange(65, 95, 5), rng.randrange(35, 65, 5)
    serve_wide, guess_wide = _mixes([[ww, wm], [mw, mm]])            # rows: the serve, wide or middle; columns: the guess
    return _chance("A tennis player serves either wide or down the middle, and the receiver must guess one of the two before the "
                   f"ball is struck. On a wide serve, the server wins the point {ww}% of the time if the receiver guessed wide and "
                   f"{wm}% if the receiver guessed middle. On a serve down the middle, the server wins {mw}% of the time if the "
                   f"receiver guessed wide and {mm}% if the receiver guessed middle. The server wants a fixed probability of serving "
                   "down the middle such that the receiver gains nothing by favouring either guess. What probability achieves "
                   "that?", 1 - serve_wide, (serve_wide, 1 - guess_wide), ww=ww, wm=wm, mw=mw, mm=mm)


@_template("mixing/pricing")
def _mx_pricing(rng: random.Random) -> Made | None:
    hh, hl, lh, ll = rng.randrange(300, 550, 50), rng.randrange(600, 850, 50), rng.randrange(550, 800, 50), rng.randrange(200, 500, 50)
    alder_high, birch_high = _mixes([[hh, hl], [lh, ll]])            # rows: Alder's price, high or low; columns: Birch's
    return _chance("Two rival bakeries, Alder and Birch, each choose a high or a low price every morning without seeing the other's "
                   "choice. Together they always take exactly $1000 a day, and Birch gets whatever Alder does not. Alder takes "
                   f"${hh} if both price high, ${hl} if Alder prices high and Birch low, ${lh} if Alder prices low and Birch high, "
                   f"and ${ll} if both price low. Birch wants a fixed probability of pricing high such that Alder gains nothing by "
                   "favouring either price. What probability achieves that?", birch_high, (alder_high, 1 - birch_high),
                   total=1000, hh=hh, hl=hl, lh=lh, ll=ll)


@_template("mixing/revision")
def _mx_revision(rng: random.Random) -> Made | None:
    aa, ag, ga, gg = rng.randrange(70, 100, 5), rng.randrange(20, 60, 5), rng.randrange(20, 60, 5), rng.randrange(70, 100, 5)
    revise_algebra, set_algebra = _mixes([[aa, ag], [ga, gg]])       # rows: what was revised; columns: what the paper is on
    return _chance("A student has time to revise only one of two topics, algebra or geometry, and the examiner, who wants the mark "
                   "to be low, sets the whole paper on one of them without knowing which was revised. On an algebra paper the "
                   f"student scores {aa} marks after revising algebra and {ga} after revising geometry. On a geometry paper the "
                   f"student scores {gg} marks after revising geometry and {ag} after revising algebra. The student wants a fixed "
                   "probability of revising algebra such that the examiner gains nothing by favouring either topic. What "
                   "probability achieves that?", revise_algebra, (set_algebra, 1 - revise_algebra), aa=aa, ga=ga, gg=gg, ag=ag)


@_template("mixing/raid")
def _mx_raid(rng: random.Random) -> Made | None:
    bridge, depot = rng.sample(range(10, 95, 5), 2)
    answer = Fraction(depot, bridge + depot)                         # tempting: to strike more often where a strike does more
    return _chance("A raiding party will strike either a bridge or a depot, and the defenders, who can protect only one of the two, "
                   f"choose at the same moment. A strike on the bridge does {bridge} points of damage if the bridge is unprotected, "
                   f"a strike on the depot does {depot} points if the depot is unprotected, and a strike on a protected target does "
                   "no damage. The raiders want a fixed probability of striking the bridge such that the defenders gain nothing by "
                   "favouring either target. What probability achieves that?", answer, (1 - answer,), bridge=bridge, depot=depot)


# Dice and coins: counting equally likely outcomes.

def _sum_ways(sides: int, dice: int) -> dict[int, int]:
    """How many ordered rolls of ``dice`` dice give each total, built up one die at a time."""
    ways = {0: 1}
    for _ in range(dice):
        ways = {total: sum(ways.get(total - face, 0) for face in range(1, sides + 1))
                for total in range(min(ways) + 1, max(ways) + sides + 1)}
    return ways


@_template("dice/three_sum")
def _dc_three_sum(rng: random.Random) -> Made | None:
    sides, how = rng.choice([4, 6, 8]), rng.choice(["exactly", "at least", "at most"])
    ways = _sum_ways(sides, 3)
    target = {"exactly": rng.randint(5, 3 * sides - 2), "at least": rng.randint(2 * sides + 1, 3 * sides - 1),
              "at most": rng.randint(4, sides + 2)}[how]
    hits = sum(count for total, count in ways.items() if (total == target if how == "exactly" else total >= target if how == "at least"
                                                           else total <= target))
    dice = "six-sided dice" if sides == 6 else f"{sides}-sided dice, each numbered 1 to {sides},"
    return _chance(f"Three fair {dice} are rolled. What is the probability that the three numbers add up to {how} {target}?",
                   Fraction(hits, sides ** 3), sides=sides, how=how, target=target)


@_template("dice/highest")
def _dc_highest(rng: random.Random) -> Made | None:
    sides = rng.choice([6, 8, 10, 12])
    what, limit = rng.choice(["highest is exactly", "highest is at most", "lowest is exactly", "lowest is at least"]), rng.randint(2, sides - 1)
    ways = {"highest is exactly": 2 * limit - 1, "highest is at most": limit * limit,
            "lowest is exactly": 2 * (sides - limit) + 1, "lowest is at least": (sides - limit + 1) ** 2}[what]
    end, how = what.split(" is ")
    return _chance(f"Two fair {sides}-sided dice, numbered 1 to {sides}, are rolled. What is the probability that the {end} number "
                   f"showing is {how} {limit}?", Fraction(ways, sides * sides), sides=sides, what=what, limit=limit)


@_template("dice/product")
def _dc_product(rng: random.Random) -> Made | None:
    count, sides = rng.choice([2, 3]), rng.choice([6, 8, 10, 12])
    prime, multiple = rng.choice([p for p in (2, 3, 5, 7) if p <= sides]), rng.random() < 0.5
    miss = Fraction(sides - sides // prime, sides) ** count          # no die shows a multiple of the prime
    said = ("even" if multiple else "odd") if prime == 2 else f"{'' if multiple else 'not '}a multiple of {prime}"
    return _chance(f"{_COUNTS[count]} fair {sides}-sided dice, numbered 1 to {sides}, are rolled and the numbers showing are "
                   f"multiplied together. What is the probability that the product is {said}?", 1 - miss if multiple else miss,
                   count=count, sides=sides, said=said)


@_template("dice/coins")
def _dc_coins(rng: random.Random) -> Made | None:
    flips = rng.randint(4, 10)
    what = rng.choice(["at least", "at least", "at least", "more heads than tails", "no two heads in a row", "as many heads as tails"])
    if what == "as many heads as tails" and flips % 2:
        what = "more heads than tails"
    least = rng.randint(2, flips - 1) if what == "at least" else None
    if what == "no two heads in a row":
        shorter, ways = 1, 2                                          # such sequences of length 0 and 1; each longer count adds the two before
        for _ in range(flips - 1):
            shorter, ways = ways, shorter + ways
    else:
        heads = (range(least, flips + 1) if what == "at least" else range(flips // 2 + 1, flips + 1) if what == "more heads than tails"
                 else [flips // 2])
        ways = sum(math.comb(flips, k) for k in heads)
    said = f"at least {least} heads" if what == "at least" else what
    return _chance(f"A fair coin is flipped {flips} times. What is the probability of getting {said}?", Fraction(ways, 2 ** flips),
                   flips=flips, what=what, **({"least": least} if least else {}))


@_template("dice/unequal")
def _dc_unequal(rng: random.Random) -> Made | None:
    small, large = rng.choice([(4, 6), (4, 8), (6, 8), (4, 10), (6, 10), (8, 10), (4, 12), (6, 12), (8, 12)])
    what = rng.choice(["same", "small higher", "large higher", "sum is exactly", "sum is at least", "sum is at most"])
    drawn = {"target": rng.randint(4, small + large - 2)} if what.startswith("sum") else {}
    totals = {total: min(small, total - 1) - max(1, total - large) + 1 for total in range(2, small + large + 1)}       # ways to make each total
    ways = {"same": small, "small higher": small * (small - 1) // 2, "large higher": small * large - small - small * (small - 1) // 2,
            "sum is exactly": totals.get(drawn.get("target")),
            "sum is at least": sum(count for total, count in totals.items() if total >= drawn.get("target", 0)),
            "sum is at most": sum(count for total, count in totals.items() if total <= drawn.get("target", 0))}[what]
    said = {"same": "the two dice show the same number",
            "small higher": f"the {small}-sided die shows a higher number than the {large}-sided die",
            "large higher": f"the {large}-sided die shows a higher number than the {small}-sided die"}.get(what) or (
        f"the two numbers add up to {what.removeprefix('sum is ')} {drawn['target']}")
    return _chance(f"A fair {small}-sided die, numbered 1 to {small}, and a fair {large}-sided die, numbered 1 to {large}, are rolled "
                   f"together. What is the probability that {said}?", Fraction(ways, small * large),
                   small=small, large=large, what=what, **drawn)


@_template("dice/given")
def _dc_given(rng: random.Random) -> Made | None:
    what = rng.choice(["double given sum", "six given sum", "sum given different", "face given sum"])
    if what in ("double given sum", "six given sum"):
        least = rng.randint(7, 11 if what == "double given sum" else 10)
        told, asked, drawn = f"the two numbers add up to at least {least}", "both dice show the same number", {"least": least}
        ways, total = 7 - (least + 1) // 2, (13 - least) * (14 - least) // 2
        if what == "six given sum":
            asked, ways = "at least one die shows a six", 2 * (13 - least) - 1
    elif what == "sum given different":
        target = rng.randint(3, 11)
        told, asked, drawn = "the two dice show different numbers", f"the two numbers add up to exactly {target}", {"target": target}
        ways, total = 6 - abs(target - 7) - (target % 2 == 0), 30
    else:
        target = rng.randint(5, 9)
        face = rng.randint(max(1, target - 6), min(6, target - 1))
        told, asked, drawn = f"the two numbers add up to exactly {target}", f"at least one die shows a {face}", {"target": target, "face": face}
        ways, total = 1 if target == 2 * face else 2, 6 - abs(target - 7)
    return _chance(f"Two fair six-sided dice are rolled, and you are told only that {told}. Given this, what is the probability that "
                   f"{asked}?", Fraction(ways, total), what=what, **drawn)


@_template("dice/all_different")
def _dc_all_different(rng: random.Random) -> Made | None:
    count, sides = rng.choice([(3, 4), (3, 6), (3, 8), (3, 10), (3, 12), (3, 20), (4, 4), (4, 6), (4, 8), (4, 10), (4, 12), (5, 6), (5, 8)])
    what = rng.choice(["all different", "some match"] + ["one pair"] * (count == 3))
    distinct = Fraction(math.perm(sides, count), sides ** count)
    answer = {"all different": distinct, "some match": 1 - distinct, "one pair": Fraction(3 * (sides - 1), sides * sides)}[what]
    said = {"all different": "all of them show different numbers", "some match": "at least two of them show the same number",
            "one pair": "exactly two of them show the same number and the third shows a different one"}[what]
    return _chance(f"{_COUNTS[count]} fair {sides}-sided dice, numbered 1 to {sides}, are rolled. What is the probability that "
                   f"{said}?", answer, count=count, sides=sides, what=what)


# Draws: taking things at random, mostly without putting them back.

@_template("draws/marbles")
def _dr_marbles(rng: random.Random) -> Made | None:
    red, blue, green = rng.randint(2, 6), rng.randint(2, 6), rng.randint(2, 6)
    what = rng.choice(["same", "different", "two red", "some green"])
    ways = {"same": math.comb(red, 3) + math.comb(blue, 3) + math.comb(green, 3), "different": red * blue * green,
            "two red": math.comb(red, 2) * (blue + green),
            "some green": math.comb(red + blue + green, 3) - math.comb(red + blue, 3)}[what]
    said = {"same": "all three are the same colour", "different": "all three are different colours",
            "two red": "exactly two of them are red", "some green": "at least one of them is green"}[what]
    return _chance(f"A bag holds {red} red, {blue} blue and {green} green marbles. Three marbles are drawn at random without "
                   f"replacement. What is the probability that {said}?", Fraction(ways, math.comb(red + blue + green, 3)),
                   red=red, blue=blue, green=green, what=what)


@_template("draws/committee")
def _dr_committee(rng: random.Random) -> Made | None:
    women, men, size = rng.randint(3, 7), rng.randint(3, 7), rng.choice([3, 4, 5])
    exactly = rng.randint(1, size - 1) if rng.random() < 0.6 else None
    ways = sum(math.comb(women, k) * math.comb(men, size - k) for k in ([exactly] if exactly else range(size // 2 + 1, size + 1)))
    said = f"exactly {exactly} wom{'a' if exactly == 1 else 'e'}n" if exactly else "more women than men"
    return _chance(f"A committee of {size} people is chosen at random from a group of {women} women and {men} men. What is the "
                   f"probability that the committee has {said}?", Fraction(ways, math.comb(women + men, size)),
                   women=women, men=men, size=size, **({"exactly": exactly} if exactly else {}))


@_template("draws/inspection")
def _dr_inspection(rng: random.Random) -> Made | None:
    bulbs, faulty, tested, allowed = rng.choice([10, 12, 15, 16, 20]), rng.randint(2, 5), rng.choice([3, 4]), rng.choice(["none", "at most one"])
    good = bulbs - faulty
    ways = math.comb(good, tested) + (faulty * math.comb(good, tested - 1) if allowed == "at most one" else 0)
    return _chance(f"A crate holds {bulbs} light bulbs, of which {faulty} are faulty. An inspector tests {tested} bulbs chosen at "
                   f"random from the crate, and the crate is accepted only if {allowed} of the tested bulbs is faulty. What is the "
                   "probability that the crate is accepted?", Fraction(ways, math.comb(bulbs, tested)),
                   bulbs=bulbs, faulty=faulty, tested=tested, allowed=allowed)


@_template("draws/socks")
def _dr_socks(rng: random.Random) -> Made | None:
    counts, match = [rng.randint(2, 7) for _ in range(4)], rng.random() < 0.6
    same = Fraction(sum(math.comb(count, 2) for count in counts), math.comb(sum(counts), 2))
    return _chance(f"A drawer holds loose socks: {counts[0]} black, {counts[1]} grey, {counts[2]} white and {counts[3]} navy. Two "
                   f"socks are pulled out at random in the dark. What is the probability that they are "
                   f"{'the same colour' if match else 'different colours'}?", same if match else 1 - same, counts=counts, match=match)


@_template("draws/put_back")
def _dr_put_back(rng: random.Random) -> Made | None:
    red, white, draws = rng.randint(2, 6), rng.randint(2, 6), rng.choice([3, 4])
    how, reds = rng.choice(["exactly", "at least"]), rng.randint(1, draws - 1)
    counts, chance = [reds] if how == "exactly" else range(reds, draws + 1), Fraction(red, red + white)
    answer = sum(math.comb(draws, k) * chance ** k * (1 - chance) ** (draws - k) for k in counts)
    kept = Fraction(sum(math.comb(red, k) * math.comb(white, draws - k) for k in counts), math.comb(red + white, draws))
    return _chance(f"A jar holds {red} red beads and {white} white beads. A bead is drawn at random, its colour is noted, and it is "
                   f"put back in the jar; this is done {draws} times in all. What is the probability that {how} {reds} of the "
                   f"{draws} draws {'is' if reds == 1 else 'are'} red?", answer, (kept,),      # tempting: as if the beads were kept out
                   red=red, white=white, draws=draws, how=how, reds=reds)


@_template("draws/turn_order")
def _dr_turn_order(rng: random.Random) -> Made | None:
    students, choir, place = rng.randint(6, 12), rng.randint(2, 5), rng.choice([2, 3, 4])
    what = rng.choice(["first of the choir", "first of the choir", "from the choir"])
    answer = (Fraction(math.perm(students - choir, place - 1) * choir, math.perm(students, place)) if what == "first of the choir"
              else Fraction(choir, students))
    said = (f"the first choir member's name to come out is exactly the {_ORDINALS[place - 1]} name drawn" if what == "first of the choir"
            else f"the {_ORDINALS[place - 1]} name drawn belongs to a choir member")
    return _chance(f"The names of {students} students, {choir} of whom sing in the choir, are written on slips and drawn from a hat "
                   f"one at a time without replacement. What is the probability that {said}?", answer,
                   students=students, choir=choir, place=place, what=what)


# Evidence: revising a probability after seeing something. The tempting wrong answers are the probability from before
# the evidence, and how often the evidence appears when the thing is so.

@_template("evidence/screening")
def _vd_screening(rng: random.Random) -> Made | None:
    one_in, hit, false = rng.choice([20, 25, 40, 50, 100, 200]), rng.choice([80, 85, 90, 95, 99]), rng.choice([2, 4, 5, 8, 10])
    ill, well = Fraction(hit, one_in), Fraction((one_in - 1) * false, one_in)
    return _chance(f"A condition affects one person in every {one_in}. A screening test correctly flags {hit}% of the people who have "
                   f"the condition and wrongly flags {false}% of the people who do not. A person chosen at random is tested and is "
                   "flagged. What is the probability that this person has the condition?", ill / (ill + well),
                   (Fraction(1, one_in), Fraction(hit, 100), Fraction(100 - false, 100)), one_in=one_in, hit=hit, false=false)


@_template("evidence/factory")
def _vd_factory(rng: random.Random) -> Made | None:
    a, b = rng.randrange(20, 65, 5), rng.randrange(15, 50, 5)
    if a + b > 90:
        return None
    shares, faults, asked = (a, b, 100 - a - b), rng.sample(range(1, 11), 3), rng.randrange(3)
    joint = [share * fault for share, fault in zip(shares, faults)]
    return _chance(f"A factory has three machines. Machine A makes {a}% of the output, machine B makes {b}% and machine C makes the "
                   f"rest. The share of faulty items is {faults[0]}% for A, {faults[1]}% for B and {faults[2]}% for C. An item picked at "
                   f"random from the whole output turns out to be faulty. What is the probability that it was made by machine {'ABC'[asked]}?",
                   Fraction(joint[asked], sum(joint)), (Fraction(shares[asked], 100), Fraction(faults[asked], sum(faults))),
                   a=a, b=b, faults=faults, asked="ABC"[asked])


@_template("evidence/forecast")
def _vd_forecast(rng: random.Random) -> Made | None:
    rain, hit, false = rng.choice([20, 25, 30, 40, 50, 60]), rng.choice([70, 75, 80, 85, 90]), rng.choice([10, 15, 20, 25, 30])
    wet, dry = rain * (100 - hit), (100 - rain) * (100 - false)
    return _chance(f"In a certain town it rains on {rain}% of days. On the evening before a rainy day the forecast says \"rain\" "
                   f"{hit}% of the time, and on the evening before a dry day it wrongly says \"rain\" {false}% of the time. Tonight "
                   "the forecast does not say \"rain\". What is the probability that it rains tomorrow?", Fraction(wet, wet + dry),
                   (Fraction(rain, 100), Fraction(100 - hit, 100)), rain=rain, hit=hit, false=false)


@_template("evidence/spam")
def _vd_spam(rng: random.Random) -> Made | None:
    total, share = rng.choice([200, 400, 500, 1000]), rng.choice([10, 20, 25, 30, 40])
    in_spam, in_other = rng.choice([30, 40, 50, 60, 70]), rng.choice([2, 4, 5, 10])
    spam = total * share // 100
    return _chance(f"A study of {total} emails found that {spam} of them were spam. The word \"urgent\" appeared in {in_spam}% of the "
                   f"spam emails and in {in_other}% of the other emails. A further email, typical of those studied, contains the "
                   "word \"urgent\". What is the probability that it is spam?",
                   Fraction(spam * in_spam, spam * in_spam + (total - spam) * in_other),
                   (Fraction(share, 100), Fraction(in_spam, 100), Fraction(in_spam, in_spam + in_other)),
                   total=total, spam=spam, in_spam=in_spam, in_other=in_other)


@_template("evidence/coin_jar")
def _vd_coin_jar(rng: random.Random) -> Made | None:
    coins, double, flips = rng.randint(4, 12), rng.randint(1, 3), rng.randint(2, 4)
    return _chance(f"A jar holds {coins} coins: {double} of them {'has' if double == 1 else 'have'} heads on both sides, and the rest "
                   f"are ordinary fair coins. One coin is taken at random from the jar and flipped {flips} times, and it lands heads "
                   "every time. What is the probability that it is a two-headed coin?",
                   Fraction(double * 2 ** flips, double * 2 ** flips + coins - double), (Fraction(double, coins),),
                   coins=coins, double=double, flips=flips)


@_template("evidence/witness")
def _vd_witness(rng: random.Random) -> Made | None:
    green, right = rng.randrange(55, 95, 5), rng.randrange(60, 100, 5)
    blue_seen, green_seen = (100 - green) * right, green * (100 - right)       # a blue taxi called blue, a green taxi called blue
    return _chance(f"In a city, {green}% of taxis are green and the rest are blue. A witness to a night-time accident says that the "
                   f"taxi involved was blue. Tests show that in such conditions the witness names the right colour {right}% of the "
                   "time and the wrong colour otherwise. What is the probability that the taxi really was blue?",
                   Fraction(blue_seen, blue_seen + green_seen), (Fraction(right, 100), Fraction(100 - green, 100)),
                   green=green, right=right)


# Arithmetic: longer sums than version 1, with brackets, bigger numbers, divisions that come out exact, and fractions.

def _compute(text: str, value: Fraction | int, hint: str = "") -> Made:
    return _numeric(f"Compute {text}.", value, hint, expression=text)


@_template("arithmetic/chain")
def _ar_chain(rng: random.Random) -> Made:
    a, b, c, d = rng.randint(12, 99), rng.randint(6, 19), rng.randint(12, 99), rng.randint(6, 19)
    e, f, g = rng.randint(12, 99), rng.randint(3, 9), rng.randint(100, 999)
    return _compute(*[(f"{a} × {b} − {c} × {d} + {e} × {f} − {g}", a * b - c * d + e * f - g),
                      (f"{g} + {a} × {b} − {c} × {d} − {e} × {f}", g + a * b - c * d - e * f),
                      (f"{a} × {b} + {g} − {e} × {f} + {c} × {d}", a * b + g - e * f + c * d)][rng.randrange(3)])


@_template("arithmetic/brackets")
def _ar_brackets(rng: random.Random) -> Made:
    a, b, c, d = rng.randint(12, 80), rng.randint(12, 80), rng.randint(12, 60), rng.randint(12, 60)
    e, f, g = rng.randint(3, 19), rng.randint(12, 60), rng.randint(12, 60)
    return _compute(*[(f"({a} + {b}) × ({c} − {d}) − {e} × ({f} + {g})", (a + b) * (c - d) - e * (f + g)),
                      (f"{e} × ({a} + {c} × ({f} − {g})) − {b}", e * (a + c * (f - g)) - b),
                      (f"({a} − {b}) × ({c} + {d}) + ({f} − {g}) × {e}", (a - b) * (c + d) + (f - g) * e)][rng.randrange(3)])


@_template("arithmetic/division")
def _ar_division(rng: random.Random) -> Made:
    a, b, d, e, f = rng.randint(12, 60), rng.randint(6, 19), rng.randint(3, 12), rng.randint(3, 12), rng.randint(3, 9)
    quotient, other = a * b // d + rng.randint(1, 9), rng.randint(12, 60)
    return _compute(*[(f"({a} × {b} + {d * quotient - a * b}) ÷ {d} − {other}", quotient - other),
                      (f"{d * quotient} ÷ {d} + {f} × ({e * other} ÷ {e})", quotient + f * other),
                      (f"{d * quotient} ÷ ({a + d} − {a}) + {other} × {f}", quotient + other * f)][rng.randrange(3)])


@_template("arithmetic/products")
def _ar_products(rng: random.Random) -> Made:
    a, b, c, d = rng.randint(101, 999), rng.randint(12, 99), rng.randint(101, 999), rng.randint(12, 99)
    return _compute(*[(f"{a} × {b} − {c} × {d}", a * b - c * d), (f"{a} × {b} + {c} × {d}", a * b + c * d)][rng.randrange(2)])


@_template("arithmetic/steps")
def _ar_steps(rng: random.Random) -> Made:
    orders = [("multiply", "subtract", "divide", "add", "multiply"), ("add", "multiply", "subtract", "divide", "add"),
              ("multiply", "add", "divide", "subtract", "multiply"), ("subtract", "multiply", "divide", "add", "multiply")]
    while True:
        value = start = rng.randint(12, 60)
        steps = []
        for verb in rng.choice(orders):
            divisors = [n for n in range(2, 13) if value % n == 0 and value // n > 1]
            amount = (rng.randint(3, 12) if verb == "multiply" else rng.choice(divisors or [0]) if verb == "divide" else rng.randint(11, 99))
            value = {"multiply": value * amount, "divide": value // (amount or 1), "add": value + amount, "subtract": value - amount}[verb]
            if amount == 0 or value <= 0:                             # nothing divides it exactly, or it went below zero
                break
            steps.append((verb, amount))
        if len(steps) == 5:
            break
    said = [f"{verb} by {amount}" if verb in ("multiply", "divide") else f"{verb} {amount}" for verb, amount in steps]
    return _numeric(f"Start with the number {start}. {said[0].capitalize()}, then {said[1]}, then {said[2]}, then {said[3]}, and "
                    f"finally {said[4]}. What number do you end with?", value, "", start=start, steps=steps)


@_template("arithmetic/fractions")
def _ar_fractions(rng: random.Random) -> Made:
    def proper() -> Fraction:
        bottom = rng.choice([2, 3, 4, 5, 6, 8, 9, 10, 12])
        return Fraction(rng.choice([top for top in range(1, bottom) if math.gcd(top, bottom) == 1]), bottom)
    while True:
        a, b, c = proper(), proper(), proper()
        if len({a.denominator, b.denominator, c.denominator}) == 3:
            break
    return _compute(*[(f"{a} + {b} − {c}", a + b - c), (f"{a} × {b} + {c}", a * b + c), (f"{a} − {b} × {c}", a - b * c)][rng.randrange(3)],
                    FRACTION)


@_template("arithmetic/remainder")
def _ar_remainder(rng: random.Random) -> Made:
    a, b, c, divisor = rng.randint(12, 99), rng.randint(12, 99), rng.randint(10, 99), rng.choice([7, 8, 9, 11, 12, 13])
    return _numeric(f"What is the remainder when {a} × {b} + {c} is divided by {divisor}?", (a * b + c) % divisor, "",
                    expression=f"{a} × {b} + {c}", divisor=divisor)


# Ordering: putting five to seven things in order from comparisons, and reading a position off the order.

def _comparisons(order: list[str], rng: random.Random, extra: int) -> list[tuple[str, str]]:
    """Every neighbouring pair of ``order``, which is what fixes it, and ``extra`` pairs further apart, each as
    (the one that comes first, the one that comes later), shuffled."""
    pairs = [(order[i], order[i + 1]) for i in range(len(order) - 1)]
    pairs += rng.sample([(order[i], order[j]) for i in range(len(order)) for j in range(i + 2, len(order))], extra)
    rng.shuffle(pairs)
    return pairs


def _said(pairs: list[tuple[str, str]], rng: random.Random, forward: str, backward: str) -> str:
    """Each pair said one of two ways round, as in "Ana is taller than Ben." or "Ben is shorter than Ana."."""
    return " ".join(f"{a} {forward} {b}." if rng.random() < 0.5 else f"{b} {backward} {a}." for a, b in pairs)


@_template("ordering/heights")
def _or_heights(rng: random.Random) -> Made:
    order = rng.sample(_PEOPLE, 6)                                   # tallest first
    facts = _comparisons(order, rng, 1)
    place, ask = rng.choice([(1, "second tallest"), (2, "third tallest"), (3, "third shortest"), (4, "second shortest")])
    return _choice(f"Six friends compare heights, and no two are the same height. {_said(facts, rng, 'is taller than', 'is shorter than')} "
                   f"Who is the {ask} of the six?", order[place], NAME, names=sorted(order), facts=facts, ask=ask)


@_template("ordering/race")
def _or_race(rng: random.Random) -> Made:
    order = rng.sample(_PEOPLE, 7)                                   # the winner first
    facts = _comparisons(order, rng, 1)
    place, side = rng.randint(1, 5), rng.choice(["ahead of", "behind"])
    return _numeric(f"Seven runners finished a race, with no ties. {_said(facts, rng, 'finished ahead of', 'finished behind')} How many "
                    f"of the seven finished {side} {order[place]}?", place if side == "ahead of" else 6 - place, COUNT,
                    names=sorted(order), facts=facts, side=side, runner=order[place])


@_template("ordering/ages")
def _or_ages(rng: random.Random) -> Made:
    names, youngest = rng.sample(_PEOPLE, 5), rng.randint(6, 30)
    ages = dict(zip(names, rng.sample(range(youngest, youngest + 12), 5)))
    links = []                                                       # each person after the first is tied to an earlier one
    for i in range(1, 5):
        older, younger = sorted([names[i], rng.choice(names[:i])], key=ages.get, reverse=True)
        links.append((older, younger, ages[older] - ages[younger]))
    rng.shuffle(links)
    said = " ".join(f"{older} is {gap} year{'s' if gap > 1 else ''} older than {younger}." if rng.random() < 0.5
                    else f"{younger} is {gap} year{'s' if gap > 1 else ''} younger than {older}." for older, younger, gap in links)
    known, ranks = rng.choice(names), ["oldest", "second oldest", "third oldest", "second youngest", "youngest"]
    ask = rng.choice(ranks)
    return _choice(f"Five cousins all have different ages. {said} {known} is {ages[known]} years old. Who is the {ask} of the five?",
                   sorted(names, key=ages.get, reverse=True)[ranks.index(ask)], NAME,
                   names=sorted(names), links=links, known=(known, ages[known]), ask=ask)


@_template("ordering/prices")
def _or_prices(rng: random.Random) -> Made:
    order = rng.sample(_PEOPLE, 6)                                   # whoever paid most first
    facts = _comparisons(order, rng, 1)
    place = rng.randrange(4)
    ends = rng.sample([order[place], order[place + 2]], 2)
    return _choice(f"Six friends each bought a bicycle, and no two paid the same price. {_said(facts, rng, 'paid more than', 'paid less than')} "
                   f"Exactly one of them paid an amount between what {ends[0]} paid and what {ends[1]} paid. Who?", order[place + 1], NAME,
                   names=sorted(order), facts=facts, ends=ends)


def _queue_holds(clue: tuple, queue: tuple[str, ...]) -> bool:
    kind, first, *rest = clue
    at = queue.index(first)
    if kind in ("front", "back"):
        return at == (0 if kind == "front" else len(queue) - 1)
    other = queue.index(rest[0])
    if kind == "between":                                            # that many people stand between the two
        return abs(at - other) == rest[1] + 1
    return at == other + 1 if kind == "directly behind" else at < other


def _queue_said(clue: tuple) -> str:
    if clue[0] == "between":
        return f"Exactly {'one person stands' if clue[3] == 1 else 'two people stand'} between {clue[1]} and {clue[2]}."
    return {"front": "{0} is at the front.", "back": "{0} is at the back.", "directly behind": "{0} is directly behind {1}.",
            "ahead": "{0} is somewhere ahead of {1}."}[clue[0]].format(*clue[1:])


def _pin_down(clues: list[tuple], worlds: list, holds: Callable[[tuple, object], bool], rng: random.Random) -> list[tuple] | None:
    """Some of ``clues``, in a random order, that leave exactly one of ``worlds`` possible, none of which could be
    left out; None when even all of them leave more than one."""
    rng.shuffle(clues)
    chosen, left = [], list(worlds)
    for clue in clues:
        fewer = [world for world in left if holds(clue, world)]
        if len(fewer) < len(left):
            chosen, left = chosen + [clue], fewer
        if len(left) == 1:
            break
    if len(left) != 1:
        return None
    for clue in list(chosen):
        others = [other for other in chosen if other is not clue]
        if sum(all(holds(other, world) for other in others) for world in worlds) == 1:
            chosen = others
    return chosen


@_template("ordering/queue")
def _or_queue(rng: random.Random) -> Made:
    while True:
        size = rng.choice([5, 6])
        order = rng.sample(_PEOPLE, size)                            # front of the queue first
        apart = [(i, j) for i in range(size) for j in range(i + 2, size)]
        clues = [("front", order[0]), ("back", order[-1])]
        clues += [("directly behind", order[i + 1], order[i]) for i in rng.sample(range(size - 1), 2)]
        clues += [("ahead", order[i], order[j]) for i, j in rng.sample(apart, 3)]
        clues += [("between", *rng.sample([order[i], order[i + gap + 1]], 2), gap) for gap in (1, 2) for i in [rng.randrange(size - gap - 1)]]
        chosen = _pin_down(clues, list(permutations(sorted(order))), _queue_holds, rng)
        if chosen and 4 <= len(chosen) <= 6:
            break
    said = " ".join(_queue_said(clue) for clue in chosen)
    place = rng.randint(1, size - 2)
    names = sorted(order)
    return _choice(f"{_COUNTS[size]} people stand in a single queue at a bakery: {', '.join(names[:-1])} and {names[-1]}. {said} Who is "
                   f"{_ORDINALS[place]} in the queue, counting from the front?", order[place], NAME,
                   names=names, clues=chosen, ask=_ORDINALS[place])


@_template("ordering/scores")
def _or_scores(rng: random.Random) -> Made:
    order = rng.sample(_PEOPLE, 7)                                   # the top score first
    facts = _comparisons(order, rng, 1)
    apart = rng.randint(1, 4)                                        # how many scored between the two who are named
    upper = rng.randint(0, 5 - apart)
    lower = upper + apart + 1
    return _numeric(f"Seven players took a quiz, and no two got the same score. {_said(facts, rng, 'scored higher than', 'scored lower than')} "
                    f"How many of the seven scored lower than {order[upper]} but higher than {order[lower]}?", lower - upper - 1, COUNT,
                    names=sorted(order), facts=facts, upper=order[upper], lower=order[lower])


# Logic: small deduction puzzles. Each is built by adding clues until only one answer is left.

def _owner_holds(clue: tuple, owner: dict[str, str]) -> bool:
    return owner[clue[1]] != clue[2] if clue[0] == "not" else owner[clue[1]] in clue[2:]


@_template("logic/owners")
def _lg_owners(rng: random.Random) -> Made:
    while True:
        people, pets = sorted(rng.sample(_PEOPLE, 4)), rng.sample(["cat", "dog", "parrot", "rabbit", "hamster", "goldfish", "tortoise"], 4)
        owner = dict(zip(pets, rng.sample(people, 4)))
        clues = [("not", pet, person) for pet in pets for person in people if owner[pet] != person]
        clues += [("either", pet, *rng.sample([owner[pet], rng.choice([person for person in people if person != owner[pet]])], 2)) for pet in pets]
        chosen = _pin_down(clues, [dict(zip(pets, order)) for order in permutations(people)], _owner_holds, rng)
        if chosen and len(chosen) <= 6:
            break
    said = " ".join(f"{clue[2]} does not own the {clue[1]}." if clue[0] == "not" else f"The {clue[1]} belongs to either {clue[2]} or {clue[3]}."
                    for clue in chosen)
    asked = rng.choice(pets)
    return _choice(f"{', '.join(people[:3])} and {people[3]} each own exactly one of four pets: a {', a '.join(pets[:3])} and a {pets[3]}. "
                   f"{said} Who owns the {asked}?", owner[asked], NAME, people=people, pets=pets, clues=chosen, asked=asked)


def _seat_holds(clue: tuple, row: tuple[str, ...]) -> bool:
    kind, first, *rest = clue
    at = row.index(first)
    if kind in ("end", "inside"):
        return (at in (0, len(row) - 1)) == (kind == "end")
    if kind == "seat":
        return at == rest[0] - 1
    other = row.index(rest[0])
    return {"next": abs(at - other) == 1, "apart": abs(at - other) > 1, "left": at < other}[kind]


@_template("logic/seats")
def _lg_seats(rng: random.Random) -> Made:
    while True:
        row = rng.sample(_PEOPLE, 5)                                 # seat 1 first
        pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
        given = rng.randrange(5)
        clues = [("seat", row[given], given + 1), ("end", rng.choice([row[0], row[4]])), ("inside", rng.choice(row[1:4]))]
        clues += [("next", *rng.sample([row[i], row[i + 1]], 2)) for i in rng.sample(range(4), 2)]
        clues += [("apart", *rng.sample([row[i], row[j]], 2)) for i, j in rng.sample([pair for pair in pairs if pair[1] - pair[0] > 1], 2)]
        clues += [("left", row[i], row[j]) for i, j in rng.sample(pairs, 2)]
        chosen = _pin_down(clues, list(permutations(sorted(row))), _seat_holds, rng)
        if chosen and 4 <= len(chosen) <= 6:
            break
    said = " ".join({"seat": "{0} sits in seat {1}.", "end": "{0} sits at one of the two ends.", "inside": "{0} does not sit at either end.",
                     "next": "{0} sits directly next to {1}.", "apart": "{0} does not sit next to {1}.",
                     "left": "{0} sits somewhere to the left of {1}."}[clue[0]].format(*clue[1:]) for clue in chosen)
    asked = rng.choice([seat for seat in range(1, 6) if ("seat", row[seat - 1], seat) not in chosen])
    names = sorted(row)
    return _choice(f"Five friends, {', '.join(names[:4])} and {names[4]}, sit in a row of five seats numbered 1 to 5 from left to right. "
                   f"{said} Who sits in seat {asked}?", row[asked - 1], NAME, names=names, clues=chosen, asked=asked)


def _spoken(statements: list[tuple], said: dict[str, str]) -> str:
    """Each speaker's statement in quotation marks; a speaker who names himself or herself says "I"."""
    return " ".join(f"{speaker} says: \"{said[kind].format(*['I' if name == speaker else name for name in names])}\""
                    for speaker, kind, *names in statements)


@_template("logic/culprit")
def _lg_culprit(rng: random.Random) -> Made:
    while True:
        people, one = sorted(rng.sample(_PEOPLE, 4)), rng.choice(["true", "false"])
        statements = []
        for speaker in people:
            others, kind = [person for person in people if person != speaker], rng.choice(["did", "did", "did not", "did not", "self", "or"])
            statements.append((speaker, "did not", speaker) if kind == "self" else (speaker, kind, *rng.sample(others, 2 if kind == "or" else 1)))
        fits = [suspect for suspect in people
                if sum((suspect in names) == (kind != "did not") for _, kind, *names in statements) == (1 if one == "true" else 3)]
        if len(fits) == 1:
            break
    said = _spoken(statements, {"did": "{0} did it.", "did not": "{0} did not do it.", "or": "It was {0} or {1}."})
    return _choice(f"One of four children broke a window: {', '.join(people[:3])} or {people[3]}. {said} Exactly one of these four "
                   f"statements is {one}. Who broke the window?", fits[0], NAME, people=people, statements=statements, one=one)


@_template("logic/truth_teller")
def _lg_truth_teller(rng: random.Random) -> Made:
    while True:
        people, statements = sorted(rng.sample(_PEOPLE, 4)), []
        for speaker in people:
            others, kind = [person for person in people if person != speaker], rng.choice(["liar", "liar", "honest", "among"])
            statements.append((speaker, kind, *rng.sample(others, 2 if kind == "among" else 1)))
        fits = [honest for honest in people
                if all(((honest in names) == (kind != "liar")) == (speaker == honest) for speaker, kind, *names in statements)]
        if len(fits) == 1:
            break
    said = _spoken(statements, {"liar": "{0} is a liar.", "honest": "{0} is the truthful one.", "among": "The truthful one is {0} or {1}."})
    return _choice(f"Exactly one of four islanders, {', '.join(people[:3])} and {people[3]}, always tells the truth; the other three "
                   f"always lie. {said} Who is the one that always tells the truth?", fits[0], NAME, people=people, statements=statements)


@_template("logic/clubs")
def _lg_clubs(rng: random.Random) -> Made:
    where = rng.choice(["a class of {} pupils", "an office of {} people", "a club of {} members", "a street of {} households"])
    first, second = rng.choice([("play chess", "play tennis"), ("speak French", "speak Spanish"), ("own a cat", "own a dog"),
                                ("drink tea", "drink coffee"), ("can ski", "can skate")])
    only_first, both, only_second, neither = rng.randint(3, 12), rng.randint(2, 9), rng.randint(3, 12), rng.randint(1, 8)
    ask = rng.choice(["both", "first only", "exactly one"])
    said = {"both": "do both", "first only": f"{first} but do not {second.removeprefix('can ')}", "exactly one": "do exactly one of the two"}[ask]
    return _numeric(f"In {where.format(only_first + both + only_second + neither)}, {only_first + both} {first}, {only_second + both} "
                    f"{second}, and {neither} do neither. How many of them {said}?",
                    {"both": both, "first only": only_first, "exactly one": only_first + only_second}[ask], COUNT,
                    total=only_first + both + only_second + neither, first=only_first + both, second=only_second + both,
                    neither=neither, ask=ask)


def _number_holds(clue: tuple, number: int) -> bool:
    tens, ones = divmod(number, 10)
    return {"digit sum": lambda: tens + ones == clue[1], "digits differ": lambda: abs(tens - ones) == clue[1], "odd": lambda: number % 2 == 1,
            "even": lambda: number % 2 == 0, "divisible": lambda: number % clue[1] == 0, "tens larger": lambda: tens > ones,
            "ones larger": lambda: ones > tens, "same digits": lambda: tens == ones, "above": lambda: number > clue[1],
            "below": lambda: number < clue[1]}[clue[0]]()


@_template("logic/number")
def _lg_number(rng: random.Random) -> Made:
    while True:
        secret = rng.randint(10, 99)
        tens, ones = divmod(secret, 10)
        clues = [("digit sum", tens + ones), ("odd",) if secret % 2 else ("even",),
                 ("tens larger",) if tens > ones else ("ones larger",) if ones > tens else ("same digits",)]
        clues += [("digits differ", abs(tens - ones))] * (tens != ones) + [("divisible", n) for n in (3, 4, 5, 6, 7, 8, 9, 11) if secret % n == 0]
        if secret > 20:
            clues.append(("above", rng.randrange(10, secret, 10)))
        if secret < 80:
            clues.append(("below", rng.randrange(secret // 10 * 10 + 10, 100, 10)))
        chosen = _pin_down(clues, list(range(10, 100)), _number_holds, rng)
        if chosen and 3 <= len(chosen) <= 5:
            break
    said = " ".join({"digit sum": "Its two digits add up to {0}.", "digits differ": "Its two digits differ by {0}.", "odd": "It is odd.",
                     "even": "It is even.", "divisible": "It is divisible by {0}.", "tens larger": "Its tens digit is larger than its ones digit.",
                     "ones larger": "Its ones digit is larger than its tens digit.", "same digits": "Its two digits are the same.",
                     "above": "It is greater than {0}.", "below": "It is less than {0}."}[clue[0]].format(*clue[1:]) for clue in chosen)
    return _numeric(f"I am thinking of a whole number from 10 to 99. {said} What is the number?", secret, COUNT, clues=chosen)


# Rates: work, speed, mixtures and unit prices.

@_template("rates/tank")
def _rt_tank(rng: random.Random) -> Made:
    while True:
        a, b, drain = rng.choice([2, 3, 4, 5, 6, 8, 10, 12]), rng.choice([3, 4, 5, 6, 8, 10, 12, 15]), rng.choice([6, 8, 10, 12, 15, 20, 24])
        if a != b and drain > min(a, b):
            break
    return _numeric(f"A tank has two inlet pipes and a drain. Pipe A alone fills the empty tank in {a} hours, pipe B alone fills it in "
                    f"{b} hours, and the drain alone empties the full tank in {drain} hours. Starting with the tank empty and with "
                    "both pipes and the drain open, how many hours does it take to fill the tank?",
                    1 / (Fraction(1, a) + Fraction(1, b) - Fraction(1, drain)), a=a, b=b, drain=drain)


@_template("rates/crew")
def _rt_crew(rng: random.Random) -> Made:
    workers, days = rng.randint(5, 12), rng.randint(6, 20)
    worked, leave = rng.randint(2, days - 2), rng.randint(2, workers - 2)
    return _numeric(f"A team of {workers} workers, all working at the same steady rate, can finish a job in {days} days. They start together, "
                    f"but after {worked} days {leave} of them leave. How many more days do the remaining workers need to finish the "
                    "job?", Fraction(workers * (days - worked), workers - leave), workers=workers, days=days, worked=worked, leave=leave)


@_template("rates/catch_up")
def _rt_catch_up(rng: random.Random) -> Made:
    slow, fast, head = rng.choice([12, 15, 16, 18, 20, 24]), rng.choice([40, 45, 48, 50, 54, 60, 72]), rng.randint(2, 4)
    return _numeric(f"A cyclist leaves a village riding at a steady {slow} km/h. {_COUNTS[head]} hours later a van leaves the same village "
                    f"along the same road at a steady {fast} km/h. How many hours after the van sets off does it catch up with the "
                    "cyclist?", Fraction(slow * head, fast - slow), slow=slow, fast=fast, head=head)


@_template("rates/round_trip")
def _rt_round_trip(rng: random.Random) -> Made | None:
    distance, (out, back) = rng.choice([60, 90, 120, 180, 240, 360]), rng.sample([30, 40, 45, 48, 50, 60, 72, 75, 80, 90], 2)
    return _numeric(f"A courier drives {distance} km from the depot to a customer at a steady {out} km/h and returns along the same "
                    f"road at a steady {back} km/h. What is the courier's average speed for the whole round trip, in km/h?",
                    Fraction(2 * out * back, out + back), tempting=(Fraction(out + back, 2),),      # the plain mean of the two speeds
                    distance=distance, out=out, back=back)


@_template("rates/mixture")
def _rt_mixture(rng: random.Random) -> Made:
    litres, weak, strong = rng.choice([2, 3, 4, 5, 6, 8, 10, 12]), rng.randrange(10, 35, 5), rng.randrange(50, 95, 10)
    target = rng.randrange(weak + 5, strong, 5)
    return _numeric(f"A chemist has {litres} litres of a solution that is {weak}% acid. How many litres of a {strong}% acid solution "
                    f"must be added to obtain a mixture that is {target}% acid?", Fraction(litres * (target - weak), strong - target),
                    litres=litres, weak=weak, strong=strong, target=target)


@_template("rates/unit_price")
def _rt_unit_price(rng: random.Random) -> Made:
    while True:
        sizes, per_litre = rng.sample([250, 400, 500, 600, 750, 800, 1000, 1200, 1500], 3), rng.choice([8, 10, 12, 15, 18, 20])
        prices = [max(2, (size * per_litre + 500) // 1000 + rng.randint(-1, 2)) for size in sizes]
        best = _close_best([Fraction(1000 * price, size) for size, price in zip(sizes, prices)], 2, lowest=True)
        if best is not None:
            break
    lines = " ".join(f"Bottle {letter} holds {size} ml and costs ${price}." for letter, size, price in zip("ABC", sizes, prices))
    return _choice(f"A shop sells the same olive oil in three bottles. {lines} Which bottle has the lowest price per millilitre, A, B "
                   "or C?", "ABC"[best], LETTER, sizes=sizes, prices=prices)


@_template("rates/presses")
def _rt_presses(rng: random.Random) -> Made:
    a, b, c, d = rng.choice([20, 30, 40, 50, 60]), rng.choice([2, 3, 4, 5]), rng.choice([15, 25, 35, 45]), rng.choice([2, 3, 4, 6])
    leaflets = rng.choice([600, 900, 1200, 1500, 1800])
    return _numeric(f"One printing press prints {a} leaflets every {b} minutes, and a second press prints {c} leaflets every {d} "
                    f"minutes. Running together at these steady rates, how many minutes do the two presses need to print {leaflets} "
                    "leaflets?", leaflets / (Fraction(a, b) + Fraction(c, d)), a=a, b=b, c=c, d=d, leaflets=leaflets)


def templates(family: str) -> tuple[str, ...]:
    """The names of a family's version-2 templates, in the order their questions are generated."""
    return tuple(name for name in TEMPLATES if name.split("/")[0] == family)


def instances(seed: int, template: str, count: int) -> list[tuple[Question, dict]]:
    """``count`` distinct questions from one version-2 template, each with the quantities its maker drew. The same
    for the same seed, and a longer list starts with the shorter one."""
    family, name = template.split("/")
    rng, seen, made, tries = random.Random(f"battery2-{seed}-{family}-{name}"), set(), [], 0
    while len(made) < count:
        tries += 1
        if tries > 200 * count:
            raise ValueError(f"The {template} template cannot make {count} different questions")
        prompt, answer, kind, drawn = TEMPLATES[template](rng)
        if prompt not in seen:
            seen.add(prompt)
            made.append((Question(family, prompt, answer, kind, template), drawn))
    return made


def generate(seed: int, per_family: int, families: tuple[str, ...] | None = None, version: int = 1) -> list[Question]:
    """``per_family`` distinct questions from each family, the same for the same seed.

    Version 1 is the original battery: nine families, one wording each. Version 2 has eleven families of several
    templates; a family's questions are shared as evenly as possible among its templates (the first templates get
    the remainder) and come family by family, template by template."""
    if version not in (1, 2):
        raise ValueError(f"There is no version {version} of the battery")
    families = (FAMILIES if version == 1 else FAMILIES_V2) if families is None else families
    known = _MAKERS if version == 1 else FAMILIES_V2
    if unknown := [family for family in families if family not in known]:
        raise ValueError(f"Version {version} of the battery has no family called {', '.join(unknown)}")
    questions: list[Question] = []
    for family in families:
        if version == 2:
            names = templates(family)
            for index, name in enumerate(names):
                questions += [question for question, _ in instances(seed, name, per_family // len(names) + (index < per_family % len(names)))]
            continue
        rng, seen, tries = random.Random(f"battery-{seed}-{family}"), set(), 0
        while len(seen) < per_family:
            tries += 1
            if tries > 200 * per_family:
                raise ValueError(f"The {family} family cannot make {per_family} different questions")
            question = _MAKERS[family](rng)
            if question.prompt not in seen:
                seen.add(question.prompt)
                questions.append(replace(question, template=family))
    return questions


_ANSWER = re.compile(r"answer\s*[:=]\s*(.+)", re.IGNORECASE)
_NUMBER = re.compile(r"-?\$?\s*\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d[\d,]*(?:\.\d+)?)?\s*%?")


def final_answer(text: str) -> str | None:
    """What follows the last "Answer:" in a reply, on its line."""
    found = _ANSWER.findall(text)
    return found[-1].strip().strip("*`. ") if found else None


def as_number(text: str) -> Fraction | None:
    """A number written as an integer, a decimal, a fraction or a percentage; None when there is none."""
    match = _NUMBER.search(text.replace("−", "-").replace("\\frac", ""))
    if not match:
        return None
    raw = match.group(0).replace("$", "").replace(",", "").replace(" ", "")
    percent = raw.endswith("%")
    raw = raw.rstrip("%")
    try:
        if "/" in raw:
            top, bottom = raw.split("/")
            value = Fraction(top) / Fraction(bottom)
        else:
            value = Fraction(raw)
    except (ValueError, ZeroDivisionError):
        return None
    return value / 100 if percent else value


def grade(question: Question, reply: str) -> bool:
    """Whether a reply's final answer is right. A number may be off by a rounding of its third decimal."""
    given = final_answer(reply)
    if given is None:
        return False
    if question.kind == "choice":
        words = re.findall(r"[A-Za-z]+", given)
        return bool(words) and words[0].lower() == question.answer.lower()
    if question.kind == "text":
        return " ".join(given.lower().split()) == " ".join(question.answer.lower().split())
    value = as_number(given)
    if value is None:
        return False
    truth = Fraction(question.answer)
    return abs(value - truth) <= max(Fraction(1, 200), abs(truth) / 200)
