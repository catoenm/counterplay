"""A fixed ladder of tiny programs at ten levels of difficulty, written by a generator and never by a model.

The ladder is the measure: the same programs for every run, each marked exactly (``lang.check`` knows what
each prints). The levels go from one line of arithmetic to nested loops and three variables that feed each
other. Nothing here is trained on; a program a model happens to write that is also on the ladder is kept
out of its practice.

Levels 11 to 15 are the upper ladder, added when the first run had levels 1 to 8 at 100% after 100 steps
(docs/duel.md). They are the same kinds of program run two to four times as long, so what they ask for is
keeping several values right over a hundred steps and more; their answers need room (about 3,000 tokens).
They come after the first ten, so the first ten are the same programs with or without them.

    fixed(per_level)          the ladder: per_level programs at each of the LEVELS levels, the same every time
    fixed(per_level, TOP)     the same, and then the upper ladder
    make(level, rng)          one new program of a level
"""
from __future__ import annotations

import random

from .lang import Program, Refused, check

LEVELS = 10
TOP = 15
NAMES = ("a", "b", "c", "d", "m", "n", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "acc", "cur", "total", "count", "val")
# Executed steps a program of each level must fall within, so that the levels stay apart.
STEPS = {1: (1, 1), 2: (3, 5), 3: (5, 8), 4: (8, 14), 5: (14, 26), 6: (22, 40), 7: (24, 60), 8: (30, 60), 9: (55, 110), 10: (40, 90),
         11: (85, 130), 12: (80, 130), 13: (120, 200), 14: (140, 240), 15: (190, 320)}
WHAT = {1: "one line of arithmetic", 2: "three assignments", 3: "one branch", 4: "a loop that adds up", 5: "a loop with a branch inside",
        6: "a loop with two variables that feed each other", 7: "a while loop", 8: "a loop inside a loop",
        9: "a loop inside a loop with a branch and two variables", 10: "a long loop with three variables and three branches",
        11: "level 9 with twice the passes", 12: "level 10 with twice the passes", 13: "a while loop around a loop, two variables that feed each other",
        14: "three loops inside each other with a branch", 15: "two long loops, the second starting from what the first left"}


def _write(level: int, rng: random.Random) -> str:
    n = lambda low, high: rng.randint(low, high)              # noqa: E731
    v = rng.sample(NAMES, 4)
    i, j = rng.sample(("i", "j", "k", "h"), 2)
    if level == 1:
        return "print(" + rng.choice(["{} + {} * {}", "{} * {} - {}", "({} + {}) * {}", "{} * {} % {}", "{} - {} + {} * 2"]).format(n(3, 12), n(3, 12), n(2, 9)) + ")"
    if level == 2:
        return (f"{v[0]} = {n(4, 15)}\n{v[1]} = {v[0]} * {n(2, 6)} {rng.choice('+-')} {n(2, 9)}\n"
                f"print({v[1]} {rng.choice(['%', '//'])} {n(3, 7)} + {v[0]})")
    if level == 3:
        return (f"{v[0]} = {n(3, 12)}\n{v[1]} = {n(10, 40)}\nif {v[0]} * {n(2, 5)} {rng.choice(['>', '<', '>='])} {v[1]} {rng.choice('+-')} {n(1, 6)}:\n"
                f"    {v[2]} = {v[1]} - {v[0]}\nelse:\n    {v[2]} = {v[0]} + {v[1]} % {n(3, 7)}\nprint({v[2]} * {n(2, 4)} - {v[0]})")
    if level == 4:
        update = rng.choice([f"{v[0]} += {i} * {n(2, 5)}", f"{v[0]} = {v[0]} + {n(2, 9)} - {i}", f"{v[0]} = {v[0]} * 2 - {i}"])
        return f"{v[0]} = {n(2, 12)}\nfor {i} in range({n(3, 4)}):\n    {update}\nprint({v[0]})"
    if level == 5:
        test = rng.choice([f"{i} % 2 == 0", f"{v[0]} % 3 == 0", f"{i} * {n(2, 4)} > {v[0]}", f"{v[0]} > {n(8, 20)}"])
        return (f"{v[0]} = {n(2, 12)}\nfor {i} in range(1, {n(5, 7)}):\n    if {test}:\n        {v[0]} += {i} * {n(2, 4)}\n"
                f"    else:\n        {v[0]} -= {n(1, 5)}\nprint({v[0]})")
    if level == 6:
        return (f"{v[0]} = {n(1, 6)}\n{v[1]} = {n(1, 6)}\nfor {i} in range({n(5, 7)}):\n    {v[2]} = {v[0]} + {v[1]}\n"
                f"    {v[0]} = {v[1]}\n    {v[1]} = {v[2]} % {n(5, 11)}\nprint({v[0]} * {n(2, 5)} + {v[1]})")
    if level == 7:
        if rng.random() < 0.5:
            return (f"{v[0]} = {n(6, 60)}\n{v[1]} = 0\nwhile {v[0]} > 1:\n    if {v[0]} % 2 == 0:\n        {v[0]} //= 2\n"
                    f"    else:\n        {v[0]} = {v[0]} * 3 + 1\n    {v[1]} += 1\nprint({v[1]} * {n(2, 5)} + {v[0]})")
        return (f"{v[0]} = {n(25, 80)}\n{v[1]} = {n(2, 6)}\n{v[2]} = 0\nwhile {v[0]} > {v[1]}:\n    {v[0]} -= {v[1]}\n"
                f"    {v[1]} += {n(1, 2)}\n    {v[2]} += 1\nprint({v[0]} * {v[2]} + {v[1]})")
    if level == 8:
        inner = rng.choice([f"{v[0]} += {i} * {j} + {n(1, 4)}", f"{v[0]} = {v[0]} + {i} - {j} * {n(2, 3)}",
                            f"if ({i} + {j}) % 2 == 0:\n            {v[0]} += {i} + {n(1, 5)}\n        else:\n            {v[0]} -= {j}"])
        return f"{v[0]} = {n(1, 9)}\nfor {i} in range(1, {n(4, 5)}):\n    for {j} in range({n(3, 4)}):\n        {inner}\nprint({v[0]})"
    if level == 9:
        return (f"{v[0]} = {n(1, 6)}\n{v[1]} = {n(2, 7)}\nfor {i} in range({n(3, 4)}):\n    for {j} in range(1, {n(4, 5)}):\n"
                f"        if ({i} + {j}) % {n(2, 3)} == 0:\n            {v[0]} += {v[1]}\n        else:\n"
                f"            {v[1]} = ({v[1]} + {i} * {j}) % {n(5, 9)}\nprint({v[0]} * {n(2, 3)} + {v[1]})")
    if level == 11:
        return (f"{v[0]} = {n(1, 6)}\n{v[1]} = {n(2, 7)}\nfor {i} in range({n(5, 6)}):\n    for {j} in range(1, {n(6, 7)}):\n"
                f"        if ({i} + {j}) % {n(2, 3)} == 0:\n            {v[0]} += {v[1]}\n        else:\n"
                f"            {v[1]} = ({v[1]} + {i} * {j}) % {n(5, 9)}\nprint({v[0]} * {n(2, 3)} + {v[1]})")
    if level == 12:
        return (f"{v[0]} = {n(3, 9)}\n{v[1]} = {n(3, 9)}\n{v[2]} = {n(0, 3)}\nfor {i} in range({n(18, 24)}):\n"
                f"    if {v[0]} > {v[1]}:\n        {v[0]} = ({v[0]} - {v[1]} + {i}) % {n(11, 19)}\n        {v[2]} += 1\n"
                f"    elif {v[2]} % 2 == 0:\n        {v[1]} = ({v[1]} + {v[2]} * {n(2, 3)}) % {n(13, 23)}\n        {v[2]} = {v[2]} + {v[0]} % {n(2, 4)}\n"
                f"    else:\n        {v[1]} -= {i} % {n(3, 5)}\n        {v[0]} += {v[2]} % {n(4, 7)}\nprint({v[0]} + {v[1]} * {n(2, 3)} - {v[2]})")
    if level == 13:
        return (f"{v[0]} = {n(2, 9)}\n{v[1]} = {n(1, 6)}\n{v[2]} = 0\nwhile {v[2]} < {n(9, 12)}:\n    for {i} in range({n(3, 4)}):\n"
                f"        {v[3]} = ({v[0]} + {v[1]} * {i}) % {n(7, 13)}\n        {v[0]} = {v[1]} + {i}\n        {v[1]} = {v[3]}\n"
                f"    {v[2]} += 1 + {v[1]} % 2\nprint({v[0]} * {n(2, 4)} + {v[1]} + {v[2]})")
    if level == 14:
        k = next(name for name in ("i", "j", "k", "h") if name not in (i, j))
        return (f"{v[0]} = {n(1, 9)}\n{v[1]} = {n(1, 5)}\nfor {i} in range({n(3, 4)}):\n    for {j} in range(1, {n(4, 5)}):\n"
                f"        for {k} in range({n(3, 4)}):\n            if ({i} + {j} * {k}) % {n(2, 3)} == 0:\n                {v[0]} = ({v[0]} + {j} + {v[1]}) % {n(17, 29)}\n"
                f"            else:\n                {v[1]} = ({v[1]} * 2 + {k}) % {n(5, 11)}\nprint({v[0]} * {n(2, 3)} - {v[1]})")
    if level == 15:
        return (f"{v[0]} = {n(2, 9)}\n{v[1]} = {n(2, 9)}\n{v[2]} = 0\nfor {i} in range({n(34, 42)}):\n    if ({v[0]} + {i}) % {n(2, 4)} == 0:\n"
                f"        {v[0]} = ({v[0]} * {n(2, 3)} + {v[1]}) % {n(19, 31)}\n    else:\n        {v[1]} = ({v[1]} + {v[0]} + {i}) % {n(11, 17)}\n"
                f"        {v[2]} += 1\nwhile {v[2]} > 0:\n    {v[0]} = ({v[0]} + {v[2]} * {v[1]}) % {n(23, 37)}\n    {v[1]} = ({v[1]} + {v[0]}) % {n(7, 13)}\n"
                f"    {v[2]} -= 1\nprint({v[0]} * {n(2, 3)} + {v[1]})")
    return (f"{v[0]} = {n(3, 9)}\n{v[1]} = {n(3, 9)}\n{v[2]} = {n(0, 3)}\nfor {i} in range({n(8, 10)}):\n"
            f"    if {v[0]} > {v[1]}:\n        {v[0]} = {v[0]} - {v[1]} + {i}\n        {v[2]} += 1\n"
            f"    elif {v[2]} % 2 == 0:\n        {v[1]} = {v[1]} + {v[2]} * {n(2, 3)}\n        {v[2]} = {v[2]} + {v[0]} % {n(2, 4)}\n"
            f"    else:\n        {v[1]} -= {i}\n        {v[0]} += {v[2]}\nprint({v[0]} + {v[1]} * {n(2, 3)} - {v[2]})")


def make(level: int, rng: random.Random, avoid: set[str] | None = None) -> Program:
    """One program of ``level`` that runs, stays within the level's band of steps, and whose key is not in ``avoid``."""
    low, high = STEPS[level]
    for _ in range(2000):
        try:
            program = check(_write(level, rng))
        except Refused:
            continue
        if low <= program.steps <= high and not (avoid and program.key in avoid):
            return program
    raise RuntimeError(f"No program of level {level} could be written")


def fixed(per_level: int, levels: int = LEVELS) -> list[tuple[int, Program]]:
    """The ladder: ``per_level`` different programs at each level up to ``levels``, the same for every run."""
    out, seen = [], set()
    for level in range(1, levels + 1):
        rng = random.Random(f"duel-ladder-{level}")
        for _ in range(per_level):
            program = make(level, rng, seen)
            seen.add(program.key)
            out.append((level, program))
    return out
