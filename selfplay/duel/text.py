"""The two prompts of the duel, and reading a reply to each.

The challenger is asked for a program and answers with one fenced block. The solver is shown a program and
asked what it prints; it works through it in the reply and ends on "Answer: N".
"""
from __future__ import annotations

import re

from . import lang
from .lang import Program, check

# Hand-written programs shown to the challenger as examples before it has written any of its own. They are
# deliberately not the shapes of the ladder (ladder.py), which is the measure.
SEEDS: tuple[Program, ...] = tuple(check(source) for source in (
    "a = 5\nb = 9\nc = a * b - 7\nprint(c % 6 + b)",
    "x = 3\nfor i in range(4):\n    x = x * 2 - i\nprint(x)",
    "n = 17\nsteps = 0\nwhile n != 1:\n    n = n // 2 if n % 2 == 0 else n - 1\n    steps += 1\nprint(steps)",
    "low = 2\nhigh = 30\nwhile high - low > 3:\n    mid = (low + high) // 2\n    if mid * mid > 90:\n        high = mid\n    else:\n        low = mid\nprint(low + high)",
    "s = 0\nfor i in range(2, 7):\n    s += max(i, 4) - min(i, 3)\nprint(s)",
    "a = 4\nb = 11\nfor i in range(3):\n    if a < b:\n        a += b % 4\n    else:\n        b += a // 2\nprint(a * b)",
    "t = 1\nfor i in range(1, 4):\n    for j in range(i):\n        t += i - j\nprint(t)",
    "x = 20\nflag = 0\nfor i in range(5):\n    if x % 3 == 0 and i > 1:\n        flag += 1\n    x -= i + 2\nprint(flag * 10 + x)",
))

RULES = (f"- Whole numbers only, none above {lang.MAX_LITERAL} written in the program. Variables, + - * // %, comparisons, "
         "and / or / not, abs, min, max.\n"
         "- Statements: assignment, += -= *= //= %=, for ... in range(...), while, if / elif / else.\n"
         "- No functions, lists, strings, imports, break or continue.\n"
         "- The last line is the only print, and it prints one whole number.\n"
         f"- At most {lang.MAX_STATEMENTS} statements. It must finish within {lang.MAX_STEPS} steps and never divide by zero.")
FENCE = re.compile(r"```[ \t]*(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
ANSWER = re.compile(r"answer\s*[:=]\s*", re.IGNORECASE)
NUMBER = re.compile(r"[\s*`$\\(\[{\"']*(-?\d[\d,]*)")


def block(source: str) -> str:
    return f"```python\n{source.strip()}\n```"


def solve(source: str) -> str:
    """The solver's prompt for one program."""
    return ("What does this program print?\n\n" + block(source) + "\n\n"
            "Work through it line by line, keeping track of each variable, and keep it short. Then finish with a line of the "
            "form \"Answer: N\", where N is the number it prints.")


def challenge(examples: list[str]) -> str:
    """The challenger's prompt. ``examples`` are earlier programs, shown for the format and to be different from."""
    shown = "\n\n".join(block(source) for source in examples)
    return ("Write a short program for someone else to work out by hand, in a small subset of Python.\n\n"
            "The subset:\n" + RULES + "\n\n"
            "Aim for a program whose output a careful reader gets right only about half the time: more than a glance, "
            "less than a slog.\n\n"
            f"Here are {len(examples)} earlier programs. Write one that is different from them:\n\n" + shown + "\n\n"
            "Reply with your program in one ```python block and nothing else.")


def program_of(reply: str) -> str | None:
    """The program a challenger's reply holds: the text of its first fenced block; None when there is none."""
    found = FENCE.search(reply)
    return found.group(1) if found else None


def answer_of(reply: str) -> tuple[int | None, bool]:
    """The number a solver's reply ends on, and whether the reply got as far as an answer line at all."""
    marks = list(ANSWER.finditer(reply))
    if not marks:
        return None, False
    number = NUMBER.match(reply[marks[-1].end():])
    return (int(number.group(1).replace(",", "")) if number else None), True
