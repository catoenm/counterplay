"""A tiny language of programs that print one whole number, run by its own interpreter.

A program is written in a small subset of Python, so that a model already knows how to write and read it:

    x = 7
    total = 0
    for i in range(1, 5):
        if (x + i) % 2 == 0:
            total += i * x
        else:
            total -= 1
    print(total)

Whole numbers and truth values only. Statements: assignment, ``+= -= *= //= %=``, ``for`` over ``range``,
``while``, ``if``/``elif``/``else``, ``pass``, and exactly one ``print``, the last line, of one whole number.
Expressions: ``+ - * // %``, comparisons, ``and``/``or``/``not``, ``x if c else y``, ``abs``, ``min``, ``max``.

The text is parsed with Python's own parser and then run here, statement by statement. It is never handed
to Python to execute, so nothing a model writes runs as code. A program is refused (``Refused``) when it
uses anything else, is too long, runs too long, makes a number too large, or divides by zero. What a
program prints here is what Python would print for the same text.

    check(source)        a Program (its output, how many steps it ran, how deeply it nests), or Refused
"""
from __future__ import annotations

import ast
from dataclasses import dataclass

MAX_CHARS = 700            # of source text
MAX_STATEMENTS = 16        # statements written
MAX_STEPS = 400            # statements executed, each loop test included
MAX_NUMBER = 10 ** 7       # any value a program computes
MAX_LITERAL = 99           # any number written in the source: the difficulty is meant to be in the flow, not in long multiplication
WORDS = ("print", "range", "abs", "min", "max")


class Refused(ValueError):
    """Why a text is not a program of this language. ``reason`` is a short fixed label, for counting."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass(frozen=True)
class Program:
    source: str            # as Python writes the parsed program back: one spelling per program
    output: int            # the number it prints
    steps: int             # statements executed, each loop test included
    statements: int        # statements written
    depth: int             # deepest nesting of loops and branches
    key: str               # the source with its variables renamed in order of appearance, so that two programs
                           # that differ only in names have the same key


_BINARY = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
           ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b}
_COMPARE = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b, ast.Lt: lambda a, b: a < b,
            ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b}
_UNARY = (ast.USub, ast.UAdd, ast.Not)
_ALLOWED = (ast.Module, ast.Assign, ast.AugAssign, ast.For, ast.While, ast.If, ast.Expr, ast.Pass, ast.Name, ast.Load,
            ast.Store, ast.Constant, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Call, ast.And, ast.Or,
            *_BINARY, *_COMPARE, *_UNARY)
_BLOCKS = (ast.For, ast.While, ast.If)
_STATEMENTS = (ast.Assign, ast.AugAssign, ast.For, ast.While, ast.If, ast.Expr, ast.Pass)


def _depth(body: list[ast.stmt]) -> int:
    deepest = 0
    for node in body:
        if isinstance(node, _BLOCKS):
            deepest = max(deepest, 1 + max(_depth(node.body), _depth(node.orelse)))
    return deepest


def _validate(tree: ast.Module) -> None:
    """Everything that can be refused without running the program, branches never taken included."""
    if not tree.body:
        raise Refused("empty")
    prints = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print"]
    last = tree.body[-1]
    if len(prints) != 1 or not (isinstance(last, ast.Expr) and last.value is prints[0]) or len(prints[0].args) != 1:
        raise Refused("print", "exactly one print, of one value, as the last line")
    ranges = {id(node.iter) for node in ast.walk(tree) if isinstance(node, ast.For)}
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise Refused("not in the language", type(node).__name__)
        if isinstance(node, ast.Assign) and not (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
            raise Refused("not in the language", "assignment to anything but one name")
        if isinstance(node, ast.AugAssign) and not (isinstance(node.target, ast.Name) and type(node.op) in _BINARY):
            raise Refused("not in the language", "augmented assignment")
        if isinstance(node, ast.For):
            call = node.iter
            if not (isinstance(node.target, ast.Name) and not node.orelse and isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name) and call.func.id == "range" and 1 <= len(call.args) <= 3):
                raise Refused("not in the language", "for loops run over range(...) only")
        if isinstance(node, ast.While) and node.orelse:
            raise Refused("not in the language", "while ... else")
        if isinstance(node, ast.Expr) and node.value is not prints[0]:
            raise Refused("not in the language", "a bare expression")
        if isinstance(node, ast.Constant) and (type(node.value) not in (int, bool) or abs(node.value) > MAX_LITERAL):
            raise Refused("number", f"whole numbers up to {MAX_LITERAL} only")
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else None
            if name not in WORDS or node.keywords or any(isinstance(arg, ast.Starred) for arg in node.args):
                raise Refused("not in the language", "a call to anything but abs, min, max")
            if (name == "range" and id(node) not in ranges) or (name == "abs" and len(node.args) != 1) \
                    or (name in ("min", "max") and len(node.args) < 2):
                raise Refused("not in the language", f"{name} used that way")
        if isinstance(node, ast.Name) and node.id in WORDS and not isinstance(getattr(node, "ctx", None), ast.Load):
            raise Refused("not in the language", f"{node.id} as a variable")
        if isinstance(node, ast.BinOp) and type(node.op) not in _BINARY:
            raise Refused("not in the language", type(node.op).__name__)
        if isinstance(node, ast.UnaryOp) and not isinstance(node.op, _UNARY):
            raise Refused("not in the language", type(node.op).__name__)
        if isinstance(node, ast.Compare) and any(type(op) not in _COMPARE for op in node.ops):
            raise Refused("not in the language", "a comparison other than == != < <= > >=")
    if sum(isinstance(node, _STATEMENTS) for node in ast.walk(tree)) > MAX_STATEMENTS:
        raise Refused("too long", f"more than {MAX_STATEMENTS} statements")


class _Run:
    def __init__(self) -> None:
        self.names: dict[str, int] = {}
        self.steps = 0
        self.output: int | None = None

    def tick(self) -> None:
        self.steps += 1
        if self.steps > MAX_STEPS:
            raise Refused("runs too long", f"more than {MAX_STEPS} steps")

    def bounded(self, value: int) -> int:
        if abs(value) > MAX_NUMBER:
            raise Refused("number too large")
        return value

    def value(self, node: ast.expr) -> int:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in self.names:
                raise Refused("unknown name", node.id)
            return self.names[node.id]
        if isinstance(node, ast.BinOp):
            left, right = self.value(node.left), self.value(node.right)
            if isinstance(node.op, (ast.FloorDiv, ast.Mod)) and right == 0:
                raise Refused("division by zero")
            return self.bounded(_BINARY[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp):
            inner = self.value(node.operand)
            return (not inner) if isinstance(node.op, ast.Not) else -inner if isinstance(node.op, ast.USub) else +inner
        if isinstance(node, ast.BoolOp):                        # as Python: the deciding operand itself is the value
            result = self.value(node.values[0])
            for following in node.values[1:]:
                if bool(result) != isinstance(node.op, ast.And):
                    return result
                result = self.value(following)
            return result
        if isinstance(node, ast.Compare):
            left = self.value(node.left)
            for op, following in zip(node.ops, node.comparators):
                right = self.value(following)
                if not _COMPARE[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return self.value(node.body if self.value(node.test) else node.orelse)
        arguments = [self.value(arg) for arg in node.args]      # a Call: abs, min or max (validated)
        return {"abs": abs, "min": min, "max": max}[node.func.id](*arguments)

    def block(self, body: list[ast.stmt]) -> None:
        for node in body:
            self.statement(node)

    def statement(self, node: ast.stmt) -> None:
        self.tick()
        if isinstance(node, ast.Assign):
            self.names[node.targets[0].id] = self.value(node.value)
        elif isinstance(node, ast.AugAssign):
            if node.target.id not in self.names:
                raise Refused("unknown name", node.target.id)
            right = self.value(node.value)
            if isinstance(node.op, (ast.FloorDiv, ast.Mod)) and right == 0:
                raise Refused("division by zero")
            self.names[node.target.id] = self.bounded(_BINARY[type(node.op)](self.names[node.target.id], right))
        elif isinstance(node, ast.For):
            bounds = [self.value(arg) for arg in node.iter.args]
            if any(type(bound) is not int for bound in bounds) or (len(bounds) == 3 and bounds[2] == 0):
                raise Refused("range", "whole-number bounds and a step that is not zero")
            for index in range(*bounds):
                self.tick()
                self.names[node.target.id] = index
                self.block(node.body)
        elif isinstance(node, ast.While):
            while True:
                self.tick()
                if not self.value(node.test):
                    break
                self.block(node.body)
        elif isinstance(node, ast.If):
            self.block(node.body if self.value(node.test) else node.orelse)
        elif isinstance(node, ast.Expr):                        # the print
            printed = self.value(node.value.args[0])
            if type(printed) is not int:
                raise Refused("print", "it must print a whole number")
            self.output = printed


class _Rename(ast.NodeTransformer):
    def __init__(self) -> None:
        self.names: dict[str, str] = {}

    def visit_Name(self, node: ast.Name) -> ast.Name:
        if node.id not in WORDS:
            node.id = self.names.setdefault(node.id, f"v{len(self.names)}")
        return node


def check(source: str) -> Program:
    """Parse, validate and run ``source``. Returns the program with what it prints; raises ``Refused`` otherwise."""
    if len(source) > MAX_CHARS:
        raise Refused("too long", f"more than {MAX_CHARS} characters")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise Refused("not Python") from None
    _validate(tree)
    run = _Run()
    try:
        run.block(tree.body)
    except RecursionError:
        raise Refused("not in the language", "nested too deeply") from None
    written = ast.unparse(tree)
    return Program(source=written, output=run.output, steps=run.steps,
                   statements=sum(isinstance(node, _STATEMENTS) for node in ast.walk(tree)), depth=_depth(tree.body),
                   key=ast.unparse(_Rename().visit(ast.parse(written))))
