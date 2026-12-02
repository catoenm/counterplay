"""Game selection for the paired targeted-versus-random practice experiment."""
from __future__ import annotations

import random
from statistics import mean

from . import family
from .spec import Game


def candidate_menus(seed: int, steps: int, avoid: list[Game]) -> list[dict[str, Game]]:
    """One fresh example of each rule per step. Both arms receive the identical menu."""
    rng = random.Random(f"practice-menus-{seed}")
    used = set(avoid)
    menus = []
    for _ in range(steps):
        menu = {}
        for kind in family.KINDS:
            while True:
                game = family.draw(rng, kind.split("/")[0])
                if family.kind(game) == kind and game not in used:
                    menu[kind] = game
                    used.add(game)
                    break
        menus.append(menu)
    return menus


def weaknesses(diagnostic_rows: list[dict]) -> dict[str, float]:
    """Mean exploitability relative to random, on two practice-only games per rule."""
    scores = {kind: [] for kind in family.KINDS}
    for row in diagnostic_rows:
        scores[row["kind"]].append(row["share_of_random"])
    if any(len(pair) != 2 for pair in scores.values()):
        raise ValueError("Expected two diagnostic games per rule")
    return {kind: mean(values) for kind, values in scores.items()}


def choose_kind(arm: str, seed: int, step: int, scores: dict[str, float]) -> str:
    rng = random.Random(f"practice-choice-{seed}-{step}")
    explore, uniform = rng.random(), rng.choice(family.KINDS)
    if arm == "random" or explore < 0.25:
        return uniform
    if arm != "targeted" or set(scores) != set(family.KINDS):
        raise ValueError("Targeted practice requires diagnostic scores for every rule")
    weakest = sorted(family.KINDS, key=scores.__getitem__, reverse=True)[:2]
    return rng.choice(weakest)
