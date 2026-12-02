"""Complete the one-off RunPod comparison after its calibration and base jobs have started.

Run from the repository root with python -m scripts.gamekit_practice_study.
Only the four selected-adapter jobs can be rented here, once each, with a $9 limit each.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
import random
from statistics import mean
import subprocess
import sys
import time

from selfplay.gamekit import family

RUNS = Path("runs/gamekit")
SCREEN = RUNS / "practice-skill-screen-s4901"
STUDY = Path("runs/gamekit-practice-study-v1")
SLOTS = Path("runs/lab/cloud")
ARMS = ("random", "targeted")
ENDPOINTS = ("kit", "kuhn", "leduc", "liars-dice")
METRICS = ("against_solver", "share_of_random", "legal", "fallback_against_solver")


def save_new(name, payload):
    with (STUDY / name).open("x") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")


def load(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def select(scores):
    """The confirmation panel is intentionally not an input."""
    def rank(pair):
        ordered = sorted((0, *pair), key=scores.__getitem__)
        gaps = [scores[b] - scores[a] for a, b in zip(ordered, ordered[1:])]
        return min(gaps), sum(gaps), tuple(-step for step in pair)
    other = max(itertools.combinations(sorted(set(scores) - {0}), 2), key=rank)
    return sorted((0, *other), key=scores.__getitem__)


def checkpoint_path(step):
    if step == 0:
        return ""
    return str(SCREEN / ("adapter" if step == 160 else f"adapter-{step:04d}"))


def select_and_confirm():
    if load(SCREEN / "summary.json")["steps"] != 160:
        raise RuntimeError("Calibration stopped before the five candidate readings were complete")
    data = rows(SCREEN / "curve.jsonl")
    if [r["step"] for r in data] != [0, 40, 80, 120, 160] or any("named" in r for r in data):
        raise RuntimeError("Unexpected calibration schedule or a named-game reading in calibration")
    expected = family.practice_panels()
    rank_names = [family.name(g) for g in expected["skill-screen"]]
    confirm_names = [family.name(g) for g in expected["skill-confirm"]]
    by_step = {r["step"]: {g["game"]: g for g in r["family"]["games"]} for r in data}
    if any(set(games) != set(rank_names + confirm_names) for games in by_step.values()):
        raise ValueError("Calibration panel mismatch")
    scores = {s: mean(games[n]["against_solver"] for n in rank_names) for s, games in by_step.items()}
    selected = select(scores)
    save_new("checkpoint-selection.json", {"screen_scores": scores, "selected_by_strength": selected,
             "weights": {s: (digest(Path(checkpoint_path(s)) / "adapter_model.safetensors") if s else "base Qwen/Qwen3.5-2B")
                         for s in selected}})
    # Only after writing the immutable selection, open the independent confirmation readings.
    groups = [[i for i, g in enumerate(expected["skill-confirm"]) if family.kind(g) == kind] for kind in family.KINDS]
    rng = random.Random(8101)
    subsets = [[rng.choice(group) for group in groups for _ in group] for _ in range(20000)]
    gaps = []
    for low, high in zip(selected, selected[1:]):
        delta = [by_step[high][g]["against_solver"] - by_step[low][g]["against_solver"] for g in confirm_names]
        boot = sorted(sum(delta[i] for i in ix) / len(ix) for ix in subsets)
        gaps.append({"from": low, "to": high, "gap": mean(delta), "lower_bound": boot[499]})
    save_new("checkpoint-confirmation.json", {"gaps": gaps, "three_levels_confirmed": all(g["lower_bound"] > 0 for g in gaps)})
    return selected


def comparisons(selected):
    return [(0, 5100), *zip(sorted(set(selected) - {0}), (5200, 5300))]


def output(arm, seed):
    return RUNS / f"practice-{arm}-s{seed}"


def verify_run(arm, seed, step):
    folder = output(arm, seed)
    cfg = load(folder / "config.json")
    if cfg["seed"] != seed or cfg["config"]["train"]["practice"] != arm or cfg["config"]["train"]["init_from"] != checkpoint_path(step):
        raise ValueError(f"Incorrect starting checkpoint, arm or seed in {folder}")
    summary = load(folder / "summary.json")
    curve = rows(folder / "curve.jsonl")
    choices = rows(folder / "practice-choices.jsonl")
    diagnostics = rows(folder / "practice-diagnostics.jsonl")
    updates = load(folder / "steps.json")
    if (summary["steps"] != 96 or [r["step"] for r in curve] != [0, 96] or
        [r["step"] for r in updates] != list(range(1, 97)) or [r["step"] for r in choices] != list(range(1, 97)) or
        [r["step"] for r in diagnostics] != [0, 24, 48, 72]):
        raise ValueError(f"Incomplete or duplicated training or measurement schedule in {folder}")
    for r in choices:
        if r["arm"] != arm or r["game"] != r["menu"][r["kind"]] or updates[r["step"]-1]["game"] != r["game"]:
            raise ValueError(f"Lost game-to-update binding at {folder} step {r['step']}")
    values = {}
    for key in ENDPOINTS:
        at = ([{m: mean(g[m] for g in r["family"]["games"]) for m in METRICS} for r in curve] if key == "kit"
              else [r["named"][key] for r in curve])
        values[key] = {m: {"before": at[0][m], "after": at[1][m], "change": at[1][m] - at[0][m]} for m in METRICS}
    return choices, values, digest(folder / "adapter/adapter_model.safetensors")


def report(selected):
    results, missing = [], []
    for step, block in comparisons(selected):
        for seed in range(block + 1, block + 4):
            try:
                rand, rv, rh = verify_run("random", seed, step)
                target, tv, th = verify_run("targeted", seed, step)
                if any(a["menu"] != b["menu"] for a, b in zip(rand, target)):
                    raise ValueError("The paired menus differ")
                if rh == th:
                    raise ValueError("The arms have identical final adapter bytes")
                effects = {k: {m: tv[k][m]["change"] - rv[k][m]["change"] for m in METRICS} for k in ENDPOINTS}
                results.append({"start_step": step, "training_seed": seed, "random": rv, "targeted": tv, "paired": effects,
                                "adapter_sha256": {"random": rh, "targeted": th}})
            except (OSError, ValueError, KeyError) as err:
                missing.append({"start_step": step, "seed": seed, "reason": str(err)})
    save_new("paired-results.json", {"confirmation": load(STUDY / "checkpoint-confirmation.json"), "pairs": results, "missing": missing})
    return results, missing


def launch_remaining(selected):
    children = []
    for step, block in comparisons(selected)[1:]:
        for arm in ARMS:
            slot = f"gkp{block}{arm[0]}"
            seeds = list(range(block + 1, block + 4))
            if any(output(arm, s).exists() for s in seeds) or (SLOTS / f"pod-{slot}.json").exists():
                raise RuntimeError(f"The scheduled output or slot for {slot} already exists")
            command = [sys.executable, "-u", "-m", "selfplay.orderbook_lab.cloud", "--slot", slot, "go",
                       f"configs/gamekit/practice-{arm}.toml", "--seeds", *map(str, seeds),
                       "--set", f"train.init_from={json.dumps(checkpoint_path(step))}", "--gpu", "NVIDIA A40",
                       "--hours", "15", "--max-usd", "9", "--pull-every", "15", "--yes"]
            save_new(f"{slot}-intent.json", {"slot": slot, "seeds": seeds, "start_step": step, "arm": arm, "max_usd": 9})
            with (STUDY / f"{slot}.log").open("x") as log:
                children.append((slot, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)))
    return children


def main():
    STUDY.mkdir(exist_ok=True)
    save_new("followup-start.json", {"started_unix": time.time(), "protocol_sha256": digest(Path("docs/gamekit-practice-comparison.md")),
                                     "screen_and_base_slots": ["gkscreen1", "gkbrand1", "gkbtarget1"],
                                     "remaining_slots": 4, "max_usd_per_remaining_slot": 9})
    while (SLOTS / "pod-gkscreen1.json").exists():
        time.sleep(45)
    selected = select_and_confirm()
    children = launch_remaining(selected)
    codes = {slot: child.wait() for slot, child in children}
    while any((SLOTS / f"pod-{slot}.json").exists() for slot in ("gkbrand1", "gkbtarget1")):
        time.sleep(45)
    results, missing = report(selected)
    save_new("completion.json", {"paired_results": len(results), "missing_pairs": len(missing), "launcher_codes": codes})
    if missing:
        raise SystemExit("Some pairs are incomplete; see paired-results.json")


if __name__ == "__main__":
    main()
