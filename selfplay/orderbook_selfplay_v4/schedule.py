"""Fixed, fresh self-play and evaluation schedule; no model or provider calls."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

from selfplay.arena.orderbook_v2 import OrderBookEnvV2
from selfplay.orderbook_screen import scenario_fingerprint
from selfplay.orderbook_throughput_v1.rollouts import (
    SEED_RANGES as THROUGHPUT_RANGES, _scenario_fingerprint, canonical, digest,
)

UPDATES = 256
GAMES_PER_COHORT = 16
ROUNDS = 8
DEVELOPMENT_VERSIONS = (0, 16, 64, 128, 256)
FINAL_VERSIONS = (0, "latest_at_stopping_rule")
OPPONENTS = ("random", "signal")
BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 990_137
SEED_RANGES = {"calibration": (400_000_000, 410_000_000),
               "train": (410_000_000, 420_000_000),
               "development": (420_000_000, 430_000_000),
               "final": (430_000_000, 440_000_000)}
ENVIRONMENT_OPTIONS = {"max_rounds": ROUNDS, "background_count": 8,
                       "background_ttl": 2, "background_cash": 2400,
                       "background_inventory": 24, "fee": 0}
PRIOR_RUNS = ("orderbook-neural-pilot-gpu-v1", "orderbook-neural-pilot-gpu-v2",
              "orderbook-learning-gpu-v1", "orderbook-selfplay-v3-gpu")


def environment(spec):
    split, seed = spec["split"], spec["seed"]
    if (split not in SEED_RANGES or type(seed) is not int
            or not SEED_RANGES[split][0] <= seed < SEED_RANGES[split][1]):
        raise ValueError("Scenario is outside the fresh v4 split")
    regime = "eval" if split in ("development", "final") or spec.get("purpose") == "evaluation_calibration" else "train"
    env = OrderBookEnvV2(seed, regime=regime, **ENVIRONMENT_OPTIONS)
    if canonical(env.configuration()) != canonical(spec["configuration"]):
        raise ValueError("Frozen environment changed")
    return env


def _spec(seed, split, episode_id, learner_seats, purpose):
    regime = "eval" if split in ("development", "final") or purpose == "evaluation_calibration" else "train"
    env = OrderBookEnvV2(seed, regime=regime, **ENVIRONMENT_OPTIONS)
    fingerprint = _scenario_fingerprint(env)
    return {"episode_id": episode_id, "environment": "market", "split": split,
            "purpose": purpose, "seed": seed, "configuration": env.configuration(),
            "learner_seats": learner_seats, "scenario_sha256": fingerprint,
            "causal_state_sha256": scenario_fingerprint(env.snapshot()),
            "initial_state_sha256": digest(env.snapshot()),
            "scenario_family_id": "orderbook-v2:" + fingerprint}


@lru_cache(maxsize=257, typed=True)
def _training_specs(index, split):
    limit = UPDATES if split == "train" else 1
    if type(index) is not int or not 1 <= index <= limit:
        raise ValueError("Index is outside the fixed update/calibration schedule")
    start = SEED_RANGES[split][0] + (index - 1) * GAMES_PER_COHORT
    return [_spec(start + i, split, f"orderbook-selfplay-v4-{split}-{index:03d}-{i:02d}",
                  [0, 1], "retained_selfplay" if split == "train" else "temporary_profile")
            for i in range(GAMES_PER_COHORT)]


def training_specs(update_index):
    return deepcopy(_training_specs(update_index, "train"))


def calibration_specs(repetition=1):
    return deepcopy(_training_specs(repetition, "calibration"))


@lru_cache(maxsize=3, typed=True)
def _evaluation_specs(panel, repetition=1):
    if panel not in ("calibration", "development", "final"):
        raise ValueError("Unknown fixed evaluation panel")
    if type(repetition) is not int or not 1 <= repetition <= 1:
        raise ValueError("Invalid fixed evaluation calibration repetition")
    count = {"calibration": 4, "development": 4, "final": 32}[panel]
    start = SEED_RANGES[panel][0] + (1000 + (repetition-1)*4 if panel == "calibration" else 0)
    tag = f"calibration-{repetition}" if panel == "calibration" else panel
    purpose = "evaluation_calibration" if panel == "calibration" else panel + "_evaluation"
    result = []
    for family in range(count):
        for opponent in OPPONENTS:
            for seat in (0, 1):
                spec = _spec(start + family, panel,
                             f"orderbook-selfplay-v4-{tag}-{family:03d}-{opponent}-seat{seat}",
                             [seat], purpose)
                spec["opponent"] = opponent
                result.append(spec)
    return result


def evaluation_specs(panel="development", repetition=1):
    return deepcopy(_evaluation_specs(panel, repetition))


@lru_cache(maxsize=1)
def _schedule():
    development = evaluation_specs("development")
    return {"kind": "orderbook_selfplay_v4_fixed_schedule", "model": "Qwen/Qwen3-8B",
            "training": [{"round": i, "learner_version": i - 1, "opponent_version": i - 1,
                          "optimizer_steps": 1, "specs": training_specs(i)} for i in range(1, UPDATES + 1)],
            "calibration": [{"repetition": i, "temporary_optimizer_steps": 1,
                             "retained_optimizer_steps": 0, "specs": calibration_specs(i)} for i in range(1, 2)],
            "evaluation_calibration_specs": evaluation_specs("calibration"),
            "evaluation_calibration": [{"repetition": i, "specs": evaluation_specs("calibration", i)}
                                       for i in range(1, 2)],
            "development_versions": list(DEVELOPMENT_VERSIONS),
            "development_specs": development, "final_versions": list(FINAL_VERSIONS),
            "final_specs": evaluation_specs("final"),
            "final_panel_access": "Only after the durable resource-or-256 stopping receipt. Score saved base v0 and latest published checkpoint once; no winner selection, training restart, or intermediate final-panel exposure.",
            "replay_episode_ids": [evaluation_specs("final")[0]["episode_id"], evaluation_specs("final")[7]["episode_id"]],
            "replay_versions": [0, "latest_at_stopping_rule"],
            "bootstrap": {"replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED,
                          "unit": "scenario family, averaging two opponents and both seats before resampling"},
            "counts": {"retained_optimizer_steps": UPDATES, "training_games": 4096,
                       "training_learner_decisions": 65536, "training_decisions_per_update": 256,
                       "calibration_games": 16, "calibration_native_decisions": 256,
                       "temporary_optimizer_steps": 1, "evaluation_calibration_games_per_repetition": 16,
                       "evaluation_calibration_games": 16, "evaluation_calibration_native_decisions": 128,
                       "development_families": 4, "development_games_per_checkpoint": 16,
                       "maximum_development_games": 80, "maximum_development_native_decisions": 640,
                       "final_families": 32, "final_games_per_checkpoint": 128,
                       "final_games": 256, "final_native_decisions": 2048},
            "fixed_endpoint": {"reference": 0, "endpoint": 256, "primary_panel": "final",
                               "primary_metric": "own_simulated_profit_per_game",
                               "checkpoint_selection": False, "performance_based_stopping": False,
                               "resource_stopping": "Latest complete update before immutable measured evaluation reserve; otherwise target256",
                               "partial_endpoint_is_fixed_256_completion": False},
            "limits": "One shared current-current policy across both seats; own terminal return only. Fixed-opponent improvements do not isolate a causal benefit of self-play without a matched non-self-play control; one training seed, simulator only."}


def selfplay_schedule():
    return deepcopy(_schedule())


def _all_specs(schedule):
    return ([s for stage in schedule["training"] + schedule["calibration"] for s in stage["specs"]]
            + [s for stage in schedule["evaluation_calibration"] for s in stage["specs"]]
            + schedule["development_specs"] + schedule["final_specs"])


def validate_schedule(schedule):
    if canonical(schedule) != canonical(_schedule()):
        raise ValueError("Schedule differs from the fixed 256-update study")
    groups = {"train": [s for stage in schedule["training"] for s in stage["specs"]],
              "calibration": [s for stage in schedule["calibration"] for s in stage["specs"]],
              "evaluation_calibration": [s for stage in schedule["evaluation_calibration"] for s in stage["specs"]],
              "development": schedule["development_specs"], "final": schedule["final_specs"]}
    counts = {"train": 4096, "calibration": 16, "evaluation_calibration": 4,
              "development": 4, "final": 32}
    sets = {name: {s["scenario_sha256"] for s in specs} for name, specs in groups.items()}
    if any(len(sets[name]) != counts[name] for name in groups):
        raise ValueError("Repeated causal scenario inside a fixed split")
    names = list(groups)
    if any(sets[a] & sets[b] for i, a in enumerate(names) for b in names[i+1:]):
        raise ValueError("Training/calibration/development/final scenario overlap")
    return {"schedule_sha256": digest(schedule), "scenario_counts": counts,
            **deepcopy(schedule["counts"])}


def training_round(schedule, round_index):
    validate_schedule(schedule)
    if type(round_index) is not int or not 1 <= round_index <= UPDATES:
        raise ValueError("Invalid retained update index")
    return deepcopy(schedule["training"][round_index - 1])


def validate_training_specs(specs):
    if not isinstance(specs, list) or len(specs) != GAMES_PER_COHORT:
        raise ValueError("The entire fixed sixteen-game cohort is required")
    split = specs[0].get("split")
    if split not in ("train", "calibration"):
        raise ValueError("Only training or declared temporary-profile scenarios can train")
    first = specs[0].get("seed")
    if type(first) is not int:
        raise ValueError("Invalid cohort seed")
    index, remainder = divmod(first - SEED_RANGES[split][0], GAMES_PER_COHORT)
    if remainder or canonical(specs) != canonical(_training_specs(index + 1, split)):
        raise ValueError("Cohort differs from its predeclared fresh scenarios")
    return {"split": split, "index": index + 1, "specs_sha256": digest(specs)}


def validate_evaluation_specs(specs, panel="development"):
    candidates = range(1, 2) if panel == "calibration" else (1,)
    if not any(canonical(specs) == canonical(_evaluation_specs(panel, i)) for i in candidates):
        raise ValueError("The complete fixed scenario/opponent/seat panel is required")
    return digest(specs)


def _fingerprints(value):
    result = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("scenario_sha256", "causal_state_sha256", "scenario_family_id") and isinstance(item, str):
                candidate = item.rsplit(":", 1)[-1]
                if re.fullmatch(r"[0-9a-f]{64}", candidate):
                    result.add(candidate)
            result.update(_fingerprints(item))
    elif isinstance(value, list):
        for item in value:
            result.update(_fingerprints(item))
    return result


def prepare_schedule(root):
    """Read saved prior input fingerprints; do not execute old runs or audits.

    Returns a new schedule and immutable-ready evidence for the caller to save.
    Both historical fingerprint encodings are compared. The unlaunched
    throughput seed ranges are excluded; any saved throughput schedule inputs
    that exist are also fingerprint-compared.
    """
    root = Path(root).resolve()
    prior, sources = set(), {}
    for name in PRIOR_RUNS:
        run = root / "runs" / name
        manifest_path = run / "manifest.json"
        manifest_bytes = manifest_path.read_bytes()
        sources[str(manifest_path.relative_to(root))] = hashlib.sha256(manifest_bytes).hexdigest()
        manifest = json.loads(manifest_bytes)
        for relative in ("inputs/schedule.json", "inputs/prepared-inputs.json"):
            if relative not in manifest["inputs"]:
                if relative == "inputs/schedule.json":
                    raise ValueError("Prior manifest omits its frozen schedule")
                continue
            raw = (run / relative).read_bytes()
            hashed = hashlib.sha256(raw).hexdigest()
            if hashed != manifest["inputs"][relative]:
                raise ValueError("Prior schedule/prepared-input bytes differ from manifest")
            sources[str((run / relative).relative_to(root))] = hashed
            prior.update(_fingerprints(json.loads(raw)))
    # Pilot v1's four calibration specs were saved outside its input schedule.
    calibration = root / "runs/orderbook-neural-pilot-gpu-v1/admission/calibration/cohort.json"
    raw = calibration.read_bytes()
    sources[str(calibration.relative_to(root))] = hashlib.sha256(raw).hexdigest()
    prior.update(_fingerprints(json.loads(raw)["specs"]))
    throughput_paths = sorted((root / "runs").glob("*throughput*/inputs/schedule.json"))
    for path in throughput_paths:
        raw = path.read_bytes()
        sources[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
        prior.update(_fingerprints(json.loads(raw)))
    schedule = selfplay_schedule()
    verification = validate_schedule(schedule)
    new = _fingerprints(_all_specs(schedule))
    overlap = sorted(new & prior)
    if overlap:
        raise ValueError("New scenarios overlap prior saved causal fingerprints")
    if any(lo <= spec["seed"] < hi for spec in _all_specs(schedule)
           for lo, hi in THROUGHPUT_RANGES.values()):
        raise ValueError("New seed falls inside a reserved throughput range")
    receipt = {"kind": "orderbook_selfplay_v4_freshness_verification",
               "schedule_sha256": verification["schedule_sha256"], "passed": True,
               "prior_input_sha256": sources, "prior_fingerprint_count": len(prior),
               "new_fingerprint_count": len(new), "overlap": [],
               "fingerprint_encodings": ["full_causal_state", "causal_state_plus_noise_parameters"],
               "excluded_throughput_seed_ranges": deepcopy(THROUGHPUT_RANGES),
               "saved_throughput_schedule_count": len(throughput_paths),
               "old_model_calls": 0, "old_rollout_regeneration": False, "old_audit_reruns": 0}
    return schedule, receipt
