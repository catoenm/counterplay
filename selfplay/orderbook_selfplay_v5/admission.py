"""Measured resource planning for a future, explicitly bounded V5 execution.

This module makes no spending authorization and has no provider operations.
The current local build has no allocation, reservation, or execution deadline.
"""
from __future__ import annotations

import math
import re

from .schedule import (UPDATES, GAMES_PER_COHORT, ROUNDS, SEATS, DECISIONS_PER_COHORT,
                       EVALUATION_CALIBRATION_GAMES, FINAL_GAMES_PER_CHECKPOINT,
                       DEVELOPMENT_VERSIONS, evaluation_specs)

HEADROOM = 1.25
FINAL_GAMES = 2 * FINAL_GAMES_PER_CHECKPOINT
CLEANUP_SECONDS = 1800.
ANALYSIS_SECONDS = 600.
ANALYSIS_DIGESTS_PER_PANEL = 3


def analysis_workload():
    """Count final and worst-case development replays performed by comparison.

Each comparison validates two complete panels again. The development base is
revalidated for each trained checkpoint. Three additional full-panel digests
cover two selected replay examples plus the final comparison's output binding;
development comparisons use only one, so this common profile is conservative.
"""
    final = 2 * len(evaluation_specs('final'))
    development = 2 * (len(DEVELOPMENT_VERSIONS)-1) * len(evaluation_specs('development'))
    return {'final_game_verifications':final,'development_game_verifications':development,
            'maximum_game_verifications':final+development,
            'full_panel_digests_per_verification':ANALYSIS_DIGESTS_PER_PANEL}


def positive(value, name, zero=False):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < 0 or (not zero and value == 0)):
        raise ValueError("Invalid finite measurement: " + name)
    return value


def validate_envelope(budget):
    """Validate explicit limits, without treating them as funding or approval."""
    for key in ("maximum_hours", "reservation_usd", "main_cap_usd", "admission_cap_usd",
                "protected_cap_usd", "combined_hourly_rate"):
        positive(budget[key], key)
    caps = sum(budget[k] for k in ("main_cap_usd", "admission_cap_usd", "protected_cap_usd"))
    if caps > budget["reservation_usd"] + 1e-9:
        raise ValueError("Stage limits exceed the total resource limit")
    if budget.get("protected_seconds") != CLEANUP_SECONDS:
        raise ValueError("Cleanup/export time must remain reserved")
    if budget["protected_cap_usd"] + 1e-9 < CLEANUP_SECONDS / 3600 * budget["combined_hourly_rate"]:
        raise ValueError("Protected cost limit cannot cover the reserved cleanup time")
    if (type(budget.get("batch_size")) is not int or not 1 <= budget["batch_size"] <= 64
            or type(budget.get("token_width")) is not int or not 1 <= budget["token_width"] <= 4096):
        raise ValueError("An explicit fixed physical batch geometry is required")


def timing_gate(cycles, evaluations, budget, *, analysis_profile=None, allow_test_doubles=False):
    """Require one real smoke and room for an update plus the final pair.

All-target forecasts remain advisory. Geometry and work counts must describe
this two-game, four-seat workload; measurements from an older cohort cannot
admit it. Fewer games reduce work per update but also reduce independent
scenario diversity; no number of retained updates is guaranteed.
"""
    validate_envelope(budget)
    if len(cycles) != 1 or len(evaluations) != 1:
        raise ValueError("Exactly one prescribed cycle and evaluation profile required")
    for row, kind, games in ((cycles[0], "cycle", GAMES_PER_COHORT),
                             (evaluations[0], "evaluation", EVALUATION_CALIBRATION_GAMES)):
        if (row.get("kind") != kind or row.get("repetition") != 1 or row.get("games") != games
                or row.get("rounds") != ROUNDS or row.get("strategic_seats") != len(SEATS)
                or row.get("batch_size") != budget["batch_size"]
                or row.get("token_width") != budget["token_width"]
                or row.get("completed") is not True
                or (row.get("native_cuda") is not True and not (
                    allow_test_doubles and row.get("evidence") == "cpu_test_double"))
                or not re.fullmatch("[0-9a-f]{64}", row.get("intent_sha256", ""))):
            raise ValueError("Smoke is not the complete prescribed V5 CUDA work unit")
        positive(row["wall_seconds"], "wall_seconds")
    cycle, evaluation = cycles[0], evaluations[0]
    if (cycle["intent_sha256"] == evaluation["intent_sha256"] or cycle.get("learner_rows") != DECISIONS_PER_COHORT
            or cycle.get("temporary_optimizer_steps") != 1 or cycle.get("state_restored") is not True):
        raise ValueError("Distinct intents, a genuine temporary update, and restoration are required")
    analysis=analysis_profile
    if (not isinstance(analysis,dict) or analysis.get('kind')!='orderbook_selfplay_v5_saved_analysis_profile'
            or analysis.get('repetition')!=1 or analysis.get('games')!=EVALUATION_CALIBRATION_GAMES
            or analysis.get('rounds')!=ROUNDS or analysis.get('strategic_seats')!=len(SEATS)
            or analysis.get('replay_validations')!=1
            or analysis.get('full_panel_digests')!=ANALYSIS_DIGESTS_PER_PANEL
            or analysis.get('model_calls')!=0 or analysis.get('optimizer_steps')!=0
            or analysis.get('completed') is not True
            or analysis.get('test_double_only') is not allow_test_doubles
            or analysis.get('evaluation_intent_sha256')!=evaluation['intent_sha256']
            or not re.fullmatch('[0-9a-f]{64}',str(analysis.get('intent_sha256','')))
            or analysis['intent_sha256'] in (cycle['intent_sha256'],evaluation['intent_sha256'])
            or not re.fullmatch('[0-9a-f]{64}',str(analysis.get('collection_sha256','')))
            or not re.fullmatch('[0-9a-f]{64}',str(analysis.get('collection_seal_sha256','')))
            or analysis['collection_seal_sha256']!=evaluation.get('collection_seal_sha256')):
        raise ValueError('One measured saved-calibration replay/hash analysis profile required')
    analysis_wall=positive(analysis.get('wall_seconds'),'analysis wall_seconds')
    elapsed = positive(budget["elapsed_seconds"], "elapsed_seconds", True)
    remaining = positive(budget["remaining_seconds"], "remaining_seconds")
    hourly = budget["combined_hourly_rate"]
    if elapsed + remaining > budget["maximum_hours"] * 3600 + 1e-6:
        raise ValueError("Profile cannot extend the original execution window")
    if elapsed + 1e-6 < cycle["wall_seconds"] + evaluation["wall_seconds"] + analysis_wall:
        raise ValueError("Startup and smoke time cannot disappear")
    maximum_load = positive(budget["maximum_checkpoint_load_seconds"], "maximum_checkpoint_load_seconds")
    evaluation_reserve = HEADROOM * (FINAL_GAMES * evaluation["wall_seconds"] / EVALUATION_CALIBRATION_GAMES + 2 * maximum_load)
    cycle_reserve = HEADROOM * cycle["wall_seconds"]
    workload=analysis_workload()
    analysis_reserve=ANALYSIS_SECONDS+HEADROOM*workload['maximum_game_verifications']*analysis_wall/EVALUATION_CALIBRATION_GAMES
    main_available = min(remaining - CLEANUP_SECONDS, budget["main_cap_usd"] / hourly * 3600)
    training_available = main_available - evaluation_reserve - analysis_reserve
    full_schedule = UPDATES * cycle_reserve + evaluation_reserve + analysis_reserve
    for value in (evaluation_reserve, cycle_reserve, analysis_reserve, full_schedule):
        positive(value, "derived_forecast")
    return {"kind": "orderbook_selfplay_v5_resource_plan", "test_double_only": allow_test_doubles,
            "passed":
            elapsed / 3600 * hourly <= budget["admission_cap_usd"]
            and training_available >= cycle_reserve
            and (elapsed + max(0, main_available) + CLEANUP_SECONDS) / 3600 * hourly <= budget["reservation_usd"],
            "target_updates": UPDATES, "target_fresh_training_games": UPDATES * GAMES_PER_COHORT,
            "training_games_per_update": GAMES_PER_COHORT,
            "terminal_trajectories_per_update": GAMES_PER_COHORT * len(SEATS),
            "rounds_per_game": ROUNDS, "training_decisions_per_update": DECISIONS_PER_COHORT,
            "full_schedule_forecast_fits": full_schedule <= main_available,
            "full_schedule_forecast_is_advisory": True,
            "checkpoint_selection": False, "performance_based_stopping": False,
            "headroom": HEADROOM, "initial_cycle_reserve_seconds": cycle_reserve,
            "evaluation_reserve_seconds": evaluation_reserve,
            "cleanup_reserve_seconds": CLEANUP_SECONDS, "analysis_reserve_seconds": analysis_reserve,
            "base_analysis_reserve_seconds":ANALYSIS_SECONDS,"analysis_workload":workload,
            "analysis_profile_wall_seconds":analysis_wall,
            "analysis_profile_intent_sha256":analysis['intent_sha256'],
            "analysis_profile_collection_sha256":analysis['collection_sha256'],
            "analysis_seconds_per_game_verification":analysis_wall/EVALUATION_CALIBRATION_GAMES,
            "main_available_seconds": main_available, "training_available_seconds": training_available,
            "projected_full_schedule_seconds": full_schedule, "final_games": FINAL_GAMES,
            "maximum_checkpoint_load_seconds": maximum_load,
            "evaluation_seconds_per_game": evaluation["wall_seconds"] / EVALUATION_CALIBRATION_GAMES,
            "incurred_smoke_and_startup_usd": elapsed / 3600 * hourly,
            "smoke_repetitions": 1, "temporary_optimizer_steps": 1}


def stopping_receipt(*, completed, checked_unix, training_cutoff_unix, hard_deadline_unix,
                     next_cycle_reserve_seconds, evaluation_reserve_seconds, analysis_reserve_seconds):
    from .experiment import validate_stopping_receipt
    value = {"kind": "orderbook_selfplay_v5_training_stop", "target_updates": UPDATES,
             "completed_training_updates": completed, "latest_checkpoint_version": completed,
             "reason": "target_reached" if completed == UPDATES else "resource_cutoff",
             "checked_unix": checked_unix, "training_cutoff_unix": training_cutoff_unix,
             "hard_deadline_unix": hard_deadline_unix,
             "next_cycle_reserve_seconds": next_cycle_reserve_seconds,
             "evaluation_reserve_seconds": evaluation_reserve_seconds,
             "cleanup_reserve_seconds": CLEANUP_SECONDS, "analysis_reserve_seconds": analysis_reserve_seconds,
             "checkpoint_selection": False,
             "training_may_resume": False}
    validate_stopping_receipt(value, completed)
    return value
