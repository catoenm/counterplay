"""One bounded correctness smoke; time forecasts reserve evaluation, not select results."""
from __future__ import annotations

import math
import re

UPDATES = 256
HEADROOM = 1.25
FINAL_GAMES = 256
CLEANUP_SECONDS = 1800.
ANALYSIS_SECONDS = 600.


def positive(value, name, zero=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError("Invalid finite measurement: " + name)
    return value


def timing_gate(cycles, evaluations, budget):
    """Require one complete smoke and reserve actual measured final workload.

    A forecast that all 256 updates will not fit is advisory. Admission requires
    room for one complete retained update and the independent final comparison.
    Nothing here reads rewards or chooses a scientifically favorable endpoint.
    """
    if len(cycles) != 1 or len(evaluations) != 1:
        raise ValueError("Exactly one prescribed cycle and evaluation profile required")
    for row, kind in ((cycles[0], "cycle"), (evaluations[0], "evaluation")):
        if (row.get("kind") != kind or row.get("repetition") != 1 or row.get("games") != 16
                or row.get("rounds") != 8 or row.get("batch_size") != 8
                or row.get("token_width") != 1170 or row.get("completed") is not True
                or row.get("native_cuda") is not True
                or not re.fullmatch("[0-9a-f]{64}", row.get("intent_sha256", ""))):
            raise ValueError("Smoke is not the complete prescribed CUDA work unit")
        positive(row["wall_seconds"], "wall_seconds")
    cycle, evaluation = cycles[0], evaluations[0]
    if (cycle["intent_sha256"] == evaluation["intent_sha256"] or cycle.get("learner_rows") != 256
            or cycle.get("temporary_optimizer_steps") != 1 or cycle.get("state_restored") is not True):
        raise ValueError("Distinct intents, genuine temporary update and exact restoration required")
    elapsed = positive(budget["elapsed_seconds"], "elapsed_seconds", True)
    remaining = positive(budget["remaining_seconds"], "remaining_seconds")
    hourly = positive(budget["combined_hourly_rate"], "combined_hourly_rate")
    if (hourly > 5.29 + .14 + 170*.10/(28*24) + 1e-12
            or budget.get("reservation_usd") != 60 or budget.get("main_cap_usd") != 49
            or budget.get("admission_cap_usd") != 6 or budget.get("protected_seconds") != CLEANUP_SECONDS):
        raise ValueError("Fresh v4 budget envelope differs")
    if elapsed + remaining > 36000 + 1e-6:
        raise ValueError("Profile cannot extend the immutable ten-hour lease")
    if elapsed + 1e-6 < cycle["wall_seconds"] + evaluation["wall_seconds"]:
        raise ValueError("Smoke time cannot disappear from incurred cost")
    maximum_load = positive(budget["maximum_checkpoint_load_seconds"], "maximum_checkpoint_load_seconds")
    evaluation_reserve = HEADROOM * (FINAL_GAMES * evaluation["wall_seconds"] / 16 + 2 * maximum_load)
    cycle_reserve = HEADROOM * cycle["wall_seconds"]
    # The main-dollar cutoff includes final evaluation and analysis, while the
    # outer hard deadline additionally preserves cleanup. Neither clock resets.
    main_available = min(remaining - CLEANUP_SECONDS, 49 / hourly * 3600)
    training_available = main_available - evaluation_reserve - ANALYSIS_SECONDS
    full_schedule = UPDATES * cycle_reserve + evaluation_reserve + ANALYSIS_SECONDS
    for value in (evaluation_reserve, cycle_reserve, full_schedule):
        positive(value, "derived_forecast")
    return {"kind": "orderbook_selfplay_v4_resource_plan", "passed": elapsed/3600*hourly <= 6
            and training_available >= cycle_reserve
            and (elapsed + max(0, main_available) + CLEANUP_SECONDS)/3600*hourly <= 60,
            "target_updates": UPDATES, "target_fresh_training_games": UPDATES*16,
            "full_schedule_forecast_fits": full_schedule <= main_available,
            "full_schedule_forecast_is_advisory": True,
            "checkpoint_selection": False, "performance_based_stopping": False,
            "headroom": HEADROOM, "initial_cycle_reserve_seconds": cycle_reserve,
            "evaluation_reserve_seconds": evaluation_reserve,
            "cleanup_reserve_seconds": CLEANUP_SECONDS, "analysis_reserve_seconds": ANALYSIS_SECONDS,
            "main_available_seconds": main_available, "training_available_seconds": training_available,
            "projected_full_schedule_seconds": full_schedule, "final_games": FINAL_GAMES,
            "maximum_checkpoint_load_seconds": maximum_load,
            "evaluation_seconds_per_game": evaluation["wall_seconds"] / 16,
            "incurred_smoke_and_startup_usd": elapsed/3600*hourly,
            "smoke_repetitions": 1, "temporary_optimizer_steps": 1}


def stopping_receipt(*, completed, checked_unix, training_cutoff_unix, hard_deadline_unix,
                     next_cycle_reserve_seconds, evaluation_reserve_seconds):
    from .experiment import validate_stopping_receipt
    value = {"kind": "orderbook_selfplay_v4_training_stop", "target_updates": UPDATES,
             "completed_training_updates": completed, "latest_checkpoint_version": completed,
             "reason": "target_reached" if completed == UPDATES else "resource_cutoff",
             "checked_unix": checked_unix, "training_cutoff_unix": training_cutoff_unix,
             "hard_deadline_unix": hard_deadline_unix,
             "next_cycle_reserve_seconds": next_cycle_reserve_seconds,
             "evaluation_reserve_seconds": evaluation_reserve_seconds,
             "cleanup_reserve_seconds": CLEANUP_SECONDS, "checkpoint_selection": False,
             "training_may_resume": False}
    validate_stopping_receipt(value, completed)
    return value
