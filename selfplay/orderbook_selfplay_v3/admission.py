"""Complete-operation admission for the fixed v3 workload, never an endpoint selector."""
from __future__ import annotations
import math
import re

HEADROOM = 1.5
UPDATES = 256
TRAINING_GAMES = 16
EVALUATION_GAMES = 5 * 128 + 2 * 256
CALIBRATION_EVAL_GAMES = 16


def positive(value, name, zero=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError('Invalid finite measurement: ' + name)
    return value


def timing_gate(cycles, evaluations, budget):
    """Three distinct prescribed repetitions, max wall time, then fixed headroom.

    Each cycle wall includes collection, serialization, re-scoring, all numerical
    gates, genuine temporary Adam, checkpoint publication/verification, actor
    loads and exact restoration. It therefore overcounts main-work restoration.
    Eval walls include full eight-round neural-vs-bot games and durable replay.
    Geometry is physically padded B8 x T1170 throughout, with no length scaling.
    """
    if len(cycles) != 3 or len(evaluations) != 3:
        raise ValueError('Exactly three prescribed complete repetitions required')
    intents = [r.get('intent_sha256') for r in cycles + evaluations]
    if any(not isinstance(s,str) or not re.fullmatch('[0-9a-f]{64}',s) for s in intents) or len(set(intents)) != 6:
        raise ValueError('Six distinct durable SHA-256 intents required')
    for rows, kind, games in ((cycles, 'cycle', TRAINING_GAMES), (evaluations, 'evaluation', CALIBRATION_EVAL_GAMES)):
        if {r.get('repetition') for r in rows} != {1, 2, 3}:
            raise ValueError('Missing or duplicate benchmark repetition')
        if len({r.get('intent_sha256') for r in rows}) != 3:
            raise ValueError('Each operation must have its own durable intent')
        for row in rows:
            if (row.get('kind') != kind or row.get('games') != games or row.get('rounds') != 8
                    or row.get('batch_size') != 8 or row.get('token_width') != 1170
                    or row.get('completed') is not True or row.get('native_cuda') is not True):
                raise ValueError('Benchmark is not the complete prescribed CUDA work unit')
            positive(row['wall_seconds'], 'wall_seconds')
            if kind == 'cycle' and (row.get('learner_rows') != 256 or row.get('temporary_optimizer_steps') != 1
                                   or row.get('state_restored') is not True):
                raise ValueError('Complete genuine temporary update and restore required')
    elapsed = positive(budget['elapsed_seconds'], 'elapsed_seconds', True)
    remaining = positive(budget['remaining_seconds'], 'remaining_seconds')
    hourly = positive(budget['combined_hourly_rate'], 'combined_hourly_rate')
    if hourly > 5.29 + .14 + 170*.10/(28*24) + 1e-12:
        raise ValueError('Tariff exceeds fixed cap')
    if budget.get('reservation_usd') != 80 or budget.get('main_cap_usd') != 65 or budget.get('admission_cap_usd') != 10 or budget.get('protected_seconds') != 1800:
        raise ValueError('Budget envelope differs')
    if elapsed + remaining > 50400 + 1e-6:
        raise ValueError('Benchmark time cannot extend the fourteen-hour lease')
    measured = sum(r['wall_seconds'] for r in cycles + evaluations)
    if elapsed + 1e-6 < measured:
        raise ValueError('Measured admission time cannot disappear from incurred costs')
    cycle = max(r['wall_seconds'] for r in cycles)
    per_eval_game = max(r['wall_seconds'] / r['games'] for r in evaluations)
    # Final base/final actor swaps are additional to the per-update swaps in cycles.
    extra_loads = 3 * positive(budget['maximum_checkpoint_load_seconds'], 'maximum_checkpoint_load_seconds')
    # Final analysis/export reserve is explicit, outside the protected cleanup time.
    analysis_export = 600.
    main = HEADROOM * (UPDATES * cycle + EVALUATION_GAMES * per_eval_game + extra_loads + analysis_export)
    protected = 1800.
    main_usd = main / 3600 * hourly
    total_usd = (elapsed + main + protected) / 3600 * hourly
    admission_usd = elapsed / 3600 * hourly
    for value in (main, main_usd, total_usd): positive(value,'derived_forecast')
    return {'kind': 'orderbook_selfplay_v3_complete_work_timing_gate',
        'passed': admission_usd <= 10 and main + protected <= remaining and main_usd <= 65 and total_usd <= 80,
        'retained_updates': UPDATES, 'fresh_training_games': UPDATES * TRAINING_GAMES,
        'learner_decisions': UPDATES * 256, 'evaluation_games': EVALUATION_GAMES,
        'headroom': HEADROOM, 'maximum_complete_cycle_seconds': cycle,
        'maximum_evaluation_seconds_per_game': per_eval_game,
        'extra_checkpoint_load_seconds': extra_loads, 'analysis_export_seconds_before_headroom': analysis_export,
        'projected_main_seconds': main, 'protected_seconds': protected,
        'required_remaining_seconds': main + protected, 'remaining_seconds': remaining,
        'elapsed_admission_seconds': elapsed, 'conservative_admission_usd': admission_usd, 'projected_main_usd': main_usd,
        'projected_total_usd': total_usd, 'projections_are_not_actual_cost_or_duration': True,
        'endpoint_selection': False, 'schedule_shortening_allowed': False}
