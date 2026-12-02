"""Price the complete new Phase A from its own once-only restored SFT profile."""
import math

from .protocol import STEPS, BATCH, PROPOSED_ENVELOPE, schedule, validate_schedule


def _finite(value, name, zero=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError('Invalid finite measurement: '+name)
    return float(value)


def timing_gate(profile, measurements, context_bound, budget, frozen_schedule):
    validate_schedule(frozen_schedule)
    if (profile.get('passed') is not True or profile.get('state_restored') is not True
            or profile.get('state_before') != profile.get('state_after')
            or not profile.get('state_before') or profile.get('retained_optimizer_steps') != 0
            or profile.get('temporary_optimizer_steps') != 1
            or profile.get('temporary_update', {}).get('optimizer_steps') != 1
            or profile.get('temporary_update', {}).get('examples') != BATCH
            or profile.get('temporary_update', {}).get('training_use') is not False
            or profile.get('temporary_checkpoint', {}).get('optimizer_step') != 1
            or profile.get('work_counts', {}).get('checkpoint_export_operations') != 1
            or profile.get('work_counts', {}).get('forward_requests') != 64
            or profile.get('work_counts', {}).get('backward_requests') != 32):
        raise ValueError('A successful genuine restored SFT profile is required')
    _finite(profile['temporary_update']['parameter_delta_l2'], 'temporary genuine parameter change')
    _finite(profile['checkpoint_seconds'], 'temporary checkpoint export')
    gate = profile.get('gate', {})
    if (gate.get('passed') is not True or gate.get('tolerance') != .002
            or gate.get('optimizer_steps') != 0 or gate.get('state_unchanged') is not True
            or not gate.get('state_before') or gate.get('state_before') != gate.get('state_after')
            or gate.get('work_counts') != {'forward_requests':64, 'backward_requests':0}):
        raise ValueError('Complete independent scalar score gate required')
    maximum = context_bound['maximum_input_tokens']
    lengths = measurements['profile_input_tokens']
    if (type(maximum) is not int or maximum != 1170 or len(lengths) != BATCH
            or any(type(n) is not int or not 1 <= n <= maximum for n in lengths)):
        raise ValueError('Exact reviewed context/profile lengths required')
    # The complete profile RPC includes learner full-vector gates, forward and
    # backward passes, post-step scoring, temporary checkpoint writing/reading,
    # state restoration and associated overhead. Scaling ALL of it is conservative.
    profile_seconds = _finite(measurements['profile_rpc_seconds'], 'complete profile RPC')
    profile_elapsed = _finite(profile['elapsed_seconds'], 'profile elapsed')
    gate_elapsed = _finite(profile['gate_elapsed_seconds'], 'gate elapsed')
    if (profile_seconds+1e-6 < profile_elapsed+gate_elapsed
            or profile_elapsed+1e-6 < profile['checkpoint_seconds']):
        raise ValueError('Complete RPC timing omitted required profile work')
    full_step = profile_seconds * max((maximum/n)**2 for n in lengths)
    scores = measurements['score_rows']
    draws = measurements['sample_rows']
    if not scores or not draws:
        raise ValueError('Both full-vector scoring and native sampling timings required')
    def worst(rows):
        out = []
        for row in rows:
            n = row['input_tokens']
            if type(n) is not int or not 1 <= n <= maximum:
                raise ValueError('Timed row outside context proof')
            out.append(_finite(row['elapsed_seconds'], 'forward RPC') * (maximum/n)**2)
        return max(out)
    score = worst(scores); sample = worst(draws)
    load = max(_finite(measurements['checkpoint_load_seconds'], 'actor base checkpoint load'),
               profile['checkpoint_seconds'])
    #512 actor reference vectors precede the16 learner steps. Endpoint panels
    #have512 validation+256 permutation rows, plus512 economic sampled decisions.
    counts = {'sft_steps': STEPS, 'gradient_examples': STEPS*BATCH,
              'external_score_rows': STEPS*BATCH + 512 + 256,
              'economic_sample_rows': 512, 'actor_checkpoint_loads': STEPS,
              'learner_step_includes_gate_prepost_and_checkpoint': True,
              'fixed_overhead_seconds': 900., 'protected_export_seconds': 1800.}
    work = STEPS*full_step + counts['external_score_rows']*score + 512*sample + STEPS*load + 900
    main = 1.5*work
    hourly = sum(_finite(budget[k], k, zero=True) for k in ('gpu_hourly_rate','guard_hourly_rate','storage_hourly_rate'))
    if hourly <= 0:
        raise ValueError('Positive combined rate required')
    elapsed = _finite(budget['elapsed_seconds'], 'elapsed lifetime', zero=True)
    remaining = _finite(budget['remaining_seconds'], 'remaining lifetime')
    admission_cost = elapsed*hourly/3600
    main_cost = main*hourly/3600
    total = admission_cost + (main+1800)*hourly/3600
    for name, value in (('step bound', full_step), ('score bound', score), ('sample bound', sample),
                        ('main work', main), ('admission cost', admission_cost),
                        ('main cost', main_cost), ('total cost', total)):
        _finite(value, name, zero=name=='admission cost')
    checks = {'admission_cap': admission_cost <= 6, 'main_cap': main_cost <= 34,
              'total_cap': total <= 45, 'deadline': main+1800 <= remaining}
    return {'kind': 'orderbook_learning_v1_timing_gate', 'passed': all(checks.values()),
            'checks': checks, 'counts': counts, 'profile_full_step_bound_seconds': full_step,
            'score_row_bound_seconds': score, 'sample_row_bound_seconds': sample,
            'actor_checkpoint_load_bound_seconds':load,
            'checkpoint_load_bound_method':'maximum of measured base actor load and full temporary Adam checkpoint write/readback',
            'projected_main_seconds': main, 'projected_main_usd': main_cost,
            'projected_total_usd': total, 'remaining_seconds': remaining,
            'forecast_not_actual_cost_or_duration': True,
            'safety_factor': 1.5, 'retry_or_schedule_shortening_allowed': False}
