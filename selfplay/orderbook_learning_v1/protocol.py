"""Fixed Phase A schedule and pure preparation; this module authorizes no spend."""
from copy import deepcopy
import math

from .diagnostics import build_dataset, digest, menu_permutation, SEED_RANGES

STUDY = 'orderbook_learning_v1'
STEPS = 16
BATCH = 32
MODEL_SEED = 953113
LEARNING_RATE = 2e-4
FAMILIES = {'sft_train': 16, 'diagnostic': 4, 'validation': 16,
            'calibration': 4, 'economics': 16}
PROPOSED_ENVELOPE = {'total_usd': 45., 'admission_usd': 6., 'main_usd': 34.,
                     'protected_usd': 5., 'hours': 7, 'protected_seconds': 1800,
                     'safety_factor': 1.5, 'authorized': False}
THRESHOLDS = {'teacher_nll_relative_reduction': .10,
              'teacher_probability_absolute_gain': .05,
              'maximum_mean_semantic_tv': .10}


def schedule():
    return {'kind': STUDY + '_phase_a_schedule', 'phase': 'diagnostics_and_supervised_control',
            'model_seed': MODEL_SEED, 'learning_rate': LEARNING_RATE,
            'gradient_clip': 1.0, 'likelihood_tolerance': .002,
            'objective': 'mean_teacher_cross_entropy',
            'optimizer_steps': STEPS, 'batch_size': BATCH,
            'seeds': {split: list(range(SEED_RANGES[split][0],
                                       SEED_RANGES[split][0] + count))
                      for split, count in FAMILIES.items()},
            'nominated_seat': 'scenario_index_modulo_two',
            'training_presentations': '128 states x 2 menus x 2 fixed passes',
            'checkpoint_endpoints': [0, STEPS], 'thresholds': deepcopy(THRESHOLDS),
            'economic_opponent': 'random', 'economic_games_per_endpoint': 32,
            'maximum_retained_updates': STEPS,
            'evaluation_selection': 'fixed endpoints, no checkpoint selection or schedule extension',
            'interpretation': 'One-seed developmental imitation positive control. No RL/self-play improvement claim.',
            'funding': 'Unfunded; proposed maximum45 USD and7 hours require a new scoped authorization.',
            'later_stages': 'Fixed-opponent RL and matched historical-opponent comparison are separate future stages.'}


def validate_schedule(value):
    if value != schedule():
        raise ValueError('The predeclared Phase A schedule differs')
    return digest(value)


def nominated_rows(dataset, seeds):
    index = {seed: i for i, seed in enumerate(sorted(seeds))}
    episodes = {f'orderbook-learning-v1-{dataset["manifest"]["split"]}-{seed}': i
                for seed, i in index.items()}
    return [deepcopy(row) for row in dataset['rows']
            if row['request']['player'] == episodes[row['request']['episode_id']] % 2]


def presentations(rows, permutations):
    result = []
    for row in rows:
        for permutation in range(permutations):
            changed = menu_permutation(row['request'], permutation)
            request = changed['request']
            result.append({**deepcopy(row), 'request': request,
                           'request_sha256': digest(request),
                           'target_index': request['actions'].index(row['target_action']),
                           'example_id': row['example_id'] + f':menu{permutation}',
                           'semantic_example_id': row['example_id'],
                           'permuted_to_reference': changed['permuted_to_reference']})
    return result


def prepare_inputs(value=None):
    value = schedule() if value is None else value
    validate_schedule(value)
    datasets, selected, families = {}, {}, set()
    for split, seeds in value['seeds'].items():
        dataset = build_dataset(seeds, split=split)
        ids = {r['scenario_family_id'].split(':', 1)[1] for r in dataset['rows']}
        if len(ids) != len(seeds) or families & ids:
            raise ValueError('Duplicate causal scenario within or across splits')
        families.update(ids)
        datasets[split] = dataset
        selected[split] = nominated_rows(dataset, seeds)
    train = presentations(selected['sft_train'], 2)
    # A second deterministic pass is explicitly declared, not an adaptive retry.
    ordered = []
    for epoch in range(2):
        # Interleave menus and market families; fixed order is sealed before use.
        indices = sorted(range(len(train)), key=lambda i: digest(['training-order', epoch, train[i]['example_id']]))
        ordered.extend({**deepcopy(train[i]), 'presentation_id': f'pass{epoch}:'+train[i]['example_id']}
                       for i in indices)
    batches = [ordered[i:i+BATCH] for i in range(0, len(ordered), BATCH)]
    calibration = presentations(selected['calibration'], 1)
    result = {'schedule': value, 'datasets': datasets, 'training_batches': batches,
              'calibration': calibration,
              'validation': presentations(selected['validation'], 2),
              'diagnostic': presentations(selected['diagnostic'], 4)}
    if (len(batches) != STEPS or any(len(b) != BATCH for b in batches)
            or len(calibration) != BATCH or len(result['validation']) != 256
            or len(result['diagnostic']) != 128):
        raise ValueError('Prepared work differs from the fixed operation counts')
    return result


def decision(base, final, semantic_tv):
    """Engineering decision at the fixed endpoint, not a statistical test."""
    for report in (base, final):
        for key in ('teacher_nll', 'teacher_probability'):
            value = report[key]
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError('Finite held-out metrics required')
        if report['teacher_probability'] > 1:
            raise ValueError('Probability outside unit interval')
    if type(semantic_tv) not in (int, float) or not math.isfinite(semantic_tv) or not 0 <= semantic_tv <= 1:
        raise ValueError('Finite semantic total variation required')
    tests = {'nll_reduction': final['teacher_nll'] <= .9 * base['teacher_nll'],
             'teacher_mass_gain': final['teacher_probability'] - base['teacher_probability'] >= .05,
             'semantic_consistency': semantic_tv <= .10}
    return {'passed': all(tests.values()), 'criteria': tests, 'thresholds': deepcopy(THRESHOLDS),
            'interpretation': 'Developmental imitation criterion only; no significance, profit, RL, or self-play claim.',
            'automatic_next_paid_stage': False}
