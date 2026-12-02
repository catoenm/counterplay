"""Descriptive endpoint analysis for fresh supervised controls; no model calls."""
from collections import defaultdict
from copy import deepcopy
from itertools import combinations
import math
from statistics import mean

from .diagnostics import canonical, score_vector, digest
from .protocol import decision, schedule


def probabilities(log_probs):
    if (not isinstance(log_probs, list) or not log_probs
            or any(type(v) not in (float, int) or not math.isfinite(v) or v > 1e-5 for v in log_probs)):
        raise ValueError('Finite full legal probability vector required')
    values = [math.exp(v) for v in log_probs]
    total = sum(values)
    if abs(total - 1) > 1e-5:
        raise ValueError('Log probabilities are not normalized')
    return [v/total for v in values]


def score_panel(examples, scored):
    if len(examples) != len(scored) or not examples:
        raise ValueError('Complete fixed score panel required')
    split = examples[0]['split']
    expected = {'validation': (256, 128, 16, 2), 'diagnostic': (128, 32, 4, 4)}
    if split not in expected or any(e['split'] != split for e in examples):
        raise ValueError('An intact fixed validation or diagnostic split is required')
    count, states, families, menus = expected[split]
    if (len(examples) != count or len({e['example_id'] for e in examples}) != count
            or len({e['scenario_family_id'] for e in examples}) != families):
        raise ValueError('Fixed panel coverage differs')
    metrics, groups, views, targets, menu_ids = [], defaultdict(list), {}, {}, defaultdict(set)
    for example, score in zip(examples, scored, strict=True):
        requested = example['request']; observed = score['request']
        if any(observed.get(k) != v for k, v in requested.items()):
            raise ValueError('Score request differs from prepared example')
        probs = probabilities(score['log_probs'])
        if len(probs) != len(requested['actions']):
            raise ValueError('Full menu vector required')
        target = requested['actions'].index(example['target_action'])
        key = example['semantic_example_id']
        view = deepcopy(requested)
        view.pop('actions'); view.pop('menu_seed', None)
        if key in views and (views[key] != view or targets[key] != example['target_action']):
            raise ValueError('Paired presentations changed the underlying state or teacher')
        views[key], targets[key] = view, example['target_action']
        menu_id = digest(requested['actions'])
        if menu_id in menu_ids[key]: raise ValueError('Duplicate displayed menu within a paired state')
        menu_ids[key].add(menu_id)
        semantic = {canonical(a): p for a, p in zip(requested['actions'], probs, strict=True)}
        if len(semantic) != len(probs): raise ValueError('Duplicate semantic actions in menu')
        groups[example['semantic_example_id']].append(semantic)
        metric = score_vector(example, probs)
        metric['teacher_nll'] = -score['log_probs'][target]
        metric['teacher_probability'] = probs[target]
        metrics.append(metric)
    if len(groups) != states or any(len(group) != menus for group in groups.values()):
        raise ValueError('Missing fixed semantic states or permutation coverage')
    tv, per_state_tv, agreements = [], [], []
    for group in groups.values():
        pairs = []
        for first, other in combinations(group, 2):
            if set(other) != set(first):
                raise ValueError('Paired menus have different semantic actions')
            pairs.append(.5 * sum(abs(first[k] - other[k]) for k in other))
            first_top = {k for k, v in first.items() if v == max(first.values())}
            other_top = {k for k, v in other.items() if v == max(other.values())}
            agreements.append(first_top == other_top)
        tv.extend(pairs)
        if pairs: per_state_tv.append(mean(pairs))
    aggregate_keys = ('negative_quoted_edge_probability', 'positive_quoted_edge_probability',
                      'hold_probability', 'cancel_probability', 'first_five_label_probability',
                      'first_five_uniform_probability', 'entropy', 'teacher_is_probability_maximizer')
    return {'examples': len(examples), 'semantic_states': len(groups),
            'scenario_families': len({x['scenario_family_id'] for x in examples}),
            'teacher_nll': mean(x['teacher_nll'] for x in metrics),
            'teacher_probability': mean(x['teacher_probability'] for x in metrics),
            'mean_semantic_tv': mean(per_state_tv) if per_state_tv else 0.,
            'maximum_semantic_tv': max(tv, default=0.),
            'semantic_argmax_set_agreement': mean(agreements) if agreements else 1.,
            'paired_menu_comparisons': len(tv),
            'per_state_semantic_tv': per_state_tv,
            'probability_diagnostics': {k: mean(x[k] for x in metrics) for k in aggregate_keys},
            'records': metrics, 'examples_sha256': digest(examples),
            'scores_sha256': digest(scored)}


def economic_summary(records):
    from .experiment import economic_specs
    specs = economic_specs(schedule()['seeds']['economics'])
    if len(records) != 32 or len({r['scenario_family_id'] for r in records}) != 16:
        raise ValueError('All16 economic scenarios and both seats required')
    for record, spec in zip(records, specs, strict=True):
        if (record.get('spec') != spec or record['scenario_family_id'] != spec['scenario_family_id']
                or record['learner_seat'] != spec['learner_seats'][0]):
            raise ValueError('Economic panel changed its scenario, order, or paired seat')
        for key in ('pnl', 'reward'):
            if type(record[key]) not in (int, float) or not math.isfinite(record[key]):
                raise ValueError('Finite economic outcomes required')
        if abs(record['reward'] - record['pnl']/(128+abs(record['pnl']))) > 1e-12:
            raise ValueError('Bounded utility differs from profit')
    paired = [{'scenario_family_id':records[i]['scenario_family_id'],
               'mean_profit':mean(r['pnl'] for r in records[i:i+2])} for i in range(0,32,2)]
    return {'games': 32, 'scenario_families': 16,
            'mean_profit': mean(r['pnl'] for r in records),
            'mean_bounded_reward': mean(r['reward'] for r in records),
            'positive_profit_fraction': mean(r['pnl'] > 0 for r in records),
            'mean_filled_units': mean(r['diagnostics']['metrics']['filled_units'][r['learner_seat']] for r in records),
            'paired_scenario_profit': paired,
            'mean_pnl_by_counterparty': {key:mean(r['diagnostics']['pnl_by_counterparty'][r['learner_seat']][key]
                for r in records) for key in ('background','other_player')},
            'records_sha256': digest(records)}


def analyze_endpoints(endpoints):
    if set(endpoints) != {0, 16}:
        raise ValueError('Only the fixed base/final endpoints form this comparison')
    base, final = endpoints[0], endpoints[16]
    gate = decision(base['validation'], final['validation'], final['diagnostic']['mean_semantic_tv'])
    return {'kind': 'orderbook_learning_v1_phase_a_results', 'endpoints': endpoints,
            'developmental_criterion': gate,
            'economic_profit_change': final['economics']['mean_profit']-base['economics']['mean_profit'],
            'retained_supervised_updates': 16, 'retained_rl_updates': 0,
            'interpretation': 'Single-seed imitation positive control. Economic results are descriptive; no neural RL, self-play, or confirmatory generalization claim.',
            'automatic_new_experiment_authorized': False}
