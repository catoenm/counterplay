"""Pure Phase A schedule, diagnostic, and admission contracts.

Scripted dataset preparation and synthetic probability vectors exercise these
checks without loading a model, calling a provider, or running an experiment.
"""
from collections import Counter
from copy import deepcopy
import json
import math
import unittest

from selfplay.orderbook_learning_v1 import admission, analysis, protocol
from selfplay.orderbook_learning_v1.diagnostics import canonical, validate_disjoint
from selfplay.orderbook_learning_v1.experiment import economic_specs
from selfplay.orderbook_learning_v1.policy import supervised_targets


def scored_rows(examples, *, position_bias=False):
    result = []
    for example in examples:
        request = example['request']
        width = len(request['actions'])
        target = 0 if position_bias else request['actions'].index(example['target_action'])
        probs = [.3/(width-1)]*width
        probs[target] = .7
        result.append({'request': deepcopy(request), 'log_probs': [math.log(p) for p in probs]})
    return result


def timing_inputs():
    identity = {'adapter': 'unchanged', 'optimizer_step': 0}
    profile = {
        'passed': True, 'state_restored': True,
        'state_before': deepcopy(identity), 'state_after': deepcopy(identity),
        'retained_optimizer_steps': 0, 'temporary_optimizer_steps': 1,
        'temporary_update': {'optimizer_steps': 1, 'examples': 32,
                             'training_use': False, 'parameter_delta_l2': .001},
        'temporary_checkpoint': {'optimizer_step': 1},
        'work_counts': {'forward_requests': 64, 'backward_requests': 32,
                        'checkpoint_export_operations': 1},
        'checkpoint_seconds': 2., 'elapsed_seconds': 12., 'gate_elapsed_seconds': 3.,
        'gate': {'passed': True, 'tolerance': .002, 'optimizer_steps': 0,
                 'state_unchanged': True, 'state_before': deepcopy(identity),
                 'state_after': deepcopy(identity),
                 'work_counts': {'forward_requests': 64, 'backward_requests': 0}},
    }
    measurements = {'profile_input_tokens': [1170]*32, 'profile_rpc_seconds': 16.,
                    'score_rows': [{'input_tokens': 1170, 'elapsed_seconds': .1}],
                    'sample_rows': [{'input_tokens': 1170, 'elapsed_seconds': .2}],
                    'checkpoint_load_seconds': .5}
    context = {'maximum_input_tokens': 1170}
    budget = {'gpu_hourly_rate': 1., 'guard_hourly_rate': .1,
              'storage_hourly_rate': .01, 'elapsed_seconds': 60., 'remaining_seconds': 20000.}
    return profile, measurements, context, budget, protocol.schedule()


class LearningProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prepared = protocol.prepare_inputs()

    def test_exact_fresh_schedule_counts_and_semantic_targets(self):
        prepared = self.prepared
        split_check = validate_disjoint(list(prepared['datasets'].values()))
        self.assertEqual(split_check['scenario_count'], 56)
        self.assertNotIn('test', split_check['splits'])
        self.assertEqual(len(prepared['training_batches']), 16)
        training = [e for batch in prepared['training_batches'] for e in batch]
        self.assertEqual(len(training), 512)
        self.assertEqual(len({e['presentation_id'] for e in training}), 512)
        self.assertEqual(set(Counter(e['example_id'] for e in training).values()), {2})
        self.assertEqual(len({e['semantic_example_id'] for e in training}), 128)
        for batch in prepared['training_batches']:
            self.assertEqual(len(batch), 32)
            self.assertEqual(supervised_targets(batch), [e['target_index'] for e in batch])
        self.assertEqual(len(prepared['calibration']), 32)
        self.assertEqual(len(prepared['validation']), 256)
        self.assertEqual(len(prepared['diagnostic']), 128)
        self.assertFalse(protocol.PROPOSED_ENVELOPE['authorized'])
        self.assertEqual(prepared['schedule']['checkpoint_endpoints'], [0, 16])

    def test_schedule_changes_cannot_extend_shorten_or_reuse_seeds(self):
        for key, value in (('optimizer_steps', 17), ('batch_size', 16),
                           ('checkpoint_endpoints', [0, 1, 16])):
            changed = protocol.schedule(); changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                protocol.validate_schedule(changed)
        changed = protocol.schedule()
        changed['seeds']['validation'][0] = changed['seeds']['sft_train'][0]
        with self.assertRaises(ValueError): protocol.prepare_inputs(changed)
        self.assertEqual(protocol.validate_schedule(protocol.schedule()),
                         protocol.validate_schedule(json.loads(json.dumps(protocol.schedule()))))

    def test_semantic_scores_distinguish_teacher_learning_from_label_bias(self):
        for split, states, pairs in (('validation', 128, 128), ('diagnostic', 32, 192)):
            panel = self.prepared[split]
            semantic = analysis.score_panel(panel, scored_rows(panel))
            positional = analysis.score_panel(panel, scored_rows(panel, position_bias=True))
            self.assertEqual(semantic['semantic_states'], states)
            self.assertEqual(semantic['paired_menu_comparisons'], pairs)
            self.assertAlmostEqual(semantic['teacher_probability'], .7)
            self.assertAlmostEqual(semantic['teacher_nll'], -math.log(.7))
            self.assertAlmostEqual(semantic['mean_semantic_tv'], 0.)
            self.assertEqual(semantic['semantic_argmax_set_agreement'], 1.)
            self.assertGreater(positional['mean_semantic_tv'], .1)

    def test_missing_permutations_duplicate_rows_and_changed_states_fail(self):
        panel = self.prepared['diagnostic']
        with self.assertRaises(ValueError):
            analysis.score_panel(panel[::4], scored_rows(panel[::4]))
        duplicated = deepcopy(panel); duplicated[1] = deepcopy(duplicated[0])
        with self.assertRaises(ValueError): analysis.score_panel(duplicated, scored_rows(duplicated))
        changed = deepcopy(panel)
        changed[1]['request']['observation']['round'] += 1
        with self.assertRaises(ValueError): analysis.score_panel(changed, scored_rows(changed))
        repeated_menu = deepcopy(panel)
        repeated_menu[1]['request'] = deepcopy(repeated_menu[0]['request'])
        with self.assertRaises(ValueError): analysis.score_panel(repeated_menu, scored_rows(repeated_menu))

    def test_probability_inputs_must_be_finite_and_complete(self):
        for vector in ([], [0., 0.], [10000., 0.], [float('nan')], [float('inf')], [True]):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                analysis.probabilities(vector)
        panel = self.prepared['validation']; scores = scored_rows(panel)
        scores[0]['request']['sample_seed'] += 1
        with self.assertRaises(ValueError): analysis.score_panel(panel, scores)

    def test_criterion_is_fixed_developmental_and_cannot_authorize_paid_stage(self):
        base = {'teacher_nll': 2., 'teacher_probability': .2}
        final = {'teacher_nll': 1.7, 'teacher_probability': .3}
        accepted = protocol.decision(base, final, .05)
        self.assertTrue(accepted['passed']); self.assertFalse(accepted['automatic_next_paid_stage'])
        self.assertFalse(protocol.decision(base, final, .11)['passed'])
        self.assertFalse(protocol.decision(base, base, .05)['passed'])
        for bad in (float('nan'), float('inf'), -.1, 1.1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                protocol.decision(base, final, bad)

    def test_economic_summary_requires_both_seats_exact_specs_and_finite_utility(self):
        records = []
        for index, spec in enumerate(economic_specs(protocol.schedule()['seeds']['economics'])):
            seat = spec['learner_seats'][0]; pnl = float(index-16)
            records.append({'spec': spec, 'scenario_family_id': spec['scenario_family_id'],
                            'learner_seat': seat, 'opponent': 'random', 'pnl': pnl,
                            'reward': pnl/(128+abs(pnl)),
                            'diagnostics': {'metrics': {'filled_units': [1, 2]},
                                            'pnl_by_counterparty': [
                                                {'background': pnl, 'other_player': 0.},
                                                {'background': pnl, 'other_player': 0.}]}})
        summary = analysis.economic_summary(records)
        self.assertEqual(summary['games'], 32)
        self.assertEqual(len(summary['paired_scenario_profit']), 16)
        self.assertEqual(summary['mean_profit'], -.5)
        mutations = []
        bad = deepcopy(records); bad[1] = deepcopy(bad[0]); mutations.append(bad)
        bad = deepcopy(records); bad[0]['spec']['seed'] += 1; mutations.append(bad)
        bad = deepcopy(records); bad[0]['pnl'] = float('nan'); mutations.append(bad)
        bad = deepcopy(records); bad[0]['reward'] = .99; mutations.append(bad)
        for index, changed in enumerate(mutations):
            with self.subTest(index=index), self.assertRaises(ValueError):
                analysis.economic_summary(changed)


class LearningAdmissionTests(unittest.TestCase):
    def test_forecast_prices_complete_main_work_once_and_protected_export(self):
        args = timing_inputs(); result = admission.timing_gate(*args)
        counts = result['counts']
        self.assertTrue(result['passed'])
        self.assertEqual(counts['external_score_rows'], 1280)
        self.assertEqual(counts['economic_sample_rows'], 512)
        self.assertEqual(counts['gradient_examples'], 512)
        self.assertEqual(counts['actor_checkpoint_loads'], 16)
        self.assertEqual(result['actor_checkpoint_load_bound_seconds'], 2)
        expected = 1.5*(16*16 + 1280*.1 + 512*.2 + 16*2 + 900)
        self.assertAlmostEqual(result['projected_main_seconds'], expected)
        self.assertAlmostEqual(result['projected_total_usd'], (60+expected+1800)*1.11/3600)
        self.assertTrue(result['forecast_not_actual_cost_or_duration'])
        self.assertFalse(result['retry_or_schedule_shortening_allowed'])

    def test_context_scaling_uses_worst_row_and_full_profile(self):
        args = list(timing_inputs())
        args[1]['profile_input_tokens'][0] = 585
        args[1]['score_rows'].append({'input_tokens': 585, 'elapsed_seconds': .2})
        result = admission.timing_gate(*args)
        self.assertEqual(result['profile_full_step_bound_seconds'], 64.)
        self.assertAlmostEqual(result['score_row_bound_seconds'], .8)

    def test_profile_requires_every_recorded_operation_and_exact_restore(self):
        for field, value in (('forward_requests', 0), ('backward_requests', 0),
                             ('checkpoint_export_operations', 0)):
            args = list(timing_inputs()); args[0]['work_counts'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError): admission.timing_gate(*args)
        for field, value in (('passed', False), ('tolerance', .003), ('optimizer_steps', 1)):
            args = list(timing_inputs()); args[0]['gate'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError): admission.timing_gate(*args)
        args = list(timing_inputs()); args[0]['gate']['work_counts']['forward_requests'] = 32
        with self.assertRaises(ValueError): admission.timing_gate(*args)
        args = list(timing_inputs()); args[0]['state_after']['optimizer_step'] = 1
        with self.assertRaises(ValueError): admission.timing_gate(*args)

    def test_rpc_timing_contains_profile_gate_and_checkpoint(self):
        args = list(timing_inputs()); args[1]['profile_rpc_seconds'] = 14.
        with self.assertRaises(ValueError): admission.timing_gate(*args)
        args = list(timing_inputs()); args[0]['checkpoint_seconds'] = 13.
        with self.assertRaises(ValueError): admission.timing_gate(*args)

    def test_invalid_or_overflowing_measurements_are_rejected(self):
        for value in (0., -1., float('nan'), float('inf'), 1e308):
            args = list(timing_inputs()); args[1]['profile_rpc_seconds'] = value
            with self.subTest(value=value), self.assertRaises(ValueError): admission.timing_gate(*args)
        for value in (0, 1171, True, 1.5):
            args = list(timing_inputs()); args[1]['profile_input_tokens'][0] = value
            with self.subTest(value=value), self.assertRaises(ValueError): admission.timing_gate(*args)
        args = list(timing_inputs()); args[1]['sample_rows'] = []
        with self.assertRaises(ValueError): admission.timing_gate(*args)
        args = list(timing_inputs()); args[3]['gpu_hourly_rate'] = 1e308
        with self.assertRaises(ValueError): admission.timing_gate(*args)

    def test_caps_and_deadline_fail_closed_without_schedule_shortening(self):
        args = list(timing_inputs()); result = admission.timing_gate(*args)
        args[3]['remaining_seconds'] = result['projected_main_seconds'] + 1800
        self.assertTrue(admission.timing_gate(*args)['passed'])
        args[3]['remaining_seconds'] -= 1
        failed = admission.timing_gate(*args)
        self.assertFalse(failed['passed']); self.assertFalse(failed['checks']['deadline'])
        args = list(timing_inputs()); args[3]['gpu_hourly_rate'] = 100.
        failed = admission.timing_gate(*args)
        self.assertFalse(failed['passed']); self.assertFalse(failed['checks']['main_cap'])
        args = list(timing_inputs()); args[3]['elapsed_seconds'] = 0.
        self.assertTrue(admission.timing_gate(*args)['passed'])


if __name__ == '__main__':
    unittest.main()
