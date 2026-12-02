"""Fake-model execution of the frozen rollout/update/evaluation orchestration.

These tests use the real orderbook and evidence collectors. They do not load a
model, contact a provider, or present fake policy updates as learning evidence.
"""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from selfplay.orderbook_pilot_v2 import analysis, processes, run
from selfplay.orderbook_pilot_v2.schedule import pilot_schedule
from selfplay.orderbook_rollouts import digest
from tests.test_orderbook_pilot_v2_processes import Policy, ShapedFakePolicy


class RuntimePolicy(Policy):
    def choose(self, requests, checkpoint):
        self.choose_count += 1
        result = ShapedFakePolicy().choose(requests, checkpoint)
        for row in result:
            row.update(menu_sha256=digest(row['actions']), prompt_sha256=digest(row['observation']),
                       action_token_id=row['action_index'] + 100)
        return result

    def numerical_smoke(self, requests):
        return {'passed': True, 'state_restored': True, 'binding': deepcopy(self.binding),
                'rows': self.choose(requests, self.binding)}


class FakeClient:
    clients = []
    fail_checkpoint = False

    def __init__(self, role, model_dir, config, journal, worker_id=None):
        self.role, self.policy_role = worker_id or role, role
        self.policy = RuntimePolicy(role)
        self.journal = journal
        self.process = SimpleNamespace(is_alive=lambda: not self.stopped)
        self.stopped = False
        self.operations = []
        self.clients.append(self)

    def ready(self):
        return {'ready': True, 'base_identity': {'model': 'test-double'}}

    def call(self, method, data):
        self.journal.admit()
        self.operations.append((method, deepcopy(data)))
        if method == 'update' and self.fail_checkpoint:
            def fail(*args, **kwargs):
                raise OSError('Injected checkpoint publication failure')
            self.policy.save_checkpoint = fail
        return processes._dispatch(self.policy, {'method': method, 'data': data}, self.journal)

    def stop(self):
        self.stopped = True


class RunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        (self.folder/'inputs').mkdir()
        self.schedule = pilot_schedule()
        self.write('manifest.json', {'test_double': True})
        self.write('status.json', {'state': 'prepared'})
        self.write('inputs/schedule.json', self.schedule)
        self.write('inputs/model-file-sha256.json', {})
        self.write('inputs/context-bound.json', {'test_double': True})
        start = time.time()
        self.manifest = {'deployment': {'deadline_unix': start + 7200,
            'created_at': datetime.fromtimestamp(start, timezone.utc).isoformat(),
            'gpu_hourly_rate': 1., 'guard_hourly_rate': .1, 'storage_hourly_rate': .01},
            'config': {'policy': {'environment_weights': {'market': 1.0}}}}
        FakeClient.clients = []; FakeClient.fail_checkpoint = False
        self.gate_inputs = []
        self.analysis_calls = []

    def write(self, name, value):
        (self.folder/name).write_text(json.dumps(value))

    def execute(self, admitted):
        def gate(profile, measurements, context, budget):
            self.gate_inputs.append((deepcopy(profile), deepcopy(measurements)))
            self.assertEqual(profile['decisions'], 32)
            self.assertEqual(len(profile['input_tokens']), 32)
            self.assertEqual(len(measurements), 64)
            return {'passed': admitted, 'test_double': True}
        original_analysis = analysis.analyze_evaluations
        def analyze(evaluations, schedule, **kwargs):
            self.analysis_calls.append((evaluations, kwargs))
            # Explicitly retain test-double labeling in the actual analyzer.
            return original_analysis(evaluations, schedule, allow_test_doubles=True, **kwargs)
        with patch.object(run, 'verify_run', side_effect=lambda *a, **k:
                          (self.manifest, json.loads((self.folder/'status.json').read_text()))), \
             patch.object(run.importlib.metadata, 'version', side_effect=lambda name: run.VERSIONS[name]), \
             patch.object(run, 'index_model', return_value={'files': {}}), \
             patch.object(processes, 'ProcessClient', FakeClient), \
             patch('selfplay.orderbook_pilot_v2.admission.timing_gate', side_effect=gate), \
             patch('scripts.cloud.bootstrap_orderbook_pilot_v2.stage_deadline', return_value=time.time()+600), \
             patch.object(analysis, 'analyze_evaluations', side_effect=analyze), \
             patch.object(analysis, 'BOOTSTRAP_REPLICATES', 100):
            run.run_experiment(self.folder, self.folder/'no-model')

    def test_four_actual_update_calls_and_all_fixed_evaluation_panels(self):
        self.execute(True)
        learner, actor, opponent = FakeClient.clients
        updates = [(method, data) for method, data in learner.operations if method == 'update']
        self.assertEqual([d['index'] for _, d in updates], [1, 2, 3, 4])
        self.assertEqual(len(learner.policy.profiles), 1)
        self.assertEqual(len(learner.policy.updates), 4)
        self.assertEqual([len(episodes) for episodes in learner.policy.updates], [16]*4)
        self.assertEqual(learner.policy.step, 4)
        self.assertEqual([d['current']['binding']['version'] for _, d in updates], [0, 1, 2, 3])
        for index in (1, 2, 3, 4):
            cohort = json.loads((self.folder/f'training/{index}/cohort/cohort.json').read_text())
            self.assertEqual(cohort['opponent_binding']['version'], (0, 1, 0, 2)[index-1])
        evaluations, arguments = self.analysis_calls[0]
        self.assertEqual(set(evaluations), {0, 1, 2, 4})
        self.assertEqual([len(evaluations[v]) for v in (0, 1, 2, 4)], [64]*4)
        self.assertEqual(arguments['expected_records_sha256'], {v: digest(evaluations[v]) for v in evaluations})
        results = json.loads((self.folder/'results.json').read_text())
        self.assertEqual(results['evidence_kind'], 'test_double_validation_only')
        self.assertTrue(results['external_record_commitments_verified'])
        self.assertEqual(json.loads((self.folder/'training-complete.json').read_text())['retained_updates'], 4)
        self.assertEqual(json.loads((self.folder/'status.json').read_text())['state'], 'complete')
        self.assertTrue(all(c.stopped for c in FakeClient.clients))
        with self.assertRaisesRegex(ValueError, 'No restart'):
            self.execute(True)

    def test_timing_failure_closes_without_training_or_evaluation(self):
        self.execute(False)
        learner = FakeClient.clients[0]
        self.assertEqual(learner.policy.updates, [])
        self.assertEqual(learner.policy.step, 0)
        self.assertEqual(len(learner.policy.profiles), 1)
        self.assertFalse((self.folder/'training-admission.json').exists())
        self.assertFalse((self.folder/'evaluation').exists())
        self.assertFalse((self.folder/'results.json').exists())
        self.assertEqual(json.loads((self.folder/'status.json').read_text())['state'], 'admission_timing_failed')
        self.assertTrue(all(c.stopped for c in FakeClient.clients))

    def test_checkpoint_failure_preserves_known_optimizer_step_without_completion(self):
        FakeClient.fail_checkpoint = True
        with self.assertRaisesRegex(OSError, 'checkpoint publication'):
            self.execute(True)
        failure = json.loads((self.folder/'failure.json').read_text())
        self.assertEqual(failure['known_completed_optimizer_steps'], 1)
        self.assertEqual(failure['retained_updates'], 1)
        self.assertEqual(failure['published_checkpoint_updates'], 0)
        self.assertFalse(failure['optimizer_outcome_unknown'])
        self.assertFalse((self.folder/'training-complete.json').exists())
        self.assertEqual(json.loads((self.folder/'status.json').read_text())['state'], 'failed')
        self.assertTrue(all(c.stopped for c in FakeClient.clients))

    def test_unresolved_optimizer_intent_never_means_zero_updates(self):
        prefix = self.folder/'training/1/update'
        prefix.mkdir(parents=True)
        (prefix/'optimizer-intent.json').write_text('{}')
        report = run.optimizer_progress(self.folder)
        self.assertIsNone(report['retained_updates'])
        self.assertTrue(report['optimizer_outcome_unknown'])
        self.assertEqual(report['known_completed_optimizer_steps'], 0)
        self.assertEqual(report['unresolved_optimizer_intents'], ['training/1/update/optimizer-intent.json'])


if __name__ == '__main__':
    unittest.main()
