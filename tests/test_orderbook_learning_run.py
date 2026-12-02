"""Fresh Phase A orchestration with CPU mocks, never CUDA learning evidence."""
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from selfplay.arena_mixed_scalar.runner import Journal, exclusive_json, file_sha
from selfplay.orderbook_learning_v1 import admission, processes, protocol, run
from selfplay.orderbook_learning_v1.policy import default_config
from selfplay.orderbook_pilot_v2 import admission as frozen_context
from scripts import runpod_orderbook_learning_v1 as controller
from tests.test_orderbook_learning_processes import Policy
from tests.test_orderbook_rollouts import FakePolicy


class MockPolicy(Policy):
    def _request(self, request):
        return {**deepcopy(request), 'input_ids': list(range(100))}

    def numerical_smoke(self, requests):
        return {'passed': True, 'state_restored': True, 'test_double': True}

    def choose(self, requests, binding):
        self.draws += 1
        return [{**row, 'input_ids': list(range(100))}
                for row in FakePolicy('hold').choose(requests, binding)]

    def supervised_profile(self, batch, binding, gate, checkpoint_folder=None):
        started = time.monotonic()
        report = super().supervised_profile(batch, binding, gate, checkpoint_folder)
        report.update(temporary_update={'optimizer_steps': 1, 'examples': 32,
                                       'training_use': False, 'parameter_delta_l2': .1},
                      temporary_checkpoint={'optimizer_step': 1},
                      work_counts={'checkpoint_export_operations': 1,
                                   'forward_requests': 64, 'backward_requests': 32})
        report['elapsed_seconds'] = time.monotonic()-started
        report['checkpoint_seconds'] = report['elapsed_seconds']/2
        return report

    def score_likelihood_gate(self, reference_scores):
        report = super().score_likelihood_gate(reference_scores)
        report['work_counts'] = {'forward_requests': 2*len(reference_scores['rows']),
                                 'backward_requests': 0}
        return report


class MockProcess:
    def __init__(self):
        self.alive = True

    def is_alive(self):
        return self.alive


class MockClient:
    instances = []
    fail_update = None
    stop_error = False

    def __init__(self, role, model_dir, config, journal, worker_id=None):
        self.role = worker_id or role
        self.policy_role = role
        self.journal, self.outer = journal, journal
        self.policy, self.counter = MockPolicy(role), 0
        self.policy.config = deepcopy(config)
        self.calls, self.stopped = [], False
        self.process = MockProcess()
        self.instances.append(self)

    def ready(self):
        return {'base_identity': {'mock': True}, 'test_double': True}

    def call(self, method, data):
        self.calls.append((method, deepcopy(data), self.journal.deadline))
        command = {'id': f'{self.role}-{self.counter:06d}', 'method': method,
                   'data': {**deepcopy(data), 'stage_deadline_unix': self.journal.deadline}}
        self.counter += 1
        if method == 'supervised_step' and data['index'] == self.fail_update:
            def fail(*args):
                self.policy.poisoned = True
                self.policy.last_failure = {'optimizer_step_attempted': True, 'optimizer_steps': None}
                raise RuntimeError('Mock ambiguous optimizer outcome')
            self.policy.supervised_step = fail
        return processes.execute_command(self.policy, command,
            processes.stage_journal(command, self.outer))['result']

    def stop(self):
        self.stopped = True
        self.process.alive = False
        if self.stop_error:
            raise RuntimeError('Mock shutdown error after exit')


class OrderbookLearningRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Scripted simulator data only; no model, optimizer or provider calls.
        cls.prepared = protocol.prepare_inputs()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        created = time.time()
        plan = {'phase': 'orderbook_learning_v1',
                'created_at': datetime.fromtimestamp(created, timezone.utc).isoformat(),
                'deadline_unix': int(created+7*3600),
                'gpu_hourly_rate': 5.29, 'guard_hourly_rate': .14,
                'storage_hourly_rate': 170*.1/(28*24), 'other_reserved_cost_usd': 0,
                'stage_caps_usd': {'admission': 6., 'comparison': 34., 'protected': 5.}}
        config = default_config(seed=protocol.MODEL_SEED, learning_rate=protocol.LEARNING_RATE,
                                learning_arm='supervised_control', max_context_tokens=1170,
                                model_index_sha256='a'*64, tokenizer_files_sha256='b'*64)
        self.manifest = {'kind': 'orderbook_learning_v1_phase_a', 'deployment': plan,
                         'config': {'policy': config}}
        exclusive_json(self.folder/'manifest.json', self.manifest)
        exclusive_json(self.folder/'inputs/model-file-sha256.json', {'mock': 'c'*64})
        exclusive_json(self.folder/'inputs/context-bound.json', {'maximum_input_tokens': 1170})
        run.atomic_status(self.folder, {'state': 'prepared', 'manifest_sha256': file_sha(self.folder/'manifest.json'),
                                       'artifacts': {}})
        MockClient.instances, MockClient.fail_update, MockClient.stop_error = [], None, False
        self.addCleanup(setattr, MockClient, 'stop_error', False)
        self.addCleanup(setattr, MockClient, 'fail_update', None)
        self.addCleanup(setattr, MockClient, 'instances', [])
        patches = [patch.object(run, 'verify_run', side_effect=self.verify),
                   patch.object(run.importlib.metadata, 'version', side_effect=lambda key: run.VERSIONS[key]),
                   patch.object(run, 'index_model', return_value={'files': {'mock': 'c'*64}}),
                   patch.object(run, 'validate_prepared', return_value=self.prepared),
                   patch.object(run, 'compare_actor_reports', return_value={'passed': True, 'test_double': True}),
                   patch.object(processes, 'ProcessClient', MockClient)]
        for item in patches:
            item.start(); self.addCleanup(item.stop)

    def verify(self, folder, require_active=False):
        return deepcopy(self.manifest), json.loads((Path(folder)/'status.json').read_text())

    def read(self, name):
        return json.loads((self.folder/name).read_text())

    def assert_stopped(self):
        self.assertEqual(len(MockClient.instances), 2)
        self.assertTrue(all(c.stopped and not c.process.is_alive() for c in MockClient.instances))

    def test_complete_fixed_schedule_16_updates_and_two_actual_cpu_economic_panels(self):
        run.run_experiment(self.folder, 'unused-model')
        self.assertEqual(self.read('status.json')['state'], 'complete')
        self.assertEqual(run.optimizer_progress(self.folder), {
            'retained_updates': 16, 'known_completed_optimizer_steps': 16,
            'published_checkpoint_updates': 16, 'optimizer_outcome_unknown': False,
            'unresolved_optimizer_intents': []})
        self.assertEqual(self.read('training-complete.json')['evaluation_versions'], [0, 16])
        result = self.read('results.json')
        self.assertEqual(result['retained_supervised_updates'], 16)
        self.assertEqual(result['retained_rl_updates'], 0)
        self.assertFalse(result['automatic_new_experiment_authorized'])
        for version in (0, 16):
            panel = self.read(f'evaluation/v{version}/economics/replay-verification.json')
            self.assertEqual((panel['episodes'], panel['candidate_decisions']), (32, 256))
            self.assertFalse(panel['cuda_likelihood_validation_performed'])
            diagnostic = self.read(f'evaluation/v{version}/diagnostic/summary.json')
            self.assertEqual((diagnostic['examples'], diagnostic['semantic_states'],
                              diagnostic['paired_menu_comparisons']), (128, 32, 192))
        learner, actor = MockClient.instances
        update_calls = [data for method, data, deadline in learner.calls if method == 'supervised_step']
        self.assertEqual([c['index'] for c in update_calls], list(range(1, 17)))
        self.assertTrue(all(len(c['examples']) == 32 for c in update_calls))
        self.assertTrue(all(e['split'] == 'sft_train' for c in update_calls for e in c['examples']))
        self.assertEqual(actor.policy.draws, 32+512)
        self.assertTrue(all(deadline <= client.outer.deadline
                            for client in MockClient.instances for _, _, deadline in client.calls))
        self.assert_stopped()
        with self.assertRaisesRegex(ValueError, 'No restart or resume'):
            run.run_experiment(self.folder, 'unused-model')
        self.assertEqual(len(MockClient.instances), 2)

    def test_failed_admission_keeps_profile_but_never_starts_retained_work(self):
        with patch.object(admission, 'timing_gate', return_value={'passed': False, 'test_double': True}):
            run.run_experiment(self.folder, 'unused-model')
        self.assertEqual(self.read('status.json')['state'], 'admission_timing_failed')
        self.assertTrue((self.folder/'admission/profile/profile.json').is_file())
        self.assertFalse((self.folder/'training-admission.json').exists())
        self.assertFalse((self.folder/'evaluation').exists())
        self.assertEqual(run.optimizer_progress(self.folder)['retained_updates'], 0)
        self.assert_stopped()
        with self.assertRaisesRegex(ValueError, 'No restart or resume'):
            run.run_experiment(self.folder, 'unused-model')

    def test_unknown_optimizer_outcome_is_durable_and_stops_schedule(self):
        MockClient.fail_update = 3
        with self.assertRaisesRegex(RuntimeError, 'ambiguous optimizer'):
            run.run_experiment(self.folder, 'unused-model')
        failure = self.read('failure.json')
        self.assertIsNone(failure['retained_updates'])
        self.assertEqual(failure['known_completed_optimizer_steps'], 2)
        self.assertEqual(failure['published_checkpoint_updates'], 2)
        self.assertTrue(failure['optimizer_outcome_unknown'])
        self.assertEqual(failure['unresolved_optimizer_intents'], ['training/3/update/optimizer-intent.json'])
        self.assertEqual(self.read('status.json')['state'], 'failed')
        self.assertFalse((self.folder/'training/4').exists())
        self.assertFalse((self.folder/'evaluation/v16').exists())
        self.assertFalse((self.folder/'results.json').exists())
        self.assert_stopped()

    def test_cleanup_error_downgrades_terminal_and_preserves_receipt(self):
        MockClient.stop_error = True
        with patch.object(admission, 'timing_gate', return_value={'passed': False, 'test_double': True}):
            run.run_experiment(self.folder, 'unused-model')
        self.assertEqual(self.read('status.json')['state'], 'failed')
        self.assertEqual(self.read('status.json')['stage'], 'shutdown_error')
        self.assertEqual(self.read('shutdown-errors.json')['errors'], ['RuntimeError', 'RuntimeError'])
        self.assert_stopped()

    def test_duplicate_execution_intent_blocks_even_if_status_appears_prepared(self):
        exclusive_json(self.folder/'execution-intent.json', {'earlier_attempt': True})
        with self.assertRaises(FileExistsError):
            run.run_experiment(self.folder, 'unused-model')
        self.assertEqual(MockClient.instances, [])

    def test_policy_setting_changes_block_before_any_process(self):
        self.manifest['config']['policy']['learning_rate'] = .001
        with self.assertRaisesRegex(ValueError, 'Phase A settings'):
            run.run_experiment(self.folder, 'unused-model')
        self.assertEqual(MockClient.instances, [])

    def test_optimizer_completed_but_unpublished_is_not_unknown_or_published(self):
        exclusive_json(self.folder/'training/1/update/optimizer-intent.json', {'attempt': True})
        exclusive_json(self.folder/'training/1/update/optimizer-result.json', {'optimizer_steps': 1})
        progress = run.optimizer_progress(self.folder)
        self.assertEqual(progress['retained_updates'], 1)
        self.assertEqual(progress['published_checkpoint_updates'], 0)
        self.assertFalse(progress['optimizer_outcome_unknown'])


class FixedPreparedInputTests(unittest.TestCase):
    def test_prepared_schedule_is_disjoint_and_retained_targets_are_training_only(self):
        prepared = protocol.prepare_inputs()
        self.assertEqual(len(prepared['training_batches']), 16)
        ids = []
        for split, seeds in prepared['schedule']['seeds'].items():
            ids.extend(seeds)
            self.assertNotEqual(split, 'test')
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(e['split'] == 'sft_train' for batch in prepared['training_batches'] for e in batch))
        targets = {}
        for batch in prepared['training_batches']:
            for example in batch:
                key = example['semantic_example_id']
                self.assertEqual(targets.setdefault(key, example['target_action']), example['target_action'])
        self.assertEqual(len(targets), 128)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            exclusive_json(folder/'inputs/schedule.json', prepared['schedule'])
            changed = deepcopy(prepared)
            changed['training_batches'][0][0]['split'] = 'validation'
            exclusive_json(folder/'inputs/prepared-inputs.json', changed)
            with self.assertRaisesRegex(ValueError, 'Frozen examples'):
                run.validate_prepared(folder)


class PreparationTests(unittest.TestCase):
    """Temporary scientific preparation only; the synthetic lease spends nothing."""
    @classmethod
    def setUpClass(cls):
        cls.prepared = protocol.prepare_inputs()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.target = self.root/'fresh-run'
        self.preflight = self.root/'preflight'
        self.model_inputs = self.root/'model-inputs'
        self.lease = self.root/'synthetic-public-lease.json'
        created = time.time()
        rate, storage = 5.29, controller.STORAGE_RATE
        self.plan = {'phase': 'orderbook_learning_v1', 'intent': 'a'*32, 'project': 'cardinal-gpu',
                    'created_at': datetime.fromtimestamp(created, timezone.utc).isoformat(),
                    'deadline_unix': math.floor(created+7*3600), 'maximum_hours': 7,
                    'reservation_usd': 45., 'estimate_usd': 7*(rate+.14+storage), 'gpu_id': 'NVIDIA H200',
                    'maximum_gpu_rate_usd_hour': rate, 'maximum_cpu_rate_usd_hour': .14,
                    'gpu_disk_gb': 160, 'guard_disk_gb': 10,
                    'gpu_image': 'runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404',
                    'guard_source_sha256': file_sha(run.ROOT/'scripts/cloud/cardinal_guard.py'),
                    'primitives_sha256': file_sha(run.ROOT/'scripts/runpod_cardinal.py'),
                    'controller_sha256': file_sha(run.ROOT/'scripts/runpod_orderbook_learning_v1.py'),
                    'stage_caps_usd': {'admission': 6., 'comparison': 34., 'protected': 5.},
                    'protected_export_seconds': 1800, 'gpu_hourly_rate': rate, 'guard_hourly_rate': .14,
                    'storage_hourly_rate': storage, 'other_reserved_cost_usd': 0.,
                    'human_authorization': {'sha256': 'b'*64, 'authorization_id': 'c'*32,
                        'scope': 'phase_a_diagnostics_and_sft_only'}}
        exclusive_json(self.lease, self.plan)
        self.proof = {'maximum_input_tokens': 1170, 'synthetic_context_proof_for_cpu_test': True}
        self.hashes = run.sources()
        exclusive_json(self.preflight/'implementation-review.json', {'passed': True, 'sources': self.hashes,
            'scope': 'synthetic fixture, not a real independent review or authorization'})
        exclusive_json(self.preflight/'context-bound.json', self.proof)
        exclusive_json(self.preflight/'context-review.json', {'passed': True,
            'context_sha256': file_sha(self.preflight/'context-bound.json')})
        exclusive_json(self.preflight/'schedule.json', self.prepared['schedule'])
        exclusive_json(self.preflight/'prepared-inputs.json', self.prepared)
        for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json'):
            exclusive_json(self.model_inputs/'tokenizer'/name, {'synthetic_test_input': name})
        self.model_hashes = {name: file_sha(self.model_inputs/'tokenizer'/name)
                             for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json')}
        self.model_hashes['model.safetensors.index.json'] = 'd'*64
        exclusive_json(self.model_inputs/'model-file-sha256.json', self.model_hashes)
        exclusive_json(self.model_inputs/'model-info.json', {'model': run.MODEL_REPO,
            'revision': run.MODEL_REVISION, 'synthetic_metadata_for_cpu_test': True})
        context = patch.object(frozen_context, 'build_context_bound', return_value=self.proof)
        self.context_mock = context.start(); self.addCleanup(context.stop)

    def prepare(self):
        return run.prepare(self.target, self.lease, self.preflight, self.model_inputs)

    def test_prepare_freezes_reviewed_sources_inputs_and_exact_policy_binding(self):
        manifest = self.prepare()
        observed, status = run.verify_run(self.target, require_active=True)
        self.assertEqual(observed, manifest)
        self.assertEqual(run.canonical(run.validate_prepared(self.target)), run.canonical(self.prepared))
        self.assertEqual(status['state'], 'prepared')
        self.assertEqual(status['artifacts'], {})
        self.assertEqual(manifest['sources'], self.hashes)
        config = manifest['config']['policy']
        self.assertEqual(config['study'], 'orderbook_learning_v1')
        self.assertEqual(config['learning_arm'], 'supervised_control')
        self.assertEqual(config['learning_rate'], protocol.LEARNING_RATE)
        self.assertEqual(config['model_index_sha256'], self.model_hashes['model.safetensors.index.json'])
        self.assertEqual(config['tokenizer_files_sha256'], run.digest({key: self.model_hashes[key]
            for key in ('tokenizer.json', 'tokenizer_config.json')}))
        self.assertEqual(manifest['config']['deadline_unix'], self.plan['deadline_unix'])
        self.assertEqual(manifest['config']['retained_updates'], 16)
        self.assertNotIn('guard_secret_path', manifest['deployment'])
        self.assertFalse((self.target/'execution-intent.json').exists())
        self.assertFalse((self.target/'processes').exists())
        self.assertEqual(self.context_mock.call_count, 1)
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_missing_or_wrong_phase_authorization_fails_before_creating_run(self):
        for altered in ({'human_authorization': {}}, {'human_authorization': {
                **self.plan['human_authorization'], 'scope': 'old_orderbook_pilot_v2'}}):
            with self.subTest(altered=altered):
                self.lease.write_text(json.dumps({**self.plan, **altered}))
                with self.assertRaises((ValueError, KeyError)):
                    self.prepare()
                self.assertFalse(self.target.exists())
        self.assertFalse((self.root/'.secrets').exists())
        self.assertFalse((self.root/'budget.json').exists())

    def test_stale_source_review_rejected_before_new_run(self):
        stale = deepcopy(self.hashes)
        stale[next(iter(stale))] = '0'*64
        (self.preflight/'implementation-review.json').write_text(json.dumps({'passed': True, 'sources': stale}))
        with self.assertRaisesRegex(ValueError, 'review must bind all sources'):
            self.prepare()
        self.assertFalse(self.target.exists())

    def test_changed_frozen_copy_is_rejected_without_touching_original_source(self):
        self.prepare()
        name = 'selfplay/orderbook_learning_v1/policy.py'
        original_hash = file_sha(run.ROOT/name)
        copied = self.target/'source'/name
        copied.write_bytes(copied.read_bytes()+b'\n# test corruption in temporary snapshot only\n')
        with self.assertRaisesRegex(ValueError, 'Frozen source changed'):
            run.verify_run(self.target)
        self.assertEqual(file_sha(run.ROOT/name), original_hash)

    def test_changed_tokenizer_bytes_rejected_before_manifest_commit(self):
        token = self.model_inputs/'tokenizer/tokenizer.json'
        token.write_text('{"synthetic_test_input":"changed"}')
        with self.assertRaisesRegex(ValueError, 'Pinned input changed'):
            self.prepare()
        self.assertFalse((self.target/'manifest.json').exists())
        self.assertFalse((self.target/'execution-intent.json').exists())

    def test_public_lease_rejects_deadline_rate_and_lifecycle_source_changes(self):
        for altered in ({'deadline_unix': self.plan['deadline_unix']+1},
                        {'gpu_hourly_rate': 5.30}, {'reservation_usd': 90},
                        {'controller_sha256': '0'*64}):
            with self.subTest(altered=altered), self.assertRaises(ValueError):
                run.public_deployment({**self.plan, **altered})


if __name__ == '__main__':
    unittest.main()
