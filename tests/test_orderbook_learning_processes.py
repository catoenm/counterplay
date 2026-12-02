"""CPU protocol tests. Mock scores are never neural or scientific evidence."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
import unittest

from selfplay.arena_mixed_scalar.runner import Journal
from selfplay.orderbook_learning_v1 import processes
from selfplay.orderbook_learning_v1.diagnostics import digest
from selfplay.orderbook_learning_v1.policy import STUDY


def reference(folder, version=0):
    sha = hashlib.sha256(str(version).encode()).hexdigest()
    return {'folder': str(Path(folder).resolve()),
            'files': {'adapter.safetensors': sha, 'optimizer.pt': 'a' * 64, 'policy.json': 'b' * 64},
            'binding': {'checkpoint_id': 'base' if version == 0 else f'cycle{version}',
                        'version': version, 'adapter_sha256': sha, 'base_identity': {'mock': True}},
            'optimizer_step': version}


def examples(split='sft_train', count=2):
    return [{'example_id': f'{split}-{i}', 'split': split,
             'request': {'environment': 'market', 'episode_id': f'{split}-scenario-{i}',
                         'scenario_family_id': f'{split}-family-{i}', 'turn': 0, 'player': 0,
                         'sample_seed': 160000000+i, 'observation': {'private_signal': 100},
                         'actions': [{'type': 'hold'}, {'type': 'limit', 'side': 'buy', 'price': 90, 'qty': 1}]},
             'target_action': {'type': 'limit', 'side': 'buy', 'price': 90, 'qty': 1},
             'target_index': 1} for i in range(count)]


class Policy:
    def __init__(self, role='learner', current=None):
        self.role = role
        self.config = {'study': STUDY, 'environment_weights': {'market': 1.0},
                       'learning_arm': 'supervised_control'}
        self.current = deepcopy(current)
        self.binding = deepcopy(current['binding']) if current else None
        self.step = current['optimizer_step'] if current else 0
        self.loads, self.scores, self.draws, self.saves = 0, 0, 0, []
        self.gates, self.steps, self.profiles = [], [], []
        self.gate_passed, self.restored, self.poisoned = True, True, False

    def _optimizer_identity(self):
        return {'step': self.step}

    def _assert_bound(self, binding):
        if self.poisoned or binding != self.binding:
            raise ValueError('Mock policy is poisoned or checkpoint differs')

    def _request(self, request):
        return {**deepcopy(request), 'input_ids': [1, 2, 3]}

    def load_checkpoint(self, folder, files):
        version = 0 if Path(folder).name == 'base' else int(Path(folder).name.removeprefix('cycle'))
        self.loads += 1
        self.current = reference(folder, version)
        self.binding, self.step = deepcopy(self.current['binding']), version
        return {'files': deepcopy(files), 'policy': {'binding': self.binding}, 'step': self.step}

    def save_checkpoint(self, folder, version=None):
        version = self.step if version is None else version
        self.saves.append(str(folder))
        self.current = reference(folder, version)
        self.binding = deepcopy(self.current['binding'])
        return {'files': self.current['files'], 'policy': {'binding': self.binding}, 'step': self.step}

    def score_requests(self, requests, binding):
        self.scores += 1
        state = {'step': self.step}
        return {'kind': 'orderbook_learning_scores_v1', 'binding': deepcopy(binding),
                'rows': [{'request': self._request(r), 'log_probs': [-math.log(len(r['actions']))] * len(r['actions'])}
                         for r in requests], 'optimizer_steps': 0, 'sampled_actions': 0,
                'work_counts': {'forward_requests': len(requests), 'backward_requests': 0},
                'state_before': state, 'state_after': state, 'state_unchanged': True}

    def score_likelihood_gate(self, reference_scores):
        self.gates.append(deepcopy(reference_scores))
        state = {'step': self.step}
        return {'kind': 'orderbook_learning_score_gate_v1', 'passed': self.gate_passed,
                'binding': deepcopy(self.binding), 'reference_sha256': digest(reference_scores),
                'tolerance': .002, 'optimizer_steps': 0, 'state_unchanged': True,
                'state_before': state, 'state_after': state}

    def supervised_step(self, batch, binding, gate):
        self.steps.append(deepcopy(batch))
        self.step += 1
        self.binding = None
        return {'kind': 'orderbook_supervised_step_v1', 'passed': True, 'optimizer_steps': 1,
                'adam_step_before': self.step-1, 'adam_step_after': self.step,
                'source': deepcopy(binding), 'pending_version': self.step,
                'examples_sha256': digest(batch), 'gate_sha256': digest(gate),
                'training_use': True, 'parameter_delta_l2': .1}

    def supervised_profile(self, batch, binding, gate, checkpoint_folder=None):
        self.profiles.append(deepcopy(batch))
        return {'kind': 'orderbook_supervised_profile_v1', 'passed': True,
                'state_restored': self.restored, 'state_before': {'step': self.step},
                'state_after': {'step': self.step}, 'temporary_optimizer_steps': 1,
                'retained_optimizer_steps': 0, 'checkpoint_folder': str(checkpoint_folder)}

    def numerical_smoke(self, requests):
        return {'mock_smoke_requests': len(requests)}

    def choose(self, requests, binding):
        self.draws += 1
        return [{**self._request(r), 'checkpoint': deepcopy(binding), 'chosen_index': 0} for r in requests]

    def _validate_row(self, row, binding):
        if row['checkpoint'] != binding:
            raise ValueError('Mock draw binding differs')


def fake_worker(connection, role, model_dir, config, folder, run_sha256, deadline, worker_id):
    connection.send({'ready': True, 'runtime': {'test_double': True}, 'base_identity': {}})
    while True:
        command = connection.recv()
        if command['method'] == 'stop':
            return
        identifier = 'wrong-000000' if command['method'] == 'wrong' else command['id']
        connection.send({'id': identifier, 'passed': True, 'result': command['data']})


class OrderbookLearningProcessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.journal = Journal(self.tmp.name, 'c' * 64, time.time()+60)
        self.base = reference(Path(self.tmp.name)/'checkpoints/base')
        self.policy = Policy(current=self.base)
        self.actor = Policy('actor')
        self.counter = 0

    def score_command(self, batch, identifier='actor-000000'):
        return {'id': identifier, 'method': 'score', 'data': {
            'checkpoint': deepcopy(self.base), 'requests': [e['request'] for e in batch]}}

    def operation(self, method='supervised_step', split='sft_train', count=2, prefix='training/1'):
        batch = examples(split, count)
        command = self.score_command(batch, f'actor-{self.counter:06d}')
        self.counter += 1
        scores = processes.execute_command(self.actor, command, self.journal)['result']
        return {'id': 'learner-000000', 'method': method, 'data': {
            'current': deepcopy(self.base), 'examples': batch, 'reference_scores': scores,
            'prefix': prefix, 'index': 1}}

    def read(self, name):
        return json.loads(self.journal.path(name).read_text())

    def test_step_commits_actor_gate_intent_result_and_exact_next_checkpoint(self):
        command = self.operation()
        result = processes.execute_command(self.policy, command, self.journal)['result']
        self.assertEqual(result['checkpoint']['binding']['version'], 1)
        self.assertEqual(result['checkpoint']['optimizer_step'], 1)
        self.assertEqual(self.policy.steps, [command['data']['examples']])
        for artifact in ('gate-intent', 'gate', 'optimizer-intent', 'optimizer-result', 'update'):
            self.assertTrue(self.journal.path(f'training/1/{artifact}.json').is_file())
        self.assertEqual(self.read('training/1/optimizer-result.json'), result['report'])
        self.assertEqual(self.policy.gates, [command['data']['reference_scores']])
        with self.assertRaises(FileExistsError):
            processes.execute_command(self.policy, command, self.journal)
        command['id'] = 'learner-000001'
        with self.assertRaisesRegex(ValueError, 'exact current learner'):
            processes.execute_command(self.policy, command, self.journal)
        self.assertEqual(len(self.policy.steps), 1)

    def test_actor_score_receipt_is_raw_and_one_rpc_cannot_score_again(self):
        command = self.score_command(examples())
        result = processes.execute_command(self.actor, command, self.journal)['result']
        raw = self.read('processes/actor-000000-raw-scores.json')
        self.assertEqual(raw['policy_role'], 'actor')
        self.assertNotIn('worker_score_reference', raw['result'])
        self.assertEqual(raw['result'], {k: v for k, v in result.items() if k != 'worker_score_reference'})
        with self.assertRaises(FileExistsError):
            processes.execute_command(self.actor, command, self.journal)
        self.assertEqual(self.actor.scores, 1)

    def test_bad_score_vector_preserved_before_validation_rejection(self):
        original = self.actor.score_requests
        def malformed(requests, binding):
            report = original(requests, binding)
            report['rows'][0]['log_probs'] = [0, 0]
            return report
        self.actor.score_requests = malformed
        with self.assertRaisesRegex(ValueError, 'normalized'):
            processes.execute_command(self.actor, self.score_command(examples()), self.journal)
        self.assertEqual(self.read('processes/actor-000000-raw-scores.json')['result']['rows'][0]['log_probs'], [0, 0])
        self.assertFalse(self.read('processes/actor-000000-execution-result.json')['passed'])

    def test_uncommitted_or_tampered_actor_scores_never_reach_optimizer(self):
        command = self.operation()
        for mutation in ('missing', 'hash', 'payload', 'foreign_path', 'checkpoint'):
            with self.subTest(mutation=mutation):
                bad = deepcopy(command)
                scores = bad['data']['reference_scores']
                if mutation == 'missing':
                    scores.pop('worker_score_reference')
                elif mutation == 'hash':
                    scores['worker_score_reference']['file_sha256'] = '0'*64
                elif mutation == 'payload':
                    scores['rows'][0]['log_probs'] = [math.log(.75), math.log(.25)]
                elif mutation == 'foreign_path':
                    scores['worker_score_reference']['path'] = '/unrelated/actor-000000-raw-scores.json'
                else:
                    scores['binding']['base_identity']['changed'] = True
                with self.assertRaises(ValueError):
                    processes._dispatch(self.policy, bad, self.journal)
        self.assertEqual(self.policy.gates, [])
        self.assertEqual(self.policy.steps, [])

    def test_validation_test_and_calibration_are_not_retained_training(self):
        for split in ('validation', 'test', 'calibration', 'diagnostic', 'economics'):
            command = self.operation(split=split)
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, 'sft_train'):
                processes._dispatch(self.policy, command, self.journal)
        self.assertEqual(self.policy.gates, [])

    def test_exact_current_adam_and_reference_requests_checked_before_gate(self):
        command = self.operation()
        self.policy.step = 1
        with self.assertRaisesRegex(ValueError, 'exact current learner'):
            processes._dispatch(self.policy, command, self.journal)
        self.policy.step = 0
        command['data']['examples'][0]['request']['sample_seed'] += 1
        with self.assertRaisesRegex(ValueError, 'provenance differs'):
            processes._dispatch(self.policy, command, self.journal)
        self.assertEqual(self.policy.gates, [])

    def test_failed_gate_is_durable_and_consumes_version_under_new_prefix(self):
        command = self.operation()
        self.policy.gate_passed = False
        with self.assertRaisesRegex(ValueError, 'score likelihood gate'):
            processes._dispatch(self.policy, command, self.journal)
        self.assertFalse(self.read('training/1/gate.json')['passed'])
        self.assertFalse(self.journal.path('training/1/optimizer-intent.json').exists())
        command['data']['prefix'] = 'training/retry'
        with self.assertRaisesRegex(ValueError, 'unattempted'):
            processes._dispatch(self.policy, command, self.journal)
        self.assertEqual(self.policy.steps, [])

    def test_profile_exact_32_calibration_once_and_original_state(self):
        command = self.operation('supervised_profile', 'calibration', 32, 'admission/profile')
        result = processes._dispatch(self.policy, command, self.journal)
        self.assertEqual(result['retained_optimizer_steps'], 0)
        self.assertEqual(result['temporary_optimizer_steps'], 1)
        self.assertEqual(result['decisions'], 32)
        self.assertEqual(result['input_tokens'], [3]*32)
        self.assertGreaterEqual(result['gate_elapsed_seconds'], 0)
        self.assertEqual(self.policy.binding, self.base['binding'])
        self.assertEqual(self.policy.step, 0)
        self.assertEqual(self.policy.saves, [])
        command['data']['prefix'] = 'admission/retry'
        with self.assertRaisesRegex(ValueError, 'one fresh-base profile'):
            processes._dispatch(self.policy, command, self.journal)

    def test_profile_refuses_short_batch_and_preserves_failed_restore(self):
        short = self.operation('supervised_profile', 'calibration', 31, 'short/profile')
        with self.assertRaisesRegex(ValueError, 'exactly 32'):
            processes._dispatch(self.policy, short, self.journal)
        self.assertEqual(self.policy.gates, [])
        command = self.operation('supervised_profile', 'calibration', 32, 'bad/profile')
        self.policy.restored = False
        with self.assertRaisesRegex(ValueError, 'did not restore'):
            processes._dispatch(self.policy, command, self.journal)
        self.assertTrue(self.policy.poisoned)
        self.assertFalse(self.read('bad/profile/optimizer-result.json')['state_restored'])
        self.assertTrue(self.journal.path('bad/profile/profile.json').is_file())

    def test_zero_update_is_preserved_and_never_published(self):
        command = self.operation()
        self.policy.supervised_step = lambda *args: {'passed': True, 'optimizer_steps': 0}
        with self.assertRaisesRegex(ValueError, 'one genuine supervised step'):
            processes._dispatch(self.policy, command, self.journal)
        self.assertEqual(self.read('training/1/optimizer-result.json')['optimizer_steps'], 0)
        self.assertTrue(self.policy.poisoned)
        self.assertEqual(self.policy.saves, [])
        self.assertFalse(self.journal.path('training/1/update.json').exists())

    def test_optimizer_failure_preserves_original_error_evidence(self):
        command = self.operation()
        def fail(*args):
            self.policy.last_failure = {'optimizer_step_attempted': True, 'optimizer_steps': None}
            raise RuntimeError('Mock ambiguous Adam failure')
        self.policy.supervised_step = fail
        with self.assertRaisesRegex(RuntimeError, 'ambiguous Adam'):
            processes.execute_command(self.policy, command, self.journal)
        failure = self.read('processes/learner-000000-execution-result.json')
        self.assertEqual(failure['neural_failure'], self.policy.last_failure)
        self.assertTrue(self.journal.path('training/1/optimizer-intent.json').exists())
        self.assertEqual(self.policy.saves, [])

    def test_raw_draws_preserved_before_native_validation(self):
        command = {'id': 'actor-000000', 'method': 'choose', 'data': {
            'requests': [examples()[0]['request']], 'checkpoint': self.base, 'binding': self.base['binding']}}
        def reject(*args):
            raise ValueError('Mock native validation failure')
        self.actor._validate_row = reject
        with self.assertRaisesRegex(ValueError, 'native validation failure'):
            processes.execute_command(self.actor, command, self.journal)
        self.assertEqual(self.read('processes/actor-000000-raw-draws.json')['rows'][0]['chosen_index'], 0)
        with self.assertRaises(FileExistsError):
            processes.execute_command(self.actor, command, self.journal)
        self.assertEqual(self.actor.draws, 1)

    def test_actor_load_cached_and_cross_run_checkpoint_rejected(self):
        for index in range(2):
            processes.execute_command(self.actor, self.score_command(examples(), f'actor-{index:06d}'), self.journal)
        self.assertEqual(self.actor.loads, 1)
        command = self.score_command(examples(), 'actor-000002')
        command['data']['checkpoint'] = reference('/unrelated/checkpoints/base')
        with self.assertRaisesRegex(ValueError, 'this fresh run'):
            processes.execute_command(self.actor, command, self.journal)
        self.assertEqual(self.actor.scores, 2)
        with self.assertRaisesRegex(ValueError, 'separate immutable actor'):
            processes._dispatch(self.policy, self.score_command(examples()), self.journal)

    def test_base_publish_once_and_market_study_identity_required(self):
        policy = Policy()
        command = {'method': 'publish_base', 'data': {}}
        self.assertEqual(processes._dispatch(policy, command, self.journal), self.base)
        with self.assertRaisesRegex(ValueError, 'one fresh learner base'):
            processes._dispatch(policy, command, self.journal)
        for change in ({'study': 'historical'}, {'environment_weights': {'chess': 1.0}}):
            invalid = Policy(current=self.base)
            invalid.config.update(change)
            with self.assertRaisesRegex(ValueError, 'Fresh market-only'):
                processes._dispatch(invalid, command, self.journal)

    def test_worker_stage_deadline_cannot_extend_original(self):
        deadline = self.journal.deadline-1
        self.assertEqual(processes.stage_journal({'data': {'stage_deadline_unix': deadline}}, self.journal).deadline, deadline)
        for invalid in (self.journal.deadline+1, float('nan'), float('inf'), None, True):
            with self.assertRaises(ValueError):
                processes.stage_journal({'data': {'stage_deadline_unix': invalid}}, self.journal)
        with self.assertRaises(TimeoutError):
            processes.stage_journal({'data': {'stage_deadline_unix': time.time()-1}}, self.journal)

    def test_fake_spawn_queue_capacity_and_ambiguous_response_block_retries(self):
        client = processes.ProcessClient('actor', 'unused', {}, self.journal,
                                         worker_id='scorer', target=fake_worker)
        try:
            client.ready()
            pending = client.request('echo', {'test': True})
            with self.assertRaisesRegex(ValueError, 'Queue capacity'):
                client.request('echo', {})
            self.assertEqual(pending.result(), {'test': True, 'stage_deadline_unix': self.journal.deadline})
            client.journal = Journal(self.tmp.name, 'c'*64, client.original_deadline+1)
            with self.assertRaisesRegex(ValueError, 'cannot extend'):
                client.request('echo', {})
            client.journal = self.journal
            with self.assertRaises(RuntimeError):
                client.call('wrong', {})
            self.assertIsNotNone(client.pending)
            with self.assertRaisesRegex(ValueError, 'Queue capacity'):
                client.request('echo', {})
            self.assertTrue(self.journal.path('processes/scorer-000001-result.json').is_file())
        finally:
            client.stop()


if __name__ == '__main__':
    unittest.main()
