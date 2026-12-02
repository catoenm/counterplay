"""CPU protocol tests only; fake policies provide no neural evidence."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time
import unittest

from selfplay.arena_mixed_scalar.runner import Journal
from selfplay.orderbook_rollouts import collect_cohort, cohort_specs, digest
from selfplay.orderbook_pilot_v2 import processes
from tests.test_orderbook_rollouts import FakePolicy, binding


class ShapedFakePolicy(FakePolicy):
    def choose(self, requests, checkpoint):
        return [{**row, 'input_ids': [1, 2, 3]} for row in super().choose(requests, checkpoint)]


def reference(folder, version=0):
    return {'folder': str(Path(folder).resolve()),
            'files': {'adapter.safetensors': str(version) * 64, 'optimizer.pt': 'a' * 64,
                      'policy.json': 'b' * 64},
            'binding': binding(version), 'optimizer_step': version}


class Policy:
    def __init__(self, role='learner', current=None):
        self.role = role
        self.config = {'environment_weights': {'market': 1.0}}
        self.current = deepcopy(current)
        self.binding = deepcopy(current['binding']) if current else None
        self.step = current['optimizer_step'] if current else 0
        self.loads = 0
        self.choose_count = 0
        self.validated = []
        self.updates = []
        self.profiles = []
        self.gated = []
        self.gate_passed = True
        self.restored = True

    def _optimizer_identity(self):
        return {'step': self.step}

    def _assert_bound(self, expected):
        if self.binding != expected:
            raise ValueError('Fake binding differs')

    def _validate_row(self, row, expected):
        if row['checkpoint'] != expected:
            raise ValueError('Fake native row validation differs')
        self.validated.append(deepcopy(row))

    def load_checkpoint(self, folder, files):
        self.loads += 1
        version = int(files['adapter.safetensors'][0])
        self.current = reference(folder, version)
        self.binding = deepcopy(self.current['binding'])
        self.step = version
        return {'files': files, 'policy': {'binding': self.binding}, 'step': self.step}

    def choose(self, requests, checkpoint):
        self.choose_count += 1
        return FakePolicy().choose(requests, checkpoint)

    def gate_at_checkpoint(self, rows, folder, files):
        self.gated.append(deepcopy(rows))
        return {'passed': self.gate_passed, 'tolerance': .002, 'learner_restored': True,
                'learner_state_before': {'step': self.step}, 'learner_state_after': {'step': self.step}}

    def train_cohort(self, episodes, behavior, gate):
        self.updates.append(deepcopy(episodes))
        self.step += 1
        self.binding = None
        return {'passed': True, 'optimizer_steps': 1, 'policy_lag': 0,
                'adam_step_before': self.step-1, 'adam_step_after': self.step,
                'source': deepcopy(behavior), 'behavior': deepcopy(behavior),
                'parameter_delta_l2': .1}

    def profile_cohort(self, episodes, behavior, gate, checkpoint_folder=None):
        self.profiles.append(deepcopy(episodes))
        return {'passed': True, 'state_restored': self.restored,
                'state_before': {'step': self.step}, 'state_after': {'step': self.step},
                'temporary_optimizer_steps': 1, 'retained_optimizer_steps': 0}

    def save_checkpoint(self, folder, version=None):
        version = self.step if version is None else version
        self.current = reference(folder, version)
        self.binding = deepcopy(self.current['binding'])
        return {'files': self.current['files'], 'policy': {'binding': self.binding}, 'step': self.step}


def fake_worker(connection, role, model_dir, config, folder, run_sha256, deadline, worker_id):
    connection.send({'ready': True, 'runtime': {'test_double': True}, 'base_identity': {}})
    while True:
        command = connection.recv()
        if command['method'] == 'stop':
            return
        identifier = 'wrong-000000' if command['method'] == 'wrong' else command['id']
        connection.send({'id': identifier, 'passed': True, 'result': command['data']})


class OrderbookProcessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.journal = Journal(self.tmp.name, 'c' * 64, time.time() + 60)
        self.base = reference(Path(self.tmp.name) / 'checkpoints/base')
        self.policy = Policy(current=self.base)

    def cohort(self, split='train'):
        specs = cohort_specs(1, split=split, max_rounds=2, background_count=4)
        return collect_cohort(specs, ShapedFakePolicy(), self.base['binding'],
                              ShapedFakePolicy('hold'), self.base['binding'])

    def operation(self, method='update', split='train', prefix='cohorts/1'):
        cohort = self.cohort(split)
        saved = processes.save_cohort(self.journal, 'draw/' + split, cohort)
        command = {'method': method, 'data': {'cohort': saved, 'current': self.base,
                    'behavior': deepcopy(self.base), 'index': 1, 'prefix': prefix}}
        return command, cohort

    def test_update_replays_sealed_cohort_and_excludes_opponent_actions(self):
        command, cohort = self.operation()
        result = processes._dispatch(self.policy, command, self.journal)
        learner_rows = [r for e in cohort['episodes'] for r in e['transitions']]
        self.assertEqual(self.policy.gated, [learner_rows])
        self.assertEqual(digest(self.policy.updates), digest([cohort['episodes']]))
        self.assertEqual(result['checkpoint']['binding']['version'], 1)
        self.assertEqual(result['checkpoint']['optimizer_step'], 1)
        self.assertTrue(self.journal.path('cohorts/1/optimizer-intent.json').exists())
        self.assertTrue(self.journal.path('cohorts/1/update.json').exists())
        with self.assertRaisesRegex(ValueError, 'exact current learner'):
            processes._dispatch(self.policy, command, self.journal)
        self.assertEqual(len(self.policy.updates), 1)

    def test_changed_external_file_or_seal_rejected_before_gate(self):
        command, _ = self.operation()
        for field in ('file_sha256', 'seal_sha256'):
            bad = deepcopy(command)
            bad['data']['cohort'][field] = '0' * 64
            with self.assertRaises(ValueError):
                processes._dispatch(self.policy, bad, self.journal)
        self.assertEqual(self.policy.gated, [])
        path = Path(command['data']['cohort']['path'])
        path.write_bytes(path.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'externally committed bytes'):
            processes._dispatch(self.policy, command, self.journal)
        self.assertEqual(self.policy.updates, [])

    def test_eval_and_calibration_never_enter_retained_update(self):
        for split in ('eval', 'calibration'):
            with self.subTest(split=split):
                command, _ = self.operation(split=split)
                with self.assertRaisesRegex(ValueError, 'Wrong cohort split'):
                    processes._dispatch(self.policy, command, self.journal)
        self.assertEqual(self.policy.gated, [])

    def test_stale_behavior_and_wrong_adam_step_rejected(self):
        command, _ = self.operation()
        bad = deepcopy(command)
        bad['data']['behavior'] = reference('/historical', 1)
        with self.assertRaisesRegex(ValueError, 'lag zero'):
            processes._dispatch(self.policy, bad, self.journal)
        self.policy.step = 1
        with self.assertRaisesRegex(ValueError, 'lag zero'):
            processes._dispatch(self.policy, command, self.journal)
        self.assertEqual(self.policy.updates, [])

    def test_failed_full_gate_is_durable_and_retry_cannot_use_new_prefix(self):
        command, _ = self.operation()
        self.policy.gate_passed = False
        with self.assertRaisesRegex(ValueError, 'Full behavior likelihood gate'):
            processes._dispatch(self.policy, command, self.journal)
        self.assertTrue(self.journal.path('cohorts/1/gate.json').exists())
        self.assertFalse(self.journal.path('cohorts/1/optimizer-intent.json').exists())
        command['data']['prefix'] = 'attempted-again'
        with self.assertRaisesRegex(ValueError, 'unattempted'):
            processes._dispatch(self.policy, command, self.journal)
        self.assertEqual(self.policy.updates, [])

    def test_profile_uses_calibration_once_and_requires_exact_restore(self):
        command, _ = self.operation('profile', 'calibration', 'admission/profile')
        result = processes._dispatch(self.policy, command, self.journal)
        self.assertEqual(result['retained_optimizer_steps'], 0)
        self.assertEqual(result['decisions'], 8)
        self.assertEqual(result['input_tokens'], [3] * 8)
        self.assertGreaterEqual(result['gate_elapsed_seconds'], 0)
        self.assertEqual(self.policy.step, 0)
        command['data']['prefix'] = 'admission/retry'
        with self.assertRaisesRegex(ValueError, 'one fresh-base profile'):
            processes._dispatch(self.policy, command, self.journal)
        other = Policy(current=self.base)
        other.restored = False
        command['data']['prefix'] = 'admission/bad-restore'
        with self.assertRaisesRegex(ValueError, 'did not restore'):
            processes._dispatch(other, command, self.journal)
        self.assertTrue(self.journal.path('admission/bad-restore/profile.json').exists())
        self.assertEqual(other.updates, [])

    def test_actor_loads_once_and_validates_each_native_draw(self):
        actor = Policy('actor')
        request = self.cohort()['episodes'][0]['events'][0]['requests'][0]
        command = {'method': 'choose', 'data': {'requests': [request],
                   'binding': self.base['binding'], 'checkpoint': self.base}}
        processes._dispatch(actor, command, self.journal)
        processes._dispatch(actor, command, self.journal)
        self.assertEqual(actor.loads, 1)
        self.assertEqual(len(actor.validated), 2)
        with self.assertRaisesRegex(ValueError, 'separate immutable actor'):
            processes._dispatch(self.policy, command, self.journal)
        later = reference('/later', 2)
        command['data'].update(checkpoint=later, binding=later['binding'])
        processes._dispatch(actor, command, self.journal)
        self.assertEqual(actor.loads, 2)

    def test_admission_learner_draw_is_base_only_and_once(self):
        request = self.cohort()['episodes'][0]['events'][0]['requests'][0]
        command = {'method': 'admission_choose', 'data': {'requests': [request], 'checkpoint': self.base}}
        result = processes._dispatch(self.policy, command, self.journal)
        self.assertEqual(result, self.policy.validated)
        with self.assertRaisesRegex(ValueError, 'one-shot'):
            processes._dispatch(self.policy, command, self.journal)
        self.assertEqual(self.policy.choose_count, 1)

    def test_worker_commits_raw_response_and_duplicate_id_cannot_redraw(self):
        actor = Policy('actor')
        request = self.cohort()['episodes'][0]['events'][0]['requests'][0]
        command = {'id': 'opponent-000000', 'method': 'choose', 'data': {'requests': [request],
                   'binding': self.base['binding'], 'checkpoint': self.base}}
        response = processes.execute_command(actor, command, self.journal)
        persisted = json.loads(self.journal.path('processes/opponent-000000-execution-result.json').read_text())
        self.assertEqual(response, persisted)
        self.assertEqual(persisted['result'][0]['old_log_probs'], response['result'][0]['old_log_probs'])
        with self.assertRaises(FileExistsError):
            processes.execute_command(actor, command, self.journal)
        self.assertEqual(actor.choose_count, 1)

    def test_failed_worker_call_keeps_failure_evidence(self):
        command = {'id': 'learner-000000', 'method': 'not-supported', 'data': {}}
        with self.assertRaises(ValueError):
            processes.execute_command(self.policy, command, self.journal)
        persisted = json.loads(self.journal.path('processes/learner-000000-execution-result.json').read_text())
        self.assertFalse(persisted['passed'])

    def test_rejected_native_draw_keeps_original_rows(self):
        actor = Policy('actor')
        request = self.cohort()['episodes'][0]['events'][0]['requests'][0]
        command = {'id': 'actor-000000', 'method': 'choose', 'data': {'requests': [request],
                   'binding': self.base['binding'], 'checkpoint': self.base}}
        def reject(row, checkpoint):
            raise ValueError('Injected native replay failure')
        actor._validate_row = reject
        with self.assertRaisesRegex(ValueError, 'native replay failure'):
            processes.execute_command(actor, command, self.journal)
        raw = json.loads(self.journal.path('processes/actor-000000-raw-draws.json').read_text())
        self.assertEqual(len(raw['rows']), 1)
        self.assertEqual(raw['rows'][0]['checkpoint'], self.base['binding'])
        self.assertFalse(json.loads(self.journal.path('processes/actor-000000-execution-result.json').read_text())['passed'])

    def test_distinct_actor_process_names_and_queue_poison_on_ambiguous_result(self):
        client = processes.ProcessClient('actor', 'unused', {}, self.journal,
                                         worker_id='opponent', target=fake_worker)
        try:
            client.ready()
            first = client.request('echo', {'test': True})
            with self.assertRaisesRegex(ValueError, 'Queue capacity'):
                client.request('echo', {})
            self.assertEqual(first.result(), {'test': True, 'stage_deadline_unix': self.journal.deadline})
            with self.assertRaises(RuntimeError):
                client.call('wrong', {})
            self.assertIsNotNone(client.pending)
            with self.assertRaises(ValueError):
                client.request('echo', {})
            self.assertTrue(self.journal.path('processes/opponent-000001-result.json').exists())
            self.assertFalse(self.journal.path('processes/actor-start-intent.json').exists())
        finally:
            client.stop()

    def test_zero_gradient_skip_cannot_become_one_retained_update(self):
        command, _ = self.operation()
        def skip(*args):
            return {'passed': True, 'optimizer_steps': 0}
        self.policy.train_cohort = skip
        with self.assertRaisesRegex(ValueError, 'one genuine retained step'):
            processes._dispatch(self.policy, command, self.journal)
        self.assertTrue(self.policy.poisoned)
        self.assertTrue(self.journal.path('cohorts/1/optimizer-result.json').exists())
        self.assertFalse(self.journal.path('cohorts/1/update.json').exists())

    def test_worker_stage_deadline_can_never_extend_outer_clock(self):
        command = {'data': {'stage_deadline_unix': self.journal.deadline - 10}}
        self.assertEqual(processes.stage_journal(command, self.journal).deadline, self.journal.deadline - 10)
        for deadline in (self.journal.deadline + 1, float('nan'), None):
            with self.assertRaises(ValueError):
                processes.stage_journal({'data': {'stage_deadline_unix': deadline}}, self.journal)
        with self.assertRaises(TimeoutError):
            processes.stage_journal({'data': {'stage_deadline_unix': time.time() - 1}}, self.journal)


if __name__ == '__main__':
    unittest.main()
