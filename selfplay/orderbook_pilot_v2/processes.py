"""Once-only orderbook actor/learner RPCs, separate from every closed study.

Importing this module loads no model. Full requests and raw worker responses
are committed before a response leaves the worker; ambiguous calls stay spent.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import time
import traceback

from selfplay.arena_mixed_scalar.cuda_policy import FILES, validate_binding
from selfplay.arena_mixed_scalar.processes import (
    ProcessClient as ScalarClient, checkpoint_reference,
)
from selfplay.arena_mixed_scalar.runner import Journal, now
from selfplay.orderbook_rollouts import digest, learner_episodes, verify_cohort


def save_cohort(journal, prefix, cohort):
    """Persist complete replay evidence and its separately committed seal."""
    verify_cohort(cohort)
    path = journal.path(prefix + '/cohort.json')
    cohort_sha = journal.write(prefix + '/cohort.json', cohort)
    reference = {'path': str(path.resolve()), 'file_sha256': cohort_sha,
                 'seal_sha256': digest(cohort['seal'])}
    journal.write(prefix + '/cohort-reference.json', reference)
    return reference


def load_cohort(reference, allowed_split, journal=None):
    if set(reference) != {'path', 'file_sha256', 'seal_sha256'}:
        raise ValueError('Exact externally committed cohort reference required')
    path = Path(reference['path'])
    if journal is not None and not path.resolve().is_relative_to(journal.folder.resolve()):
        raise ValueError('Cohort must belong to this new run')
    data = path.read_bytes()
    import hashlib
    if hashlib.sha256(data).hexdigest() != reference['file_sha256']:
        raise ValueError('Cohort file differs from its externally committed bytes')
    cohort = json.loads(data)
    verify_cohort(cohort, reference['seal_sha256'])
    if any(s['split'] != allowed_split for s in cohort['specs']):
        raise ValueError('Wrong cohort split for this operation')
    if allowed_split == 'train':
        learner_episodes(cohort, reference['seal_sha256'])
    return cohort


def _reference(checkpoint):
    if set(checkpoint) != {'folder', 'files', 'binding', 'optimizer_step'}:
        raise ValueError('Complete immutable checkpoint reference required')
    validate_binding(checkpoint['binding'])
    if (type(checkpoint['optimizer_step']) is not int or checkpoint['optimizer_step'] < 0
            or not isinstance(checkpoint['files'], dict) or set(checkpoint['files']) != set(FILES)
            or any(not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value)
                   for value in checkpoint['files'].values())
            or checkpoint['files']['adapter.safetensors'] != checkpoint['binding']['adapter_sha256']
            or not isinstance(checkpoint['folder'], str) or not Path(checkpoint['folder']).is_absolute()):
        raise ValueError('Invalid checkpoint step or file inventory')
    return checkpoint


def _ensure_actor_checkpoint(policy, checkpoint):
    _reference(checkpoint)
    if policy.role != 'actor':
        raise ValueError('Rollout decisions require a separate immutable actor')
    if getattr(policy, '_orderbook_loaded_reference', None) != checkpoint:
        state = policy.load_checkpoint(checkpoint['folder'], checkpoint['files'])
        if checkpoint_reference(checkpoint['folder'], state) != checkpoint:
            raise ValueError('Loaded checkpoint differs from requested reference')
        policy._orderbook_loaded_reference = deepcopy(checkpoint)
    policy._assert_bound(checkpoint['binding'])


def _draw_and_validate(policy, requests, binding, command, journal):
    rows = policy.choose(requests, binding)
    # Preserve the untouched output even if the independent categorical/token
    # check rejects it; failed calls never justify redrawing a decision.
    if 'id' in command:
        if not re.fullmatch(r'[a-z][a-z0-9_]*-[0-9]{6}', command['id']):
            raise ValueError('Unsafe RPC identity')
        journal.write(f"processes/{command['id']}-raw-draws.json",
                      {'kind': 'orderbook_native_draws_before_validation',
                       'binding': binding, 'rows': rows})
    for row in rows:
        policy._validate_row(row, binding)
    return rows


def _dispatch(policy, command, journal):
    method, data = command['method'], command['data']
    if policy.config['environment_weights'] != {'market': 1.0}:
        raise ValueError('Orderbook worker requires the market-only objective')
    if method == 'publish_base':
        if policy.role != 'learner' or policy.binding is not None:
            raise ValueError('Only a fresh learner may publish base')
        folder = journal.path('checkpoints/base')
        return checkpoint_reference(folder, policy.save_checkpoint(folder))
    if method == 'load':
        checkpoint = data['checkpoint']
        _reference(checkpoint)
        if policy.role == 'actor':
            _ensure_actor_checkpoint(policy, checkpoint)
        else:
            raise ValueError('Learner load cannot discard or replace its live state')
        return deepcopy(checkpoint)
    if method == 'smoke':
        if 'checkpoint' in data:
            if policy.role == 'actor':
                _ensure_actor_checkpoint(policy, data['checkpoint'])
            elif policy.binding != data['checkpoint']['binding']:
                raise ValueError('Smoke must use the current learner checkpoint')
        return policy.numerical_smoke(data['requests'])
    if method == 'choose':
        if data['binding'] != data['checkpoint']['binding']:
            raise ValueError('Decision binding differs from its checkpoint')
        _ensure_actor_checkpoint(policy, data['checkpoint'])
        return _draw_and_validate(policy, data['requests'], data['binding'], command, journal)
    if method == 'admission_choose':
        checkpoint = _reference(data['checkpoint'])
        if (policy.role != 'learner' or policy.binding != checkpoint['binding']
                or checkpoint['binding']['version'] != 0
                or getattr(policy, '_orderbook_admission_choose_attempted', False)):
            raise ValueError('Cross-process sampling is one-shot at the exact base learner')
        policy._orderbook_admission_choose_attempted = True
        return _draw_and_validate(policy, data['requests'], checkpoint['binding'], command, journal)
    if method == 'replay_rows':
        checkpoint = _reference(data['checkpoint'])
        if policy.role != 'learner' or policy.binding is None:
            raise ValueError('Independent replay requires a bound learner')
        report = policy.gate_at_checkpoint(data['rows'], checkpoint['folder'], checkpoint['files'])
        if (report.get('passed') is not True or report.get('tolerance') != .002
                or report.get('learner_restored') is not True
                or report.get('learner_state_before') != report.get('learner_state_after')):
            raise ValueError('Replay likelihood gate or exact restoration failed')
        return report
    if method not in ('update', 'profile'):
        raise ValueError('Unknown orderbook worker operation')
    if policy.role != 'learner':
        raise ValueError('Optimizer only runs in the separate learner process')
    current, behavior = _reference(data['current']), _reference(data['behavior'])
    if (policy.binding != current['binding'] or current != behavior
            or current['optimizer_step'] != policy._optimizer_identity()['step']):
        raise ValueError('Orderbook update requires the exact current learner at lag zero')
    cohort = load_cohort(data['cohort'], 'calibration' if method == 'profile' else 'train', journal)
    if cohort['behavior_binding'] != behavior['binding']:
        raise ValueError('Sealed cohort was sampled from another behavior checkpoint')
    if method == 'profile':
        if current['binding']['version'] != 0 or getattr(policy, '_orderbook_profile_attempted', False):
            raise ValueError('Only one fresh-base profile attempt is allowed')
        policy._orderbook_profile_attempted = True
    else:
        index = data['index']
        attempted = getattr(policy, '_orderbook_update_attempts', set())
        if type(index) is not int or index != current['binding']['version'] + 1 or index in attempted:
            raise ValueError('Update index must be the next unattempted policy version')
        policy._orderbook_update_attempts = attempted | {index}
    prefix = data['prefix']
    episodes = cohort['episodes']
    journal.intent(prefix + '/gate-intent.json', 'orderbook_behavior_gate',
                   {'current': current, 'behavior': behavior, 'cohort': data['cohort']})
    rows = [row for episode in episodes for row in episode['transitions']]
    gate_started = time.monotonic()
    gate = policy.gate_at_checkpoint(rows, behavior['folder'], behavior['files'])
    gate_elapsed = time.monotonic() - gate_started
    journal.write(prefix + '/gate.json', gate)
    if (gate.get('passed') is not True or gate.get('tolerance') != .002
            or gate.get('learner_restored') is not True
            or gate.get('learner_state_before') != gate.get('learner_state_after')):
        raise ValueError('Full behavior likelihood gate or exact restoration failed; no retry')
    # The scalar policy validates all native categorical samples, full legal
    # probability vectors, their individual .002 errors and train/eval coverage.
    journal.intent(prefix + '/optimizer-intent.json', 'orderbook_temporary_profile' if method == 'profile'
                   else 'orderbook_optimizer_update',
                   {'current': current, 'cohort': data['cohort'], 'gate_sha256': digest(gate)})
    if method == 'profile':
        report = policy.profile_cohort(episodes, behavior['binding'], gate,
                                      checkpoint_folder=journal.path(prefix + '/profile-checkpoint'))
        report = {**report, 'gate': gate, 'gate_elapsed_seconds': gate_elapsed,
                  'decisions': len(rows), 'input_tokens': [len(row['input_ids']) for row in rows],
                  'minimum_input_tokens': min(len(row['input_ids']) for row in rows)}
        journal.write(prefix + '/profile.json', report)
        if (report.get('passed') is not True or report.get('state_restored') is not True
                or report.get('state_before') != report.get('state_after')
                or report.get('temporary_optimizer_steps') != 1
                or report.get('retained_optimizer_steps') != 0
                or policy.binding != current['binding']
                or policy._optimizer_identity()['step'] != current['optimizer_step']):
            raise ValueError('Profile failed or did not restore the exact base state; no retry')
        return report
    report = policy.train_cohort(episodes, behavior['binding'], gate)
    journal.write(prefix + '/optimizer-result.json', report)
    if (report.get('passed') is not True or report.get('optimizer_steps') != 1
            or report.get('adam_step_before') != current['optimizer_step']
            or report.get('adam_step_after') != current['optimizer_step'] + 1
            or policy._optimizer_identity()['step'] != current['optimizer_step'] + 1
            or report.get('source') != current['binding']
            or report.get('behavior') != behavior['binding'] or report.get('policy_lag') != 0
            or not isinstance(report.get('parameter_delta_l2'), (int, float))
            or not math.isfinite(report['parameter_delta_l2']) or report['parameter_delta_l2'] <= 0):
        policy.poisoned = True
        raise ValueError('Optimizer did not complete exactly one genuine retained step')
    folder = journal.path(f"checkpoints/cycle{data['index']}")
    state = policy.save_checkpoint(folder, version=data['index'])
    result = {'report': report, 'checkpoint': checkpoint_reference(folder, state),
              'committed_at': now()}
    journal.write(prefix + '/update.json', result)
    return result


def execute_command(policy, command, journal):
    """Commit raw results before IPC; caller must never resend an ambiguous ID."""
    identifier = command['id']
    if not re.fullmatch(r'[a-z][a-z0-9_]*-[0-9]{6}', identifier):
        raise ValueError('Unsafe RPC identity')
    journal.intent(f'processes/{identifier}-execution-intent.json', 'orderbook_worker_rpc',
                   {'request_id': identifier, 'method': command['method'],
                    'data': deepcopy(command['data'])})
    try:
        result = _dispatch(policy, command, journal)
        response = {'id': identifier, 'passed': True, 'result': result}
    except BaseException as error:
        journal.write(f'processes/{identifier}-execution-result.json',
                      {'id': identifier, 'passed': False, 'error_type': type(error).__name__,
                       'reason': str(error), 'at': now()})
        raise
    journal.write(f'processes/{identifier}-execution-result.json', response)
    return response


def stage_journal(command, outer):
    deadline = command['data'].get('stage_deadline_unix')
    if (type(deadline) not in (int, float) or not math.isfinite(deadline)
            or deadline > outer.deadline):
        raise ValueError('Worker stage deadline cannot extend the original outer deadline')
    result = Journal(outer.folder, outer.run_sha256, deadline)
    result.admit()
    return result


def worker(connection, role, model_dir, config, folder, run_sha256, deadline, worker_id):
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    journal = Journal(folder, run_sha256, deadline)
    try:
        from selfplay.arena_mixed_scalar.cuda_policy import CudaActionPolicy
        if config['environment_weights'] != {'market': 1.0}:
            raise ValueError('Only a fresh market-only policy is supported')
        policy = CudaActionPolicy(model_dir, config, role=role)
        connection.send({'ready': True, 'runtime': policy.runtime,
                         'base_identity': policy.base_identity, 'worker_id': worker_id,
                         'policy_role': role})
        counter = 0
        while True:
            if not connection.poll(max(0., deadline - time.time())):
                raise TimeoutError('Immutable orderbook worker deadline reached')
            command = connection.recv()
            if command['method'] == 'stop':
                return
            journal.admit()
            if command['id'] != f'{worker_id}-{counter:06d}':
                raise ValueError('Duplicate or out-of-order RPC identity')
            counter += 1
            connection.send(execute_command(policy, command, stage_journal(command, journal)))
    except BaseException as error:
        failure = {'passed': False, 'error_type': type(error).__name__, 'reason': str(error),
                   'traceback': traceback.format_exc(), 'role': role, 'worker_id': worker_id,
                   'at': now()}
        if 'policy' in locals() and hasattr(policy, 'last_failure'):
            failure['neural_failure'] = policy.last_failure
        try:
            journal.write(f'processes/{worker_id}-failure.json', failure)
            connection.send(failure)
        finally:
            connection.close()
        raise


class ProcessClient(ScalarClient):
    """One unresolved request per worker, with distinct actor/opponent IDs."""
    def __init__(self, role, model_dir, config, journal, *, worker_id=None, target=worker):
        worker_id = worker_id or role
        if role not in ('actor', 'learner') or not re.fullmatch(r'[a-z][a-z0-9_]*', worker_id):
            raise ValueError('Invalid orderbook process role or identity')
        self.role, self.policy_role = worker_id, role
        self.journal, self.counter, self.pending = journal, 0, None
        self.original_deadline = journal.deadline
        context = multiprocessing.get_context('spawn')
        parent, child = context.Pipe(duplex=True)
        self.connection = parent
        self.process = context.Process(target=target,
            args=(child, role, str(model_dir), config, str(journal.folder),
                  journal.run_sha256, journal.deadline, worker_id), name=f'orderbook-{worker_id}')
        journal.intent(f'processes/{worker_id}-start-intent.json', 'orderbook_process_launch',
                       {'role': role, 'worker_id': worker_id, 'config_sha256': digest(config)})
        self.process.start()
        child.close()

    def request(self, method, data):
        deadline = self.journal.deadline
        if (type(deadline) not in (int, float) or not math.isfinite(deadline)
                or deadline > self.original_deadline):
            raise ValueError('Stage cannot extend the original process deadline')
        return super().request(method, {**deepcopy(data), 'stage_deadline_unix': deadline})

    def choose(self, requests, binding):
        raise ValueError('Use BoundActor with an exact checkpoint reference')

    def submit(self, *args, **kwargs):
        raise ValueError('Use the separately sealed orderbook collector')


class BoundActor:
    def __init__(self, client, checkpoint):
        if client.policy_role != 'actor':
            raise ValueError('BoundActor requires the separate actor process')
        self.client, self.checkpoint = client, deepcopy(_reference(checkpoint))

    def choose(self, requests, binding):
        if binding != self.checkpoint['binding']:
            raise ValueError('Collector requested a different immutable actor binding')
        return self.client.call('choose', {'requests': requests, 'binding': binding,
                                           'checkpoint': self.checkpoint})
