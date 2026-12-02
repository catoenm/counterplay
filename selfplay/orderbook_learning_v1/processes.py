"""Once-only CPU-testable RPC protocol for the fresh learning experiment.

Imports load no neural runtime. Actor scores and categorical draws are saved
untouched before validation. The learner consumes the exact committed actor
score receipt, records a full-vector gate, then records its optimizer intent.
Every ambiguous command remains spent, including failures before publication.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import time
import traceback

from ..arena_mixed_scalar.cuda_policy import FILES, validate_binding
from ..arena_mixed_scalar.processes import ProcessClient as ScalarClient, checkpoint_reference
from ..arena_mixed_scalar.runner import Journal, now
from .diagnostics import digest
from .policy import STUDY, supervised_targets, validate_vector


RPC_PATTERN = r'[a-z][a-z0-9_]*-[0-9]{6}'


def _reference(checkpoint):
    if not isinstance(checkpoint, dict) or set(checkpoint) != {'folder', 'files', 'binding', 'optimizer_step'}:
        raise ValueError('Complete immutable checkpoint reference required')
    validate_binding(checkpoint['binding'])
    if (type(checkpoint['optimizer_step']) is not int or checkpoint['optimizer_step'] < 0
            or checkpoint['optimizer_step'] != checkpoint['binding']['version']
            or not isinstance(checkpoint['files'], dict) or set(checkpoint['files']) != set(FILES)
            or any(not isinstance(v, str) or not re.fullmatch(r'[0-9a-f]{64}', v)
                   for v in checkpoint['files'].values())
            or checkpoint['files']['adapter.safetensors'] != checkpoint['binding']['adapter_sha256']
            or not isinstance(checkpoint['folder'], str) or not Path(checkpoint['folder']).is_absolute()):
        raise ValueError('Invalid checkpoint version, optimizer step, or file inventory')
    return checkpoint


def _run_checkpoint(checkpoint, journal):
    _reference(checkpoint)
    if not Path(checkpoint['folder']).resolve().is_relative_to(journal.path('checkpoints').resolve()):
        raise ValueError('Checkpoint must belong to this fresh run')
    return checkpoint


def _ensure_actor_checkpoint(policy, checkpoint, journal):
    _run_checkpoint(checkpoint, journal)
    if policy.role != 'actor':
        raise ValueError('Scoring and draws require a separate immutable actor')
    if getattr(policy, '_learning_loaded_reference', None) != checkpoint:
        state = policy.load_checkpoint(checkpoint['folder'], checkpoint['files'])
        if checkpoint_reference(checkpoint['folder'], state) != checkpoint:
            raise ValueError('Loaded checkpoint differs from its exact reference')
        policy._learning_loaded_reference = deepcopy(checkpoint)
    policy._assert_bound(checkpoint['binding'])


def _current_learner(policy, checkpoint, journal):
    _run_checkpoint(checkpoint, journal)
    if (policy.role != 'learner' or policy.binding != checkpoint['binding']
            or checkpoint['optimizer_step'] != policy._optimizer_identity()['step']):
        raise ValueError('Operation requires the exact current learner checkpoint and Adam step')
    policy._assert_bound(checkpoint['binding'])


def _identifier(command):
    identifier = command.get('id')
    if not isinstance(identifier, str) or not re.fullmatch(RPC_PATTERN, identifier):
        raise ValueError('Unsafe or missing once-only RPC identity')
    return identifier


def _validate_scores(policy, report, requests, binding):
    if (not isinstance(report, dict) or report.get('kind') != 'orderbook_learning_scores_v1'
            or report.get('binding') != binding or report.get('optimizer_steps') != 0
            or report.get('sampled_actions') != 0 or report.get('state_unchanged') is not True
            or report.get('state_before') != report.get('state_after')
            or not isinstance(report.get('rows'), list) or len(report['rows']) != len(requests)
            or not requests):
        raise ValueError('Malformed exact-checkpoint score report')
    for requested, row in zip(requests, report['rows'], strict=True):
        if not isinstance(row, dict) or set(row) != {'request', 'log_probs'}:
            raise ValueError('Malformed score row')
        prepared = row['request']
        if (any(prepared.get(k) != v for k, v in requested.items())
                or policy._request(prepared) != prepared):
            raise ValueError('Score request or prepared provenance differs')
        validate_vector(row['log_probs'], len(requested['actions']))


def _actor_scores(policy, data, command, journal):
    checkpoint = data['checkpoint']
    _ensure_actor_checkpoint(policy, checkpoint, journal)
    if 'binding' in data and data['binding'] != checkpoint['binding']:
        raise ValueError('Score binding differs from its checkpoint')
    report = policy.score_requests(data['requests'], checkpoint['binding'])
    identifier = _identifier(command)
    path = f'processes/{identifier}-raw-scores.json'
    file_sha = journal.write(path, {
        'kind': 'orderbook_learning_raw_scores_before_validation',
        'request_id': identifier, 'policy_role': policy.role,
        'checkpoint': deepcopy(checkpoint), 'result': report,
    })
    _validate_scores(policy, report, data['requests'], checkpoint['binding'])
    return {**report, 'worker_score_reference': {
        'path': str(journal.path(path).resolve()), 'file_sha256': file_sha,
    }}


def _independent_scores(reference, checkpoint, journal):
    if not isinstance(reference, dict) or 'worker_score_reference' not in reference:
        raise ValueError('A committed independent actor score reference is required')
    descriptor = reference['worker_score_reference']
    if (not isinstance(descriptor, dict) or set(descriptor) != {'path', 'file_sha256'}
            or not isinstance(descriptor['path'], str) or not Path(descriptor['path']).is_absolute()
            or not isinstance(descriptor['file_sha256'], str)
            or not re.fullmatch(r'[0-9a-f]{64}', descriptor['file_sha256'])):
        raise ValueError('Malformed actor score file reference')
    path = Path(descriptor['path']).resolve()
    if not path.is_relative_to(journal.path('processes').resolve()):
        raise ValueError('Actor score receipt must belong to this fresh run')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != descriptor['file_sha256']:
        raise ValueError('Independent actor score receipt bytes changed')
    receipt = json.loads(raw)
    supplied = {k: v for k, v in reference.items() if k != 'worker_score_reference'}
    if (receipt.get('kind') != 'orderbook_learning_raw_scores_before_validation'
            or receipt.get('policy_role') != 'actor' or receipt.get('checkpoint') != checkpoint
            or not isinstance(receipt.get('request_id'), str)
            or not re.fullmatch(RPC_PATTERN, receipt['request_id'])
            or path.name != receipt['request_id'] + '-raw-scores.json'
            or receipt.get('result') != supplied):
        raise ValueError('Independent actor score provenance or exact checkpoint differs')
    return reference


def _dispatch(policy, command, journal):
    method, data = command['method'], command['data']
    if policy.config.get('study') != STUDY or policy.config.get('environment_weights') != {'market': 1.0}:
        raise ValueError('Fresh market-only orderbook learning study required')
    journal.admit()
    if method == 'publish_base':
        if (policy.role != 'learner' or policy.binding is not None
                or getattr(policy, '_learning_publish_base_attempted', False)):
            raise ValueError('Only one fresh learner base publication is allowed')
        policy._learning_publish_base_attempted = True
        folder = journal.path('checkpoints/base')
        return _reference(checkpoint_reference(folder, policy.save_checkpoint(folder)))
    if method == 'load':
        _ensure_actor_checkpoint(policy, data['checkpoint'], journal)
        return deepcopy(data['checkpoint'])
    if method == 'smoke':
        checkpoint = data['checkpoint']
        if policy.role == 'actor':
            _ensure_actor_checkpoint(policy, checkpoint, journal)
        else:
            _current_learner(policy, checkpoint, journal)
        return policy.numerical_smoke(data['requests'])
    if method == 'score':
        return _actor_scores(policy, data, command, journal)
    if method == 'choose':
        checkpoint = data['checkpoint']
        if data['binding'] != checkpoint['binding']:
            raise ValueError('Decision binding differs from its checkpoint')
        _ensure_actor_checkpoint(policy, checkpoint, journal)
        rows = policy.choose(data['requests'], checkpoint['binding'])
        journal.write(f'processes/{_identifier(command)}-raw-draws.json', {
            'kind': 'orderbook_learning_native_draws_before_validation',
            'binding': checkpoint['binding'], 'rows': rows,
        })
        if not isinstance(rows, list) or len(rows) != len(data['requests']):
            raise ValueError('Native draw response count differs')
        for request, row in zip(data['requests'], rows, strict=True):
            if any(row.get(k) != v for k, v in request.items()):
                raise ValueError('Native draw changed the requested decision')
            policy._validate_row(row, checkpoint['binding'])
        return rows
    if method not in ('supervised_profile', 'supervised_step'):
        raise ValueError('Unknown fresh orderbook learning operation')
    current = data['current']
    _current_learner(policy, current, journal)
    if policy.config.get('learning_arm') != 'supervised_control':
        raise ValueError('Supervised operations require the separate supervised-control arm')
    examples = data['examples']
    split = 'calibration' if method == 'supervised_profile' else 'sft_train'
    supervised_targets(examples, split)
    reference = _independent_scores(data['reference_scores'], current, journal)
    _validate_scores(policy, reference, [e['request'] for e in examples], current['binding'])
    if method == 'supervised_profile':
        if (current['binding']['version'] != 0 or len(examples) != 32
                or getattr(policy, '_learning_profile_attempted', False)):
            raise ValueError('Only one fresh-base profile of exactly 32 calibration examples is allowed')
        policy._learning_profile_attempted = True
    else:
        index = data['index']
        attempted = getattr(policy, '_learning_update_attempts', set())
        if type(index) is not int or index != current['binding']['version'] + 1 or index in attempted:
            raise ValueError('Update index must be the next unattempted policy version')
        policy._learning_update_attempts = attempted | {index}
    prefix = data['prefix']
    journal.intent(prefix + '/gate-intent.json', 'orderbook_learning_score_gate', {
        'current': current, 'examples_sha256': digest(examples),
        'reference_scores_sha256': digest(reference),
        'actor_score_receipt': reference['worker_score_reference'],
    })
    gate_started = time.monotonic()
    gate = policy.score_likelihood_gate(reference)
    gate_elapsed = time.monotonic() - gate_started
    journal.write(prefix + '/gate.json', gate)
    if (gate.get('passed') is not True or gate.get('tolerance') != .002
            or gate.get('binding') != current['binding'] or gate.get('optimizer_steps') != 0
            or gate.get('reference_sha256') != digest(reference)
            or gate.get('state_unchanged') is not True
            or gate.get('state_before') != gate.get('state_after')):
        raise ValueError('Full score likelihood gate or exact state preservation failed; no retry')
    journal.intent(prefix + '/optimizer-intent.json', 'orderbook_learning_temporary_profile'
                   if method == 'supervised_profile' else 'orderbook_learning_supervised_update', {
                       'current': current, 'examples_sha256': digest(examples),
                       'gate_sha256': digest(gate), 'actor_score_receipt': reference['worker_score_reference'],
                   })
    if method == 'supervised_profile':
        report = policy.supervised_profile(examples, current['binding'], gate,
                                          checkpoint_folder=journal.path(prefix + '/profile-checkpoint'))
        journal.write(prefix + '/optimizer-result.json', report)
        lengths = [len(row['request']['input_ids']) for row in reference['rows']]
        result = {**report, 'gate': gate, 'gate_elapsed_seconds': gate_elapsed,
                  'decisions': len(examples), 'input_tokens': lengths,
                  'minimum_input_tokens': min(lengths)}
        journal.write(prefix + '/profile.json', result)
        if (report.get('passed') is not True or report.get('state_restored') is not True
                or report.get('state_before') != report.get('state_after')
                or report.get('temporary_optimizer_steps') != 1
                or report.get('retained_optimizer_steps') != 0
                or policy.binding != current['binding']
                or policy._optimizer_identity()['step'] != current['optimizer_step']):
            policy.poisoned = True
            raise ValueError('Profile failed or did not restore exact base state; no retry')
        return result
    report = policy.supervised_step(examples, current['binding'], gate)
    journal.write(prefix + '/optimizer-result.json', report)
    if (report.get('passed') is not True or report.get('optimizer_steps') != 1
            or report.get('adam_step_before') != current['optimizer_step']
            or report.get('adam_step_after') != current['optimizer_step'] + 1
            or policy._optimizer_identity()['step'] != current['optimizer_step'] + 1
            or report.get('source') != current['binding'] or report.get('pending_version') != data['index']
            or report.get('examples_sha256') != digest(examples) or report.get('gate_sha256') != digest(gate)
            or report.get('training_use') is not True
            or type(report.get('parameter_delta_l2')) not in (int, float)
            or not math.isfinite(report['parameter_delta_l2']) or report['parameter_delta_l2'] <= 0):
        policy.poisoned = True
        raise ValueError('Optimizer did not complete exactly one genuine supervised step')
    journal.admit()
    folder = journal.path(f"checkpoints/cycle{data['index']}")
    checkpoint = _reference(checkpoint_reference(folder, policy.save_checkpoint(folder, version=data['index'])))
    if checkpoint['optimizer_step'] != current['optimizer_step'] + 1:
        policy.poisoned = True
        raise ValueError('Published checkpoint has the wrong optimizer step')
    result = {'report': report, 'checkpoint': checkpoint, 'committed_at': now()}
    journal.write(prefix + '/update.json', result)
    return result


def execute_command(policy, command, journal):
    identifier = _identifier(command)
    journal.intent(f'processes/{identifier}-execution-intent.json', 'orderbook_learning_worker_rpc', {
        'request_id': identifier, 'method': command['method'], 'data': deepcopy(command['data']),
    })
    try:
        response = {'id': identifier, 'passed': True, 'result': _dispatch(policy, command, journal)}
    except BaseException as error:
        failure = {'id': identifier, 'passed': False, 'error_type': type(error).__name__,
                   'reason': str(error), 'at': now()}
        if hasattr(policy, 'last_failure'):
            failure['neural_failure'] = deepcopy(policy.last_failure)
        journal.write(f'processes/{identifier}-execution-result.json', failure)
        raise
    journal.write(f'processes/{identifier}-execution-result.json', response)
    return response


def stage_journal(command, outer):
    deadline = command['data'].get('stage_deadline_unix')
    if type(deadline) not in (int, float) or not math.isfinite(deadline) or deadline > outer.deadline:
        raise ValueError('Worker stage deadline cannot extend the original outer deadline')
    result = Journal(outer.folder, outer.run_sha256, deadline)
    result.admit()
    return result


def worker(connection, role, model_dir, config, folder, run_sha256, deadline, worker_id):
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    journal = Journal(folder, run_sha256, deadline)
    try:
        from .policy import OrderbookLearningPolicy
        policy = OrderbookLearningPolicy(model_dir, config, role=role)
        connection.send({'ready': True, 'runtime': policy.runtime, 'base_identity': policy.base_identity,
                         'worker_id': worker_id, 'policy_role': role})
        counter = 0
        while True:
            if not connection.poll(max(0., deadline - time.time())):
                raise TimeoutError('Immutable orderbook learning worker deadline reached')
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
                   'traceback': traceback.format_exc(), 'role': role, 'worker_id': worker_id, 'at': now()}
        if 'policy' in locals() and hasattr(policy, 'last_failure'):
            failure['neural_failure'] = policy.last_failure
        try:
            journal.write(f'processes/{worker_id}-failure.json', failure)
            connection.send(failure)
        finally:
            connection.close()
        raise


class ProcessClient(ScalarClient):
    def __init__(self, role, model_dir, config, journal, *, worker_id=None, target=worker):
        worker_id = worker_id or role
        if role not in ('actor', 'learner') or not re.fullmatch(r'[a-z][a-z0-9_]*', worker_id):
            raise ValueError('Invalid orderbook learning process role or identity')
        self.role, self.policy_role = worker_id, role
        self.journal, self.counter, self.pending = journal, 0, None
        self.original_deadline = journal.deadline
        context = multiprocessing.get_context('spawn')
        parent, child = context.Pipe(duplex=True)
        self.connection = parent
        self.process = context.Process(target=target, args=(
            child, role, str(model_dir), config, str(journal.folder), journal.run_sha256,
            journal.deadline, worker_id), name=f'orderbook-learning-{worker_id}')
        journal.intent(f'processes/{worker_id}-start-intent.json', 'orderbook_learning_process_launch', {
            'role': role, 'worker_id': worker_id, 'config_sha256': digest(config),
        })
        self.process.start()
        child.close()

    def request(self, method, data):
        deadline = self.journal.deadline
        if type(deadline) not in (int, float) or not math.isfinite(deadline) or deadline > self.original_deadline:
            raise ValueError('Stage cannot extend the original process deadline')
        return super().request(method, {**deepcopy(data), 'stage_deadline_unix': deadline})

    def choose(self, requests, binding):
        raise ValueError('Use BoundActor with an exact checkpoint reference')

    def submit(self, *args, **kwargs):
        raise ValueError('Only the fresh learning protocol may submit worker commands')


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

    def score(self, requests):
        return self.client.call('score', {'requests': requests, 'checkpoint': self.checkpoint})
