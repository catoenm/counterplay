"""Fresh Phase A diagnostics and supervised control; no implicit launch or resume."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import fcntl
import importlib.metadata
import json
from pathlib import Path
import shutil
import time
import math
from selfplay.arena_mixed_scalar.experiment import atomic_status, commit_status, index_model, VERSIONS, sources as scalar_sources
from selfplay.arena_mixed_scalar.cuda_policy import MODEL as MODEL_REPO, REVISION as MODEL_REVISION, compare_actor_reports
from .policy import default_config
from selfplay.arena_mixed_scalar.runner import Journal, exclusive_json, file_sha, now
from selfplay.orderbook_rollouts import canonical, digest
from .protocol import schedule, validate_schedule, prepare_inputs, STUDY, STEPS, MODEL_SEED, LEARNING_RATE
from .experiment import collect_economic_games
ROOT = Path(__file__).resolve().parents[2]
TERMINAL = {'complete', 'admission_timing_failed', 'failed'}

def load(path):
    return json.loads(Path(path).read_text())

def public_deployment(plan):
    # Validate locally without exposing guard tokens or SSH private paths.
    from scripts.runpod_orderbook_learning_v1 import validate, STORAGE_RATE
    if 'guard_secret_path' in plan:
        validate(plan)
    keys = ('phase', 'intent', 'project', 'created_at', 'deadline_unix', 'maximum_hours',
        'reservation_usd', 'estimate_usd', 'gpu_id', 'maximum_gpu_rate_usd_hour',
        'maximum_cpu_rate_usd_hour', 'gpu_disk_gb', 'guard_disk_gb', 'gpu_image',
        'guard_source_sha256', 'primitives_sha256', 'controller_sha256', 'stage_caps_usd',
        'protected_export_seconds', 'gpu_hourly_rate', 'guard_hourly_rate',
        'storage_hourly_rate', 'other_reserved_cost_usd')
    public = {key: plan[key] for key in keys}
    approval = plan.get('human_authorization', {})
    public['human_authorization'] = {k: approval[k] for k in ('sha256', 'authorization_id', 'scope')}
    if (public['human_authorization']['scope'] != 'phase_a_diagnostics_and_sft_only'
            or len(approval['sha256']) != 64 or len(approval['authorization_id']) != 32
            or any(c not in '0123456789abcdef' for c in approval['sha256'] + approval['authorization_id'])):
        raise ValueError('Fresh explicit Phase A authorization provenance required')
    fixed = {'phase':'orderbook_learning_v1', 'project':'cardinal-gpu', 'maximum_hours':7,
        'gpu_id':'NVIDIA H200',
        'reservation_usd':45, 'stage_caps_usd':{'admission':6.,'comparison':34.,'protected':5.},
        'protected_export_seconds':1800, 'maximum_cpu_rate_usd_hour':.14,
        'guard_hourly_rate':.14, 'storage_hourly_rate':STORAGE_RATE,
        'other_reserved_cost_usd':0, 'gpu_disk_gb':160, 'guard_disk_gb':10,
        'gpu_image':'runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404'}
    if any(public.get(k)!=v for k,v in fixed.items()):
        raise ValueError('Public lease envelope differs')
    created = datetime.fromisoformat(public['created_at'])
    rate, deadline, estimate = public['gpu_hourly_rate'], public['deadline_unix'], public['estimate_usd']
    if (created.tzinfo is None or type(rate) not in (int,float) or not math.isfinite(rate)
            or not 0 < rate <= 5.29 or rate != public['maximum_gpu_rate_usd_hour']
            or type(estimate) not in (int,float) or not math.isfinite(estimate) or estimate + 5 > 45
            or type(deadline) not in (int,float) or not math.isfinite(deadline)
            or int(deadline)!=deadline or not 25200-1 < deadline-created.timestamp() <= 25200
            or abs(estimate-7*(rate+.14+STORAGE_RATE))>1e-9
            or not isinstance(public['intent'],str) or len(public['intent'])!=32
            or any(c not in '0123456789abcdef' for c in public['intent'])):
        raise ValueError('Public rates, deadline or intent differ')
    for key,name in (('guard_source_sha256','scripts/cloud/cardinal_guard.py'),
            ('primitives_sha256','scripts/runpod_cardinal.py'),
            ('controller_sha256','scripts/runpod_orderbook_learning_v1.py')):
        if public[key] != file_sha(ROOT/name):
            raise ValueError('Public lifecycle source identity differs')
    return public


def sources():
    names = set(scalar_sources())
    names.update(str(p.relative_to(ROOT)) for p in (ROOT/'selfplay/orderbook_learning_v1').glob('*.py'))
    names.update(('selfplay/orderbook_pilot_v2/admission.py', 'selfplay/orderbook_pilot_v2/experiment.py', 'selfplay/orderbook_pilot_v2/schedule.py', 'selfplay/arena/orderbook_v2.py', 'selfplay/orderbook_rollouts.py',
        'selfplay/orderbook_screen.py', 'scripts/runpod_orderbook_learning_v1.py',
        'scripts/orderbook_learning_v1_dispatch.py', 'scripts/orderbook_learning_v1_supervisor.py',
        'scripts/cloud/bootstrap_orderbook_learning_v1.py', 'scripts/cloud/run_orderbook_learning_v1_job.py'))
    names.update(str(p.relative_to(ROOT)) for p in (ROOT/'tests').glob('test_orderbook_learning_*.py'))
    names.add('docs/orderbook-learning-v1.md')
    names.update(('tests/test_orderbook_v2.py', 'tests/test_orderbook_rollouts.py',
                  'tests/test_orderbook_screen.py', 'tests/test_arena_mixed_cuda_policy.py',
                  'tests/test_runpod_cardinal.py'))
    return {name: file_sha(ROOT/name) for name in sorted(names)}


def prepare(run, deployment, preflight, model_inputs):
    from selfplay.orderbook_pilot_v2.admission import build_context_bound
    run, preflight, model_inputs = map(Path, (run, preflight, model_inputs))
    if run.exists():
        raise FileExistsError('A new run directory is required')
    plan = public_deployment(load(deployment))
    reviewed, hashes = load(preflight/'implementation-review.json'), sources()
    if reviewed.get('passed') is not True or reviewed.get('sources') != hashes:
        raise ValueError('Independent implementation review must bind all sources')
    context = load(preflight/'context-bound.json')
    proof = build_context_bound(model_inputs/'tokenizer')
    if context != proof:
        raise ValueError('Frozen context proof differs')
    context_review = load(preflight/'context-review.json')
    if context_review.get('passed') is not True or context_review.get('context_sha256') != file_sha(preflight/'context-bound.json'):
        raise ValueError('Independent context review required')
    schedule = load(preflight/'schedule.json')
    validate_schedule(schedule)
    if canonical(load(preflight/'prepared-inputs.json')) != canonical(prepare_inputs(schedule)):
        raise ValueError('Prepared examples differ from their fixed causal schedule')
    sha = load(model_inputs/'model-file-sha256.json')
    config = default_config(seed=MODEL_SEED, learning_rate=LEARNING_RATE, learning_arm='supervised_control',
        max_context_tokens=proof['maximum_input_tokens'],
        model_index_sha256=sha['model.safetensors.index.json'],
        tokenizer_files_sha256=digest({k:sha[k] for k in ('tokenizer.json','tokenizer_config.json')}))
    manifest = {'kind':'orderbook_learning_v1_phase_a', 'phase':'orderbook_learning_v1',
        'created_at':now(), 'deployment':plan, 'config':{'policy':config,
            'deadline_unix':plan['deadline_unix'], 'retained_updates':STEPS,
            'shared_policy_across_seats':True, 'maximum_policy_lag':0},
        'sources':hashes, 'inputs':{}}
    run.mkdir(parents=True)
    for name, expected in hashes.items():
        dest = run/'source'/name; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, dest)
        if file_sha(dest) != expected: raise ValueError('Source changed during freezing')
    (run/'inputs/tokenizer').mkdir(parents=True)
    for source in sorted(preflight.glob('*.json')):
        shutil.copyfile(source, run/'inputs'/source.name)
    for name in ('model-info.json','model-file-sha256.json'):
        shutil.copyfile(model_inputs/name, run/'inputs'/name)
    for name in ('config.json','tokenizer.json','tokenizer_config.json'):
        source = model_inputs/'tokenizer'/name
        if file_sha(source) != sha[name]: raise ValueError('Pinned input changed')
        shutil.copyfile(source, run/'inputs/tokenizer'/name)
    exclusive_json(run/'deployment.json', plan)
    manifest['inputs'] = {str(p.relative_to(run)):file_sha(p) for p in sorted((run/'inputs').rglob('*')) if p.is_file()}
    exclusive_json(run/'manifest.json', manifest)
    atomic_status(run, {'manifest_sha256':file_sha(run/'manifest.json'), 'state':'prepared',
        'stage':'prepared', 'artifacts':{}, 'at':now()})
    verify_run(run, require_active=True)
    return manifest


def verify_run(run, require_active=False):
    run = Path(run).resolve(); manifest, status = load(run/'manifest.json'), load(run/'status.json')
    if manifest['kind'] != 'orderbook_learning_v1_phase_a' or status['manifest_sha256'] != file_sha(run/'manifest.json'):
        raise ValueError('Orderbook manifest identity differs')
    if public_deployment(load(run/'deployment.json')) != manifest['deployment']:
        raise ValueError('Deployment identity differs')
    if manifest['config']['deadline_unix'] != manifest['deployment']['deadline_unix']:
        raise ValueError('Immutable deadline differs')
    if manifest['config']['policy']['max_context_tokens'] != load(run/'inputs/context-bound.json')['maximum_input_tokens']:
        raise ValueError('Runtime context limit differs from the frozen proof')
    for name, expected in manifest['sources'].items():
        path = (ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or file_sha(path) != expected or file_sha(run/'source'/name) != expected:
            raise ValueError('Frozen source changed: '+name)
    for mapping in (manifest['inputs'], status['artifacts']):
        for name, expected in mapping.items():
            path = (run/name).resolve()
            if not path.is_relative_to(run) or file_sha(path) != expected:
                raise ValueError('Committed artifact changed: '+name)
    if require_active and time.time() >= manifest['deployment']['deadline_unix']-1800:
        raise TimeoutError('Scientific cutoff exhausted')
    return manifest, status


def optimizer_progress(run):
    """Keep completed Adam calls distinct from published or unknown outcomes."""
    run = Path(run)
    known, published, unresolved = 0, 0, []
    for index in range(1, STEPS+1):
        prefix = run/f'training/{index}/update'
        intent, result = prefix/'optimizer-intent.json', prefix/'optimizer-result.json'
        if not intent.exists():
            continue
        report = load(result) if result.exists() else {}
        steps = report.get('optimizer_steps')
        if type(steps) is int and steps in (0, 1): known += steps
        else: unresolved.append(str(intent.relative_to(run)))
        if (prefix/'update.json').exists(): published += 1
    return {'retained_updates': None if unresolved else known,
            'known_completed_optimizer_steps': known, 'published_checkpoint_updates': published,
            'optimizer_outcome_unknown': bool(unresolved), 'unresolved_optimizer_intents': unresolved}


def validate_prepared(run):
    frozen = load(Path(run)/'inputs/schedule.json')
    validate_schedule(frozen)
    prepared = load(Path(run)/'inputs/prepared-inputs.json')
    if canonical(prepared) != canonical(prepare_inputs(frozen)):
        raise ValueError('Frozen examples, split identities, or presentation order differ')
    return prepared


def run_experiment(run, model_dir):
    from .processes import ProcessClient, BoundActor
    from .admission import timing_gate
    from .analysis import score_panel, economic_summary, analyze_endpoints
    from scripts.cloud.bootstrap_orderbook_learning_v1 import stage_deadline
    run = Path(run).resolve(); manifest, status = verify_run(run, require_active=True)
    if status['state'] != 'prepared': raise ValueError('No restart or resume is allowed')
    if {k:importlib.metadata.version(k).split('+')[0] for k in VERSIONS} != VERSIONS:
        raise ValueError('Exact reviewed CUDA runtime required')
    if index_model(model_dir, run/'inputs/model-info.json')['files'] != load(run/'inputs/model-file-sha256.json'):
        raise ValueError('Pinned model bytes differ')
    prepared = validate_prepared(run)
    plan, config = manifest['deployment'], manifest['config']['policy']
    expected = default_config(seed=MODEL_SEED, learning_rate=LEARNING_RATE,
        learning_arm='supervised_control', max_context_tokens=config['max_context_tokens'],
        model_index_sha256=config['model_index_sha256'], tokenizer_files_sha256=config['tokenizer_files_sha256'])
    if config != expected: raise ValueError('Frozen policy differs from Phase A settings')
    outer = Journal(run, file_sha(run/'manifest.json'), plan['deadline_unix']-1800)
    admission = Journal(run, outer.run_sha256, stage_deadline(plan))
    clients = []; terminal = 'failed'; stage = 'initialization'
    with (run/'worker.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        admission.intent('execution-intent.json', STUDY+'_execution', {'deadline_unix':plan['deadline_unix']})
        try:
            commit_status(run, manifest, 'running', 'admission_model_loading')
            for role in ('learner', 'actor'):
                clients.append(ProcessClient(role, model_dir, config, outer, worker_id=role))
            learner, actor = clients
            for client in clients: client.journal = admission
            ready = [client.ready() for client in clients]
            if any(r['base_identity'] != ready[0]['base_identity'] for r in ready):
                raise ValueError('Actor/learner base identities differ')
            base = learner.call('publish_base', {})
            started = time.monotonic(); actor.call('load', {'checkpoint':base})
            load_seconds = time.monotonic()-started
            calibration = prepared['calibration']
            requests = [e['request'] for e in calibration]
            smokes = []
            for client in (actor, learner):
                smoke = client.call('smoke', {'requests':requests[:2], 'checkpoint':base})
                admission.write(f'admission/{client.role}-smoke.json', smoke)
                if smoke.get('passed') is not True or smoke.get('state_restored') is not True:
                    raise ValueError('Numerical full-vector/derivative smoke failed')
                smokes.append(smoke)
            cross = compare_actor_reports(*smokes)
            admission.write('admission/cross-process.json', cross)
            if not cross['passed']: raise ValueError('Cross-process full-vector gate failed')
            bound = BoundActor(actor, base)
            scores, draws = [], []
            # Timings are scalar RPCs over the fixed calibration bank. Scoring
            # consumes no random draws. Each sampling request is made once.
            for index, request in enumerate(requests):
                started = time.monotonic(); scored = bound.score([request])
                measurement = {'elapsed_seconds':time.monotonic()-started,
                    'input_tokens':len(scored['rows'][0]['request']['input_ids']),
                    'score_sha256':digest(scored)}
                admission.write(f'admission/score-timing/{index:04d}.json', measurement)
                scores.append(measurement)
                started = time.monotonic(); sampled = bound.choose([request], base['binding'])
                measurement = {'elapsed_seconds':time.monotonic()-started,
                    'input_tokens':len(sampled[0]['input_ids']), 'draw_sha256':digest(sampled)}
                admission.write(f'admission/sample-timing/{index:04d}.json', measurement)
                draws.append(measurement)
            reference = bound.score(requests)
            started = time.monotonic()
            profile = learner.call('supervised_profile', {'current':base, 'examples':calibration,
                'reference_scores':reference, 'prefix':'admission/profile'})
            profile_seconds = time.monotonic()-started
            checked = time.time()
            hourly = sum(plan[k] for k in ('gpu_hourly_rate','guard_hourly_rate','storage_hourly_rate'))
            budget = {k:plan[k] for k in ('gpu_hourly_rate','guard_hourly_rate','storage_hourly_rate')}
            budget.update(elapsed_seconds=checked-datetime.fromisoformat(plan['created_at']).timestamp(),
                remaining_seconds=plan['deadline_unix']-checked, checked_at=now())
            measurements = {'profile_input_tokens':profile['input_tokens'],
                'profile_rpc_seconds':profile_seconds, 'score_rows':scores, 'sample_rows':draws,
                'checkpoint_load_seconds':load_seconds}
            admission.write('admission/timing-budget.json', budget)
            admission.write('admission/timing-measurements.json', measurements)
            decision = timing_gate(profile, measurements, load(run/'inputs/context-bound.json'),
                                   budget, prepared['schedule'])
            admission.write('admission/timing-gate.json', decision)
            if not decision['passed']:
                terminal, stage = 'admission_timing_failed', 'timing_gate'
                return
            admission.admit()
            main = Journal(run, outer.run_sha256, min(outer.deadline, time.time()+34/hourly*3600))
            main.intent('training-admission.json', STUDY+'_sft_admitted', {
                'timing_sha256':file_sha(run/'admission/timing-gate.json'),
                'deadline_unix':main.deadline, 'retained_updates':STEPS, 'rl_updates':0})
            for client in clients: client.journal = main
            checkpoints, endpoints = {0:base}, {}
            def evaluate(version):
                commit_status(run, manifest, 'running', f'evaluation_v{version}')
                current = checkpoints[version]
                bound = BoundActor(actor, current)
                reports = {}
                for name in ('validation', 'diagnostic'):
                    panel = prepared[name]; rows = []
                    # Batches are RPC packaging only; each physical forward is scalar.
                    for offset in range(0, len(panel), 32):
                        batch = panel[offset:offset+32]
                        report = bound.score([e['request'] for e in batch])
                        main.write(f'evaluation/v{version}/{name}/scores-{offset:04d}.json', report)
                        rows.extend(report['rows'])
                    reports[name] = score_panel(panel, rows)
                    main.write(f'evaluation/v{version}/{name}/summary.json', reports[name])
                records = collect_economic_games(bound.choose, current['binding'],
                    prepared['schedule']['seeds']['economics'], main, f'evaluation/v{version}/economics')
                reports['economics'] = economic_summary(records)
                reports['checkpoint_binding'] = current['binding']
                endpoints[version] = reports
                main.write(f'evaluation/v{version}/endpoint.json', reports)
            evaluate(0)
            for index, examples in enumerate(prepared['training_batches'], 1):
                current = checkpoints[index-1]
                commit_status(run, manifest, 'running', f'supervised_step_{index}')
                reference = BoundActor(actor, current).score([e['request'] for e in examples])
                main.write(f'training/{index}/actor-scores.json', reference)
                result = learner.call('supervised_step', {'current':current, 'examples':examples,
                    'reference_scores':reference, 'index':index, 'prefix':f'training/{index}/update'})
                if (result['report'].get('optimizer_steps') != 1
                        or result['checkpoint']['optimizer_step'] != current['optimizer_step']+1
                        or result['checkpoint']['binding']['version'] != index):
                    raise ValueError('Step did not publish exactly one retained supervised Adam update')
                checkpoints[index] = result['checkpoint']
            evaluate(STEPS)
            main.admit()
            if optimizer_progress(run) != {'retained_updates':STEPS,
                    'known_completed_optimizer_steps':STEPS, 'published_checkpoint_updates':STEPS,
                    'optimizer_outcome_unknown':False, 'unresolved_optimizer_intents':[]}:
                raise ValueError('Actual retained optimizer history differs from the complete schedule')
            main.write('results.json', analyze_endpoints(endpoints))
            main.write('training-complete.json', {'retained_updates':STEPS, 'rl_updates':0,
                'checkpoints':checkpoints, 'evaluation_versions':[0,STEPS], 'completed_at':now()})
            terminal, stage = 'complete', 'supervised_control_and_fixed_panels_complete'
        except BaseException as error:
            outer.write('failure.json', {'error_type':type(error).__name__, 'reason':str(error),
                'retry_allowed':False, **optimizer_progress(run), 'at':now()})
            raise
        finally:
            errors = []
            for client in clients:
                try: client.stop()
                except BaseException as error: errors.append(type(error).__name__)
            if any(c.process.is_alive() for c in clients): raise RuntimeError('Child writer survived cleanup')
            if errors:
                outer.write('shutdown-errors.json', {'errors':errors}); terminal, stage = 'failed', 'shutdown_error'
            commit_status(run, manifest, terminal, stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare','run'))
    for name in ('run','deployment','preflight','model-inputs','model-dir'):
        parser.add_argument('--'+name, type=Path, required=name=='run')
    args = parser.parse_args()
    if args.command == 'prepare': prepare(args.run, args.deployment, args.preflight, args.model_inputs)
    else: run_experiment(args.run, args.model_dir)


if __name__ == '__main__': main()


