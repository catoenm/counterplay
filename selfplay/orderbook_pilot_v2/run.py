"""One fresh, bounded orderbook neural pilot. No implicit launch or resume."""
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
from selfplay.arena_mixed_scalar.cuda_policy import MODEL as MODEL_REPO, REVISION as MODEL_REVISION, default_config, compare_actor_reports
from selfplay.arena_mixed_scalar.runner import Journal, exclusive_json, file_sha, now
from selfplay.orderbook_rollouts import canonical, digest, collect_cohort, _environment, _request
from .schedule import pilot_schedule, validate_schedule, calibration_specs
from .experiment import collect_eval_games
ROOT = Path(__file__).resolve().parents[2]
TERMINAL = {'complete', 'admission_timing_failed', 'failed'}

def load(path):
    return json.loads(Path(path).read_text())

def public_deployment(plan):
    # Validate locally without exposing guard tokens or SSH private paths.
    from scripts.runpod_orderbook_pilot_v2 import validate, STORAGE_RATE
    if 'guard_secret_path' in plan:
        validate(plan)
    keys = ('phase', 'intent', 'project', 'created_at', 'deadline_unix', 'maximum_hours',
        'reservation_usd', 'estimate_usd', 'gpu_id', 'maximum_gpu_rate_usd_hour',
        'maximum_cpu_rate_usd_hour', 'gpu_disk_gb', 'guard_disk_gb', 'gpu_image',
        'guard_source_sha256', 'primitives_sha256', 'controller_sha256', 'stage_caps_usd',
        'protected_export_seconds', 'gpu_hourly_rate', 'guard_hourly_rate',
        'storage_hourly_rate', 'other_reserved_cost_usd')
    public = {key: plan[key] for key in keys}
    fixed = {'phase':'orderbook_pilot_v2', 'project':'cardinal-gpu', 'maximum_hours':7,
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
            ('controller_sha256','scripts/runpod_orderbook_pilot_v2.py')):
        if public[key] != file_sha(ROOT/name):
            raise ValueError('Public lifecycle source identity differs')
    return public


def sources():
    names = set(scalar_sources())
    names.update(str(p.relative_to(ROOT)) for p in (ROOT/'selfplay/orderbook_pilot_v2').glob('*.py'))
    names.update(('selfplay/arena/orderbook_v2.py', 'selfplay/orderbook_rollouts.py',
        'selfplay/orderbook_screen.py', 'scripts/runpod_orderbook_pilot_v2.py',
        'scripts/orderbook_pilot_v2_dispatch.py', 'scripts/orderbook_pilot_v2_supervisor.py',
        'scripts/cloud/bootstrap_orderbook_pilot_v2.py', 'scripts/cloud/run_orderbook_pilot_v2_job.py'))
    names.update(str(p.relative_to(ROOT)) for p in (ROOT/'tests').glob('test_*orderbook_pilot_v2*.py'))
    names.update(('tests/test_orderbook_v2.py', 'tests/test_orderbook_rollouts.py',
                  'tests/test_orderbook_screen.py'))
    return {name: file_sha(ROOT/name) for name in sorted(names)}


def prepare(run, deployment, preflight, model_inputs):
    from .admission import build_context_bound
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
    sha = load(model_inputs/'model-file-sha256.json')
    config = default_config({'market': 1.0}, seed=952012,
        max_context_tokens=proof['maximum_input_tokens'],
        model_index_sha256=sha['model.safetensors.index.json'],
        tokenizer_files_sha256=digest({k:sha[k] for k in ('tokenizer.json','tokenizer_config.json')}))
    manifest = {'kind':'orderbook_neural_pilot_v2', 'phase':'orderbook_pilot_v2',
        'created_at':now(), 'deployment':plan, 'config':{'policy':config,
            'deadline_unix':plan['deadline_unix'], 'retained_updates':4,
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
    if manifest['kind'] != 'orderbook_neural_pilot_v2' or status['manifest_sha256'] != file_sha(run/'manifest.json'):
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


class TimedActor:
    def __init__(self, actor, journal, prefix):
        self.actor, self.journal, self.prefix = actor, journal, prefix
        self.measurements = []

    def choose(self, requests, binding):
        self.journal.admit()
        start = time.monotonic()
        rows = self.actor.choose(requests, binding)
        elapsed = time.monotonic()-start
        if len(rows) != 1: raise ValueError('Scalar sample timing requires one row')
        entry = {'elapsed_seconds':elapsed, 'input_tokens':len(rows[0]['input_ids']),
            'row_sha256':digest(rows[0])}
        self.journal.write(f'{self.prefix}/{len(self.measurements):04d}.json', entry)
        self.measurements.append(entry)
        return rows


def optimizer_progress(run):
    """Keep a completed Adam step distinct from a published checkpoint or unknown call."""
    run = Path(run)
    known, published, unresolved = 0, 0, []
    for index in range(1, 5):
        prefix = run/f'training/{index}/update'
        intent, result = prefix/'optimizer-intent.json', prefix/'optimizer-result.json'
        if not intent.exists():
            continue
        report = load(result) if result.exists() else {}
        steps = report.get('optimizer_steps')
        if type(steps) is int and steps in (0, 1):
            known += steps
        else:
            unresolved.append(str(intent.relative_to(run)))
        if (prefix/'update.json').exists():
            published += 1
    return {'retained_updates': None if unresolved else known,
            'known_completed_optimizer_steps': known, 'published_checkpoint_updates': published,
            'optimizer_outcome_unknown': bool(unresolved), 'unresolved_optimizer_intents': unresolved}


def run_experiment(run, model_dir):
    from .processes import ProcessClient, BoundActor, save_cohort
    from .admission import timing_gate
    from .analysis import analyze_evaluations
    from scripts.cloud.bootstrap_orderbook_pilot_v2 import stage_deadline
    run = Path(run).resolve(); manifest, status = verify_run(run, require_active=True)
    if status['state'] != 'prepared': raise ValueError('No restart or resume is allowed')
    if {k:importlib.metadata.version(k).split('+')[0] for k in VERSIONS} != VERSIONS:
        raise ValueError('Exact CUDA runtime required')
    if index_model(model_dir, run/'inputs/model-info.json')['files'] != load(run/'inputs/model-file-sha256.json'):
        raise ValueError('Pinned model bytes differ')
    plan, config = manifest['deployment'], manifest['config']['policy']
    outer = Journal(run, file_sha(run/'manifest.json'), plan['deadline_unix']-1800)
    admission = Journal(run, outer.run_sha256, stage_deadline(plan))
    clients = []; terminal = 'failed'; stage = 'initialization'; retained_updates = 0
    with (run/'worker.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        admission.intent('execution-intent.json','orderbook_pilot_v2_execution',{'deadline_unix':plan['deadline_unix']})
        try:
            commit_status(run, manifest, 'running', 'admission_model_loading')
            for role, worker_id in (('learner','learner'),('actor','actor'),('actor','opponent')):
                clients.append(ProcessClient(role, model_dir, config, outer, worker_id=worker_id))
            learner, actor, opponent = clients
            for client in clients: client.journal = admission
            ready = [client.ready() for client in clients]
            if any(r['base_identity'] != ready[0]['base_identity'] for r in ready):
                raise ValueError('Actor/learner base identities differ')
            base = learner.call('publish_base', {})
            loads = []
            for client in (actor, opponent):
                before = time.monotonic(); client.call('load', {'checkpoint':base}); loads.append(time.monotonic()-before)
            calibration = calibration_specs()
            requests = [_request(_environment(s), s, s['learner_seats'][0]) for s in calibration[:2]]
            smokes = []
            for client in (actor, learner):
                result = client.call('smoke', {'requests':requests})
                admission.write(f'admission/{client.role}-smoke.json', result)
                if not result['passed'] or not result['state_restored']:
                    raise ValueError('Numerical full-vector/derivative smoke failed')
                smokes.append(result)
            cross = compare_actor_reports(*smokes)
            admission.write('admission/cross-process.json', cross)
            if not cross['passed']: raise ValueError('Cross-process full-vector gate failed')
            current_actor = TimedActor(BoundActor(actor, base), admission, 'admission/sample-timing-current')
            old_actor = TimedActor(BoundActor(opponent, base), admission, 'admission/sample-timing-opponent')
            admission.intent('admission/cohort-intent.json','orderbook_calibration_cohort',{'specs':calibration,'binding':base['binding']})
            cohort = collect_cohort(calibration, current_actor, base['binding'], old_actor, base['binding'])
            reference = save_cohort(admission, 'admission/calibration', cohort)
            profile = learner.call('profile', {'cohort':reference,'current':base,'behavior':base,
                'prefix':'admission/profile','index':1})
            checked = time.time(); hourly = sum(plan[k] for k in ('gpu_hourly_rate','guard_hourly_rate','storage_hourly_rate'))
            budget = {k:plan[k] for k in ('gpu_hourly_rate','guard_hourly_rate','storage_hourly_rate')}
            budget.update(checked_at=datetime.fromtimestamp(checked,timezone.utc).isoformat(),
                aggregate_started_at=plan['created_at'],
                hard_stop=datetime.fromtimestamp(plan['deadline_unix'],timezone.utc).isoformat(),
                admission_spent_usd=(checked-datetime.fromisoformat(plan['created_at']).timestamp())/3600*hourly,
                max_checkpoint_load_seconds=max(loads))
            admission.write('admission/timing-budget.json', budget)
            decision = timing_gate(profile, current_actor.measurements+old_actor.measurements,
                load(run/'inputs/context-bound.json'), budget)
            admission.write('admission/timing-gate.json', decision)
            if not decision['passed']:
                terminal, stage = 'admission_timing_failed', 'timing_gate'
                return
            admission.admit()
            main = Journal(run, outer.run_sha256, min(outer.deadline, time.time()+34/hourly*3600))
            main.intent('training-admission.json','orderbook_training_admitted',{
                'timing_sha256':file_sha(run/'admission/timing-gate.json'),
                'deadline_unix':main.deadline,'retained_updates':4})
            for client in clients: client.journal = main
            schedule = load(run/'inputs/schedule.json'); checkpoints = {0:base}; evaluations = {}; evaluation_hashes = {}
            def evaluate(version):
                commit_status(run, manifest, 'running', f'evaluation_v{version}')
                bound = BoundActor(actor, checkpoints[version])
                evaluations[version] = collect_eval_games(bound.choose, checkpoints[version]['binding'],
                    schedule['evaluation_specs'], main, f'evaluation/v{version}')
                seal = load(run/f'evaluation/v{version}/seal.json')
                if seal['checkpoint_binding'] != checkpoints[version]['binding']:
                    raise ValueError('Persisted evaluation seal names another checkpoint')
                evaluation_hashes[version] = seal['records_sha256']
            evaluate(0)
            for training in schedule['training']:
                index = training['round']; source = checkpoints[index-1]; historical = checkpoints[training['opponent_version']]
                commit_status(run, manifest, 'running', f'fresh_rollouts_round_{index}')
                main.intent(f'training/{index}/cohort-intent.json','orderbook_training_cohort',{
                    'specs':training['specs'],'source':source,'opponent':historical})
                cohort = collect_cohort(training['specs'], BoundActor(actor, source), source['binding'],
                    BoundActor(opponent, historical), historical['binding'])
                reference = save_cohort(main, f'training/{index}/cohort', cohort)
                commit_status(run, manifest, 'running', f'optimizer_round_{index}')
                result = learner.call('update', {'cohort':reference,'current':source,'behavior':source,
                    'index':index,'prefix':f'training/{index}/update'})
                if (result['report'].get('optimizer_steps') != 1
                        or result['checkpoint']['optimizer_step'] != source['optimizer_step'] + 1
                        or result['checkpoint']['binding']['version'] != index):
                    raise ValueError('Round did not publish exactly one retained optimizer step')
                checkpoints[index] = result['checkpoint']
                retained_updates += 1
                if index in schedule['evaluation_versions']: evaluate(index)
            main.admit()
            if retained_updates != schedule['counts']['retained_optimizer_steps']:
                raise ValueError('Completed optimizer count differs from the frozen schedule')
            main.write('results.json', analyze_evaluations(evaluations, schedule,
                expected_records_sha256=evaluation_hashes))
            main.write('training-complete.json', {'retained_updates':retained_updates,'checkpoints':checkpoints,
                'evaluation_versions':schedule['evaluation_versions'],'completed_at':now()})
            terminal, stage = 'complete', 'four_rounds_and_fixed_panel_complete'
        except BaseException as error:
            outer.write('failure.json', {'error_type':type(error).__name__,'reason':str(error),
                'retry_allowed':False,**optimizer_progress(run),'at':now()})
            raise
        finally:
            errors = []
            for client in clients:
                try: client.stop()
                except BaseException as e: errors.append(type(e).__name__)
            if any(c.process.is_alive() for c in clients): raise RuntimeError('Child writer survived cleanup')
            if errors:
                outer.write('shutdown-errors.json', {'errors':errors}); terminal, stage = 'failed', 'shutdown_error'
            commit_status(run, manifest, terminal, stage)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('prepare','run'))
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--deployment', type=Path)
    p.add_argument('--preflight', type=Path)
    p.add_argument('--model-inputs', type=Path)
    p.add_argument('--model-dir', type=Path)
    a = p.parse_args()
    if a.command == 'prepare': prepare(a.run, a.deployment, a.preflight, a.model_inputs)
    else: run_experiment(a.run, a.model_dir)


if __name__ == '__main__': main()

