"""Explicit V5 source freezing and native worker entrypoints.

Importing performs no I/O, model loading, provider operation, or authorization.
Preparation requires a separately recorded fresh authorization and independently
reviewed source/input closure. The original deployment clock starts in the
controller; no function here extends or recreates that clock.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import importlib.metadata
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import time

from selfplay.arena_mixed_scalar.experiment import atomic_status, VERSIONS
from .model import (MODEL as MODEL_REPO, REVISION as MODEL_REVISION, index_model,
                    validate_metadata, input_identity, validate_architecture)
from selfplay.arena_mixed_scalar.runner import exclusive_json, file_sha, now
from selfplay.orderbook_throughput_v1.rollouts import digest

ROOT = Path(__file__).resolve().parents[2]
STUDY = 'orderbook_selfplay_v5'
REVIEW_INPUTS = ('implementation-review.json', 'context-review.json', 'context-sample.json',
                'scenario-separation.json', 'schedule.json')


def load(path):
    return json.loads(Path(path).read_text())


def public_deployment(plan):
    """Return the secret-free plan, preserving every fresh financial limit."""
    from scripts.runpod_orderbook_selfplay_v5 import validate, explicit_envelope, STORAGE_RATE, AUTHORIZED_SCOPE
    if 'guard_secret_path' in plan:
        validate(plan)
    keys = ('phase','intent','project','created_at','deadline_unix','maximum_hours','reservation_usd',
            'estimate_usd','gpu_id','maximum_gpu_rate_usd_hour','maximum_cpu_rate_usd_hour',
            'gpu_disk_gb','guard_disk_gb','gpu_image','guard_source_sha256','primitives_sha256',
            'controller_sha256','stage_caps_usd','protected_export_seconds','gpu_hourly_rate',
            'guard_hourly_rate','storage_hourly_rate','other_reserved_cost_usd',
            'cumulative_cap_usd','prior_budget_sha256')
    public = {k:plan[k] for k in keys}
    approval = plan['human_authorization']
    envelope = explicit_envelope(approval)
    public['human_authorization'] = {k:approval[k] for k in ('sha256','authorization_id','scope')}
    public['human_authorization'].update(envelope)
    fixed = dict(phase=STUDY, project='cardinal-gpu', protected_export_seconds=1800,
                 gpu_id='NVIDIA H200', maximum_cpu_rate_usd_hour=.14,
                 guard_hourly_rate=.14, storage_hourly_rate=STORAGE_RATE, other_reserved_cost_usd=0,
                 gpu_disk_gb=512, guard_disk_gb=10,
                 gpu_image='runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404')
    if any(public[k] != v for k,v in fixed.items()):
        raise ValueError('Fresh V5 hardware/runtime envelope differs')
    if any(public[k] != envelope[k] for k in ('maximum_hours','stage_caps_usd','cumulative_cap_usd','prior_budget_sha256')):
        raise ValueError('Fresh authorization limits differ')
    if public['reservation_usd'] != envelope['maximum_usd']:
        raise ValueError('Fresh authorization reservation differs')
    created = datetime.fromisoformat(public['created_at'])
    rate, deadline, estimate = (public[k] for k in ('gpu_hourly_rate','deadline_unix','estimate_usd'))
    hours, cap = public['maximum_hours'], public['reservation_usd']
    if (created.tzinfo is None
            or any(type(x) not in (int,float) or not math.isfinite(x) for x in (rate,deadline,estimate))
            or not 0 < rate <= 5.29 or rate != public['maximum_gpu_rate_usd_hour']
            or int(deadline) != deadline or not hours*3600-1 < deadline-created.timestamp() <= hours*3600
            or estimate > cap or abs(estimate-hours*(rate+.14+STORAGE_RATE)) > 1e-9
            or public['stage_caps_usd']['protected'] < .5*(rate+.14+STORAGE_RATE)):
        raise ValueError('Fresh V5 tariff/deadline differs')
    identity = public['human_authorization']
    if (identity['scope'] != AUTHORIZED_SCOPE
            or re.fullmatch('[0-9a-f]{64}',identity['sha256']) is None
            or re.fullmatch('[0-9a-f]{32}',identity['authorization_id']) is None
            or re.fullmatch('[0-9a-f]{32}',public['intent']) is None):
        raise ValueError('Fresh V5 authorization identity required')
    for key,path in [('guard_source_sha256','scripts/cloud/cardinal_guard.py'),
                     ('primitives_sha256','scripts/runpod_cardinal.py'),
                     ('controller_sha256','scripts/runpod_orderbook_selfplay_v5.py')]:
        if public[key] != file_sha(ROOT/path):
            raise ValueError('Lifecycle source changed')
    return public


def sources():
    """Freeze the complete local package/helper tree and new V5 tests/docs."""
    paths = set()
    for folder in ('selfplay','scripts'):
        paths.update(str(p.relative_to(ROOT)) for p in (ROOT/folder).rglob('*.py') if '__pycache__' not in p.parts)
    paths.update(str(p.relative_to(ROOT)) for p in (ROOT/'tests').glob('test_orderbook_selfplay_v5_*.py'))
    paths.update(('tests/test_orderbook_v3.py', 'docs/orderbook-selfplay-v5.md',
                  'scripts/cloud/arena-mixed-scalar-requirements.txt'))
    return {name:file_sha(_regular(ROOT,name)) for name in sorted(paths)}


def _regular(root, name):
    root=Path(root).resolve()
    if not isinstance(name,str) or not name or '\\' in name:
        raise ValueError('Invalid frozen path')
    relative=PurePosixPath(name)
    if relative.is_absolute() or '..' in relative.parts or relative.as_posix()!=name:
        raise ValueError('Unsafe frozen path')
    path=root/name
    if (not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root)
            or any(parent.is_symlink() for parent in path.parents if parent.is_relative_to(root))):
        raise ValueError('Regular frozen file required: '+name)
    return path


def limits_for(plan, geometry):
    from .admission import validate_envelope
    caps=plan['stage_caps_usd']
    limits={'started_unix':datetime.fromisoformat(plan['created_at']).timestamp(),
            'deadline_unix':plan['deadline_unix'], 'maximum_hours':plan['maximum_hours'],
            'reservation_usd':plan['reservation_usd'], 'admission_cap_usd':caps['admission'],
            'main_cap_usd':caps['comparison'], 'protected_cap_usd':caps['protected'],
            'combined_hourly_rate':sum(plan[k] for k in ('gpu_hourly_rate','guard_hourly_rate','storage_hourly_rate')),
            'protected_seconds':plan['protected_export_seconds'], **geometry}
    validate_envelope(limits)
    return limits


def verify_authorization(path, plan):
    from scripts.runpod_orderbook_selfplay_v5 import human_authorization
    receipt=load(path); bound=plan['human_authorization']
    if not isinstance(receipt.get('deployment'),str) or not Path(receipt['deployment']).is_absolute():
        raise ValueError('Original authorized deployment identity required')
    validated=human_authorization(path,receipt['deployment'])
    if {k:v for k,v in validated.items() if k!='path'}!=bound:
        raise ValueError('Fresh human authorization input differs')


def validate_reviews(preflight, model_inputs, hashes, geometry):
    """Require reviewed empirical context coverage; never claim a finite proof."""
    from .schedule import validate_schedule, digest as schedule_digest, ROUNDS
    preflight,model_inputs=Path(preflight),Path(model_inputs)
    for name in REVIEW_INPUTS:
        _regular(preflight,name)
    review=load(preflight/'implementation-review.json')
    if (review.get('passed') is not True or review.get('sources')!=hashes
            or not isinstance(review.get('reviewer_identity'),str) or not review['reviewer_identity'].strip()
            or review.get('runtime_geometry')!=geometry):
        raise ValueError('Independent implementation review must bind the exact source closure and geometry')
    schedule=load(preflight/'schedule.json');validate_schedule(schedule)
    context=load(preflight/'context-sample.json')
    if (context.get('all_observed_fit') is not True or context.get('rounds_per_game')!=ROUNDS
            or context.get('width_limit')!=geometry['token_width'] or context.get('truncation') is not False
            or context.get('universal_bound_proven') is not False
            or context.get('all_supplied_public_fields_losslessly_rendered') is not True
            or type(context.get('maximum_observed_tokens')) is not int
            or not 0<context['maximum_observed_tokens']<=geometry['token_width']):
        raise ValueError('Current-horizon lossless context sample required')
    if not {'selfplay/arena/orderbook_v3.py','selfplay/orderbook_selfplay_v5/schedule.py',
            'selfplay/orderbook_selfplay_v5/prompt.py'}<=set(context['implementation_sha256']):
        raise ValueError('Complete context source premises required')
    if set(context['tokenizer_sha256'])!={'config.json','tokenizer.json','tokenizer_config.json'}:
        raise ValueError('Complete context tokenizer premises required')
    for name,expected in context['implementation_sha256'].items():
        if hashes.get(name)!=expected:raise ValueError('Context source premise changed')
    for name,expected in context['tokenizer_sha256'].items():
        if file_sha(_regular(model_inputs,'tokenizer/'+name))!=expected:
            raise ValueError('Pinned context tokenizer changed')
    separate=load(preflight/'scenario-separation.json')
    if (separate.get('passed') is not True or separate.get('overlap')!=[]
            or separate.get('schedule_sha256')!=schedule_digest(schedule)):
        raise ValueError('Independent fresh scenario separation required')
    context_review=load(preflight/'context-review.json')
    expected={'context_sha256':file_sha(preflight/'context-sample.json'),
              'schedule_sha256':file_sha(preflight/'schedule.json'),
              'split_proof_sha256':file_sha(preflight/'scenario-separation.json')}
    if (context_review.get('passed') is not True or any(context_review.get(k)!=v for k,v in expected.items())
            or not isinstance(context_review.get('reviewer_identity'),str) or not context_review['reviewer_identity'].strip()
            or context_review.get('empirical_coverage_only') is not True
            or context_review.get('runtime_overflow_policy')!='fail_without_truncation'):
        raise ValueError('Current independent context/split review required')


def validate_model_inputs(model_inputs):
    """Bind the prepared policy to the exact new model's reviewed payloads."""
    model_inputs=Path(model_inputs)
    expected=validate_metadata(load(_regular(model_inputs,'model-info.json')))
    hashes=load(_regular(model_inputs,'model-file-sha256.json'))
    if hashes!=expected:raise ValueError('Exact pinned model file hashes required')
    for name in ('config.json','tokenizer.json','tokenizer_config.json'):
        if file_sha(_regular(model_inputs,'tokenizer/'+name))!=hashes[name]:
            raise ValueError('Pinned model input differs')
    validate_architecture(load(model_inputs/'tokenizer/config.json'))
    return input_identity(hashes)


def prepare(run, deployment, preflight, model_inputs, *, batch_size, token_width):
    """Freeze a newly authorized run once; no model/provider calls."""
    from .policy import default_config
    from .run import source_hashes
    from .schedule import UPDATES
    run,preflight,model_inputs=map(Path,(run,preflight,model_inputs))
    if run.exists():raise FileExistsError('Fresh V5 run directory required')
    private=load(deployment);plan=public_deployment(private)
    if time.time()>=plan['deadline_unix']-1800:raise TimeoutError('Original scientific cutoff exhausted')
    geometry={'batch_size':batch_size,'token_width':token_width}
    limits=limits_for(plan,geometry);hashes=sources()
    validate_reviews(preflight,model_inputs,hashes,geometry)
    approval=Path(private['human_authorization']['path'])
    verify_authorization(approval,plan)
    model_identity=validate_model_inputs(model_inputs)
    config=default_config(plan['intent'],batch_size=batch_size,token_width=token_width,
                          **model_identity)
    manifest={'kind':STUDY,'phase':STUDY,'created_at':now(),'deployment':plan,'limits':limits,
              'config':{'policy':config,'deadline_unix':plan['deadline_unix'],'target_updates':UPDATES,
                        'shared_policy_across_seats':True,'effective_maximum_policy_lag':0},
              'implementation_sources':source_hashes(),'sources':hashes,'inputs':{},
              'schedule_sha256':digest(load(preflight/'schedule.json')),
              'test_double_execution':False,'resource_allocation_performed':False}
    run.mkdir(parents=True)
    for name,expected in hashes.items():
        dest=run/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,dest)
        if file_sha(dest)!=expected:raise ValueError('Source changed during freezing')
    (run/'inputs/tokenizer').mkdir(parents=True)
    for name in REVIEW_INPUTS:shutil.copyfile(preflight/name,run/'inputs'/name)
    shutil.copyfile(approval,run/'inputs/human-authorization.json')
    for name in ('model-info.json','model-file-sha256.json'):
        shutil.copyfile(model_inputs/name,run/'inputs'/name)
    for name in ('config.json','tokenizer.json','tokenizer_config.json'):
        shutil.copyfile(model_inputs/'tokenizer'/name,run/'inputs/tokenizer'/name)
    manifest['inputs']={str(p.relative_to(run)):file_sha(p) for p in sorted((run/'inputs').rglob('*')) if p.is_file()}
    exclusive_json(run/'deployment.json',plan);exclusive_json(run/'manifest.json',manifest)
    atomic_status(run,{'manifest_sha256':file_sha(run/'manifest.json'),'state':'prepared',
                      'stage':'prepared','artifacts':{},'at':now(),'claims_allowed':False})
    verify_run(run,require_active=True)
    return manifest


def verify_run(run, require_active=False):
    from .policy import validate_config
    from .schedule import validate_schedule, UPDATES
    from .run import source_hashes
    run=Path(run).resolve()
    manifest,status=load(_regular(run,'manifest.json')),load(_regular(run,'status.json'))
    if (manifest.get('kind')!=STUDY or manifest.get('phase')!=STUDY
            or manifest.get('test_double_execution') is not False
            or status.get('manifest_sha256')!=file_sha(run/'manifest.json')):
        raise ValueError('V5 manifest identity differs')
    plan=public_deployment(load(_regular(run,'deployment.json')))
    config=validate_config(manifest['config']['policy'])
    geometry={'batch_size':config['inference_batch_size'],'token_width':config['max_context_tokens']}
    if (plan!=manifest['deployment'] or manifest['limits']!=limits_for(plan,geometry)
            or config['run_id']!=plan['intent'] or manifest['config']['deadline_unix']!=plan['deadline_unix']
            or manifest['config']['target_updates']!=UPDATES
            or manifest['config'].get('shared_policy_across_seats') is not True
            or manifest['config'].get('effective_maximum_policy_lag')!=0
            or manifest['implementation_sources']!=source_hashes()):
        raise ValueError('Frozen execution configuration differs')
    for name,expected in manifest['sources'].items():
        if file_sha(_regular(ROOT,name))!=expected or file_sha(_regular(run,'source/'+name))!=expected:
            raise ValueError('Frozen source changed: '+name)
    for mapping in (manifest['inputs'],status['artifacts']):
        for name,expected in mapping.items():
            if file_sha(_regular(run,name))!=expected:raise ValueError('Committed input/artifact changed: '+name)
    # The reviewed preparation freezes the full transitive tree. Validate its
    # original members, while allowing unrelated next-version files to be added
    # later without invalidating this run's retrieval or exact cleanup.
    required_sources=set(source_hashes())|{'scripts/runpod_orderbook_selfplay_v5.py',
        'scripts/orderbook_selfplay_v5_dispatch.py','scripts/orderbook_selfplay_v5_supervisor.py',
        'scripts/cloud/bootstrap_orderbook_selfplay_v5.py','scripts/cloud/run_orderbook_selfplay_v5_job.py',
        'scripts/cloud/cardinal_guard.py','scripts/runpod_cardinal.py'}
    if not required_sources<=set(manifest['sources']):raise ValueError('Required transitive source inventory differs')
    required={'inputs/'+name for name in REVIEW_INPUTS}|{'inputs/human-authorization.json',
        'inputs/model-info.json','inputs/model-file-sha256.json',
        'inputs/tokenizer/config.json','inputs/tokenizer/tokenizer.json','inputs/tokenizer/tokenizer_config.json'}
    if set(manifest['inputs'])!=required:raise ValueError('Required frozen input inventory differs')
    schedule=load(run/'inputs/schedule.json');validate_schedule(schedule)
    if digest(schedule)!=manifest['schedule_sha256']:raise ValueError('Frozen schedule differs')
    validate_reviews(run/'inputs',run/'inputs',manifest['sources'],geometry)
    if any(config.get(key)!=value for key,value in validate_model_inputs(run/'inputs').items()):
        raise ValueError('Frozen policy model payload identity differs')
    verify_authorization(run/'inputs/human-authorization.json',plan)
    if require_active and time.time()>=plan['deadline_unix']-1800:
        raise TimeoutError('Scientific cutoff exhausted')
    return manifest,status


def execute(run, model_dir):
    """Load native policies exactly once after full source/input verification."""
    from .policy import SelfplayPolicy
    from .run import run_experiment
    from scripts.cloud.bootstrap_orderbook_selfplay_v5 import stage_deadline
    run=Path(run).resolve()
    manifest,status=verify_run(run,require_active=True)
    if status['state']!='prepared' or status['artifacts']:
        raise ValueError('A new prepared run is required; no restart/resume')
    if time.time()>=stage_deadline(manifest['deployment']):
        raise TimeoutError('Original admission deadline exhausted')
    with (run/'native-worker.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        exclusive_json(run/'native-runtime-intent.json',{'kind':STUDY+'_native_runtime_attempt',
            'manifest_sha256':file_sha(run/'manifest.json'),'at':now(),'one_attempt_only':True})
        actor=learner=None
        try:
            actual={k:importlib.metadata.version(k).split('+')[0] for k in VERSIONS}
            if actual!=VERSIONS:raise ValueError('Exact numerical runtime required')
            if index_model(model_dir,run/'inputs/model-info.json')['files']!=load(run/'inputs/model-file-sha256.json'):
                raise ValueError('Pinned model bytes differ')
            config=manifest['config']['policy']
            learner=SelfplayPolicy(model_dir,config,role='learner')
            actor=SelfplayPolicy(model_dir,config,role='actor')
            return run_experiment(run,actor,learner,manifest['limits'],prepared=True)
        except BaseException as error:
            path=run/'native-runtime-failure.json'
            exclusive_json(path,{'kind':STUDY+'_native_runtime_failure','error_type':type(error).__name__,
                                 'retry_allowed':False,'at':now()})
            current=load(run/'status.json')
            artifacts=dict(current.get('artifacts',{}))
            for name in ('native-runtime-intent.json','native-runtime-failure.json'):
                artifacts[name]=file_sha(run/name)
            atomic_status(run,{**current,'state':'failed','stage':current.get('stage','native_initialization'),
                               'artifacts':artifacts,'at':now(),'claims_allowed':False})
            raise
        finally:
            for policy in (actor,learner):
                if policy is not None and callable(getattr(policy,'close',None)):policy.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','run','verify'))
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--deployment',type=Path)
    parser.add_argument('--preflight',type=Path)
    parser.add_argument('--model-inputs',type=Path)
    parser.add_argument('--model-dir',type=Path)
    parser.add_argument('--batch-size',type=int)
    parser.add_argument('--token-width',type=int)
    args=parser.parse_args()
    if args.command=='prepare':
        if any(getattr(args,k) is None for k in ('deployment','preflight','model_inputs','batch_size','token_width')):
            parser.error('prepare requires deployment, reviewed preflight, model inputs, batch size and token width')
        prepare(args.run,args.deployment,args.preflight,args.model_inputs,
                batch_size=args.batch_size,token_width=args.token_width)
    elif args.command=='run':
        if args.model_dir is None:parser.error('run requires --model-dir')
        execute(args.run,args.model_dir)
    else:
        manifest,status=verify_run(args.run)
        print(json.dumps({'manifest_sha256':file_sha(args.run/'manifest.json'),
                          'state':status['state'],'phase':manifest['phase']},sort_keys=True))


if __name__=='__main__':main()
