"""One fresh batched reward-learning run with a target and predeclared resource cutoff."""
from __future__ import annotations
import argparse
from datetime import datetime
import fcntl
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import time

from selfplay.arena_mixed_scalar.experiment import atomic_status, index_model, VERSIONS
from selfplay.arena_mixed.cuda_policy import MODEL as MODEL_REPO, REVISION as MODEL_REVISION
from selfplay.arena_mixed_scalar.runner import Journal as BaseJournal, exclusive_json, file_sha, now
from selfplay.orderbook_throughput_v1.rollouts import canonical, digest

ROOT = Path(__file__).resolve().parents[2]
STUDY = 'orderbook_selfplay_v4'
TERMINAL = {'complete', 'partial_complete', 'smoke_budget_exhausted', 'failed'}


def load(path):
    return json.loads(Path(path).read_text())


def public_deployment(plan):
    from scripts.runpod_orderbook_selfplay_v4 import validate, STORAGE_RATE
    if 'guard_secret_path' in plan:
        validate(plan)
    keys = ('phase','intent','project','created_at','deadline_unix','maximum_hours','reservation_usd',
            'estimate_usd','gpu_id','maximum_gpu_rate_usd_hour','maximum_cpu_rate_usd_hour',
            'gpu_disk_gb','guard_disk_gb','gpu_image','guard_source_sha256','primitives_sha256',
            'controller_sha256','stage_caps_usd','protected_export_seconds','gpu_hourly_rate',
            'guard_hourly_rate','storage_hourly_rate','other_reserved_cost_usd')
    public = {k: plan[k] for k in keys}
    public['human_authorization'] = {k:plan['human_authorization'][k] for k in ('sha256','authorization_id','scope')}
    fixed = dict(phase=STUDY,project='cardinal-gpu',maximum_hours=10,reservation_usd=60,
                 stage_caps_usd={'admission':6.,'comparison':49.,'protected':5.},
                 protected_export_seconds=1800,gpu_id='NVIDIA H200',maximum_cpu_rate_usd_hour=.14,
                 guard_hourly_rate=.14,storage_hourly_rate=STORAGE_RATE,other_reserved_cost_usd=0,
                 gpu_disk_gb=160,guard_disk_gb=10,gpu_image='runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404')
    if any(public[k] != v for k,v in fixed.items()): raise ValueError('Fresh v4 lease envelope differs')
    created = datetime.fromisoformat(public['created_at'])
    rate, deadline, estimate = (public[k] for k in ('gpu_hourly_rate','deadline_unix','estimate_usd'))
    if (created.tzinfo is None or any(type(x) not in (int,float) or not math.isfinite(x) for x in (rate,deadline,estimate))
            or not 0 < rate <= 5.29 or rate != public['maximum_gpu_rate_usd_hour']
            or int(deadline) != deadline or not 36000-1 < deadline-created.timestamp() <= 36000
            or estimate > 60 or abs(estimate-10*(rate+.14+STORAGE_RATE)) > 1e-9):
        raise ValueError('Fresh v4 rates/deadline differ')
    a = public['human_authorization']
    if (a['scope'] != 'batched_llm_selfplay_v4_only' or len(a['sha256']) != 64 or len(a['authorization_id']) != 32
            or len(public['intent']) != 32 or any(c not in '0123456789abcdef' for c in a['sha256']+a['authorization_id']+public['intent'])):
        raise ValueError('Fresh authorization identity required')
    for key, path in [('guard_source_sha256','scripts/cloud/cardinal_guard.py'),
                      ('primitives_sha256','scripts/runpod_cardinal.py'),
                      ('controller_sha256','scripts/runpod_orderbook_selfplay_v4.py')]:
        if public[key] != file_sha(ROOT/path): raise ValueError('Lifecycle source changed')
    return public


def sources():
    # Include transitive local imports explicitly by freezing the Python package
    # and helper tree. Only new v4 tests are invoked; historical tests are not run.
    names = set()
    for folder in ('selfplay','scripts'):
        names.update(str(p.relative_to(ROOT)) for p in (ROOT/folder).rglob('*.py') if '__pycache__' not in p.parts)
    names.update(str(p.relative_to(ROOT)) for p in (ROOT/'tests').glob('test_orderbook_selfplay_v4_*.py'))
    names.update(('scripts/cloud/arena-mixed-scalar-requirements.txt','docs/orderbook-selfplay-v4.md','docs/orderbook-selfplay-v4-lifecycle.md'))
    return {name:file_sha(ROOT/name) for name in sorted(names)}


def validate_context(context, model_inputs):
    """Reuse the frozen finite-domain proof only when all its premises still match."""
    if context.get('maximum_input_tokens') != 1170 or context.get('configuration',{}).get('max_rounds') != 8:
        raise ValueError('Context proof is not for this fixed eight-round task')
    for name, expected in context['source_sha256'].items():
        if file_sha(ROOT/name) != expected: raise ValueError('Context proof source premise changed')
    for name, expected in context['tokenizer_files_sha256'].items():
        if file_sha(Path(model_inputs)/'tokenizer'/name) != expected: raise ValueError('Context tokenizer premise changed')


def prepare(run, deployment, preflight, model_inputs):
    from .schedule import validate_schedule
    from .policy import default_config
    run, preflight, model_inputs = map(Path, (run, preflight, model_inputs))
    if run.exists(): raise FileExistsError('A fresh run directory is required')
    plan, hashes = public_deployment(load(deployment)), sources()
    review = load(preflight/'implementation-review.json')
    if review.get('passed') is not True or review.get('sources') != hashes:
        raise ValueError('Independent implementation review must bind exact new source closure')
    schedule = load(preflight/'schedule.json'); validate_schedule(schedule)
    context = load(preflight/'context-bound.json'); validate_context(context, model_inputs)
    context_review = load(preflight/'context-review.json')
    if (context_review.get('passed') is not True or context_review.get('context_sha256') != file_sha(preflight/'context-bound.json')
            or context_review.get('schedule_sha256') != file_sha(preflight/'schedule.json')
            or context_review.get('split_proof_sha256') != file_sha(preflight/'split-proof.json')):
        raise ValueError('New context/split review required')
    sha = load(model_inputs/'model-file-sha256.json')
    config = default_config(plan['intent'],batch_size=8,token_width=1170,
                            model_index_sha256=sha['model.safetensors.index.json'],
                            tokenizer_files_sha256=digest({k:sha[k] for k in ('tokenizer.json','tokenizer_config.json')}))
    manifest = {'kind':STUDY,'phase':STUDY,'created_at':now(),'deployment':plan,
                'config':{'policy':config,'deadline_unix':plan['deadline_unix'],'target_updates':256,
                          'shared_policy_across_seats':True,'effective_maximum_policy_lag':0,
                          'legacy_constructor_maximum_policy_lag':config['maximum_policy_lag'],
                          'policy_lag_note':'Inherited serializer/config field is 1; v4 admission independently requires exact current binding and permits no lag.'},
                'sources':hashes,'inputs':{}}
    run.mkdir(parents=True)
    for name, expected in hashes.items():
        dest=run/'source'/name; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(ROOT/name,dest)
        if file_sha(dest) != expected: raise ValueError('Source changed during freezing')
    (run/'inputs/tokenizer').mkdir(parents=True)
    for p in sorted(preflight.glob('*.json')): shutil.copyfile(p,run/'inputs'/p.name)
    for name in ('model-info.json','model-file-sha256.json'): shutil.copyfile(model_inputs/name,run/'inputs'/name)
    for name in ('config.json','tokenizer.json','tokenizer_config.json'):
        if file_sha(model_inputs/'tokenizer'/name) != sha[name]: raise ValueError('Pinned model input differs')
        shutil.copyfile(model_inputs/'tokenizer'/name,run/'inputs/tokenizer'/name)
    manifest['inputs']={str(p.relative_to(run)):file_sha(p) for p in sorted((run/'inputs').rglob('*')) if p.is_file()}
    exclusive_json(run/'deployment.json',plan); exclusive_json(run/'manifest.json',manifest)
    atomic_status(run,{'manifest_sha256':file_sha(run/'manifest.json'),'state':'prepared','stage':'prepared','artifacts':{},'at':now(),'claims_allowed':False})
    verify_run(run,require_active=True)
    return manifest


def verify_run(run, require_active=False):
    run=Path(run).resolve(); manifest,status=load(run/'manifest.json'),load(run/'status.json')
    if manifest['kind'] != STUDY or manifest['phase'] != STUDY or status['manifest_sha256'] != file_sha(run/'manifest.json'):
        raise ValueError('v4 manifest identity differs')
    if public_deployment(load(run/'deployment.json')) != manifest['deployment']:
        raise ValueError('Deployment identity differs')
    if manifest['config']['deadline_unix'] != manifest['deployment']['deadline_unix']:
        raise ValueError('Immutable deadline differs')
    for name, expected in manifest['sources'].items():
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or file_sha(path) != expected or file_sha(run/'source'/name) != expected:
            raise ValueError('Frozen source changed: '+name)
    for mapping in (manifest['inputs'],status['artifacts']):
        for name, expected in mapping.items():
            path=(run/name).resolve()
            if not path.is_relative_to(run) or path.is_symlink() or file_sha(path) != expected:
                raise ValueError('Committed artifact changed: '+name)
    if require_active and time.time() >= manifest['deployment']['deadline_unix']-1800:
        raise TimeoutError('Scientific cutoff exhausted')
    return manifest,status


class Journal(BaseJournal):
    """Track each immutable write once; do not repeatedly hash old checkpoints."""
    def __init__(self, folder, run_sha256, deadline, artifacts=None):
        super().__init__(folder,run_sha256,deadline)
        self.artifacts = {} if artifacts is None else artifacts

    def write(self, relative, value):
        sha=super().write(relative,value); self.artifacts[str(relative)]=sha; return sha

    def checkpoint(self, folder, state):
        for name, expected in state['files'].items():
            path=Path(folder)/name
            if file_sha(path) != expected: raise ValueError('Published checkpoint changed')
            self.artifacts[str(path.relative_to(self.folder))]=expected
        return {'folder':str(Path(folder).resolve()),'files':state['files'],
                'binding':state['policy']['binding'],'optimizer_step':state['step']}

    def status(self, state, stage, updates=0):
        atomic_status(self.folder,{'manifest_sha256':self.run_sha256,'state':state,'stage':stage,
                                  'artifacts':dict(self.artifacts),'known_completed_optimizer_steps':updates,
                                  'at':now(),'claims_allowed':False})


def optimizer_progress(run):
    known,published,unknown=0,0,[]
    movement,zero_gradient,no_movement,movement_unknown=0,0,0,[]
    for index in range(1,257):
        path=Path(run)/f'training/{index}/optimizer-intent.json'
        if not path.exists(): continue
        result=path.with_name('optimizer-result.json')
        if result.exists() and load(result).get('optimizer_steps') == 1:
            known += 1
            report=load(result)
            if (type(report.get('weight_changing_updates')) is int
                    and report['weight_changing_updates'] in (0,1)
                    and type(report.get('zero_gradient')) is bool
                    and type(report.get('no_parameter_movement')) is bool):
                movement += report['weight_changing_updates']
                zero_gradient += int(report['zero_gradient'])
                no_movement += int(report['no_parameter_movement'])
            else: movement_unknown.append(str(result.relative_to(Path(run))))
        elif result.exists() and load(result).get('optimizer_steps') == 0: pass
        else: unknown.append(str(path.relative_to(run)))
        if path.with_name('update.json').exists(): published += 1
    return dict(known_completed_optimizer_steps=known,published_checkpoint_updates=published,
                retained_updates=None if unknown else known,optimizer_outcome_unknown=bool(unknown),
                unresolved_optimizer_intents=unknown,
                weight_changing_updates=None if unknown or movement_unknown else movement,
                zero_gradient_updates=None if unknown or movement_unknown else zero_gradient,
                no_parameter_movement_updates=None if unknown or movement_unknown else no_movement,
                missing_parameter_movement_evidence=movement_unknown)


def run_experiment(run, model_dir):
    from .policy import SelfplayPolicy, rl_requests
    from .schedule import validate_schedule, DEVELOPMENT_VERSIONS, UPDATES
    from .experiment import collect_training_cohort, collect_evaluation_panel, compare_panels
    from .admission import timing_gate, stopping_receipt, HEADROOM
    from scripts.cloud.bootstrap_orderbook_selfplay_v4 import stage_deadline
    run=Path(run).resolve(); manifest,status=verify_run(run,require_active=True)
    if status['state'] != 'prepared': raise ValueError('No restart or resume is allowed')
    if {k:importlib.metadata.version(k).split('+')[0] for k in VERSIONS} != VERSIONS:
        raise ValueError('Exact CUDA runtime required')
    if index_model(model_dir,run/'inputs/model-info.json')['files'] != load(run/'inputs/model-file-sha256.json'):
        raise ValueError('Pinned model bytes differ')
    plan,config=manifest['deployment'],manifest['config']['policy']
    schedule=load(run/'inputs/schedule.json'); validate_schedule(schedule)
    outer=Journal(run,file_sha(run/'manifest.json'),plan['deadline_unix']-1800)
    for p in run.glob('*.json'):
        if p.name not in ('manifest.json','status.json') and not p.name.startswith('remote-'):
            outer.artifacts[p.name]=file_sha(p)
    admission=Journal(run,outer.run_sha256,stage_deadline(plan),outer.artifacts)
    terminal,stage,updates='failed','initialization',0
    learner=actor=None
    with (run/'worker.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        admission.intent('execution-intent.json',STUDY+'_execution',{'deadline_unix':plan['deadline_unix']})
        try:
            admission.status('running','smoke_model_loading')
            learner=SelfplayPolicy(model_dir,config,role='learner')
            actor=SelfplayPolicy(model_dir,config,role='actor')
            if learner.base_identity != actor.base_identity: raise ValueError('Actor/learner base identity differs')
            admission.write('admission/runtime.json',{'actor':actor.runtime,'learner':learner.runtime,
                'instances':'distinct actor and learner instances in one deadline-supervised process'})
            base=admission.checkpoint(run/'checkpoints/base',learner.save_checkpoint(run/'checkpoints/base'))
            loads=[]
            def actor_load(checkpoint):
                start=time.monotonic(); actor.load_checkpoint(checkpoint['folder'],checkpoint['files'])
                actor.torch.cuda.synchronize(); loads.append(time.monotonic()-start)
            actor_load(base)
            item=schedule['calibration'][0]; prefix='admission/smoke'
            admission.status('running','one_complete_correctness_smoke')
            intent_sha=admission.intent(prefix+'/cycle-intent.json',STUDY+'_single_smoke_cycle',{'specs':item['specs'],'repetition':1})
            learner.torch.cuda.synchronize(); start=time.monotonic()
            cohort=collect_training_cohort(item['specs'],actor,base['binding'],max_batch_size=8,journal=admission,prefix=prefix+'/cohort')
            scores=actor.score_requests(rl_requests(cohort),base['binding'])
            admission.write(prefix+'/actor-scores.json',scores)
            derivative_intent=learner.rl_intent(cohort,scores,'derivative-once',operation='derivative_check')
            admission.write('admission/derivative-intent.json',derivative_intent)
            derivative=learner.derivative_check(cohort,base['binding'],scores,derivative_intent)
            admission.write('admission/derivative.json',derivative)
            if derivative.get('passed') is not True or derivative.get('state_restored') is not True:
                raise ValueError('Fresh CUDA derivative smoke failed')
            intent=learner.rl_intent(cohort,scores,'profile-once',operation='temporary_profile')
            admission.write(prefix+'/optimizer-intent.json',intent)
            profile=learner.temporary_profile(cohort,base['binding'],scores,intent,run/prefix/'temporary-checkpoint')
            admission.write(prefix+'/profile.json',profile)
            if profile.get('passed') is not True or profile.get('state_restored') is not True:
                raise ValueError('Temporary profile/restore failed')
            candidate=profile['checkpoint']
            for name, sha in candidate['files'].items():
                path=Path(candidate['folder'])/name
                if file_sha(path) != sha: raise ValueError('Temporary checkpoint changed')
                admission.artifacts[str(path.relative_to(run))]=sha
            actor_load(candidate); actor_load(base)
            learner.torch.cuda.synchronize()
            cycle=dict(kind='cycle',repetition=1,intent_sha256=intent_sha,wall_seconds=time.monotonic()-start,
                       games=16,rounds=8,batch_size=8,token_width=1170,learner_rows=256,
                       temporary_optimizer_steps=1,state_restored=True,native_cuda=True,completed=True)
            admission.write(prefix+'/cycle-timing.json',cycle)
            eval_sha=admission.intent(prefix+'/evaluation-intent.json',STUDY+'_single_evaluation_profile',{'repetition':1})
            learner.torch.cuda.synchronize(); start=time.monotonic()
            panel=collect_evaluation_panel(schedule['evaluation_calibration'][0]['specs'],actor,base['binding'],
                panel='calibration',completed_training_updates=0,max_batch_size=8,journal=admission,prefix=prefix+'/evaluation')
            admission.write(prefix+'/evaluation-panel.json',panel)
            learner.torch.cuda.synchronize()
            evaluation=dict(kind='evaluation',repetition=1,intent_sha256=eval_sha,wall_seconds=time.monotonic()-start,
                            games=16,rounds=8,batch_size=8,token_width=1170,native_cuda=True,completed=True)
            admission.write(prefix+'/evaluation-timing.json',evaluation)
            checked=time.time(); hourly=sum(plan[k] for k in ('gpu_hourly_rate','guard_hourly_rate','storage_hourly_rate'))
            budget=dict(elapsed_seconds=checked-datetime.fromisoformat(plan['created_at']).timestamp(),
                        remaining_seconds=plan['deadline_unix']-checked,combined_hourly_rate=hourly,
                        reservation_usd=60,main_cap_usd=49,admission_cap_usd=6,protected_seconds=1800,
                        maximum_checkpoint_load_seconds=max(loads))
            decision=timing_gate([cycle],[evaluation],budget)
            admission.write('admission/timing-budget.json',budget); admission.write('admission/timing-gate.json',decision)
            if not decision['passed']:
                terminal,stage='smoke_budget_exhausted','insufficient_time_for_one_update_and_final_pair'; return
            admission.admit()
            main_end=min(plan['deadline_unix']-1800,checked+49/hourly*3600)
            final_eval_deadline=main_end-decision['analysis_reserve_seconds']
            training_cutoff=final_eval_deadline-decision['evaluation_reserve_seconds']
            main=Journal(run,outer.run_sha256,training_cutoff,outer.artifacts)
            final=Journal(run,outer.run_sha256,final_eval_deadline,outer.artifacts)
            analysis=Journal(run,outer.run_sha256,main_end,outer.artifacts)
            main.intent('training-admission.json',STUDY+'_admitted',{
                'timing_sha256':file_sha(run/'admission/timing-gate.json'),'training_cutoff_unix':training_cutoff,
                'final_evaluation_deadline_unix':final_eval_deadline,'analysis_deadline_unix':main_end,
                'hard_deadline_unix':plan['deadline_unix'],'target_updates':UPDATES,
                'target_fresh_training_games':4096,'forecast_is_not_all_updates_admission_gate':True})
            checkpoints={0:base}; developments={}; stop=None
            cycle_reserve=decision['initial_cycle_reserve_seconds']
            eval_reserve=HEADROOM*(evaluation['wall_seconds']+max(loads))
            def evaluate(version, panel, journal, stopping=None):
                journal.admit(); journal.status('running',f'{panel}_evaluation_v{version}',updates)
                checkpoint=checkpoints[version]; actor_load(checkpoint)
                prefix=f'evaluation/{panel}/v{version}'
                journal.intent(prefix+'/intent.json',STUDY+'_evaluation',{
                    'checkpoint':checkpoint,'panel':panel,'completed_training_updates':updates,
                    'stopping_receipt_sha256':None if stopping is None else digest(stopping)})
                result=collect_evaluation_panel(schedule['development_specs' if panel=='development' else 'final_specs'],
                    actor,checkpoint['binding'],panel=panel,completed_training_updates=updates,
                    stopping_receipt=stopping,max_batch_size=8,journal=journal,prefix=prefix)
                journal.write(prefix+'/endpoint.json',result)
                return result
            def development(version):
                try:
                    developments[version]=evaluate(version,'development',main)
                except TimeoutError:
                    if time.time() < main.deadline: raise
                    final.write(f'evaluation/development/v{version}-resource-interruption.json',{
                        'reason':'training_cutoff_reached_during_optional_development',
                        'no_retry':True,'at':now()})
            if time.time()+eval_reserve+cycle_reserve < training_cutoff:
                development(0)
            for item in schedule['training']:
                index=item['round']; current=checkpoints[index-1]
                if time.time()+cycle_reserve >= training_cutoff: break
                main.status('running',f'fresh_games_update_{index}',updates)
                prefix=f'training/{index}'
                start=time.monotonic()
                try:
                    main.intent(prefix+'/cohort-intent.json',STUDY+'_fresh_cohort',{'specs':item['specs'],'binding':current['binding']})
                    cohort=collect_training_cohort(item['specs'],actor,current['binding'],max_batch_size=8,journal=main,prefix=prefix+'/cohort')
                    scores=actor.score_requests(rl_requests(cohort),current['binding'])
                    main.write(prefix+'/actor-scores.json',scores)
                    main.admit()
                except TimeoutError:
                    if time.time() < main.deadline: raise
                    # No optimizer intent exists yet. Retain unfinished draws and
                    # evaluate the last fully published update without a retry.
                    final.write(prefix+'/resource-interruption.json',{'optimizer_attempted':False,
                        'reason':'training_cutoff_reached_before_optimizer','at':now()})
                    break
                intent=learner.rl_intent(cohort,scores,f'train-{index}')
                main.write(prefix+'/optimizer-intent.json',intent)
                report=learner.rl_step(cohort,current['binding'],scores,intent)
                main.write(prefix+'/optimizer-result.json',report)
                if report.get('optimizer_steps') != 1: raise ValueError('Expected one genuine Adam step')
                updates += 1
                path=run/f'checkpoints/cycle{index}'
                checkpoint=main.checkpoint(path,learner.save_checkpoint(path,version=index))
                if checkpoint['optimizer_step'] != index or checkpoint['binding']['version'] != index:
                    raise ValueError('Adam step/publication schedule differs')
                actor_load(checkpoint); checkpoints[index]=checkpoint
                wall=time.monotonic()-start
                main.write(prefix+'/update.json',{'checkpoint':checkpoint,'wall_seconds':wall,'at':now()})
                cycle_reserve=max(cycle_reserve,HEADROOM*wall)
                main.status('running',f'update_{index}_published',updates)
                if index in DEVELOPMENT_VERSIONS[1:]:
                    if time.time()+eval_reserve+cycle_reserve < training_cutoff:
                        development(index)
                    else:
                        main.write(f'evaluation/development/v{index}-skipped.json',{
                            'reason':'protected_training_and_final_evaluation_time','checkpoint_selection':False,'at':now()})
            stop=stopping_receipt(completed=updates,checked_unix=time.time(),training_cutoff_unix=training_cutoff,
                hard_deadline_unix=plan['deadline_unix'],next_cycle_reserve_seconds=cycle_reserve,
                evaluation_reserve_seconds=decision['evaluation_reserve_seconds'])
            final.write('training-stop.json',stop)
            final_base=evaluate(0,'final',final,stop)
            final_trained=evaluate(updates,'final',final,stop) if updates else final_base
            analysis.admit()
            replay=[]
            for panel in (final_base,final_trained):
                by_id={episode['episode_id']:episode for episode in panel['episodes']}
                for identifier in schedule['replay_episode_ids']:
                    replay.append({'version':panel['behavior_binding']['version'],'episode_id':identifier,
                        'episode':by_id[identifier],'panel_sha256':digest(panel)})
            analysis.write('replay-examples.json',{'kind':STUDY+'_prespecified_replays',
                'selection':'Scenario IDs fixed before launch; base and latest stopped checkpoint, all selected outcomes retained.',
                'schedule_sha256':file_sha(run/'inputs/schedule.json'),'examples':replay,
                'learning_claim_requires_complete_final_pair':True})
            analysis.write('results.json',{'kind':STUDY+'_resource_stopped_results','target_updates':UPDATES,
                'retained_updates':updates,'fixed_256_update_endpoint_complete':updates==UPDATES,
                'optimizer_progress':optimizer_progress(run),
                'fresh_training_games':updates*16,'learner_decisions':updates*256,'stopping_receipt':stop,
                'primary_final_comparison':compare_panels(final_base,final_trained),
                'development_comparisons':{str(v):compare_panels(developments[0],developments[v])
                    for v in sorted(developments) if v and 0 in developments},
                'self_play_causal_advantage_tested':False,'training_seed_count':1,
                'terminal_evidence_review_pending':True,'at':now()})
            analysis.write('training-complete.json',{'target_updates':UPDATES,'retained_updates':updates,
                'optimizer_progress':optimizer_progress(run),
                'fixed_256_update_endpoint_complete':updates==UPDATES,'checkpoint':checkpoints[updates],
                'development_versions':sorted(developments),'final_versions':[0,updates],'completed_at':now()})
            terminal='complete' if updates==UPDATES else 'partial_complete'
            stage=f'{updates}_retained_updates_and_final_pair_complete'
        except BaseException as error:
            stage=load(run/'status.json').get('stage',stage)
            outer.write('failure.json',{'error_type':type(error).__name__,'reason':str(error),
                'stage':stage,'retry_allowed':False,'worker_failure':getattr(learner,'last_failure',None),
                **optimizer_progress(run),'at':now()})
            raise
        finally:
            outer.status(terminal,stage,updates)

def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare'); p.add_argument('--run',required=True,type=Path); p.add_argument('--deployment',required=True,type=Path)
    p.add_argument('--preflight',required=True,type=Path); p.add_argument('--model-inputs',required=True,type=Path)
    p=sub.add_parser('verify'); p.add_argument('--run',required=True,type=Path)
    p=sub.add_parser('run'); p.add_argument('--run',required=True,type=Path); p.add_argument('--model-dir',required=True,type=Path)
    args=parser.parse_args()
    if args.action=='prepare': prepare(args.run,args.deployment,args.preflight,args.model_inputs)
    elif args.action=='verify': verify_run(args.run)
    else: run_experiment(args.run,args.model_dir)


if __name__ == '__main__': main()
