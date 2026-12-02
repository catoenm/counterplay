"""Provider-free V5 orchestration with injected actor and learner instances.

No CLI allocates resources or loads a model. A future independently authorized
launcher must supply newly initialized V5 policies and explicit immutable limits.
CPU fixtures exercise the workflow with allow_test_doubles=True; those artifacts
are marked throughout and never establish language-model learning or throughput.
"""
from __future__ import annotations
from copy import deepcopy
import fcntl
import json
from pathlib import Path
import time

from selfplay.arena_mixed_scalar.experiment import atomic_status
from selfplay.arena_mixed_scalar.runner import Journal as BaseJournal, exclusive_json, file_sha, now
from selfplay.orderbook_throughput_v1.rollouts import digest

ROOT=Path(__file__).resolve().parents[2]
STUDY='orderbook_selfplay_v5'
TERMINAL={'complete','partial_complete','smoke_budget_exhausted','failed'}


def load(path):
    return json.loads(Path(path).read_text())


def source_hashes():
    """New implementation identity; deployment must additionally freeze imports."""
    paths=list((ROOT/'selfplay/orderbook_selfplay_v5').glob('*.py'))
    paths.extend([ROOT/'selfplay/arena/orderbook_v3.py',ROOT/'selfplay/arena/market.py'])
    return {str(p.relative_to(ROOT)):file_sha(p) for p in sorted(paths)}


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


def profile_saved_analysis(panel, journal, evaluation_intent_sha256, *,
                           prefix='admission/smoke/analysis', allow_test_doubles=False):
    """Measure saved-evidence replay/hashing once, without calling a policy.

The final comparison replays each complete panel after collection. Its three
extra full-panel hashes are two prespecified replay bindings and one comparison
binding. Measuring those CPU costs on the existing calibration panel avoids
treating a fixed ten-minute allowance as evidence that full analysis fits.
"""
    from .experiment import verify_evaluation_panel, digest as comparison_digest
    from .schedule import EVALUATION_CALIBRATION_GAMES, ROUNDS, SEATS
    from .admission import ANALYSIS_DIGESTS_PER_PANEL
    if (type(allow_test_doubles) is not bool or panel.get('panel')!='calibration'
            or panel.get('completed_training_updates')!=0
            or panel.get('behavior_binding',{}).get('version')!=0
            or len(panel.get('episodes',[]))!=EVALUATION_CALIBRATION_GAMES
            or panel.get('evidence')!=('scripted_test_double' if allow_test_doubles else 'saved_native_policy')):
        raise ValueError('Analysis profile requires the existing saved calibration panel')
    journal.admit()
    seal_sha=digest(panel['seal'])
    intent=journal.intent(prefix+'-intent.json',STUDY+'_saved_analysis_profile',{
        'evaluation_intent_sha256':evaluation_intent_sha256,'collection_seal_sha256':seal_sha,
        'replay_validations':1,'full_panel_digests':ANALYSIS_DIGESTS_PER_PANEL,
        'model_calls':0,'optimizer_steps':0})
    start=time.monotonic()
    verification=verify_evaluation_panel(panel)
    # Use the same implementations as the two replay-example bindings and
    # the comparison binding, even while their canonical codecs are identical.
    for hash_panel in (digest,digest,comparison_digest):
        journal.admit()
        if hash_panel(panel)!=verification['collection_sha256']:
            raise ValueError('Saved calibration changed during the analysis profile')
    result={'kind':STUDY+'_saved_analysis_profile','repetition':1,'intent_sha256':intent,
        'evaluation_intent_sha256':evaluation_intent_sha256,'collection_seal_sha256':seal_sha,
        'collection_sha256':verification['collection_sha256'],'wall_seconds':time.monotonic()-start,
        'games':EVALUATION_CALIBRATION_GAMES,'rounds':ROUNDS,'strategic_seats':len(SEATS),
        'replay_validations':1,'full_panel_digests':ANALYSIS_DIGESTS_PER_PANEL,
        'model_calls':0,'optimizer_steps':0,'test_double_only':allow_test_doubles,'completed':True}
    journal.write(prefix+'-profile.json',result)
    return result


def run_experiment(run, actor, learner, limits, *, allow_test_doubles=False, prepared=False):
    """Execute one fresh attempt; caller owns models, funding and lifecycle.

    Creating a limits object is not authorization to spend money. This function
    has no provider credentials, reservation writes, subprocesses, or retries.
    Model load time is included through the original started_unix supplied by
    the caller. There is no resume mode and no implicit execution default.
    """
    from .policy import rl_requests, validate_config
    from .schedule import (selfplay_schedule, validate_schedule, DEVELOPMENT_VERSIONS, UPDATES,
                           ROUNDS, SEATS, GAMES_PER_COHORT, DECISIONS_PER_COHORT,
                           EVALUATION_CALIBRATION_GAMES)
    from .experiment import collect_training_cohort, collect_evaluation_panel, compare_panels
    from .admission import timing_gate, stopping_receipt, validate_envelope, positive, HEADROOM
    run=Path(run).resolve(); plan=deepcopy(limits)
    validate_envelope(plan)
    for key in ('started_unix','deadline_unix'): positive(plan[key],key)
    if (plan['deadline_unix']-plan['started_unix'] > plan['maximum_hours']*3600+1e-6
            or plan['started_unix'] > time.time() or time.time() >= plan['deadline_unix']-1800):
        raise ValueError('An active, original immutable execution window is required')
    if actor is learner or actor.role!='actor' or learner.role!='learner':
        raise ValueError('Distinct actor and learner instances are required')
    config=deepcopy(actor.config)
    if config != learner.config: raise ValueError('Actor and learner configurations differ')
    validate_config(config)
    geometry={'batch_size':config['inference_batch_size'],
              'token_width':config['max_context_tokens']}
    if any(geometry[k]!=plan[k] for k in ('batch_size','token_width')):
        raise ValueError('Execution geometry differs from resource plan')
    if prepared:
        # The native entrypoint freezes sources/inputs before allocating a pod.
        # Re-verify those exact bytes, rather than generating a second manifest
        # or silently accepting an output directory left by an earlier attempt.
        from .runtime import verify_run
        manifest,status=verify_run(run,require_active=True)
        if (allow_test_doubles or status['state']!='prepared' or status['artifacts']
                or manifest['limits']!=plan or manifest['config']['policy']!=config
                or manifest['implementation_sources']!=source_hashes()):
            raise ValueError('Exact new native prepared run required; no resume')
        schedule=load(run/'inputs/schedule.json');validate_schedule(schedule)
        if digest(schedule)!=manifest['schedule_sha256']:
            raise ValueError('Prepared schedule binding differs')
    else:
        schedule=selfplay_schedule(); validate_schedule(schedule)
        if run.exists(): raise FileExistsError('A fresh V5 output directory is required')
        run.mkdir(parents=True); (run/'inputs').mkdir()
        manifest={'kind':STUDY,'created_at':now(),'limits':plan,'policy_config':config,
                  'implementation_sources':source_hashes(),'test_double_execution':allow_test_doubles,
                  'resource_allocation_performed':False,'schedule_sha256':digest(schedule)}
        exclusive_json(run/'manifest.json',manifest)
        exclusive_json(run/'inputs/schedule.json',schedule)
        atomic_status(run,{'manifest_sha256':file_sha(run/'manifest.json'),'state':'prepared',
                          'stage':'prepared','at':now(),'artifacts':{},'claims_allowed':False})
    outer=Journal(run,file_sha(run/'manifest.json'),plan['deadline_unix']-1800)
    for p in run.glob('*.json'):
        if p.name not in ('manifest.json','status.json') and not p.name.startswith('remote-'):
            outer.artifacts[p.name]=file_sha(p)
    admission=Journal(run,outer.run_sha256,min(plan['deadline_unix']-1800, plan['started_unix']+plan['admission_cap_usd']/plan['combined_hourly_rate']*3600),outer.artifacts)
    terminal,stage,updates='failed','initialization',0
    with (run/'worker.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        admission.intent('execution-intent.json',STUDY+'_execution',{'deadline_unix':plan['deadline_unix']})
        try:
            admission.status('running','smoke_model_loading')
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
            cohort=collect_training_cohort(item['specs'],actor,base['binding'],max_batch_size=geometry['batch_size'],journal=admission,prefix=prefix+'/cohort',allow_test_doubles=allow_test_doubles)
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
                       games=GAMES_PER_COHORT,rounds=ROUNDS,strategic_seats=len(SEATS),
                       **geometry,learner_rows=DECISIONS_PER_COHORT,
                       temporary_optimizer_steps=1,state_restored=True,native_cuda=not allow_test_doubles,
                       evidence='cpu_test_double' if allow_test_doubles else 'saved_native_cuda',completed=True)
            admission.write(prefix+'/cycle-timing.json',cycle)
            eval_sha=admission.intent(prefix+'/evaluation-intent.json',STUDY+'_single_evaluation_profile',{'repetition':1})
            learner.torch.cuda.synchronize(); start=time.monotonic()
            panel=collect_evaluation_panel(schedule['evaluation_calibration'][0]['specs'],actor,base['binding'],
                panel='calibration',completed_training_updates=0,max_batch_size=geometry['batch_size'],journal=admission,prefix=prefix+'/evaluation',allow_test_doubles=allow_test_doubles)
            admission.write(prefix+'/evaluation-panel.json',panel)
            learner.torch.cuda.synchronize()
            evaluation=dict(kind='evaluation',repetition=1,intent_sha256=eval_sha,wall_seconds=time.monotonic()-start,
                            games=EVALUATION_CALIBRATION_GAMES,rounds=ROUNDS,strategic_seats=len(SEATS),**geometry,
                            collection_seal_sha256=digest(panel['seal']),
                            native_cuda=not allow_test_doubles,evidence='cpu_test_double' if allow_test_doubles else 'saved_native_cuda',completed=True)
            admission.write(prefix+'/evaluation-timing.json',evaluation)
            analysis_profile=profile_saved_analysis(panel,admission,eval_sha,allow_test_doubles=allow_test_doubles)
            checked=time.time(); hourly=plan['combined_hourly_rate']
            budget={**plan,'elapsed_seconds':checked-plan['started_unix'],
                    'remaining_seconds':plan['deadline_unix']-checked,
                    'maximum_checkpoint_load_seconds':max(loads)}
            decision=timing_gate([cycle],[evaluation],budget,analysis_profile=analysis_profile,
                                 allow_test_doubles=allow_test_doubles)
            admission.write('admission/timing-budget.json',budget); admission.write('admission/timing-gate.json',decision)
            if not decision['passed']:
                terminal,stage='smoke_budget_exhausted','insufficient_time_for_one_update_and_final_pair'; return
            admission.admit()
            main_end=min(plan['deadline_unix']-1800,checked+plan['main_cap_usd']/hourly*3600)
            final_eval_deadline=main_end-decision['analysis_reserve_seconds']
            training_cutoff=final_eval_deadline-decision['evaluation_reserve_seconds']
            main=Journal(run,outer.run_sha256,training_cutoff,outer.artifacts)
            final=Journal(run,outer.run_sha256,final_eval_deadline,outer.artifacts)
            analysis=Journal(run,outer.run_sha256,main_end,outer.artifacts)
            main.intent('training-admission.json',STUDY+'_admitted',{
                'timing_sha256':file_sha(run/'admission/timing-gate.json'),'training_cutoff_unix':training_cutoff,
                'final_evaluation_deadline_unix':final_eval_deadline,'analysis_deadline_unix':main_end,
                'hard_deadline_unix':plan['deadline_unix'],'target_updates':UPDATES,
                'target_fresh_training_games':UPDATES*GAMES_PER_COHORT,
                'rounds_per_game':ROUNDS,'decisions_per_update':DECISIONS_PER_COHORT,
                'forecast_is_not_all_updates_admission_gate':True})
            checkpoints={0:base}; developments={}; stop=None
            cycle_reserve=decision['initial_cycle_reserve_seconds']
            eval_reserve=HEADROOM*(2*evaluation['wall_seconds']+max(loads))
            def evaluate(version, panel, journal, stopping=None):
                journal.admit(); journal.status('running',f'{panel}_evaluation_v{version}',updates)
                checkpoint=checkpoints[version]; actor_load(checkpoint)
                prefix=f'evaluation/{panel}/v{version}'
                journal.intent(prefix+'/intent.json',STUDY+'_evaluation',{
                    'checkpoint':checkpoint,'panel':panel,'completed_training_updates':updates,
                    'stopping_receipt_sha256':None if stopping is None else digest(stopping)})
                result=collect_evaluation_panel(schedule['development_specs' if panel=='development' else 'final_specs'],
                    actor,checkpoint['binding'],panel=panel,completed_training_updates=updates,
                    stopping_receipt=stopping,max_batch_size=geometry['batch_size'],journal=journal,prefix=prefix,allow_test_doubles=allow_test_doubles)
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
                    cohort=collect_training_cohort(item['specs'],actor,current['binding'],max_batch_size=geometry['batch_size'],journal=main,prefix=prefix+'/cohort',allow_test_doubles=allow_test_doubles)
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
                evaluation_reserve_seconds=decision['evaluation_reserve_seconds'],
                analysis_reserve_seconds=decision['analysis_reserve_seconds'])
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
                'fresh_training_games':updates*GAMES_PER_COHORT,
                'learner_decisions':updates*DECISIONS_PER_COHORT,'stopping_receipt':stop,
                'primary_final_comparison':compare_panels(final_base,final_trained,allow_test_doubles=allow_test_doubles),
                'development_comparisons':{str(v):compare_panels(developments[0],developments[v],allow_test_doubles=allow_test_doubles)
                    for v in sorted(developments) if v and 0 in developments},
                'self_play_causal_advantage_tested':False,'training_seed_count':1,
                'terminal_evidence_review_pending':True,'test_double_execution':allow_test_doubles,'at':now()})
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
    return load(run/'results.json') if (run/'results.json').exists() else None
