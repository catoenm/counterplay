"""Synthetic full control-flow run with real simulator replay; no model/provider calls."""
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from selfplay.orderbook_selfplay_v5 import run as r, schedule as s, experiment as e
from selfplay.orderbook_selfplay_v5 import policy as p
from tests.test_orderbook_selfplay_v5_experiment import ScriptedPolicy, binding


class Clock:
    value=10_000.
    def time(self): return self.value
    def tick(self, amount): self.value+=amount


class FakeCuda:
    def synchronize(self): pass


class FakeTorch:
    cuda=FakeCuda()


class FixturePolicy(ScriptedPolicy):
    torch=FakeTorch()
    runtime={'fixture_only':True}
    def __init__(self, role):
        super().__init__(); self.config=p.default_config('0'*32); self.role=role; self.step=0; self.binding=binding(); self.base_identity=self.binding['base_identity']
    def score_requests(self, requests, checkpoint): return {'fixture_only':True}
    def rl_intent(self, cohort, scores, operation_id, operation='rl_step'):
        return {'operation_id':operation_id,'operation':operation}
    def derivative_check(self, *args): return {'passed':True,'state_restored':True}
    def rl_step(self, *args):
        self.step+=1
        return {'optimizer_steps':1,'weight_changing_updates':1,
                'zero_gradient':False,'no_parameter_movement':False}
    def save_checkpoint(self, folder, version=0):
        folder=Path(folder);folder.mkdir(parents=True)
        self.binding=binding(version)
        r.exclusive_json(folder/'fixture.json',{'binding':self.binding,'step':self.step})
        return {'files':{'fixture.json':r.file_sha(folder/'fixture.json')},'policy':{'binding':deepcopy(self.binding)},'step':self.step}
    def load_checkpoint(self, folder, hashes): self.binding=r.load(Path(folder)/'fixture.json')['binding']
    def temporary_profile(self, cohort, checkpoint, scores, intent, folder):
        saved=self.save_checkpoint(folder,version=1)
        self.binding=binding()
        return {'passed':True,'state_restored':True,'checkpoint':{
            'folder':str(folder),'files':saved['files'],'binding':binding(1)}}


class RunTests(unittest.TestCase):
    @staticmethod
    def limits():
        return {'deadline_unix':45_900.,'started_unix':9900.,'maximum_hours':10,
                'combined_hourly_rate':5.455297619047619,'reservation_usd':60,
                'main_cap_usd':49,'admission_cap_usd':6,'protected_cap_usd':5,
                'protected_seconds':1800,'batch_size':8,'token_width':4096}

    def test_real_policy_config_geometry_reaches_execution_boundary(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'fresh-run'
            actor,learner=FixturePolicy('actor'),FixturePolicy('learner')
            self.assertNotIn('batch_size',actor.config)
            self.assertNotIn('token_width',actor.config)
            with patch.object(r.time,'time',return_value=10_000.), \
                 patch.object(p,'validate_config',wraps=p.validate_config) as validate, \
                 patch.object(r.Journal,'intent',side_effect=RuntimeError('test stops before runtime')):
                with self.assertRaisesRegex(RuntimeError,'test stops before runtime'):
                    r.run_experiment(root,actor,learner,self.limits(),allow_test_doubles=True)
                validate.assert_called_once_with(actor.config)
            manifest=r.load(root/'manifest.json')
            self.assertEqual(manifest['policy_config'],actor.config)
            self.assertTrue(manifest['test_double_execution'])
            self.assertFalse((root/'checkpoints').exists())

    def test_real_policy_geometry_mismatch_fails_before_output_creation(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'fresh-run'
            actor,learner=FixturePolicy('actor'),FixturePolicy('learner')
            actor.config=p.default_config('0'*32,batch_size=4)
            learner.config=deepcopy(actor.config)
            with patch.object(r.time,'time',return_value=10_000.), \
                 self.assertRaisesRegex(ValueError,'Execution geometry differs'):
                r.run_experiment(root,actor,learner,self.limits(),allow_test_doubles=True)
            self.assertFalse(root.exists())

    def exercise(self, *, interrupt_development=False):
        clock=Clock()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'fresh-run'
            plan=self.limits()
            original_status=r.Journal.status
            def status(journal,state,stage,updates=0):
                original_status(journal,state,stage,updates)
                if stage=='update_2_published' and not interrupt_development:
                    clock.value=r.load(root/'training-admission.json')['training_cutoff_unix']-1
            actual_collect=e.collect_training_cohort
            def collect(specs,policy,checkpoint,**kwargs):
                result=actual_collect(specs,policy,checkpoint,**kwargs)
                clock.tick(10)
                return result
            actual_evaluate=e.collect_evaluation_panel
            def evaluate(specs,policy,checkpoint,**kwargs):
                if interrupt_development and kwargs['panel']=='development':
                    clock.value=r.load(root/'training-admission.json')['training_cutoff_unix']+.1
                    raise TimeoutError('Immutable worker deadline reached')
                result=actual_evaluate(specs,policy,checkpoint,**kwargs)
                clock.tick(2)
                return result
            actual_compare=e.compare_panels
            def compare(base,latest,**kwargs): return actual_compare(base,latest,**kwargs)
            actual_analysis=r.profile_saved_analysis
            actual_verify=e.verify_evaluation_panel
            def timed_verify(*args,**kwargs):
                result=actual_verify(*args,**kwargs);clock.tick(1.)
                return result
            def profile_analysis(*args,**kwargs):
                # The synthetic clock must advance inside the real measured
                # saved-panel replay, while retaining its full verification.
                with patch.object(e,'verify_evaluation_panel',side_effect=timed_verify):
                    return actual_analysis(*args,**kwargs)
            with ExitStack() as stack:
                stack.enter_context(patch.object(p,'rl_requests',side_effect=lambda cohort:[]))
                stack.enter_context(patch.object(e,'collect_training_cohort',side_effect=collect))
                stack.enter_context(patch.object(e,'collect_evaluation_panel',side_effect=evaluate))
                stack.enter_context(patch.object(e,'compare_panels',side_effect=compare))
                stack.enter_context(patch.object(r,'profile_saved_analysis',side_effect=profile_analysis))
                stack.enter_context(patch.object(r.time,'time',side_effect=clock.time))
                stack.enter_context(patch.object(r.time,'monotonic',side_effect=clock.time))
                stack.enter_context(patch.object(r.Journal,'status',new=status))
                # Positive load timing is needed even in a synthetic instant-load fixture.
                original_load=FixturePolicy.load_checkpoint
                def load(*args):
                    original_load(*args);clock.tick(.1)
                stack.enter_context(patch.object(FixturePolicy,'load_checkpoint',new=load))
                r.run_experiment(root,FixturePolicy('actor'),FixturePolicy('learner'),plan,allow_test_doubles=True)
            results=r.load(root/'results.json');final_status=r.load(root/'status.json')
            self.assertEqual(final_status['state'],'partial_complete')
            self.assertTrue(results['test_double_execution'])
            self.assertFalse(r.load(root/'admission/smoke/cycle-timing.json')['native_cuda'])
            self.assertTrue(r.load(root/'admission/timing-gate.json')['test_double_only'])
            self.assertEqual(r.load(root/'admission/smoke/analysis-profile.json')['wall_seconds'],1.)
            self.assertEqual(results['stopping_receipt']['analysis_reserve_seconds'],
                             r.load(root/'admission/timing-gate.json')['analysis_reserve_seconds'])
            self.assertFalse(results['fixed_256_update_endpoint_complete'])
            expected=0 if interrupt_development else 2
            self.assertEqual(results['retained_updates'],expected)
            self.assertEqual(results['optimizer_progress']['weight_changing_updates'],expected)
            self.assertEqual(results['fresh_training_games'],s.GAMES_PER_COHORT*expected)
            from selfplay.orderbook_selfplay_v5.schedule import ROUNDS, DECISIONS_PER_COHORT
            self.assertEqual(results['learner_decisions'],DECISIONS_PER_COHORT*expected)
            self.assertEqual(r.load(root/'admission/smoke/cycle-timing.json')['rounds'],ROUNDS)
            self.assertEqual(r.load(root/'admission/smoke/cycle-timing.json')['learner_rows'],DECISIONS_PER_COHORT)
            self.assertEqual(r.load(root/'admission/smoke/evaluation-timing.json')['rounds'],ROUNDS)
            self.assertEqual(results['primary_final_comparison']['reached_updates'],expected)
            self.assertEqual(results['stopping_receipt']['reason'],'resource_cutoff')
            self.assertEqual(len(r.load(root/'replay-examples.json')['examples']),4)
            self.assertEqual({row['episode_id'] for row in r.load(root/'replay-examples.json')['examples']},
                             set(s.selfplay_schedule()['replay_episode_ids']))
            self.assertTrue((root/'training-stop.json').exists())
            self.assertFalse((root/'failure.json').exists())
            return results

    def test_actual_simulator_run_preserves_two_updates_and_finishes_final_pair_and_replay(self):
        self.exercise()

    def test_optional_development_resource_timeout_does_not_discard_final_pair(self):
        self.exercise(interrupt_development=True)


if __name__=='__main__': unittest.main()
