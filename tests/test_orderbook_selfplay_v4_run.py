"""Synthetic full control-flow run with real simulator replay; no model/provider calls."""
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from selfplay.orderbook_selfplay_v4 import run as r, schedule as s, experiment as e
from selfplay.orderbook_selfplay_v4 import policy as p
from tests.test_orderbook_selfplay_v4_experiment import ScriptedPolicy, binding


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
    def __init__(self, model_dir, config, role):
        super().__init__(); self.role=role; self.step=0; self.binding=binding(); self.base_identity=self.binding['base_identity']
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
    def exercise(self, *, interrupt_development=False):
        clock=Clock()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); (root/'inputs').mkdir()
            r.exclusive_json(root/'manifest.json',{'fixture':True})
            r.exclusive_json(root/'inputs/model-file-sha256.json',{})
            r.exclusive_json(root/'inputs/schedule.json',s.selfplay_schedule())
            plan={'deadline_unix':45_900.,'created_at':datetime.fromtimestamp(9900,timezone.utc).isoformat(),
                  'gpu_hourly_rate':5.29,'guard_hourly_rate':.14,'storage_hourly_rate':170*.10/(28*24)}
            manifest={'deployment':plan,'config':{'policy':{} }}
            original_status=r.Journal.status
            def status(journal,state,stage,updates=0):
                original_status(journal,state,stage,updates)
                if stage=='update_2_published' and not interrupt_development:
                    clock.value=r.load(root/'training-admission.json')['training_cutoff_unix']-1
            actual_collect=e.collect_training_cohort
            def collect(specs,policy,checkpoint,**kwargs):
                result=actual_collect(specs,policy,checkpoint,allow_test_doubles=True,**kwargs)
                clock.tick(10)
                return result
            actual_evaluate=e.collect_evaluation_panel
            def evaluate(specs,policy,checkpoint,**kwargs):
                if interrupt_development and kwargs['panel']=='development':
                    clock.value=r.load(root/'training-admission.json')['training_cutoff_unix']+.1
                    raise TimeoutError('Immutable worker deadline reached')
                result=actual_evaluate(specs,policy,checkpoint,allow_test_doubles=True,**kwargs)
                clock.tick(2)
                return result
            actual_compare=e.compare_panels
            def compare(base,latest): return actual_compare(base,latest,allow_test_doubles=True)
            with ExitStack() as stack:
                for target,value in ((r,'verify_run'),):
                    stack.enter_context(patch.object(target,value,return_value=(manifest,{'state':'prepared'})))
                stack.enter_context(patch.object(r,'index_model',return_value={'files':{}}))
                stack.enter_context(patch.object(r.importlib.metadata,'version',side_effect=lambda k:r.VERSIONS[k]))
                stack.enter_context(patch.object(p,'SelfplayPolicy',FixturePolicy))
                stack.enter_context(patch.object(p,'rl_requests',side_effect=lambda cohort:[]))
                stack.enter_context(patch.object(e,'collect_training_cohort',side_effect=collect))
                stack.enter_context(patch.object(e,'collect_evaluation_panel',side_effect=evaluate))
                stack.enter_context(patch.object(e,'compare_panels',side_effect=compare))
                stack.enter_context(patch.object(r.time,'time',side_effect=clock.time))
                stack.enter_context(patch.object(r.time,'monotonic',side_effect=clock.time))
                stack.enter_context(patch.object(r.Journal,'status',new=status))
                stack.enter_context(patch('scripts.cloud.bootstrap_orderbook_selfplay_v4.stage_deadline',return_value=13_000.))
                # Positive load timing is needed even in a synthetic instant-load fixture.
                original_load=FixturePolicy.load_checkpoint
                def load(*args):
                    original_load(*args);clock.tick(.1)
                stack.enter_context(patch.object(FixturePolicy,'load_checkpoint',new=load))
                r.run_experiment(root,root/'model')
            results=r.load(root/'results.json');final_status=r.load(root/'status.json')
            self.assertEqual(final_status['state'],'partial_complete')
            self.assertFalse(results['fixed_256_update_endpoint_complete'])
            expected=0 if interrupt_development else 2
            self.assertEqual(results['retained_updates'],expected)
            self.assertEqual(results['optimizer_progress']['weight_changing_updates'],expected)
            self.assertEqual(results['fresh_training_games'],16*expected)
            self.assertEqual(results['learner_decisions'],256*expected)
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
