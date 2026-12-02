"""New V5 native entrypoint/package tests: temp files and mocks, no paid/model work."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from selfplay.orderbook_selfplay_v5 import runtime
from selfplay.orderbook_selfplay_v5 import model as pinned_model
from scripts import orderbook_selfplay_v5_dispatch as dispatch
from scripts.cloud import bootstrap_orderbook_selfplay_v5 as bootstrap
from scripts.cloud import run_orderbook_selfplay_v5_job as job


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


def deployment():
    return {'phase':'orderbook_selfplay_v5','deadline_unix':int(time.time()+72000),
        'created_at':datetime.now(timezone.utc).isoformat(),
        'gpu_hourly_rate':5.29,'guard_hourly_rate':.14,'storage_hourly_rate':522*.1/(28*24),
        'other_reserved_cost_usd':0,'stage_caps_usd':{'admission':12.,'comparison':103.,'protected':5.},
        'reservation_usd':120.}


class JobTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.run=Path(self.temp.name);write(self.run/'manifest.json',{'fixture':True})
        write(self.run/'deployment.json',deployment());self.expected=job.digest(self.run/'manifest.json')
        self.args=SimpleNamespace(run=self.run,model_dir=self.run/'models',expected_manifest_sha256=self.expected)

    def verifier(self,path):return {},{'state':'prepared','manifest_sha256':self.expected}

    def test_one_attempt_new_module_commands_and_start_bound_receipt(self):
        child=MagicMock(returncode=0)
        with patch.object(job.subprocess,'Popen',return_value=child) as popen:
            self.assertEqual(job.execute(self.args,self.verifier),0)
        self.assertEqual(popen.call_count,2)
        commands=[call.args[0] for call in popen.call_args_list]
        self.assertIn('scripts/cloud/bootstrap_orderbook_selfplay_v5.py',commands[0])
        self.assertIn('selfplay.orderbook_selfplay_v5.runtime',commands[1])
        for call in popen.call_args_list:self.assertEqual(call.kwargs['env']['PYTHONDONTWRITEBYTECODE'],'1')
        receipt=json.loads((self.run/'remote-exit.json').read_text())
        self.assertEqual(receipt['kind'],'orderbook_selfplay_v5_job_exit')
        self.assertEqual(receipt['start_sha256'],job.digest(self.run/'remote-job-start.json'))
        before=(self.run/'remote-exit.json').read_bytes()
        with self.assertRaisesRegex(RuntimeError,'already attempted'):job.execute(self.args,self.verifier)
        self.assertEqual(before,(self.run/'remote-exit.json').read_bytes())
        self.assertFalse((self.run/'remote-launch-failure.json').exists())

    def test_old_phase_fails_before_bootstrap_or_model(self):
        write(self.run/'deployment.json',{**deployment(),'phase':'orderbook_pilot_v2'})
        with patch.object(job.subprocess,'Popen') as popen:
            self.assertEqual(job.execute(self.args,self.verifier),1);popen.assert_not_called()
        receipt=json.loads((self.run/'remote-launch-failure.json').read_text())
        self.assertFalse(receipt['verification_completed'])
        self.assertEqual(receipt['kind'],'orderbook_selfplay_v5_launch_failure')

    def test_bootstrap_rejects_old_phase_and_meters_full_pair(self):
        p=deployment();created=datetime.fromisoformat(p['created_at']).timestamp()
        self.assertAlmostEqual(bootstrap.stage_deadline(p),created+p['stage_caps_usd']['admission']/(5.29+.14+522*.1/(28*24))*3600)
        p['phase']='orderbook_pilot_v2'
        with self.assertRaises(ValueError):bootstrap.stage_deadline(p)

    def test_bootstrap_parent_and_worker_are_once_only_and_manifest_bound(self):
        with self.assertRaises(FileNotFoundError):bootstrap.bootstrap_attempt(self.run,worker=True)
        parent=bootstrap.bootstrap_attempt(self.run)
        self.assertEqual(parent['manifest_sha256'],self.expected)
        with self.assertRaises(FileExistsError):bootstrap.bootstrap_attempt(self.run)
        worker=bootstrap.bootstrap_attempt(self.run,worker=True)
        self.assertEqual(worker['parent_intent_sha256'],job.digest(self.run/'bootstrap-intent.json'))
        with self.assertRaises(FileExistsError):bootstrap.bootstrap_attempt(self.run,worker=True)
        write(self.run/'manifest.json',{'changed':True})
        with self.assertRaisesRegex(ValueError,'original once-only'):bootstrap.bootstrap_attempt(self.run,worker=True)


class DispatchTests(unittest.TestCase):
    def test_failed_or_unknown_stage_cannot_repeat_remote_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'deployment';folder.mkdir();run=root/'run';run.mkdir()
            key=root/'fixture-private-path';key.write_text('synthetic key bytes, never used')
            inventory={'manifest_sha256':'a'*64,'archive_sha256':'b'*64}
            with patch.object(dispatch,'prepared',return_value=({'intent':'fixture'}, {}, {})), \
                 patch.object(dispatch,'inventory_for',return_value=inventory), \
                 patch.object(dispatch,'remaining',return_value=10), \
                 patch.object(dispatch,'live_pair',side_effect=TimeoutError('synthetic unknown')) as live:
                with self.assertRaises(TimeoutError):dispatch.stage(folder,run,key)
                first=(folder/'stage-intent.json').read_bytes()
                failure=json.loads((folder/'stage-failure.json').read_text())
                self.assertFalse(failure['retry_allowed'])
                with self.assertRaises(FileExistsError):dispatch.stage(folder,run,key)
                self.assertEqual(live.call_count,1)
                self.assertEqual(first,(folder/'stage-intent.json').read_bytes())

    def test_only_new_remote_paths_and_safe_package_members(self):
        self.assertIn('orderbook_selfplay_v5',dispatch.WRAPPER)
        self.assertIn('orderbook_selfplay_v5',dispatch.SUPERVISOR)
        self.assertIn('orderbook-selfplay-v5',dispatch.REMOTE_VENV)
        for value in ('../budget.json','/tmp/file','.secrets/key','a/../file','a\\file'):
            with self.assertRaises(ValueError):dispatch.safe_member(value)

    def test_hardware_probe_requires_scoped_evidence_disk_not_old_minimum(self):
        plan={**deployment(),'intent':'a'*32,'project':'cardinal-gpu','gpu_disk_gb':512}
        code=dispatch.hardware_code(plan,'fixturepod','b'*64)
        compile(code,'<synthetic remote hardware check>','exec')
        self.assertIn('minimum_total_bytes=460800000000',code)
        self.assertIn('minimum_free_bytes=409600000000',code)
        self.assertIn('disk.total>=minimum_total_bytes and disk.free>=minimum_free_bytes',code)
        with self.assertRaisesRegex(ValueError,'512 GB'):
            dispatch.hardware_code({**plan,'gpu_disk_gb':160},'fixturepod','b'*64)


class PreparedRuntimeTests(unittest.TestCase):
    """Exercise actual preparation/binding with synthetic local model metadata."""
    def setUp(self):
        from scripts.runpod_orderbook_selfplay_v5 import AUTHORIZATION_KIND, AUTHORIZED_SCOPE
        from selfplay.orderbook_selfplay_v5.schedule import selfplay_schedule, ROUNDS
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve();self.run=self.root/'runs/fixture-v5'
        self.preflight=self.root/'preflight';self.model=self.root/'model-inputs'
        self.approval=self.root/'authorization.json';self.planpath=self.root/'plan.json'
        self.geometry={'batch_size':8,'token_width':4096}
        from selfplay.orderbook_selfplay_v5.run import source_hashes
        self.paths=('scripts/cloud/cardinal_guard.py','scripts/runpod_cardinal.py',
                    'scripts/runpod_orderbook_selfplay_v5.py',
                    'scripts/orderbook_selfplay_v5_dispatch.py','scripts/orderbook_selfplay_v5_supervisor.py',
                    'scripts/cloud/bootstrap_orderbook_selfplay_v5.py','scripts/cloud/run_orderbook_selfplay_v5_job.py',
                    *source_hashes())
        for name in self.paths:
            target=self.root/name;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(runtime.ROOT/name,target)
        self.hashes={name:runtime.file_sha(self.root/name) for name in self.paths}
        self.approved={'kind':AUTHORIZATION_KIND,'phase':runtime.STUDY,'authorized':True,
            'scope':AUTHORIZED_SCOPE,'limit_origin':'human_explicit','prior_authorizations_reused':False,
            'authorization_id':'a'*32,'maximum_usd':120.,'maximum_hours':20.,'cumulative_cap_usd':470.,
            'prior_budget_sha256':'b'*64,'stage_caps_usd':deployment()['stage_caps_usd'],
            'deployment':str(self.root/'deployment'),'approved_at':datetime.now(timezone.utc).isoformat(),
            'human_instruction_text':'Synthetic test only; not real authorization.','human_instruction_reference':'fixture'}
        write(self.approval,self.approved)
        self.plan={**deployment(),'intent':'c'*32,'project':'cardinal-gpu','maximum_hours':20.,
            'estimate_usd':20*(5.29+.14+522*.1/(28*24)),'gpu_id':'NVIDIA H200',
            'maximum_gpu_rate_usd_hour':5.29,'maximum_cpu_rate_usd_hour':.14,
            'gpu_disk_gb':512,'guard_disk_gb':10,'protected_export_seconds':1800,
            'gpu_image':'runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404',
            'guard_source_sha256':self.hashes[self.paths[0]],'primitives_sha256':self.hashes[self.paths[1]],
            'controller_sha256':self.hashes[self.paths[2]],'cumulative_cap_usd':470.,'prior_budget_sha256':'b'*64}
        self.plan['human_authorization']={'path':str(self.approval),'sha256':runtime.file_sha(self.approval),
            **{k:self.approved[k] for k in ('authorization_id','scope','maximum_usd','maximum_hours',
                'stage_caps_usd','cumulative_cap_usd','prior_budget_sha256')}}
        write(self.planpath,self.plan)
        for name in ('config.json','tokenizer.json','tokenizer_config.json'):
            write(self.model/'tokenizer'/name,pinned_model.ARCHITECTURE if name=='config.json' else {'synthetic':name})
        model_hashes={name:runtime.file_sha(self.model/'tokenizer'/name)
                      for name in ('config.json','tokenizer.json','tokenizer_config.json')}
        # Tiny synthetic metadata replaces ONLY this new module's payload pin;
        # no pretrained weights, provider call, model inference, or legacy patch.
        payloads={name:(self.model/'tokenizer'/name).read_bytes() for name in model_hashes}
        payloads['model.safetensors']=b'synthetic weight payload; not a real model'
        model_hashes['model.safetensors']=hashlib.sha256(payloads['model.safetensors']).hexdigest()
        fixture_pin={name:(len(data),hashlib.sha256(data).hexdigest(),
                    hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest(),None)
                    for name,data in payloads.items()}
        patcher=patch.object(pinned_model,'PINNED_FILES',fixture_pin)
        patcher.start();self.addCleanup(patcher.stop)
        metadata={'model':runtime.MODEL_REPO,'revision':runtime.MODEL_REVISION,'files':[
            {'name':name,'size':row[0],'sha256':row[1],'git_blob_sha1':row[2]}
            for name,row in fixture_pin.items()]}
        write(self.model/'model-file-sha256.json',model_hashes)
        write(self.model/'model-info.json',metadata)
        write(self.preflight/'implementation-review.json',{'passed':True,'sources':self.hashes,
                                                          'reviewer_identity':'synthetic-reviewer',
                                                          'runtime_geometry':self.geometry})
        write(self.preflight/'schedule.json',selfplay_schedule())
        write(self.preflight/'context-sample.json',{'all_observed_fit':True,'rounds_per_game':ROUNDS,
            'width_limit':4096,'truncation':False,'universal_bound_proven':False,
            'all_supplied_public_fields_losslessly_rendered':True,'maximum_observed_tokens':2500,
            'implementation_sha256':{name:self.hashes[name] for name in ('selfplay/arena/orderbook_v3.py',
                'selfplay/orderbook_selfplay_v5/schedule.py','selfplay/orderbook_selfplay_v5/prompt.py')},
            'tokenizer_sha256':{name:model_hashes[name] for name in ('config.json','tokenizer.json','tokenizer_config.json')}})
        from selfplay.orderbook_selfplay_v5.schedule import digest as schedule_digest
        write(self.preflight/'scenario-separation.json',{'passed':True,'overlap':[],
              'schedule_sha256':schedule_digest(runtime.load(self.preflight/'schedule.json'))})
        write(self.preflight/'context-review.json',{'passed':True,'empirical_coverage_only':True,
            'reviewer_identity':'synthetic-context-reviewer',
            'runtime_overflow_policy':'fail_without_truncation',
            'context_sha256':runtime.file_sha(self.preflight/'context-sample.json'),
            'schedule_sha256':runtime.file_sha(self.preflight/'schedule.json'),
            'split_proof_sha256':runtime.file_sha(self.preflight/'scenario-separation.json')})
        for name,value in (('ROOT',self.root),('sources',lambda:self.hashes)):
            patcher=patch.object(runtime,name,value);patcher.start();self.addCleanup(patcher.stop)

    def prepare(self):
        return runtime.prepare(self.run,self.planpath,self.preflight,self.model,**self.geometry)

    def test_fresh_preparation_binds_sources_inputs_original_clock_and_no_secrets(self):
        manifest=self.prepare();verified,status=runtime.verify_run(self.run)
        self.assertEqual(manifest,verified);self.assertEqual(status['state'],'prepared')
        self.assertEqual(manifest['limits']['deadline_unix'],self.plan['deadline_unix'])
        self.assertEqual(manifest['limits']['started_unix'],datetime.fromisoformat(self.plan['created_at']).timestamp())
        self.assertNotIn('path',manifest['deployment']['human_authorization'])
        self.assertNotIn('guard_secret_path',manifest['deployment'])
        policy=manifest['config']['policy']
        self.assertEqual(policy['model'],pinned_model.MODEL)
        self.assertEqual(policy['revision'],pinned_model.REVISION)
        self.assertNotIn('model_index_sha256',policy)
        self.assertEqual(policy['model_manifest_sha256'],
                         pinned_model.input_identity(runtime.load(self.model/'model-file-sha256.json'))['model_manifest_sha256'])
        self.assertEqual(manifest['inputs']['inputs/human-authorization.json'],runtime.file_sha(self.approval))
        before=(self.run/'manifest.json').read_bytes()
        with self.assertRaises(FileExistsError):self.prepare()
        self.assertEqual(before,(self.run/'manifest.json').read_bytes())

    def test_old_model_metadata_fails_before_creating_new_run(self):
        path=self.model/'model-info.json'
        write(path,{**runtime.load(path),'model':'Qwen/Qwen3-8B'})
        with self.assertRaisesRegex(ValueError,'small-model revision'):self.prepare()
        self.assertFalse(self.run.exists())

    def test_hash_manifest_must_match_authoritative_model_metadata(self):
        path=self.model/'model-file-sha256.json'
        write(path,{**runtime.load(path),'model.safetensors':'0'*64})
        with self.assertRaisesRegex(ValueError,'pinned model file hashes'):self.prepare()
        self.assertFalse(self.run.exists())

    def test_frozen_policy_cannot_change_model_payload_identity(self):
        self.prepare();path=self.run/'manifest.json';manifest=runtime.load(path)
        manifest['config']['policy']['model_manifest_sha256']='0'*64
        write(path,manifest)
        status=runtime.load(self.run/'status.json')
        write(self.run/'status.json',{**status,'manifest_sha256':runtime.file_sha(path)})
        with self.assertRaisesRegex(ValueError,'model payload identity'):runtime.verify_run(self.run)

    def test_missing_independent_review_or_changed_geometry_fails_before_directory(self):
        review=runtime.load(self.preflight/'implementation-review.json')
        write(self.preflight/'implementation-review.json',{**review,'runtime_geometry':{'batch_size':4,'token_width':4096}})
        with self.assertRaisesRegex(ValueError,'implementation review'):self.prepare()
        self.assertFalse(self.run.exists())

    def test_context_claim_cannot_upgrade_sample_to_proven_bound(self):
        path=self.preflight/'context-sample.json'
        write(path,{**runtime.load(path),'universal_bound_proven':True})
        with self.assertRaisesRegex(ValueError,'context sample'):self.prepare()
        self.assertFalse(self.run.exists())

    def test_expired_original_deadline_rejected_without_creating_run(self):
        self.plan['created_at']='2026-01-01T00:00:00+00:00'
        self.plan['deadline_unix']=int(datetime.fromisoformat(self.plan['created_at']).timestamp()+72000)
        write(self.planpath,self.plan)
        with self.assertRaises(TimeoutError):self.prepare()
        self.assertFalse(self.run.exists())

    def test_authorization_or_cap_changes_cannot_be_hidden_in_public_plan(self):
        self.plan['reservation_usd']=121.
        write(self.planpath,self.plan)
        with self.assertRaisesRegex(ValueError,'reservation differs'):self.prepare()
        self.assertFalse(self.run.exists())

    def test_input_and_frozen_source_tampering_rejected(self):
        self.prepare()
        path=self.run/'inputs/schedule.json';original=path.read_bytes();path.write_text('{}')
        with self.assertRaisesRegex(ValueError,'input/artifact changed'):runtime.verify_run(self.run)
        path.write_bytes(original)
        (self.run/'source'/self.paths[-1]).write_text('# changed\n')
        with self.assertRaisesRegex(ValueError,'Frozen source changed'):runtime.verify_run(self.run)

    def test_unrelated_future_source_addition_does_not_invalidate_frozen_run(self):
        self.prepare()
        path=self.root/'selfplay/future_version.py';path.write_text('# Unrelated new preparation\n')
        with patch.object(runtime,'sources',side_effect=AssertionError('Do not redefine the old source universe')):
            _,status=runtime.verify_run(self.run)
        self.assertEqual(status['state'],'prepared')

    def test_symlinked_input_cannot_escape_even_with_matching_content(self):
        self.prepare();path=self.run/'inputs/model-info.json';saved=path.read_bytes()
        external=self.root/'outside.json';external.write_bytes(saved);path.unlink();path.symlink_to(external)
        with self.assertRaisesRegex(ValueError,'Regular frozen file'):runtime.verify_run(self.run)

    def test_native_initialization_failure_is_once_only_and_terminal(self):
        self.prepare()
        from selfplay.orderbook_selfplay_v5 import policy
        with patch.object(runtime.importlib.metadata,'version',side_effect=lambda k:runtime.VERSIONS[k]), \
             patch.object(runtime,'index_model',return_value={'files':runtime.load(self.model/'model-file-sha256.json')}), \
             patch.object(policy,'SelfplayPolicy',side_effect=RuntimeError('Synthetic model initialization failure')) as constructor:
            with self.assertRaises(RuntimeError):runtime.execute(self.run,self.root/'unused-model')
            self.assertEqual(constructor.call_count,1)
            status=runtime.load(self.run/'status.json');self.assertEqual(status['state'],'failed')
            self.assertIn('native-runtime-intent.json',status['artifacts'])
            self.assertIn('native-runtime-failure.json',status['artifacts'])
            with self.assertRaisesRegex(ValueError,'no restart'):runtime.execute(self.run,self.root/'unused-model')
            self.assertEqual(constructor.call_count,1)

    def test_prepared_experiment_uses_original_manifest_and_cannot_resume(self):
        from selfplay.orderbook_selfplay_v5 import run as experiment
        manifest=self.prepare();original=(self.run/'manifest.json').read_bytes()
        actor=SimpleNamespace(role='actor',config=manifest['config']['policy'],base_identity='actor-fixture')
        learner=SimpleNamespace(role='learner',config=manifest['config']['policy'],base_identity='different-fixture')
        with self.assertRaisesRegex(ValueError,'base identity differs'):
            experiment.run_experiment(self.run,actor,learner,manifest['limits'],prepared=True)
        self.assertEqual((self.run/'manifest.json').read_bytes(),original)
        self.assertEqual(runtime.load(self.run/'status.json')['state'],'failed')
        before=(self.run/'execution-intent.json').read_bytes()
        with self.assertRaisesRegex(ValueError,'no resume'):
            experiment.run_experiment(self.run,actor,learner,manifest['limits'],prepared=True)
        self.assertEqual((self.run/'execution-intent.json').read_bytes(),before)

    def test_prepared_experiment_rejects_different_limits_before_attempt(self):
        from selfplay.orderbook_selfplay_v5 import run as experiment
        manifest=self.prepare()
        actor=SimpleNamespace(role='actor',config=manifest['config']['policy'])
        learner=SimpleNamespace(role='learner',config=manifest['config']['policy'])
        limits={**manifest['limits'],'main_cap_usd':manifest['limits']['main_cap_usd']-1}
        with self.assertRaisesRegex(ValueError,'Exact new native prepared'):
            experiment.run_experiment(self.run,actor,learner,limits,prepared=True)
        self.assertFalse((self.run/'execution-intent.json').exists())


if __name__=='__main__':unittest.main()


