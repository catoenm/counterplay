"""Phase A lifecycle tests: temporary files and mocks only; no paid actions."""
from copy import deepcopy
from datetime import datetime, timezone
import io
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

from scripts import runpod_orderbook_learning_v1 as controller
from scripts import orderbook_learning_v1_supervisor as supervisor
from scripts.cloud import bootstrap_orderbook_learning_v1 as bootstrap
from scripts.cloud import run_orderbook_learning_v1_job as job
from tests.test_runpod_cardinal import FakeProvider


def write(path, value):
    path.write_text(json.dumps(value))


def deployment():
    return {'phase':'orderbook_learning_v1','deadline_unix':time.time()+25200,
        'created_at':datetime.now(timezone.utc).isoformat(),
        'gpu_hourly_rate':5.29,'guard_hourly_rate':.14,'storage_hourly_rate':170*.1/(28*24),
        'other_reserved_cost_usd':0,'stage_caps_usd':{'admission':6.,'comparison':34.,'protected':5.}}


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve();(self.root/'runs').mkdir()
        (self.root/'scripts/cloud').mkdir(parents=True)
        shutil.copyfile(controller.ROOT/'scripts/cloud/cardinal_guard.py',self.root/'scripts/cloud/cardinal_guard.py')
        self.patcher=patch.object(controller,'ROOT',self.root);self.patcher.start();self.addCleanup(self.patcher.stop)
        self.key=self.root/'ssh.pub';self.key.write_text('ssh-ed25519 fixture-public-only')
        self.folder=self.root/'new-deployment';self.approval=self.root/'approval.json'
        self.approved={'kind':controller.AUTHORIZATION_KIND,'phase':'orderbook_learning_v1',
            'authorization_id':'a'*32,'authorized':True,'scope':controller.AUTHORIZED_SCOPE,
            'deployment':str(self.folder),'maximum_usd':45.,'maximum_hours':7,
            'approved_at':datetime.now(timezone.utc).isoformat(),
            'human_instruction_reference':'test-fixture-only','human_instruction_text':'Synthetic approval fixture, not real authorization.'}
        write(self.approval,self.approved)
        self.budget={'approved_pilot_cap':350.,'cloud_spend_to_date':0.,'cloud_reserved_usd':255.,
            'cloud_reservations':{'old-unresolved':{'amount_usd':255.,'state':'reserved','deployment':'untouched'}}}
        write(self.root/'budget.json',self.budget)
        for i in range(8):
            write(self.root/f'runs/fixture-{i}-ledger.json',{'requests':{'call':{
                'state':'interrupted_unknown','reserved_usd':.576147678/8}}})
        self.provider=FakeProvider();self.provider.next_cost=.14

    def prepare(self):
        controller.prepare(self.folder,self.key,authorization_receipt=self.approval)
        d=controller.Deployment(self.folder,self.provider)
        self.propose(d)
        return d

    def propose(self,d):
        before=controller.load(self.root/'budget.json');after=deepcopy(before)
        created=controller.now();approval=d.plan['human_authorization'];plan_sha=controller.digest(self.folder/'plan.json')
        after['cloud_reservations'][d.plan['intent']]={
            'amount_usd':45.,'state':'reserved','phase':'orderbook_learning_v1',
            'deployment':str(self.folder),'created_at':created,'plan_sha256':plan_sha,
            'authorization_id':approval['authorization_id'],'authorization_sha256':approval['sha256']}
        after['cloud_reserved_usd']+=45.
        proposal={'kind':'orderbook_learning_v1_scoped_accounting_proposal_v1',
            'operation':'reserve_phase_a_once','deployment':str(self.folder),'intent':d.plan['intent'],
            'plan_sha256':plan_sha,'authorization_sha256':approval['sha256'],
            'ledger_sha256':controller.ledger_hashes(),'proposed_by':'fixture-proposer','proposed_at':created,
            'budget_before':before,'budget_after':after,'budget_before_sha256':controller.digest(self.root/'budget.json'),
            'budget_after_sha256':hashlib.sha256(controller.budget_bytes(after)).hexdigest()}
        write(self.folder/'scoped-accounting-proposal.json',proposal)
        review={k:proposal[k] for k in ('plan_sha256','authorization_sha256','ledger_sha256',
                                      'budget_before_sha256','budget_after_sha256')}
        review.update(kind='orderbook_learning_v1_scoped_accounting_proposal_review_v1',passed=True,
            reviewer_identity='fixture-independent-reviewer',
            proposal_sha256=controller.digest(self.folder/'scoped-accounting-proposal.json'),
            checks={k:True for k in controller.ACCOUNTING_CHECKS})
        write(self.folder/'independent-scoped-accounting-proposal-review.json',review)

    def application_review(self,d):
        applied=controller.load(self.folder/'scoped-accounting-applied.json')
        review={k:applied[k] for k in ('proposal_sha256','proposal_review_sha256','plan_sha256',
            'authorization_sha256','budget_before_sha256','budget_after_sha256','ledger_sha256')}
        review.update(kind='orderbook_learning_v1_scoped_accounting_application_review_v1',passed=True,
            reviewer_identity='fixture-independent-application-reviewer',
            applied_sha256=controller.digest(self.folder/'scoped-accounting-applied.json'),
            checks={k:True for k in controller.ACCOUNTING_CHECKS})
        write(self.folder/'independent-scoped-accounting-application-review.json',review)

    def fund(self,d):
        d.reserve();self.application_review(d)

    def test_no_approval_or_proposal_cannot_prepare_or_write_secrets(self):
        with self.assertRaisesRegex(ValueError,'human authorization'):
            controller.prepare(self.folder,self.key)
        for change in ({'authorized':False},{'phase':'orderbook_pilot_v2'},
                       {'maximum_usd':90},{'scope':'selfplay'}, {'deployment':str(self.root/'other')}):
            write(self.approval,{**self.approved,**change})
            with self.assertRaisesRegex(ValueError,'authorization scope'):
                controller.prepare(self.folder,self.key,authorization_receipt=self.approval)
        self.assertFalse(self.folder.exists());self.assertFalse((self.root/'.secrets').exists())
        self.assertEqual(self.provider.calls,[]);self.assertEqual(controller.load(self.root/'budget.json'),self.budget)

    def test_approval_is_bound_funding_once_and_unknown_liabilities_unchanged(self):
        d=self.prepare();self.assertEqual(controller.load(self.root/'budget.json'),self.budget)
        self.assertFalse(d.state['reservation_applied']);self.assertEqual(self.provider.calls,[])
        d.reserve();d.reserve();b=controller.load(self.root/'budget.json')
        self.assertEqual(b['cloud_reserved_usd'],300.)
        self.assertAlmostEqual(controller.budget_total(b),300.576147678)
        self.assertEqual(b['cloud_reservations']['old-unresolved'],self.budget['cloud_reservations']['old-unresolved'])
        self.assertEqual(b['cloud_reservations'][d.plan['intent']]['authorization_sha256'],controller.digest(self.approval))
        write(self.approval,{**self.approved,'human_instruction_text':'changed'})
        before=(self.root/'budget.json').read_bytes()
        with self.assertRaisesRegex(ValueError,'authorization changed'):d.reserve()
        with self.assertRaisesRegex(ValueError,'authorization changed'):d.create('guard')
        self.assertEqual(before,(self.root/'budget.json').read_bytes());self.assertEqual(self.provider.calls,[])

    def test_approval_identity_cannot_fund_another_intent(self):
        d=self.prepare();b=deepcopy(self.budget)
        b['cloud_reservations']['old-unresolved']['authorization_id']=self.approved['authorization_id']
        write(self.root/'budget.json',b);self.propose(d);before=(self.root/'budget.json').read_bytes()
        with self.assertRaisesRegex(ValueError,'already consumed'):d.reserve()
        self.assertEqual(before,(self.root/'budget.json').read_bytes())

    def test_old_phase_wrong_deadline_and_missing_ledger_rejected(self):
        d=self.prepare()
        for change in ({'phase':'orderbook_pilot_v2'},{'phase':'orderbook_pilot'},
                       {'deadline_unix':d.plan['deadline_unix']+1},{'human_authorization':{}}):
            with self.assertRaises(ValueError):controller.validate({**d.plan,**change})
        (self.root/'runs/fixture-0-ledger.json').unlink();before=(self.root/'budget.json').read_bytes()
        with self.assertRaisesRegex(ValueError,'eight original'):d.reserve()
        self.assertEqual(before,(self.root/'budget.json').read_bytes());self.assertEqual(self.provider.calls,[])

    def test_cumulative_ceiling_keeps_original_unknown_liabilities(self):
        d=self.prepare()
        for cap,held in ((280.,255.),(1000.,316.)):
            b=deepcopy(self.budget);b['approved_pilot_cap']=cap;b['cloud_reserved_usd']=held
            b['cloud_reservations']['old-unresolved']['amount_usd']=held
            write(self.root/'budget.json',b);self.propose(d);before=(self.root/'budget.json').read_bytes()
            with self.assertRaisesRegex(ValueError,'cap'):d.reserve()
            self.assertEqual(before,(self.root/'budget.json').read_bytes())
        self.assertEqual(self.provider.calls,[])

    def test_revoked_or_missing_approval_does_not_block_exact_cleanup(self):
        d=self.prepare();self.fund(d);d.create('guard');self.approval.unlink()
        # Cleanup must remain possible even though a further paid action is denied.
        reopened=controller.Deployment(self.folder,self.provider)
        with self.assertRaisesRegex(ValueError,'authorization receipt'):reopened.create('gpu')
        reopened.delete('guard')
        self.assertEqual(reopened.state['roles']['guard']['state'],'terminated_confirmed')
        self.assertEqual(controller.load(self.root/'budget.json')['cloud_reserved_usd'],300.)

    def test_unknown_guard_create_is_one_post_and_never_retried(self):
        d=self.prepare();self.fund(d);self.provider.lose_create_response=True
        with self.assertRaisesRegex(RuntimeError,'no repeat'):d.create('guard')
        with self.assertRaisesRegex(ValueError,'already attempted'):d.create('guard')
        self.assertEqual(self.provider.calls.count(('POST','/pods')),1)
        self.assertEqual(d.state['roles']['guard']['state'],'create_unknown')
        self.provider.rows=[];d.reconcile()
        self.assertEqual(d.state['roles']['guard']['state'],'create_unknown')

    def test_unknown_gpu_keeps_guard_and_retains_budget(self):
        d=self.prepare();self.fund(d);d.create('guard')
        d.state['roles']['gpu']={'state':'create_unknown','attempted_at':controller.now()};d.save()
        with self.assertRaisesRegex(ValueError,'creation remains ambiguous'):d.delete('guard')
        self.assertFalse(d.gpu_resolved())
        self.assertFalse(any(method=='DELETE' for method,_ in self.provider.calls))
        self.assertEqual(controller.load(self.root/'budget.json')['cloud_reserved_usd'],300.)

    def test_http_failure_status_body_is_durable_redacted_and_once_only(self):
        d=self.prepare();self.fund(d);token=controller.load(d.plan['guard_secret_path'])['token']
        secret='rpa_fixture-private-key';body=json.dumps({'code':'NO_STOCK','error':secret+' '+token}).encode()
        opener=MagicMock();opener.open.side_effect=urllib.error.HTTPError('https://fixture',503,'unavailable',{},io.BytesIO(body))
        d.client=controller.Client(secret,self.folder/'provider-errors',opener)
        with self.assertRaisesRegex(RuntimeError,'no repeat'):d.create('guard')
        receipt=d.state['roles']['guard']['provider_error'];self.assertEqual(receipt['http_status'],503)
        self.assertIn('NO_STOCK',receipt['redacted_body'])
        saved=(self.folder/'state.json').read_text()+next((self.folder/'provider-errors').glob('*.json')).read_text()
        self.assertNotIn(secret,saved);self.assertNotIn(token,saved)
        with self.assertRaisesRegex(ValueError,'already attempted'):d.create('guard')
        self.assertEqual(opener.open.call_count,1)

    def test_funding_requires_independent_proposal_review_before_any_write(self):
        d=self.prepare();path=self.folder/'independent-scoped-accounting-proposal-review.json'
        original=controller.load(path);before=(self.root/'budget.json').read_bytes()
        for change in ({'passed':False},{'reviewer_identity':'fixture-proposer'},
                       {'reviewer_identity':controller.ACCOUNTING_APPLIER},
                       {'proposal_sha256':'0'*64},{'checks':{}}):
            write(path,{**original,**change})
            with self.assertRaisesRegex(ValueError,'Independent scoped accounting proposal review'):d.reserve()
            self.assertEqual(before,(self.root/'budget.json').read_bytes())
        path.unlink()
        with self.assertRaisesRegex(ValueError,'accounting receipt missing'):d.reserve()
        self.assertFalse((self.folder/'scoped-accounting-application-intent.json').exists())
        self.assertEqual(self.provider.calls,[])

    def test_scoped_proposal_cannot_release_or_modify_any_old_hold(self):
        d=self.prepare();path=self.folder/'scoped-accounting-proposal.json'
        proposal=controller.load(path);proposal['budget_after']['cloud_reservations']['old-unresolved']['amount_usd']=0
        proposal['budget_after']['cloud_reserved_usd']=45.
        write(path,proposal);before=(self.root/'budget.json').read_bytes()
        with self.assertRaisesRegex(ValueError,'all prior liabilities must remain'):d.reserve()
        self.assertEqual(before,(self.root/'budget.json').read_bytes())
        self.assertFalse((self.folder/'scoped-accounting-application-intent.json').exists())

    def test_changed_budget_or_ledger_invalidates_review_before_funding(self):
        d=self.prepare();before=(self.root/'budget.json').read_bytes()
        changed=deepcopy(self.budget);changed['new_unreviewed_field']=True;write(self.root/'budget.json',changed)
        with self.assertRaisesRegex(ValueError,'Current budget differs'):d.reserve()
        self.assertEqual(controller.load(self.root/'budget.json'),changed)
        (self.root/'budget.json').write_bytes(before)
        ledger=self.root/'runs/fixture-0-ledger.json';ledger.write_text(ledger.read_text()+'\n')
        with self.assertRaisesRegex(ValueError,'proposal identity or ledgers differ'):d.reserve()
        self.assertEqual(before,(self.root/'budget.json').read_bytes())
        self.assertFalse((self.folder/'scoped-accounting-application-intent.json').exists())

    def test_application_review_is_required_before_provider_create(self):
        d=self.prepare();d.reserve()
        with self.assertRaisesRegex(ValueError,'application-review.json'):d.create('guard')
        self.assertEqual(self.provider.calls,[])
        self.application_review(d)
        path=self.folder/'independent-scoped-accounting-application-review.json';original=controller.load(path)
        for change in ({'passed':False},{'reviewer_identity':controller.ACCOUNTING_APPLIER},
                       {'reviewer_identity':'fixture-proposer'},{'applied_sha256':'0'*64},
                       {'checks':{}}):
            write(path,{**original,**change})
            with self.assertRaisesRegex(ValueError,'Independent scoped accounting application review'):d.create('guard')
            self.assertEqual(self.provider.calls,[])
        write(path,original);d.check_reservation()
        self.assertEqual(self.provider.calls,[])

    def test_accounting_receipts_are_immutable_and_second_reserve_is_read_only_for_budget(self):
        d=self.prepare();self.fund(d)
        names=('scoped-accounting-application-intent.json','scoped-accounting-applied.json')
        originals={name:(self.folder/name).read_bytes() for name in names}
        before=(self.root/'budget.json').read_bytes();d.reserve();d.check_reservation()
        self.assertEqual(before,(self.root/'budget.json').read_bytes())
        for name in names:
            with self.assertRaises(FileExistsError):controller.immutable_json(self.folder/name,{'overwritten':True})
            self.assertEqual(originals[name],(self.folder/name).read_bytes())

    def test_ambiguous_accounting_application_is_not_reapplied_or_used_for_create(self):
        d=self.prepare();original=controller.immutable_json
        def fail_applied(path,value):
            if Path(path).name=='scoped-accounting-applied.json':raise OSError('Synthetic receipt failure after funding')
            return original(path,value)
        with patch.object(controller,'immutable_json',side_effect=fail_applied):
            with self.assertRaisesRegex(OSError,'receipt failure'):d.reserve()
        self.assertEqual(controller.load(self.root/'budget.json')['cloud_reserved_usd'],300.)
        before=(self.root/'budget.json').read_bytes()
        with self.assertRaisesRegex(ValueError,'already attempted'):d.reserve()
        with self.assertRaisesRegex(ValueError,'accounting receipt missing'):d.check_reservation()
        self.assertEqual(before,(self.root/'budget.json').read_bytes());self.assertEqual(self.provider.calls,[])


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
        self.assertIn('scripts/cloud/bootstrap_orderbook_learning_v1.py',commands[0])
        self.assertIn('selfplay.orderbook_learning_v1.run',commands[1])
        for call in popen.call_args_list:self.assertEqual(call.kwargs['env']['PYTHONDONTWRITEBYTECODE'],'1')
        receipt=json.loads((self.run/'remote-exit.json').read_text())
        self.assertEqual(receipt['kind'],'orderbook_learning_v1_job_exit')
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
        self.assertEqual(receipt['kind'],'orderbook_learning_v1_launch_failure')

    def test_bootstrap_rejects_old_phase_and_meters_full_pair(self):
        p=deployment();created=datetime.fromisoformat(p['created_at']).timestamp()
        self.assertAlmostEqual(bootstrap.stage_deadline(p),created+6/(5.29+.14+170*.1/(28*24))*3600)
        p['phase']='orderbook_pilot_v2'
        with self.assertRaises(ValueError):bootstrap.stage_deadline(p)


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name);self.run=root/'run';self.deployment=root/'deployment'
        self.run.mkdir();self.deployment.mkdir()
        self.public={'intent':'fixture','deadline_unix':1000,'phase':'orderbook_learning_v1'}
        write(self.deployment/'plan.json',self.public);write(self.run/'deployment.json',self.public)
        write(self.run/'manifest.json',{'fixture':True});self.expected=job.digest(self.run/'manifest.json')
        self.args=SimpleNamespace(run=self.run,deployment=self.deployment,remote_run='/workspace/fixture',host='fixture',port=22,user='root')
        p=patch.object(supervisor,'public_deployment',side_effect=lambda x:x);p.start();self.addCleanup(p.stop)
        p=patch.object(supervisor,'verify_run',return_value=({}, {'manifest_sha256':self.expected,'state':'complete','artifacts':{}}))
        self.verifier=p.start();self.addCleanup(p.stop);self.origin=supervisor.capture_origin(self.args)

    def receipt(self):
        start={'kind':'orderbook_learning_v1_job_attempt','manifest_sha256':self.expected,'attempt_id':'fixed-attempt'}
        write(self.run/'remote-job-start.json',start)
        receipt={'manifest_sha256':self.expected,'attempt_id':'fixed-attempt',
            'start_sha256':job.digest(self.run/'remote-job-start.json'),'exit_code':0,
            'verification_completed':True,'observed_manifest_sha256':job.digest(self.run/'manifest.json'),
            'kind':'orderbook_learning_v1_job_exit','phase':'orderbook_learning_v1'}
        write(self.run/'remote-exit.json',receipt)
        return receipt

    def test_origin_and_exit_bind_new_phase_manifest_and_attempt(self):
        receipt=self.receipt();result=supervisor.verify_receipt(self.args,self.origin)
        self.assertTrue(result['scientific_artifacts_verified']);self.assertEqual(result['study_state'],'complete')
        for change in ({'kind':'orderbook_pilot_v2_job_exit'},{'phase':'orderbook_pilot_v2'},
                       {'attempt_id':'another'},{'manifest_sha256':'f'*64}):
            write(self.run/'remote-exit.json',{**receipt,**change})
            with self.assertRaises(ValueError):supervisor.verify_receipt(self.args,self.origin)

    def test_old_start_kind_and_nonterminal_zero_exit_rejected(self):
        receipt=self.receipt();start=json.loads((self.run/'remote-job-start.json').read_text())
        write(self.run/'remote-job-start.json',{**start,'kind':'orderbook_pilot_v2_job_attempt'})
        write(self.run/'remote-exit.json',{**receipt,'start_sha256':job.digest(self.run/'remote-job-start.json')})
        with self.assertRaisesRegex(ValueError,'receipt/start'):supervisor.verify_receipt(self.args,self.origin)
        self.receipt();self.verifier.return_value=({}, {'manifest_sha256':self.expected,'state':'running','artifacts':{}})
        with self.assertRaisesRegex(ValueError,'terminal'):supervisor.verify_receipt(self.args,self.origin)

    def test_changed_endpoint_or_deployment_cannot_rebind_saved_origin(self):
        self.receipt();self.args.host='different'
        with self.assertRaisesRegex(ValueError,'origin cannot change'):supervisor.capture_origin(self.args)
        write(self.run/'deployment.json',{**self.public,'intent':'other'})
        with self.assertRaisesRegex(ValueError,'another deployment'):supervisor.verify_receipt(self.args,self.origin)


if __name__=='__main__':unittest.main()
