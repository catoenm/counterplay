"""Self-play V4 lifecycle tests: temporary files and mocks only; no paid actions."""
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

from scripts import runpod_orderbook_selfplay_v4 as controller
from scripts import orderbook_selfplay_v4_supervisor as supervisor
from scripts import orderbook_selfplay_v4_dispatch as dispatch
from scripts.cloud import bootstrap_orderbook_selfplay_v4 as bootstrap
from scripts.cloud import run_orderbook_selfplay_v4_job as job


class FakeProvider:
    """In-memory provider double; this test module performs no provider calls."""
    key='unused-fixture-key'

    def __init__(self):
        self.rows=[];self.calls=[];self.lose_create_response=False;self.next_cost=.14
        self.delayed_delete=set()

    def pods(self):return self.rows.copy()

    def call(self,method,path,body=None):
        self.calls.append((method,path))
        if method=='POST':
            pod={**body,'id':'testpod'+str(len(self.rows)),'status':'RUNNING','cost':self.next_cost}
            self.rows.append(pod)
            if self.lose_create_response:raise TimeoutError('Synthetic lost response')
            return pod
        pod=next((p for p in self.rows if p['id']==path.rsplit('/',1)[-1]),None)
        if pod is None:raise controller.ProviderError(404)
        if method=='DELETE':
            if pod['id'] not in self.delayed_delete:self.rows.remove(pod)
            return None
        return pod



def write(path, value):
    path.write_text(json.dumps(value))


def deployment():
    return {'phase':'orderbook_selfplay_v4','deadline_unix':time.time()+36000,
        'created_at':datetime.now(timezone.utc).isoformat(),
        'gpu_hourly_rate':5.29,'guard_hourly_rate':.14,'storage_hourly_rate':170*.1/(28*24),
        'other_reserved_cost_usd':0,'stage_caps_usd':{'admission':6.,'comparison':49.,'protected':5.}}


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve();(self.root/'runs').mkdir()
        (self.root/'scripts/cloud').mkdir(parents=True)
        shutil.copyfile(controller.ROOT/'scripts/cloud/cardinal_guard.py',self.root/'scripts/cloud/cardinal_guard.py')
        self.patcher=patch.object(controller,'ROOT',self.root);self.patcher.start();self.addCleanup(self.patcher.stop)
        self.key=self.root/'ssh.pub';self.key.write_text('ssh-ed25519 fixture-public-only')
        self.folder=self.root/'new-deployment';self.approval=self.root/'approval.json'
        self.approved={'kind':controller.AUTHORIZATION_KIND,'phase':'orderbook_selfplay_v4',
            'authorization_id':'a'*32,'authorized':True,'scope':controller.AUTHORIZED_SCOPE,
            'deployment':str(self.folder),'maximum_usd':60.,'maximum_hours':10,
            'limit_origin':'agent_imposed_within_existing_cumulative_cap',
            'cumulative_cap_usd':350,'prior_authorizations_reused':False,
            'approved_at':datetime.now(timezone.utc).isoformat(),
            'human_instruction_reference':'test-fixture-only','human_instruction_text':'Synthetic approval fixture, not real authorization.'}
        write(self.approval,self.approved)
        reservations={controller.ORIGINAL_UNKNOWN_INTENT:{'amount_usd':125.,'state':'reserved','deployment':'untouched'},
                      controller.RECOVERY_INTENT:{'amount_usd':4.,'state':'reserved','deployment':'untouched'}}
        reservations.update({f'prior-{i}':{'amount_usd':9.,'state':'terminated_pending_billing'} for i in range(13)})
        reservations['prior-last']={'amount_usd':43.,'state':'terminated_pending_billing'}
        reservations['prior-unused']={'amount_usd':0.,'state':'released_unused'}
        self.budget={'approved_pilot_cap':350.,'cloud_spend_to_date':0.,'cloud_reserved_usd':289.,
            'cloud_reservations':reservations}
        write(self.root/'budget.json',self.budget)
        p=patch.object(controller,'PRIOR_BUDGET_SHA256',controller.digest(self.root/'budget.json'))
        p.start();self.addCleanup(p.stop)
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
            'amount_usd':60.,'state':'reserved','phase':'orderbook_selfplay_v4',
            'deployment':str(self.folder),'created_at':created,'plan_sha256':plan_sha,
            'authorization_id':approval['authorization_id'],'authorization_sha256':approval['sha256']}
        after['cloud_reserved_usd']+=60.
        proposal={'kind':'orderbook_selfplay_v4_scoped_accounting_proposal_v1',
            'operation':'reserve_selfplay_v4_once','deployment':str(self.folder),'intent':d.plan['intent'],
            'plan_sha256':plan_sha,'authorization_sha256':approval['sha256'],
            'ledger_sha256':controller.ledger_hashes(),'proposed_by':'fixture-proposer','proposed_at':created,
            'budget_before':before,'budget_after':after,'budget_before_sha256':controller.digest(self.root/'budget.json'),
            'budget_after_sha256':hashlib.sha256(controller.budget_bytes(after)).hexdigest()}
        write(self.folder/'scoped-accounting-proposal.json',proposal)
        review={k:proposal[k] for k in ('plan_sha256','authorization_sha256','ledger_sha256',
                                      'budget_before_sha256','budget_after_sha256')}
        review.update(kind='orderbook_selfplay_v4_scoped_accounting_proposal_review_v1',passed=True,
            reviewer_identity='fixture-independent-reviewer',
            proposal_sha256=controller.digest(self.folder/'scoped-accounting-proposal.json'),
            checks={k:True for k in controller.ACCOUNTING_CHECKS})
        write(self.folder/'independent-scoped-accounting-proposal-review.json',review)

    def application_review(self,d):
        applied=controller.load(self.folder/'scoped-accounting-applied.json')
        review={k:applied[k] for k in ('proposal_sha256','proposal_review_sha256','plan_sha256',
            'authorization_sha256','budget_before_sha256','budget_after_sha256','ledger_sha256')}
        review.update(kind='orderbook_selfplay_v4_scoped_accounting_application_review_v1',passed=True,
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
        self.assertEqual(b['cloud_reserved_usd'],349.)
        self.assertAlmostEqual(controller.budget_total(b),349.576147678)
        self.assertEqual(len(b['cloud_reservations']),18)
        for key,value in self.budget['cloud_reservations'].items():self.assertEqual(b['cloud_reservations'][key],value)
        self.assertEqual(b['cloud_reservations'][d.plan['intent']]['authorization_sha256'],controller.digest(self.approval))
        write(self.approval,{**self.approved,'human_instruction_text':'changed'})
        before=(self.root/'budget.json').read_bytes()
        with self.assertRaisesRegex(ValueError,'authorization changed'):d.reserve()
        with self.assertRaisesRegex(ValueError,'authorization changed'):d.create('guard')
        self.assertEqual(before,(self.root/'budget.json').read_bytes());self.assertEqual(self.provider.calls,[])

    def test_approval_identity_cannot_fund_another_intent(self):
        d=self.prepare();b=deepcopy(self.budget)
        b['cloud_reservations'][controller.ORIGINAL_UNKNOWN_INTENT]['authorization_id']=self.approved['authorization_id']
        write(self.root/'budget.json',b);self.propose(d);before=(self.root/'budget.json').read_bytes()
        with patch.object(controller,'PRIOR_BUDGET_SHA256',controller.digest(self.root/'budget.json')):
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
        for cap in (260.,340.):
            b=deepcopy(self.budget);b['approved_pilot_cap']=cap
            write(self.root/'budget.json',b);self.propose(d);before=(self.root/'budget.json').read_bytes()
            with patch.object(controller,'PRIOR_BUDGET_SHA256',controller.digest(self.root/'budget.json')):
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
        self.assertEqual(controller.load(self.root/'budget.json')['cloud_reserved_usd'],349.)

    def test_unknown_guard_create_is_one_post_and_never_retried(self):
        d=self.prepare();self.fund(d);self.provider.lose_create_response=True
        with self.assertRaisesRegex(RuntimeError,'no repeat'):d.create('guard')
        with self.assertRaisesRegex(ValueError,'already attempted'):d.create('guard')
        self.assertEqual(self.provider.calls.count(('POST','/pods')),1)
        self.assertEqual(d.state['roles']['guard']['state'],'create_unknown')
        self.provider.rows=[];d.reconcile()
        self.assertEqual(d.state['roles']['guard']['state'],'create_unknown')

    def test_guard_health_and_finish_use_the_exposed_physical_guard_port(self):
        d=self.prepare();self.fund(d);d.create('guard')
        identifier=d.state['roles']['guard']['pod_id']
        self.assertEqual(d.body('guard')['ports'],['8080/http'])
        health={'intent':d.plan['intent'],'deadline_unix':d.plan['deadline_unix'],
            'source_sha256':d.plan['guard_source_sha256'],'creation_closed':True}
        opener=MagicMock()
        opener.open.return_value.__enter__.side_effect=lambda:io.StringIO(json.dumps(health))
        with patch.object(controller.urllib.request,'build_opener',return_value=opener):
            d.guard_health();d.guard_health(finish=True)
        self.assertEqual([call.args[0].full_url for call in opener.open.call_args_list],
            [f'https://{identifier}-8080.proxy.runpod.net/health',f'https://{identifier}-8080.proxy.runpod.net/finish'])

    def test_unknown_gpu_keeps_guard_and_retains_budget(self):
        d=self.prepare();self.fund(d);d.create('guard')
        d.state['roles']['gpu']={'state':'create_unknown','attempted_at':controller.now()};d.save()
        with self.assertRaisesRegex(ValueError,'creation remains ambiguous'):d.delete('guard')
        self.assertFalse(d.gpu_resolved())
        self.assertFalse(any(method=='DELETE' for method,_ in self.provider.calls))
        self.assertEqual(controller.load(self.root/'budget.json')['cloud_reserved_usd'],349.)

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
        proposal=controller.load(path);proposal['budget_after']['cloud_reservations'][controller.ORIGINAL_UNKNOWN_INTENT]['amount_usd']=0
        proposal['budget_after']['cloud_reserved_usd']=60.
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
        self.assertEqual(controller.load(self.root/'budget.json')['cloud_reserved_usd'],349.)
        before=(self.root/'budget.json').read_bytes()
        with self.assertRaisesRegex(ValueError,'already attempted'):d.reserve()
        with self.assertRaisesRegex(ValueError,'accounting receipt missing'):d.check_reservation()
        self.assertEqual(before,(self.root/'budget.json').read_bytes());self.assertEqual(self.provider.calls,[])

    def test_new_envelope_and_agent_imposed_limits_are_explicit(self):
        d=self.prepare()
        self.assertEqual(d.plan['maximum_hours'],10)
        self.assertEqual(d.plan['reservation_usd'],60)
        self.assertEqual(d.plan['stage_caps_usd'],{'admission':6.,'comparison':49.,'protected':5.})
        self.assertAlmostEqual(d.plan['estimate_usd'],10*(5.29+.14+170*.1/(28*24)))
        self.assertLess(d.plan['estimate_usd'],60)
        self.assertEqual(d.plan['protected_export_seconds'],1800)
        for change in ({'limit_origin':'human_explicit_80'}, {'prior_authorizations_reused':True},
                       {'cumulative_cap_usd':1000}, {'maximum_hours':15}, {'maximum_usd':81}):
            write(self.approval,{**self.approved,**change})
            with self.assertRaisesRegex(ValueError,'authorization scope'):d.check_authorization()

    def test_changed_prior_hash_or_original_unknown_cannot_be_funded(self):
        d=self.prepare();path=self.folder/'scoped-accounting-proposal.json'
        original=controller.load(path);before=(self.root/'budget.json').read_bytes()
        wrong=deepcopy(original);wrong['budget_before_sha256']='f'*64;write(path,wrong)
        with self.assertRaisesRegex(ValueError,'prior budget hash'):d.reserve()
        for identifier in (controller.ORIGINAL_UNKNOWN_INTENT,controller.RECOVERY_INTENT):
            wrong=deepcopy(original);wrong['budget_before']['cloud_reservations'][identifier]['amount_usd']=0
            write(path,wrong)
            with self.assertRaisesRegex(ValueError,'liabilities must remain'):d.reserve()
        self.assertEqual(before,(self.root/'budget.json').read_bytes());self.assertEqual(self.provider.calls,[])

    def test_exact_cleanup_deletes_gpu_before_guard_and_does_not_repeat(self):
        d=self.prepare();self.fund(d);d.create('guard');guard=d.state['roles']['guard']['pod_id']
        self.provider.next_cost=5.29
        health={'ready':True,'guard_pod_id':guard,'last_inventory_unix':time.time()}
        with patch.object(d,'guard_health',return_value=health):d.create('gpu')
        gpu=d.state['roles']['gpu']['pod_id'];d.cleanup_if_needed(force=True)
        deleted=[path for method,path in self.provider.calls if method=='DELETE']
        self.assertEqual(deleted,['/pods/'+gpu,'/pods/'+guard])
        d.cleanup_if_needed(force=True)
        self.assertEqual([path for method,path in self.provider.calls if method=='DELETE'],deleted)
        self.assertTrue(d.gpu_resolved());self.assertEqual(d.state['roles']['guard']['state'],'terminated_confirmed')
        self.assertEqual(controller.load(self.root/'budget.json')['cloud_reserved_usd'],349.)

    def ready_pair(self):
        d=self.prepare();self.fund(d);d.create('guard');guard=d.state['roles']['guard']['pod_id']
        self.provider.next_cost=5.29
        with patch.object(d,'guard_health',return_value={'ready':True,'guard_pod_id':guard,'last_inventory_unix':time.time()}):
            d.create('gpu')
        return d,guard,d.state['roles']['gpu']['pod_id']

    def dispatch_receipts(self,d,phase,*,launched=False,failed=False):
        manifest='b'*64;run='runs/new-v4-fixture';stamp=controller.now()
        write(self.folder/'package-inventory.json',{'kind':'orderbook_selfplay_v4_package_v1',
            'intent':d.plan['intent'],'plan_sha256':d.state['plan_sha256'],'manifest_sha256':manifest,'run':run})
        write(self.folder/(phase+'-intent.json'),{'at':stamp,'intent':d.plan['intent'],
            'manifest_sha256':manifest,'one_attempt_only':True})
        if failed:write(self.folder/(phase+'-failure.json'),{'at':stamp,
            'outcome':phase+'_attempt_failed_or_unknown','retry_allowed':False,'error_type':'SyntheticFailure'})
        if launched:write(self.folder/'remote-launch.json',{'at':stamp,'pid':597,'manifest_sha256':manifest,
            'command':['/workspace/orderbook-selfplay-v4-venv/bin/python','-B','-u',
                'scripts/cloud/run_orderbook_selfplay_v4_job.py','--run','/workspace/selfplay/'+run,
                '--model-dir','/workspace/models/qwen3-8b','--expected-manifest-sha256',manifest]})

    def admission_end(self,d):
        return datetime.fromisoformat(d.plan['created_at']).timestamp()+6/(
            d.plan['gpu_hourly_rate']+d.plan['guard_hourly_rate']+d.plan['storage_hourly_rate'])*3600

    def test_bound_stage_failure_watch_cleans_pair_immediately_without_releasing_hold(self):
        d,guard,gpu=self.ready_pair();self.dispatch_receipts(d,'stage',failed=True)
        before=(self.root/'budget.json').read_bytes()
        with patch.object(controller.time,'sleep',side_effect=AssertionError('One iteration should finish')):
            result=d.watch()
        self.assertEqual(result['state'],'all_identified_resources_terminated')
        self.assertEqual([path for method,path in self.provider.calls if method=='DELETE'],['/pods/'+gpu,'/pods/'+guard])
        self.assertEqual(before,(self.root/'budget.json').read_bytes())
        state=controller.load(self.folder/'state.json')
        self.assertEqual(state['cleanup_trigger']['dispatch_evidence']['bound_failures'][0]['phase'],'stage')

    def test_bound_launch_failure_overrides_success_receipt_without_retry(self):
        d,guard,gpu=self.ready_pair();self.dispatch_receipts(d,'launch',launched=True,failed=True)
        receipts={name:(self.folder/name).read_bytes() for name in ('remote-launch.json','launch-failure.json')}
        d.cleanup_if_needed();d.cleanup_if_needed()
        self.assertEqual([path for method,path in self.provider.calls if method=='DELETE'],['/pods/'+gpu,'/pods/'+guard])
        for name,data in receipts.items():self.assertEqual((self.folder/name).read_bytes(),data)
        with self.assertRaisesRegex(ValueError,'cleanup started'):d.create('gpu')

    def test_unlaunched_pair_cleans_at_admission_cutoff_without_package_receipt(self):
        d,guard,gpu=self.ready_pair()
        with patch.object(controller.time,'time',return_value=self.admission_end(d)-1):d.cleanup_if_needed()
        self.assertFalse(any(method=='DELETE' for method,_ in self.provider.calls))
        with patch.object(controller.time,'time',return_value=self.admission_end(d)+1):d.cleanup_if_needed()
        self.assertEqual([path for method,path in self.provider.calls if method=='DELETE'],['/pods/'+gpu,'/pods/'+guard])
        self.assertTrue(d.state['cleanup_trigger']['prelaunch_admission_expired'])

    def test_exact_remote_launch_receipt_allows_main_work_until_full_deadline(self):
        d,guard,gpu=self.ready_pair();self.dispatch_receipts(d,'launch',launched=True)
        self.assertTrue(d.dispatch_evidence()['valid_remote_launch'])
        with patch.object(controller.time,'time',return_value=self.admission_end(d)+1):d.cleanup_if_needed()
        self.assertFalse(any(method=='DELETE' for method,_ in self.provider.calls))
        with patch.object(controller.time,'time',return_value=d.plan['deadline_unix']+1):d.cleanup_if_needed()
        self.assertEqual([path for method,path in self.provider.calls if method=='DELETE'],['/pods/'+gpu,'/pods/'+guard])

    def test_foreign_failure_and_malformed_launch_cannot_extend_prelaunch_budget(self):
        d,guard,gpu=self.ready_pair();self.dispatch_receipts(d,'launch',launched=True,failed=True)
        intent=controller.load(self.folder/'launch-intent.json');intent['intent']='f'*32
        write(self.folder/'launch-intent.json',intent)
        evidence=d.dispatch_evidence();self.assertFalse(evidence['valid_remote_launch']);self.assertEqual(evidence['bound_failures'],[])
        d.cleanup_if_needed();self.assertFalse(any(method=='DELETE' for method,_ in self.provider.calls))
        self.dispatch_receipts(d,'launch',launched=True,failed=False)
        (self.folder/'launch-failure.json').unlink();(self.folder/'remote-launch.json').write_text('{partial')
        with patch.object(controller.time,'time',return_value=self.admission_end(d)+1):d.cleanup_if_needed()
        self.assertEqual([path for method,path in self.provider.calls if method=='DELETE'],['/pods/'+gpu,'/pods/'+guard])

    def test_prelaunch_expiration_preserves_unknown_gpu_and_live_guard(self):
        d=self.prepare();self.fund(d);d.create('guard')
        d.state['roles']['gpu']={'state':'create_unknown','attempted_at':controller.now()};d.save()
        self.dispatch_receipts(d,'launch',failed=True)
        with patch.object(controller.time,'time',return_value=self.admission_end(d)+1):d.cleanup_if_needed()
        self.assertTrue(d.state['cleanup_started']);self.assertFalse(d.gpu_resolved())
        self.assertEqual(d.state['roles']['gpu']['state'],'create_unknown')
        self.assertFalse(any(method=='DELETE' for method,_ in self.provider.calls))
        self.assertEqual(controller.load(self.root/'budget.json')['cloud_reserved_usd'],349.)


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
        self.assertIn('scripts/cloud/bootstrap_orderbook_selfplay_v4.py',commands[0])
        self.assertIn('selfplay.orderbook_selfplay_v4.run',commands[1])
        for call in popen.call_args_list:self.assertEqual(call.kwargs['env']['PYTHONDONTWRITEBYTECODE'],'1')
        receipt=json.loads((self.run/'remote-exit.json').read_text())
        self.assertEqual(receipt['kind'],'orderbook_selfplay_v4_job_exit')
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
        self.assertEqual(receipt['kind'],'orderbook_selfplay_v4_launch_failure')

    def test_bootstrap_rejects_old_phase_and_meters_full_pair(self):
        p=deployment();created=datetime.fromisoformat(p['created_at']).timestamp()
        self.assertAlmostEqual(bootstrap.stage_deadline(p),created+6/(5.29+.14+170*.1/(28*24))*3600)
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


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name);self.run=root/'run';self.deployment=root/'deployment'
        self.run.mkdir();self.deployment.mkdir()
        self.public={'intent':'fixture','deadline_unix':1000,'phase':'orderbook_selfplay_v4'}
        write(self.deployment/'plan.json',self.public);write(self.run/'deployment.json',self.public)
        write(self.run/'manifest.json',{'fixture':True});self.expected=job.digest(self.run/'manifest.json')
        self.args=SimpleNamespace(run=self.run,deployment=self.deployment,remote_run='/workspace/fixture',host='fixture',port=22,user='root')
        p=patch.object(supervisor,'public_deployment',side_effect=lambda x:x);p.start();self.addCleanup(p.stop)
        p=patch.object(supervisor,'verify_run',return_value=({}, {'manifest_sha256':self.expected,'state':'complete','artifacts':{}}))
        self.verifier=p.start();self.addCleanup(p.stop);self.origin=supervisor.capture_origin(self.args)

    def receipt(self):
        start={'kind':'orderbook_selfplay_v4_job_attempt','manifest_sha256':self.expected,'attempt_id':'fixed-attempt'}
        write(self.run/'remote-job-start.json',start)
        receipt={'manifest_sha256':self.expected,'attempt_id':'fixed-attempt',
            'start_sha256':job.digest(self.run/'remote-job-start.json'),'exit_code':0,
            'verification_completed':True,'observed_manifest_sha256':job.digest(self.run/'manifest.json'),
            'kind':'orderbook_selfplay_v4_job_exit','phase':'orderbook_selfplay_v4'}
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
        self.assertIn('orderbook_selfplay_v4',dispatch.WRAPPER)
        self.assertIn('orderbook_selfplay_v4',dispatch.SUPERVISOR)
        self.assertIn('orderbook-selfplay-v4',dispatch.REMOTE_VENV)
        for value in ('../budget.json','/tmp/file','.secrets/key','a/../file','a\\file'):
            with self.assertRaises(ValueError):dispatch.safe_member(value)


class PhysicalGuardTests(unittest.TestCase):
    """Exercise the actual remote guard with an in-memory provider and clock."""
    def fixture(self):
        provider=FakeProvider();intent='a'*32;clock=[1000.]
        for identifier,role in (('guard','guard'),('gpu','gpu'),('foreign','gpu')):
            wanted=intent if identifier!='foreign' else 'b'*32
            provider.rows.append({'id':identifier,'name':f'selfplay-cardinal-{wanted}-{role}',
                'env':{'SELFPLAY_PROJECT':controller.PROJECT,'SELFPLAY_INTENT':wanted,'SELFPLAY_ROLE':role}})
        class API:
            def inventory(self):return provider.pods()
            def request(self,method,path):
                try:return (204 if method=='DELETE' else 200),provider.call(method,path)
                except controller.ProviderError as error:return error.status,None
        guard=controller.Guard(API(),intent,'guard',clock[0]+10*3600,'x'*40,'f'*64,clock=lambda:clock[0])
        return provider,guard,clock

    def test_actual_guard_stops_exact_gpu_at_ten_hours_and_keeps_foreign_resource(self):
        provider,guard,clock=self.fixture();guard.tick()
        self.assertTrue(guard.health()['ready'])
        clock[0]=guard.deadline-1;guard.tick()
        self.assertFalse(any(method=='DELETE' for method,_ in provider.calls))
        clock[0]=guard.deadline;guard.tick()
        self.assertEqual([p['id'] for p in provider.rows],['guard','foreign'])
        clock[0]+=15;guard.tick();clock[0]+=30;guard.tick()
        self.assertEqual([p['id'] for p in provider.rows],['foreign'])
        self.assertEqual([path for method,path in provider.calls if method=='DELETE'],['/pods/gpu','/pods/guard'])

    def test_unknown_gpu_at_deadline_keeps_guard_until_explicit_creation_closure(self):
        provider,guard,clock=self.fixture();provider.rows=[p for p in provider.rows if p['id']!='gpu']
        clock[0]=guard.deadline;guard.tick();clock[0]+=60;guard.tick()
        self.assertFalse(any(method=='DELETE' for method,_ in provider.calls))
        self.assertFalse(guard.health()['self_delete_requested'])
        guard.finish({'intent':guard.intent,'creation_closed':True})
        guard.tick();clock[0]+=30;guard.tick()
        self.assertEqual([path for method,path in provider.calls if method=='DELETE'],['/pods/guard'])

    def test_provider_delete_acceptance_without_404_keeps_protection(self):
        provider,guard,clock=self.fixture();provider.delayed_delete.add('gpu')
        clock[0]=guard.deadline;guard.tick();clock[0]+=60;guard.tick()
        self.assertFalse(guard.health()['self_delete_requested'])
        self.assertNotIn('gpu',guard.health()['confirmed_404_gpu_ids'])
        self.assertTrue(all(path=='/pods/gpu' for method,path in provider.calls if method=='DELETE'))


if __name__=='__main__':unittest.main()
