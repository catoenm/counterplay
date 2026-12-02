"""One explicitly authorized orderbook-selfplay-v5 lease; no import-time actions.

This controller owns its operations. It imports only pure legacy primitives; it
never instantiates or dispatches the previous controller. Creates are durable
single attempts. Uncertain creation retains both protection and liability.
"""
from __future__ import annotations
import argparse
import base64
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import runpod_cardinal as primitives
from scripts.cloud.cardinal_guard import Guard
from scripts.runpod_pilot import ledger_commitment, finite_money
atomic_json,digest,load=primitives.atomic_json,primitives.digest,primitives.load
lock,now,pod_id,identity,matches=primitives.lock,primitives.now,primitives.pod_id,primitives.identity,primitives.matches
NoRedirect,ProviderError=primitives.NoRedirect,primitives.ProviderError
API,PROJECT=primitives.API,primitives.PROJECT
ORIGINAL_UNKNOWN_INTENT='30f7647634854202be7aa07b37bdd25b'
RECOVERY_INTENT='ae425d54fc204b6e96750bbfd66733a5'
STORAGE_RATE=522*.10/(28*24)
AUTHORIZATION_KIND='orderbook_selfplay_v5_human_authorization_v1'
AUTHORIZED_SCOPE='four_llm_public_memory_selfplay_v5_only'
ACCOUNTING_APPLIER='orderbook_selfplay_v5_controller'
ACCOUNTING_CHECKS=('exact_scoped_addition','prior_liabilities_preserved',
    'all_eight_ledgers_unchanged','authorized_cumulative_cap','original_unknown_fully_retained')


def budget_bytes(value):
    """Match the existing atomic budget serializer exactly."""
    return (json.dumps(value,indent=2,allow_nan=False)+'\n').encode()


def immutable_json(path,value):
    path=Path(path);temporary=path.with_name('.'+path.name+'.'+uuid.uuid4().hex)
    try:
        with temporary.open('x') as stream:
            stream.write(budget_bytes(value).decode());stream.flush();os.fsync(stream.fileno())
        os.link(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def ledger_hashes():
    paths=sorted((ROOT/'runs').glob('*ledger.json'))
    if len(paths)!=8:raise ValueError('All eight original API ledgers are required')
    if any(p.is_symlink() or not p.is_file() for p in paths):raise ValueError('Regular ledger files required')
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def accounting_document(folder,name):
    path=Path(folder)/name
    if path.is_symlink() or not path.is_file():raise ValueError('Required immutable accounting receipt missing: '+name)
    raw=path.read_bytes()
    return json.loads(raw),hashlib.sha256(raw).hexdigest()


def explicit_envelope(value):
    """No historical study supplies a spending limit or execution window."""
    names=('maximum_usd','maximum_hours','cumulative_cap_usd')
    for name in names:
        number=value.get(name)
        if type(number) not in (int,float) or not math.isfinite(number) or number<=0:
            raise ValueError('Explicit positive authorization envelope required: '+name)
    if not .5 < value['maximum_hours'] <= 24:
        raise ValueError('Authorized hours must cover cleanup and fit the reviewed 24-hour guard')
    caps=value.get('stage_caps_usd')
    if not isinstance(caps,dict) or set(caps)!={'admission','comparison','protected'}:
        raise ValueError('All three explicit stage caps are required')
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in caps.values()):
        raise ValueError('Explicit positive stage caps are required')
    if sum(caps.values())>value['maximum_usd']+1e-9:
        raise ValueError('Stage caps exceed the authorized reservation')
    if value['maximum_usd']>value['cumulative_cap_usd']:
        raise ValueError('Reservation exceeds authorized cumulative cap')
    if re.fullmatch('[0-9a-f]{64}',str(value.get('prior_budget_sha256',''))) is None:
        raise ValueError('Exact prior budget hash required for this new authorization')
    return {name:value[name] for name in (*names,'stage_caps_usd','prior_budget_sha256')}


def human_authorization(receipt_path,folder):
    """Bind a separately recorded human instruction and its explicit limits.

    This validates receipt bytes and scope, not the author's authenticity. It
    never generates an approval or borrows a prior study's cap or deadline.
    """
    if receipt_path is None:raise ValueError('Explicit scoped human authorization receipt required')
    path=Path(receipt_path);folder=Path(folder).resolve()
    if path.is_symlink() or not path.is_file():raise ValueError('Regular human authorization receipt required')
    path=path.resolve();receipt=load(path)
    if (receipt.get('kind')!=AUTHORIZATION_KIND or receipt.get('phase')!='orderbook_selfplay_v5'
            or receipt.get('authorized') is not True or receipt.get('scope')!=AUTHORIZED_SCOPE
            or receipt.get('limit_origin')!='human_explicit'
            or receipt.get('prior_authorizations_reused') is not False
            or receipt.get('deployment')!=str(folder)):
        raise ValueError('Human authorization scope or deployment differs')
    envelope=explicit_envelope(receipt)
    if re.fullmatch('[0-9a-f]{32}',str(receipt.get('authorization_id',''))) is None:
        raise ValueError('Human authorization identity required')
    if any(not isinstance(receipt.get(key),str) or not receipt[key].strip()
           for key in ('human_instruction_reference','human_instruction_text','approved_at')):
        raise ValueError('Original human approval reference and text required')
    if datetime.fromisoformat(receipt['approved_at']).tzinfo is None:
        raise ValueError('Timezone-aware human approval timestamp required')
    return {'path':str(path),'sha256':digest(path),'authorization_id':receipt['authorization_id'],
            'scope':AUTHORIZED_SCOPE,**envelope}


def redact_error(raw, sensitive):
    """Preserve a bounded diagnostic body, never reflected request credentials."""
    def string(value):
        for secret in sorted(set(sensitive),key=len,reverse=True):
            if secret:value=value.replace(secret,'[REDACTED]')
        value=re.sub(r'(?i)(bearer\s+)[^\s\"<>]+',r'\1[REDACTED]',value)
        value=re.sub(r'(?i)\b(?:rpa_|sk-or-v1-|sk-)[A-Za-z0-9_-]+','[REDACTED]',value)
        return value
    def clean(value):
        if isinstance(value,dict):
            return {string(str(k)):('[REDACTED]' if re.search(r'(?i)authorization|api.?key|secret|token|password|environment|^env$|headers|request|source_b64',str(k)) else clean(v)) for k,v in value.items()}
        if isinstance(value,list):return [clean(v) for v in value]
        return string(value) if isinstance(value,str) else value
    text=raw.decode('utf-8',errors='replace')
    try:return json.dumps(clean(json.loads(text)),sort_keys=True,ensure_ascii=True)[:4096]
    except (ValueError,RecursionError):return string(text)[:4096]


class RecordedProviderError(ProviderError):
    def __init__(self,status,receipt):
        super().__init__(status);self.receipt=receipt


class Client:
    def __init__(self,key=None,receipt_dir=None,opener=None):
        self._key=key;self.receipt_dir=Path(receipt_dir) if receipt_dir else None
        self.opener=opener or urllib.request.build_opener(NoRedirect)
        self.sensitive=set()

    @property
    def key(self):
        if self._key is None:self._key=primitives.api_key('RUNPOD_API_KEY')
        return self._key

    def call(self,method,path,body=None):
        if not path.startswith('/pods') or '://' in path:raise ValueError('Only scoped pod endpoints supported')
        self.sensitive.add(self.key)
        if body is not None:
            # Redact every environment value, including the guard token/source,
            # even when an HTTP error reflects it under a different JSON key.
            self.sensitive.update(str(v) for v in body.get('env',{}).values())
        data=json.dumps(body).encode() if body is not None else None
        request=urllib.request.Request(API+path,data=data,method=method,
            headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json'})
        try:
            with self.opener.open(request,timeout=45) as response:
                raw=response.read();return json.loads(raw) if raw else None
        except urllib.error.HTTPError as error:
            raw=error.read(65537);truncated=len(raw)>65536;raw=raw[:65536]
            receipt={'at':now(),'method':method,'path':path,'http_status':error.code,
                'captured_body_bytes':len(raw),'body_truncated':truncated,
                'captured_body_sha256':hashlib.sha256(raw).hexdigest(),
                'redacted_body':('[Oversized body withheld: truncation could split a reflected credential]'
                    if truncated else redact_error(raw,self.sensitive))}
            if self.receipt_dir:
                self.receipt_dir.mkdir(parents=True,exist_ok=True)
                target=self.receipt_dir/(uuid.uuid4().hex+'.json')
                with target.open('x') as stream:json.dump(receipt,stream,sort_keys=True,allow_nan=False)
                receipt['receipt_path']=str(target)
            raise RecordedProviderError(error.code,receipt) from None

    def pods(self):
        rows=[];cursor=None;seen=set()
        for _ in range(100):
            query={'includeClusterPods':'true'}
            if cursor:query['cursor']=cursor
            page=self.call('GET','/pods?'+urllib.parse.urlencode(query))
            if not isinstance(page.get('pods'),list):raise ValueError('Invalid inventory rows')
            rows.extend(page['pods']);pagination=page['pagination']
            if pagination['hasNextPage'] is False:return rows
            cursor=pagination['nextCursor']
            if not isinstance(cursor,str) or not cursor or cursor in seen:raise ValueError('Invalid inventory pagination')
            seen.add(cursor)
        raise ValueError('Inventory pagination exceeded bounded limit')


def validate(plan):
    approval=plan.get('human_authorization',{})
    if not isinstance(approval,dict):raise ValueError('Bound human authorization required')
    envelope=explicit_envelope(approval)
    if (plan.get('phase')!='orderbook_selfplay_v5' or plan.get('project')!=PROJECT
            or plan.get('maximum_hours')!=envelope['maximum_hours']
            or plan.get('reservation_usd')!=envelope['maximum_usd']
            or plan.get('cumulative_cap_usd')!=envelope['cumulative_cap_usd']
            or plan.get('prior_budget_sha256')!=envelope['prior_budget_sha256']
            or plan.get('stage_caps_usd')!=envelope['stage_caps_usd']
            or plan.get('protected_export_seconds')!=1800
            or plan.get('gpu_id')!='NVIDIA H200'
            or plan.get('cpu_id')!='cpu5c' or plan.get('cpu_vcpu')!=4
            or (plan.get('gpu_disk_gb'),plan.get('guard_disk_gb'))!=(512,10)
            or plan.get('maximum_cpu_rate_usd_hour')!=.14):
        raise ValueError('Orderbook lease envelope differs')
    if not isinstance(plan.get('intent'),str) or re.fullmatch('[0-9a-f]{32}',plan['intent']) is None:
        raise ValueError('Invalid lease identity')
    rate=finite_money(plan['maximum_gpu_rate_usd_hour'])
    if not 0<rate<=5.29:raise ValueError('GPU rate ceiling differs')
    created=datetime.fromisoformat(plan['created_at'])
    if created.tzinfo is None:raise ValueError('Timezone-aware creation required')
    deadline=plan['deadline_unix'];seconds=envelope['maximum_hours']*3600
    if (type(deadline) not in (int,float) or not math.isfinite(deadline) or int(deadline)!=deadline
            or not seconds-1<deadline-created.timestamp()<=seconds):
        raise ValueError('Initial immutable deadline differs')
    if (plan.get('gpu_hourly_rate')!=rate or plan.get('guard_hourly_rate')!=.14
            or plan.get('storage_hourly_rate')!=STORAGE_RATE or plan.get('other_reserved_cost_usd')!=0
            or plan.get('gpu_image')!='runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404'
            or plan.get('guard_image')!='python:3.12-slim'):
        raise ValueError('Reviewed tariff/image identity differs')
    hourly=rate+.14+STORAGE_RATE;estimate=hourly*envelope['maximum_hours']
    if (abs(finite_money(plan['estimate_usd'])-estimate)>1e-9
            or estimate>envelope['maximum_usd']+1e-9
            or envelope['stage_caps_usd']['protected']+.000000001<hourly*.5):
        raise ValueError('Estimate and protected allowance exceed reservation')
    if (plan['guard_source_sha256']!=digest(ROOT/'scripts/cloud/cardinal_guard.py')
            or plan['primitives_sha256']!=digest(Path(primitives.__file__))
            or plan['controller_sha256']!=digest(Path(__file__))):
        raise ValueError('Reviewed lifecycle source changed')
    if not Path(plan['guard_secret_path']).is_absolute():raise ValueError('Absolute private token path required')
    if (approval.get('scope')!=AUTHORIZED_SCOPE
            or not Path(approval.get('path','')).is_absolute()
            or re.fullmatch('[0-9a-f]{64}',str(approval.get('sha256',''))) is None
            or re.fullmatch('[0-9a-f]{32}',str(approval.get('authorization_id',''))) is None):
        raise ValueError('Bound human authorization required')


def prepare(folder,ssh_public_key,gpu_id='NVIDIA H200',gpu_rate=5.29,*,authorization_receipt=None):
    """First write only. Call immediately before allocation, not during coding."""
    folder=Path(folder).resolve()
    if folder.exists():raise FileExistsError('New deployment directory required')
    approval=human_authorization(authorization_receipt,folder)
    public=Path(ssh_public_key).read_text().strip()
    if not public.startswith('ssh-ed25519 ') or '\n' in public:raise ValueError('Project Ed25519 public key required')
    created=time.time();intent=uuid.uuid4().hex
    private=ROOT/'.secrets/cardinal-gpu'/intent;secret_file=private/'guard.json'
    plan={'intent':intent,'phase':'orderbook_selfplay_v5','project':PROJECT,'human_authorization':approval,
        'created_at':datetime.fromtimestamp(created,timezone.utc).isoformat(),
        'deadline_unix':math.floor(created+approval['maximum_hours']*3600),
        'maximum_hours':approval['maximum_hours'],'reservation_usd':approval['maximum_usd'],
        'cumulative_cap_usd':approval['cumulative_cap_usd'],'prior_budget_sha256':approval['prior_budget_sha256'],
        'stage_caps_usd':dict(approval['stage_caps_usd']),'protected_export_seconds':1800,
        'gpu_id':gpu_id,'maximum_gpu_rate_usd_hour':gpu_rate,'maximum_cpu_rate_usd_hour':.14,
        'gpu_hourly_rate':gpu_rate,'guard_hourly_rate':.14,'storage_hourly_rate':STORAGE_RATE,
        'other_reserved_cost_usd':0.,'estimate_usd':(gpu_rate+.14+STORAGE_RATE)*approval['maximum_hours'],
        'cpu_id':'cpu5c','cpu_vcpu':4,'gpu_disk_gb':512,'guard_disk_gb':10,
        'gpu_image':'runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404','guard_image':'python:3.12-slim',
        'ssh_public_key':public,'guard_secret_path':str(secret_file),
        'guard_source_sha256':digest(ROOT/'scripts/cloud/cardinal_guard.py'),
        'primitives_sha256':digest(Path(primitives.__file__)),'controller_sha256':digest(Path(__file__)),
        'cleanup':'Independent exact-identity deadline guard and local backup; unknown creates retain protection/liability. Provider API outages are not a billing cap.'}
    validate(plan)
    Guard(None,intent,'offline-preparation-check',plan['deadline_unix'],'x'*40,plan['guard_source_sha256'],clock=lambda:created)
    folder.mkdir(parents=True);private.mkdir(parents=True,mode=0o700);os.chmod(private,0o700)
    fd=os.open(secret_file,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w') as stream:json.dump({'token':secrets.token_urlsafe(40)},stream)
    atomic_json(folder/'plan.json',plan)
    atomic_json(folder/'state.json',{'plan_sha256':digest(folder/'plan.json'),'created_at':now(),
        'reservation_applied':False,'roles':{},'events':[]})
    return {'deployment':str(folder),'intent':intent,'deadline_unix':plan['deadline_unix'],
        'reservation_usd':approval['maximum_usd'],'estimate_usd':plan['estimate_usd'],'actual_guard_constructor_passed':True}


def budget_total(budget):
    held=finite_money(budget.get('cloud_reserved_usd',0));listed=0.
    for row in budget.get('cloud_reservations',{}).values():
        amount=finite_money(row['amount_usd'])
        if row['state'] in ('reserved','terminated_pending_billing'):listed+=amount
        elif amount:raise ValueError('Unknown outstanding reservation state')
    if abs(held-listed)>1e-8:raise ValueError('Aggregate reserved liability differs')
    ledgers=sorted((ROOT/'runs').glob('*ledger.json'))
    if len(ledgers)!=8:
        raise ValueError('All eight original API ledgers are required for cumulative accounting')
    return finite_money(budget.get('cloud_spend_to_date',0))+held+sum(
        ledger_commitment(load(p)) for p in ledgers)


class Deployment:
    def __init__(self,folder,client=None):
        self.folder=Path(folder).resolve();self.plan=load(self.folder/'plan.json');self.state=load(self.folder/'state.json')
        if self.state['plan_sha256']!=digest(self.folder/'plan.json'):raise ValueError('Deployment plan changed')
        validate(self.plan)
        self.client=client or Client(receipt_dir=self.folder/'provider-errors')

    def save(self):
        self.state['updated_at']=now();atomic_json(self.folder/'state.json',self.state)

    def check_authorization(self):
        recorded=self.plan['human_authorization']
        if human_authorization(recorded['path'],self.folder)!=recorded:
            raise ValueError('Bound human authorization changed')

    def accounting_proposal(self):
        proposal,proposal_sha=accounting_document(self.folder,'scoped-accounting-proposal.json')
        review,review_sha=accounting_document(self.folder,'independent-scoped-accounting-proposal-review.json')
        approval=self.plan['human_authorization'];intent=self.plan['intent']
        plan_sha=digest(self.folder/'plan.json');ledgers=ledger_hashes()
        if (proposal.get('kind')!='orderbook_selfplay_v5_scoped_accounting_proposal_v1'
                or proposal.get('operation')!='reserve_selfplay_v5_once'
                or proposal.get('deployment')!=str(self.folder) or proposal.get('intent')!=intent
                or proposal.get('plan_sha256')!=plan_sha
                or proposal.get('authorization_sha256')!=approval['sha256']
                or proposal.get('ledger_sha256')!=ledgers
                or not isinstance(proposal.get('proposed_by'),str) or not proposal['proposed_by'].strip()):
            raise ValueError('Scoped accounting proposal identity or ledgers differ')
        created=datetime.fromisoformat(proposal['proposed_at'])
        if created.tzinfo is None:raise ValueError('Timezone-aware accounting proposal required')
        before=proposal['budget_before'];after=proposal['budget_after']
        records=before.get('cloud_reservations',{})
        if proposal.get('budget_before_sha256')!=self.plan['prior_budget_sha256']:
            raise ValueError('Original prior budget hash must remain fully retained before this scoped addition')
        for identifier,amount in ((ORIGINAL_UNKNOWN_INTENT,125.),(RECOVERY_INTENT,4.)):
            row=records.get(identifier,{})
            if row.get('amount_usd')!=amount or row.get('state')!='reserved':
                raise ValueError('Original unknown and recovery liabilities must remain fully retained')
        if intent in records:raise ValueError('Scoped funding proposal cannot repeat an existing intent')
        if any(row.get('authorization_id')==approval['authorization_id'] for row in records.values()):
            raise ValueError('Human authorization already consumed by another intent')
        expected=deepcopy(before)
        expected.setdefault('cloud_reservations',{})[intent]={
            'amount_usd':self.plan['reservation_usd'],'state':'reserved','phase':'orderbook_selfplay_v5',
            'deployment':str(self.folder),'created_at':proposal['proposed_at'],'plan_sha256':plan_sha,
            'authorization_id':approval['authorization_id'],'authorization_sha256':approval['sha256']}
        expected['cloud_reserved_usd']=finite_money(before.get('cloud_reserved_usd',0))+self.plan['reservation_usd']
        old_cap=finite_money(before['approved_pilot_cap'])
        if self.plan['cumulative_cap_usd']<old_cap:
            raise ValueError('Scoped funding cannot reduce the existing cumulative cap')
        expected['approved_pilot_cap']=self.plan['cumulative_cap_usd']
        if after!=expected:raise ValueError('Accounting may only append the authorized V5 hold, aggregate and explicit cap; all prior liabilities must remain')
        after_sha=hashlib.sha256(budget_bytes(after)).hexdigest()
        if (proposal.get('budget_after_sha256')!=after_sha
                or re.fullmatch('[0-9a-f]{64}',str(proposal.get('budget_before_sha256',''))) is None):
            raise ValueError('Scoped before/after budget hashes differ')
        if (abs(budget_total(after)-budget_total(before)-self.plan['reservation_usd'])>1e-8
                or budget_total(after)>self.plan['cumulative_cap_usd']+1e-9):
            raise ValueError('Cumulative cap would be exceeded')
        binding={'proposal_sha256':proposal_sha,'plan_sha256':plan_sha,
                 'authorization_sha256':approval['sha256'],'budget_before_sha256':proposal['budget_before_sha256'],
                 'budget_after_sha256':after_sha,'ledger_sha256':ledgers}
        reviewer=review.get('reviewer_identity')
        if (review.get('kind')!='orderbook_selfplay_v5_scoped_accounting_proposal_review_v1'
                or review.get('passed') is not True
                or not isinstance(reviewer,str) or not reviewer.strip()
                or reviewer in (proposal['proposed_by'],ACCOUNTING_APPLIER)
                or any(review.get(k)!=v for k,v in binding.items())
                or any(review.get('checks',{}).get(k) is not True for k in ACCOUNTING_CHECKS)):
            raise ValueError('Independent scoped accounting proposal review required')
        return proposal,review,{**binding,'proposal_review_sha256':review_sha}

    def accounting_applied(self,budget,require_review=True):
        proposal,proposal_review,binding=self.accounting_proposal()
        applied,applied_sha=accounting_document(self.folder,'scoped-accounting-applied.json')
        intent,intent_sha=accounting_document(self.folder,'scoped-accounting-application-intent.json')
        expected={'kind':'orderbook_selfplay_v5_scoped_accounting_application_intent_v1',
                  'deployment':str(self.folder),'intent':self.plan['intent'],'applied_by':ACCOUNTING_APPLIER,
                  **binding}
        if (any(intent.get(k)!=v for k,v in expected.items())
                or applied.get('kind')!='orderbook_selfplay_v5_scoped_accounting_applied_v1'
                or applied.get('application_intent_sha256')!=intent_sha
                or applied.get('applied_by')!=ACCOUNTING_APPLIER
                or any(applied.get(k)!=v for k,v in binding.items())
                or applied.get('deployment')!=str(self.folder) or applied.get('intent')!=self.plan['intent']
                or applied.get('prior_liabilities_preserved') is not True
                or budget!=proposal['budget_after'] or digest(ROOT/'budget.json')!=binding['budget_after_sha256']):
            raise ValueError('Applied accounting receipt or exact budget differs; no retry')
        if require_review:
            review,_=accounting_document(self.folder,'independent-scoped-accounting-application-review.json')
            reviewer=review.get('reviewer_identity')
            if (review.get('kind')!='orderbook_selfplay_v5_scoped_accounting_application_review_v1'
                    or review.get('passed') is not True or review.get('applied_sha256')!=applied_sha
                    or not isinstance(reviewer,str) or not reviewer.strip()
                    or reviewer in (proposal['proposed_by'],ACCOUNTING_APPLIER)
                    or any(review.get(k)!=v for k,v in binding.items())
                    or any(review.get('checks',{}).get(k) is not True for k in ACCOUNTING_CHECKS)):
                raise ValueError('Independent scoped accounting application review required before paid operations')
        return applied

    def check_reservation(self):
        self.check_authorization()
        with lock(ROOT/'runs/external-budget.lock'):
            budget=load(ROOT/'budget.json');row=budget.get('cloud_reservations',{}).get(self.plan['intent'],{})
            if (row.get('amount_usd')!=self.plan['reservation_usd'] or row.get('state')!='reserved'
                    or row.get('deployment')!=str(self.folder) or row.get('phase')!='orderbook_selfplay_v5'
                    or row.get('plan_sha256')!=digest(self.folder/'plan.json')
                    or row.get('authorization_sha256')!=self.plan['human_authorization']['sha256']
                    or row.get('authorization_id')!=self.plan['human_authorization']['authorization_id']):
                raise ValueError('Exact orderbook reservation required')
            if budget_total(budget)>min(self.plan['cumulative_cap_usd'],finite_money(budget['approved_pilot_cap']))+1e-9:
                raise ValueError('Current cumulative cap exceeded')
            self.accounting_applied(budget,require_review=True)

    def reserve(self):
        self.check_authorization()
        with lock(ROOT/'runs/external-budget.lock'):
            budget=load(ROOT/'budget.json')
            if (self.folder/'scoped-accounting-applied.json').exists():
                self.accounting_applied(budget,require_review=False)
            else:
                if (self.folder/'scoped-accounting-application-intent.json').exists():
                    raise ValueError('Accounting application already attempted without a completed receipt; no retry')
                proposal,review,binding=self.accounting_proposal()
                if budget!=proposal['budget_before'] or digest(ROOT/'budget.json')!=binding['budget_before_sha256']:
                    raise ValueError('Current budget differs from the independently reviewed proposal')
                intent={'kind':'orderbook_selfplay_v5_scoped_accounting_application_intent_v1',
                    'deployment':str(self.folder),'intent':self.plan['intent'],'applied_by':ACCOUNTING_APPLIER,
                    **binding,'attempted_at':now()}
                target=self.folder/'scoped-accounting-application-intent.json'
                immutable_json(target,intent)
                atomic_json(ROOT/'budget.json',proposal['budget_after'])
                if digest(ROOT/'budget.json')!=binding['budget_after_sha256'] or ledger_hashes()!=binding['ledger_sha256']:
                    raise ValueError('Accounting application differs from proposal; retain liabilities and do not retry')
                immutable_json(self.folder/'scoped-accounting-applied.json',{
                    'kind':'orderbook_selfplay_v5_scoped_accounting_applied_v1',
                    'deployment':str(self.folder),'intent':self.plan['intent'],'applied_by':ACCOUNTING_APPLIER,
                    **binding,'application_intent_sha256':digest(target),
                    'prior_liabilities_preserved':True,'applied_at':now()})
                budget=proposal['budget_after']
        self.state['reservation_applied']=True;self.save()
        return {'reserved_usd':self.plan['reservation_usd'],'cumulative_commitment_usd':budget_total(budget),
                'old_liabilities_unchanged':True,'independent_application_review_required_before_create':True}

    def body(self, role):
        p = self.plan
        env = {"SELFPLAY_PROJECT": PROJECT, "SELFPLAY_INTENT": p["intent"], "SELFPLAY_ROLE": role}
        body = {"name": f"selfplay-cardinal-{p['intent']}-{role}", "cloud": "SECURE",
                "env": env, "mounts": {}, "startJupyter": False}
        if role == "guard":
            guard = ROOT / "scripts/cloud/cardinal_guard.py"
            if digest(guard) != p["guard_source_sha256"]:
                raise ValueError("Guard source changed after review")
            env.update(RUNPOD_API_KEY=self.client.key,
                SELFPLAY_GUARD_TOKEN=load(p["guard_secret_path"])["token"],
                SELFPLAY_GUARD_SHA256=p["guard_source_sha256"],
                SELFPLAY_DEADLINE_UNIX=str(p["deadline_unix"]),
                SELFPLAY_GUARD_SOURCE_B64=base64.b64encode(guard.read_bytes()).decode())
            boot = "import os,base64; p='/tmp/cardinal_guard.py'; open(p,'wb').write(base64.b64decode(os.environ['SELFPLAY_GUARD_SOURCE_B64'])); os.execv('/usr/local/bin/python',['python','-u',p])"
            body.update(image=p["guard_image"], cpu={"id": p["cpu_id"], "vcpuCount": p["cpu_vcpu"]},
                disk=p["guard_disk_gb"], ports=["8080/http"], entrypoint=["python", "-u", "-c"], cmd=[boot])
        elif role == "gpu":
            env["PUBLIC_KEY"] = p["ssh_public_key"]
            body.update(image=p["gpu_image"], gpu={"id": p["gpu_id"], "count": 1, "minCudaVersion": "12.8"},
                        disk=p["gpu_disk_gb"], ports=["22/tcp"], startSsh=True)
        else:
            raise ValueError("Unknown deployment role")
        return body

    def guard_health(self, finish=False):
        if finish and not self.gpu_resolved():
            raise ValueError('Cannot finish guard protection while GPU creation or deletion remains unresolved')
        row = self.state["roles"].get("guard", {})
        pod_id = row.get("pod_id")
        if not pod_id:
            raise ValueError("Guard has not been identified")
        token = load(self.plan["guard_secret_path"])["token"]
        payload = json.dumps({"intent": self.plan["intent"], "creation_closed": True}).encode() if finish else None
        request = urllib.request.Request(f"https://{pod_id}-8080.proxy.runpod.net/" + ("finish" if finish else "health"),
            data=payload, headers={"X-Guard-Token": token, "Content-Type": "application/json",
                                  "User-Agent": "Mozilla/5.0"})
        with urllib.request.build_opener(NoRedirect).open(request, timeout=20) as response:
            health = json.load(response)
        if health.get("intent") != self.plan["intent"] or health.get("deadline_unix") != self.plan["deadline_unix"] or health.get("source_sha256") != self.plan["guard_source_sha256"]:
            raise ValueError("Guard readiness identity differs")
        if finish:
            if health.get("creation_closed") is not True:
                raise ValueError("Guard did not acknowledge creation closure")
            self.state["creation_closed"] = True
        self.state["guard_health"] = health
        self.state["guard_checked_at_unix"] = time.time()
        self.save()
        return health

    def create(self, role):
        self.check_reservation()
        if not self.state["reservation_applied"]:
            raise ValueError("Reserve before any create")
        if self.state.get("creation_closed") or self.state.get("cleanup_started"):
            raise ValueError("Creation has been explicitly closed or cleanup started")
        if role in self.state["roles"]:
            raise ValueError("Create already attempted; use read-only reconciliation")
        if time.time() > self.plan["deadline_unix"] - 1800:
            raise ValueError("Insufficient time left in the fixed rental window")
        admission_end=datetime.fromisoformat(self.plan['created_at']).timestamp()+self.plan['stage_caps_usd']['admission']/(
            self.plan['gpu_hourly_rate']+self.plan['guard_hourly_rate']+self.plan['storage_hourly_rate'])*3600
        if time.time()>=admission_end:
            raise ValueError('Conservative admission budget exhausted before create')
        if role == "gpu":
            health = self.guard_health()
            if (health.get("ready") is not True
                    or health.get("guard_pod_id") != self.state["roles"]["guard"]["pod_id"]
                    or health.get("finish_requested") or health.get("self_delete_requested")
                    or health.get("creation_closed") or health.get("duplicate_intent_anomaly")
                    or not isinstance(health.get("last_inventory_unix"), (int, float))
                    or not 0 <= time.time()-health["last_inventory_unix"] < 60):
                raise ValueError("Independent guard is not freshly armed and ready")
            self.reconcile()
            guard = self.state["roles"].get("guard", {})
            if guard.get("state") != "identified" or guard.get("rate_within_plan") is not True or guard.get("duplicate_intent_anomaly"):
                self.cleanup_if_needed(force=True)
                raise ValueError("Guard cost or unique identity is unverified; GPU creation blocked")
        body = self.body(role)
        request_hash = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        self.state["roles"][role] = {"state": "create_attempted", "request_sha256": request_hash, "attempted_at": now()}
        self.save()  # Durable before exactly one POST.
        try:
            pod = self.client.call("POST", "/pods", body)
            if isinstance(pod, dict) and "pod" in pod:
                pod = pod["pod"]
            if not matches(pod, self.plan["intent"], role):
                raise ValueError("Created response identity is not the requested project role")
            self.state["roles"][role].update(state="identified", pod_id=pod_id(pod["id"]), latest=identity(pod))
        except Exception as error:
            self.state["roles"][role].update(state="create_unknown", error_type=type(error).__name__,
                provider_error=getattr(error, "receipt", None))
            self.save()
            raise RuntimeError("Create outcome requires read-only reconciliation; no repeat POST") from None
        self.save()
        self.reconcile()
        self.cleanup_if_needed()
        return {"intent": self.plan["intent"], "roles": self.state["roles"]}

    def watch(self):
        """Independent local backup; no creates, no unattended reservation release."""
        while True:
            try:
                with lock(self.folder / "deployment.lock"):
                    current = Deployment(self.folder, self.client)
                    current.reconcile()
                    current.cleanup_if_needed()
                    guard = current.state["roles"].get("guard", {})
                    if guard.get("state") == "terminated_confirmed" and current.gpu_resolved():
                        return {"state": "all_identified_resources_terminated", "reservation_retained": True}
            except Exception as error:
                print(json.dumps({"at": now(), "watch_error_type": type(error).__name__}), flush=True)
            time.sleep(30)

    def rate(self, pod, role):
        value = pod.get("cost")
        verified = type(value) in (int, float) and math.isfinite(value) and value >= 0
        maximum = self.plan["maximum_gpu_rate_usd_hour" if role == "gpu" else "maximum_cpu_rate_usd_hour"]
        disk = self.plan["gpu_disk_gb" if role == "gpu" else "guard_disk_gb"] * .10 / (28*24)
        return {"verified": verified, "within_plan": verified and value <= maximum + disk + 1e-6}

    def reconcile(self):
        """Read every page and directly confirm every previously observed ID."""
        pods = self.client.pods()
        for role in ("guard", "gpu"):
            found = {pod_id(p["id"]): p for p in pods if matches(p, self.plan["intent"], role)}
            if role not in self.state["roles"] and not found:
                continue
            row = self.state["roles"].setdefault(role, {"state": "discovered_by_exact_intent"})
            known = set(row.get("known_ids", [])) | set(row.get("matching_ids", [])) | set(found)
            if row.get("pod_id"): known.add(row["pod_id"])
            absent = set()
            for identifier in sorted(known - set(found)):
                try:
                    p = self.client.call("GET", "/pods/" + pod_id(identifier))
                    if not matches(p, self.plan["intent"], role) or p.get("id") != identifier:
                        raise ValueError("Previously identified deletion identity changed")
                    found[identifier] = p
                except ProviderError as error:
                    if error.status != 404: raise
                    absent.add(identifier)
            row.update(known_ids=sorted(known), matching_ids=sorted(found), confirmed_404_ids=sorted(absent))
            row["duplicate_intent_anomaly"] = row.get("duplicate_intent_anomaly", False) or len(known)>1
            if found:
                rates = {identifier:self.rate(p, role) for identifier,p in found.items()}
                row.update(rate_checks=rates, rate_verified=all(r["verified"] for r in rates.values()),
                           rate_within_plan=all(r["within_plan"] for r in rates.values()))
                if len(found)>1:
                    row.update(state="ambiguous_multiple", latest_by_id={i:identity(p) for i,p in found.items()})
                else:
                    identifier,p = next(iter(found.items()))
                    row.update(state="identified", pod_id=identifier, latest=identity(p))
            elif known and absent == known:
                row.update(state="terminated_confirmed", confirmed_at=now())
            else:
                row["inventory_no_match_at"] = now()
                if self.state.get("creation_closed"):
                    row["creation_closed_without_resolution"] = True
        self.save()
        return {"intent": self.plan["intent"], "roles": self.state["roles"]}

    def gpu_resolved(self):
        row = self.state["roles"].get("gpu")
        if row is None: return True  # No create was ever attempted or discovered.
        if row.get("matching_ids"): return False
        known = set(row.get("known_ids", []))
        if known and set(row.get("confirmed_404_ids", [])) == known:
            return True
        # A human/local finish closes future dispatch; it cannot prove the
        # outcome of a POST whose provider ID has never been observed.
        return False

    def dispatch_evidence(self):
        """Read local dispatch receipts; never infer launch from an intent alone.

        Failure receipts are bound through their adjacent once-only intent and
        the package's exact plan/manifest identity. Invalid or partial receipts
        cannot extend the prelaunch admission window.
        """
        def document(name):
            path=self.folder/name
            try:
                if path.is_symlink() or not path.is_file():return None
                value=load(path)
                return value if isinstance(value,dict) else None
            except (OSError,ValueError):return None
        def timestamp(value):
            try:
                parsed=datetime.fromisoformat(value)
                return parsed.timestamp() if parsed.tzinfo is not None else None
            except (TypeError,ValueError,OverflowError):return None
        result={'valid_remote_launch':False,'bound_failures':[]}
        package=document('package-inventory.json')
        if (package is None or package.get('kind')!='orderbook_selfplay_v5_package_v1'
                or package.get('intent')!=self.plan['intent']
                or package.get('plan_sha256')!=self.state['plan_sha256']
                or re.fullmatch('[0-9a-f]{64}',str(package.get('manifest_sha256',''))) is None):return result
        run=package.get('run')
        if not isinstance(run,str):return result
        relative=Path(run)
        if relative.is_absolute() or '..' in relative.parts or len(relative.parts)<2 or relative.parts[0]!='runs':return result
        created=datetime.fromisoformat(self.plan['created_at']).timestamp()
        for phase in ('stage','launch'):
            intent=document(phase+'-intent.json')
            if (intent is None or intent.get('intent')!=self.plan['intent']
                    or intent.get('manifest_sha256')!=package['manifest_sha256']
                    or intent.get('one_attempt_only') is not True):continue
            intent_at=timestamp(intent.get('at'))
            if intent_at is None or not created<=intent_at<=self.plan['deadline_unix']:continue
            failure=document(phase+'-failure.json')
            failure_at=timestamp(failure.get('at')) if failure else None
            if (failure is not None and failure.get('outcome')==phase+'_attempt_failed_or_unknown'
                    and failure.get('retry_allowed') is False and failure_at is not None and failure_at>=intent_at):
                result['bound_failures'].append({'phase':phase,
                    'failure_sha256':digest(self.folder/(phase+'-failure.json')),
                    'intent_sha256':digest(self.folder/(phase+'-intent.json')),
                    'package_sha256':digest(self.folder/'package-inventory.json')})
            if phase!='launch':continue
            launched=document('remote-launch.json')
            launched_at=timestamp(launched.get('at')) if launched else None
            expected=['/workspace/orderbook-selfplay-v5-venv/bin/python','-B','-u',
                'scripts/cloud/run_orderbook_selfplay_v5_job.py','--run','/workspace/selfplay/'+run,
                '--model-dir','/workspace/models/qwen3-8b','--expected-manifest-sha256',package['manifest_sha256']]
            if (launched is not None and launched.get('manifest_sha256')==package['manifest_sha256']
                    and launched.get('command')==expected and type(launched.get('pid')) is int and launched['pid']>1
                    and launched_at is not None and launched_at>=intent_at):
                result['valid_remote_launch']=True
                result['remote_launch_sha256']=digest(self.folder/'remote-launch.json')
        return result

    def cleanup_if_needed(self, force=False):
        active = [r for r in self.state["roles"].values() if r.get("matching_ids")]
        unsafe = any(r.get("rate_within_plan") is not True or r.get("duplicate_intent_anomaly") for r in active)
        dispatch=self.dispatch_evidence()
        admission_end=datetime.fromisoformat(self.plan['created_at']).timestamp()+self.plan['stage_caps_usd']['admission']/(
            self.plan['gpu_hourly_rate']+self.plan['guard_hourly_rate']+self.plan['storage_hourly_rate'])*3600
        expired_prelaunch=time.time()>=admission_end and not dispatch['valid_remote_launch']
        if not (force or unsafe or self.state.get("cleanup_started") or dispatch['bound_failures']
                or expired_prelaunch or time.time() >= self.plan["deadline_unix"]): return
        if 'cleanup_trigger' not in self.state:
            self.state['cleanup_trigger']={'at':now(),'forced':bool(force),'unsafe_resource':unsafe,
                'prelaunch_admission_expired':expired_prelaunch,'dispatch_evidence':dispatch,
                'deadline_expired':time.time()>=self.plan['deadline_unix']}
        # Cleanup permanently forbids later creates. Neither an explicit finish
        # nor an empty inventory resolves a never-observed unknown POST.
        self.state["cleanup_started"] = True
        self.save()
        gpu = self.state["roles"].get("gpu", {})
        if gpu.get("known_ids") and not self.gpu_resolved(): self.delete("gpu")
        guard=self.state["roles"].get("guard",{})
        if self.gpu_resolved() and guard.get("known_ids") and guard.get("state")!='terminated_confirmed':
            self.delete("guard")

    def delete(self, role):
        self.reconcile()
        if role == "guard" and not self.gpu_resolved():
            raise ValueError("Guard protection required while GPU is live or creation remains ambiguous")
        row = self.state["roles"].get(role, {})
        identifiers = row.get("known_ids", [])
        if not identifiers: raise ValueError("No exact identified project resource to delete")
        for identifier in identifiers:
            identifier = pod_id(identifier)
            try:
                p = self.client.call("GET", "/pods/" + identifier)
                if not matches(p, self.plan["intent"], role) or p.get("id") != identifier:
                    raise ValueError("Deletion identity does not match this project")
                self.client.call("DELETE", "/pods/" + identifier)
                # DELETE acceptance alone is not termination confirmation.
                try:
                    remaining = self.client.call("GET", "/pods/" + identifier)
                    if not matches(remaining, self.plan["intent"], role) or remaining.get("id") != identifier:
                        raise ValueError("Deletion confirmation identity differs")
                except ProviderError as error:
                    if error.status != 404: raise
            except ProviderError as error:
                if error.status != 404: raise
            self.state["events"].append({"action":"delete_requested", "role":role, "pod_id":identifier, "at":now()})
            self.save()
        return self.reconcile()



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('prepare','reserve','create','status','health','finish','delete','watch'))
    p.add_argument('--deployment',type=Path,required=True);p.add_argument('--role',choices=('guard','gpu'))
    p.add_argument('--ssh-public-key',type=Path);p.add_argument('--gpu-id',default='NVIDIA H200')
    p.add_argument('--authorization-receipt',type=Path,
        help='Required for prepare: existing immutable explicit human approval for this exact Self-play V5 lease')
    p.add_argument('--gpu-rate',type=float,default=5.29);args=p.parse_args()
    if args.command=='prepare':result=prepare(args.deployment,args.ssh_public_key,args.gpu_id,args.gpu_rate,
        authorization_receipt=args.authorization_receipt)
    elif args.command=='watch':result=Deployment(args.deployment).watch()
    else:
        with lock(args.deployment/'deployment.lock'):
            d=Deployment(args.deployment)
            if args.command=='reserve':result=d.reserve()
            elif args.command=='create':result=d.create(args.role)
            elif args.command=='status':result=d.reconcile()
            elif args.command=='health':result=d.guard_health()
            elif args.command=='finish':result=d.guard_health(finish=True)
            else:result=d.delete(args.role)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()
