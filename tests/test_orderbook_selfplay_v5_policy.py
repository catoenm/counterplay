"""New four-seat CPU fixtures only; no pretrained model or CUDA execution."""
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from selfplay.orderbook_selfplay_v5.policy import (
    ARITHMETIC, SelfplayPolicy, _cohort_rows, default_config, digest,
    reinforce_loss, rl_requests, tensor_guard, validate_config, batch_plan, execution_contract, source_identity,
    CHECKPOINT_KIND, checkpoint_state, configure_fp32_suffix, validate_tied_embeddings,
)
from selfplay.arena_mixed import cuda_policy as shared
from selfplay.orderbook_selfplay_v5 import prompt as public
from selfplay.orderbook_selfplay_v5 import model as pretrained
from selfplay.orderbook_selfplay_v5.schedule import ROUNDS, GAMES_PER_COHORT, DECISIONS_PER_COHORT


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 0
    def apply_chat_template(self,messages,**kwargs): return "synthetic:"+messages[0]["content"]
    def encode(self,prompt,**kwargs):
        h=hashlib.sha256(prompt.encode()).digest()
        return [1+x%30 for x in h[:3+h[0]%4]]


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=torch.nn.Embedding(32,6,dtype=torch.bfloat16)
        self.embedding.requires_grad_(False)
        self.suffix=torch.nn.Linear(6,6,bias=False,dtype=torch.float32)
        self.calls=[]
    def forward(self,input_ids,attention_mask,position_ids,use_cache,return_dict):
        self.calls.append((tuple(input_ids.shape),self.training,torch.is_grad_enabled()))
        prefix=(self.embedding(input_ids)*attention_mask[:,:,None]).cumsum(1)
        return SimpleNamespace(last_hidden_state=self.suffix(prefix.float()))


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__();self.model=Backbone()
        self.head=torch.nn.Linear(6,32,bias=False,dtype=torch.bfloat16)
        self.head.requires_grad_(False)
    def get_base_model(self):return self
    def get_output_embeddings(self):return self.head


class TinyV5(SelfplayPolicy):
    """Synthetic CPU fixture only; not a pretrained or production replay claim."""
    def _verify_training_cohort(self, cohort):
        return {"evidence":"explicit_synthetic_fixture"}
    def _check_frozen_horizon(self, request):
        # Numerical fixtures deliberately include partial three-round episodes;
        # the native horizon method is tested explicitly below. No production
        # configuration or on-disk run can select this test-only subclass.
        return {"evidence":"explicit_partial_synthetic_fixture"}
    def __init__(self,role="learner",batch_size=5,entropy=0.):
        self.torch,self.device,self.role=torch,"cpu",role
        self.config=default_config("d"*32,batch_size=batch_size,token_width=8,
            learning_rate=.001,gradient_clip=1000.,entropy_coefficient=entropy)
        with torch.random.fork_rng():
            torch.manual_seed(49211);self.model=Model()
        self.model.eval();self.tokenizer=Tokenizer()
        self.labels=list("ABCDEFGHIJKLMNOP");self.label_ids=list(range(1,17))
        self.parameters={n:p for n,p in self.model.named_parameters() if p.requires_grad}
        self.optimizer=torch.optim.Adam(self.parameters.values(),lr=.001)
        self._frozen=shared.identity.frozen_fingerprints(self.model,self.parameters)
        self.base_identity={"synthetic_only":True,"model":pretrained.MODEL,"revision":pretrained.REVISION,
                            "frozen_state_sha256":self._frozen["sha256"]}
        self._frozen_guard=self._current_frozen_guard();self._label_weights=None
        self.poisoned=False;self.pending_version=None;self.last_failure=None
        self._attempted_versions,self._attempted_intents=set(),set()
        self._profile_ids,self._derivative_ids=set(),set()
        self._profile_families,self._trained_families=set(),set()
        self.bind_for_test(0)
    def bind_for_test(self,version):
        self.binding={"checkpoint_id":"base" if version==0 else f"cycle{version}","version":version,
            "adapter_sha256":digest(self.adapter_identity()),"base_identity":deepcopy(self.base_identity)}
        self.bound_adapter=self.adapter_identity();self.pending_version=None
        self._seal_bound_guard()
    def _optimizer_identity(self):
        states=self.optimizer.state_dict()["state"]
        steps={int(s["step"].item()) for s in states.values()}
        if len(steps)>1:raise ValueError("Synthetic Adam step mismatch")
        moments={str(k):{n:(v.tolist() if isinstance(v,torch.Tensor) else v) for n,v in s.items()} for k,s in states.items()}
        return {"step":next(iter(steps),0),"moments_sha256":digest(moments)}
    def _sampling_rng_identity(self):
        return {"cpu_only":hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()}
    def _state_identity(self):
        return {"adapter":self.adapter_identity(),"optimizer":self._optimizer_identity(),
            "rng":self._sampling_rng_identity(),"binding":deepcopy(self.binding),
            "pending_version":self.pending_version,"mode":self.model.training,
            "config_sha256":digest(self.config),"attempted_versions":sorted(self._attempted_versions),
            "attempted_intents":sorted(self._attempted_intents),"trained_families":sorted(self._trained_families)}


def request(episode,turn,seat,rounds=3):
    return {"episode_id":episode,"scenario_family_id":"family:"+episode,"environment":"market",
        "turn":turn,"player":seat,"menu_seed":turn*4+seat,"sample_seed":10000+turn*4+seat,
        "actions":[{"type":"hold"},{"type":"limit","side":"buy","price":98,"quantity":1}],
        "observation":{"game":"orderbook_v3","player":seat,"round":turn,"rounds_remaining":rounds-turn,
            "role_count":4,"private_signal":97+seat,
            "rules":{"objective":"synthetic objective","terminal_reward":"p/(128+abs(p))",
                "settlement":"synthetic hidden settlement","signal":"synthetic private signal","value_prior":[90,110],
                "execution":"synthetic execution","background":"synthetic background",
                "public_price_anchor":100,"fee_per_unit_per_side":0},
            "account":{"cash":1000,"inventory":4,"reserved_cash":0,"reserved_inventory":0},
            "book":{"bids":[],"asks":[]},"own_orders":[],"recent_trades":[],
            "self_pseudonym":f"T{seat:02d}","public_orders":[],"public_trades":[],"public_activity":[],"public_memory":[]}}


def make_cohort(learner,split="train",tag="one",episodes=2,rounds=3,pnls=None):
    actor=TinyV5("actor",learner.config["inference_batch_size"],learner.config["entropy_coefficient"])
    with torch.no_grad():
        for name,parameter in actor.parameters.items():parameter.copy_(learner.parameters[name])
    actor.bind_for_test(learner.binding["version"])
    actor.binding=deepcopy(learner.binding);actor._seal_bound_guard()
    # Sampling grouping intentionally differs from canonical learner replay.
    requests=[request(f"{tag}-{i}",t,p,rounds) for t in range(rounds) for i in range(episodes) for p in range(4)]
    sampled=actor.choose(requests,actor.binding)
    result=[]
    for i in range(episodes):
        name=f"{tag}-{i}";pnl=pnls if pnls is not None else [10+i,-4-i,3+i,-2-i]
        returns=[p/(128+abs(p)) for p in pnl]
        rows=[{**r,"terminal_return":returns[r["player"]]} for r in sampled if r["episode_id"]==name]
        result.append({"episode_id":name,"scenario_family_id":"family:"+name,"learner_seats":[0,1,2,3],
                       "pnl":list(pnl),"returns":returns,"transitions":rows})
    cohort={"kind":"orderbook_selfplay_v5_training_cohort","split":split,
        "behavior_binding":deepcopy(actor.binding),"opponent_binding":deepcopy(actor.binding),"episodes":result}
    scores=actor.score_requests(rl_requests(cohort),actor.binding)
    return cohort,scores


def resign(report):
    report.pop("report_sha256",None);report["report_sha256"]=digest(report);return report


def add_public_history(row):
    """A synthetic but schema-correct identified pre-action tape."""
    row=deepcopy(row);obs=row["observation"];turn=obs["round"]
    obs["public_orders"]=[{"id":11,"trader":"T12","side":"sell","price":104,"quantity":2},
                          {"id":12,"trader":"T03","side":"buy","price":98,"quantity":1}]
    obs["public_trades"]=[{"round":turn-1,"price":101,"quantity":1,"buyer":"T01","seller":"T12"}]
    obs["recent_trades"]=[{"round":turn-1,"price":101,"quantity":1}]
    obs["public_activity"]=[{"trader":"T12","first_round":max(0,turn-4),"last_round":turn-1,
        "buy_submitted":0,"sell_submitted":3,"canceled":1,"bought":0,"sold":1}]
    obs["public_memory"]=[{"trader":"T12","buy_submitted":0,"sell_submitted":3,"canceled":1,"bought":0,"sold":1,
        "submission_rounds":1,"last_submission_round":turn-1,"submission_gap_sum":0,"submission_gap_squared_sum":0,
        "last_trade_round":turn-1,"buy_notional":0,"sell_notional":101}]
    return row


class FourSeatPolicyTests(unittest.TestCase):
    def test_import_is_runtime_free_and_sources_are_separate(self):
        subprocess.run([sys.executable,"-c",
            "import sys;import selfplay.orderbook_selfplay_v5.policy;"
            "assert 'torch' not in sys.modules;assert 'transformers' not in sys.modules"],
            check=True,capture_output=True,env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"})
        config=default_config("f"*32)
        self.assertEqual(config["study"],"orderbook_selfplay_v5")
        self.assertEqual(config["model"],"Qwen/Qwen3-1.7B")
        self.assertEqual(config["revision"],pretrained.REVISION)
        self.assertIn("selfplay/orderbook_selfplay_v5/model.py",config["causal_source_sha256"])
        self.assertEqual(config["max_context_tokens"],4096)
        self.assertEqual(config["interface_contract"]["strategic_seats"],4)
        self.assertEqual(config["interface_contract"]["episode_rounds"],128)
        self.assertEqual(config["likelihood_tolerance"],.002)
        self.assertEqual(config["derivative_contract"]["epsilon"],.001)
        self.assertEqual(config["arithmetic_contract"],ARITHMETIC)
        for key,value in source_identity().items():self.assertEqual(config[key],value)
        for mutation in ({"study":"orderbook_selfplay_v4"},{"policy_source_sha256":"0"*64},
                         {"prompt_source_sha256":"0"*64},{"likelihood_tolerance":.01},
                         {"model":shared.MODEL,"revision":shared.REVISION},
                         {"model_index_sha256":"1"*64},{"model_manifest_sha256":"not-a-hash"},
                         {"thinking":True},{"seed":True},{"seed":-1},{"microbatch_size":True},
                         {"maximum_policy_lag":True},{"environment_weights":{"market":True}},
                         {"learning_rate":float("nan")},{"gradient_clip":0},{"entropy_coefficient":-1}):
            changed=deepcopy(config);changed.update(mutation)
            with self.assertRaises(ValueError):validate_config(changed)
        for batch,width in ((True,4096),(8,4097),(0,4096),(65,4096)):
            with self.assertRaises(ValueError):execution_contract(batch,width)

    def test_tied_bf16_embedding_survives_suffix_promotion_and_fp32_selected_head(self):
        class TiedModel(Model):
            def __init__(self):
                super().__init__()
                self.head.weight=self.model.embedding.weight
                self.model.layers=torch.nn.ModuleList([
                    torch.nn.Linear(6,6,bias=False,dtype=torch.bfloat16) for _ in range(10)])
                self.model.norm=torch.nn.LayerNorm(6,dtype=torch.bfloat16)
            def get_input_embeddings(self):return self.model.embedding
        model=TiedModel();embedding=model.model.embedding.weight
        before=shared.identity.tensor_identity(embedding)
        configure_fp32_suffix(model,list(range(2,10)))
        self.assertEqual(validate_tied_embeddings(model,torch)["embedding_dtype"],"torch.bfloat16")
        self.assertIs(model.head.weight,embedding)
        self.assertEqual(shared.identity.tensor_identity(embedding),before)
        self.assertEqual(model.model.norm.weight.dtype,torch.float32)
        self.assertEqual([layer.weight.dtype for layer in model.model.layers],
                         [torch.bfloat16]*2+[torch.float32]*8)
        p=TinyV5("actor");p.model=model;p.model.eval();p._label_weights=None
        p.parameters={};p._frozen=shared.identity.frozen_fingerprints(model,{})
        p._frozen_guard=p._current_frozen_guard()
        row=p._request(request("tied",0,0));scores=p.log_probs([row])
        self.assertEqual(scores.dtype,torch.float32);self.assertEqual(p._label_weights.dtype,torch.float32)
        self.assertNotEqual(p._label_weights.data_ptr(),embedding.data_ptr())
        self.assertEqual(shared.identity.tensor_identity(embedding),before)
        p.verify_frozen_bytes()
        with torch.no_grad():embedding[0,0].add_(1)
        with self.assertRaisesRegex(ValueError,"Frozen tensor"):p.verify_frozen()
        model.head.weight=torch.nn.Parameter(embedding.detach().clone(),requires_grad=False)
        with self.assertRaisesRegex(ValueError,"tied"):validate_tied_embeddings(model,torch)

    def test_native_v5_checkpoint_roundtrip_never_calls_old_8b_validation(self):
        learner=TinyV5();actor=TinyV5("actor")
        for policy in (learner,actor):
            policy._schema=shared.identity.parameter_schema(policy.parameters)
            policy._optimizer_groups=policy.optimizer.state_dict()["param_groups"]
            policy._optimizer_identity=lambda p=policy:shared.identity.CardinalCudaPolicy._optimizer_identity(p)
        # A CPU fixture supplies an explicitly synthetic single-device RNG
        # payload; no CUDA API or pretrained model is executed here.
        fake_cuda_rng=[torch.arange(16,dtype=torch.uint8)]
        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(torch.cuda,"get_rng_state_all",side_effect=lambda:[s.clone() for s in fake_cuda_rng]), \
                patch.object(torch.cuda,"set_rng_state_all",side_effect=lambda states:fake_cuda_rng.__setitem__(slice(None),[s.clone() for s in states])), \
                patch.object(shared,"validate_config",side_effect=AssertionError("old 8B validator used")), \
                patch.object(shared,"checkpoint_state",side_effect=AssertionError("old 8B checkpoint used")):
            folder=Path(temporary)/"base"
            saved=learner.save_checkpoint(folder)
            self.assertEqual(saved["policy"]["kind"],CHECKPOINT_KIND)
            self.assertEqual(saved["policy"]["config"]["model"],pretrained.MODEL)
            loaded=actor.load_checkpoint(folder,saved["files"])
            self.assertEqual(loaded,saved);self.assertEqual(actor.binding,learner.binding)
            self.assertEqual(actor.adapter_identity(),learner.adapter_identity())
            samples=actor.choose([request("loaded",0,0)],actor.binding)
            self.assertEqual(len(samples),1)
            cohort,scores=make_cohort(learner)
            update=learner.rl_step(cohort,learner.binding,scores,learner.rl_intent(cohort,scores,"saved-update"))
            changed=learner.save_checkpoint(Path(temporary)/"cycle1")
            actor.load_checkpoint(Path(temporary)/"cycle1",changed["files"])
            self.assertEqual(update["optimizer_steps"],1);self.assertEqual(changed["step"],1)
            self.assertEqual(actor.binding["version"],1)
            self.assertEqual(actor._optimizer_identity(),learner._optimizer_identity())
            self.assertEqual(actor.adapter_identity(),learner.adapter_identity())
            with self.assertRaisesRegex(ValueError,"Learner resume"):
                learner.load_checkpoint(folder,saved["files"])
            metadata=json.loads((folder/"policy.json").read_text())
            metadata["config"].update(model=shared.MODEL,revision=shared.REVISION)
            (folder/"policy.json").write_text(json.dumps(metadata))
            with patch.object(shared.identity,"checkpoint_state",side_effect=AssertionError("tensor inspection before config")):
                with self.assertRaisesRegex(ValueError,"Qwen3-1.7B"):checkpoint_state(folder)

    def test_compact_prompt_retains_every_identified_field_for_all_four_seats(self):
        p=TinyV5("actor")
        for seat in range(4):
            raw=add_public_history(request("public",5,seat,rounds=16));prepared=p._request(raw)
            self.assertIn("one of four competing strategic traders",prepared["prompt"])
            encoded=prepared["prompt"].split("Observation: ",1)[1].split("\nLegal actions:",1)[0]
            restored=json.loads(encoded)
            for key in public.TABLE_COLUMNS:
                table=restored[key]
                restored[key]=[dict(zip(table["columns"],row,strict=True)) for row in table["rows"]]
            self.assertEqual(restored,raw["observation"])
            self.assertEqual(prepared["public_observation_sha256"],digest(raw["observation"]))
            self.assertIn("T12",prepared["prompt"]);self.assertIn("buy_submitted",prepared["prompt"])
            self.assertEqual(p._request(prepared),prepared)

    def test_hidden_profiles_and_noncausal_public_history_are_rejected(self):
        p=TinyV5("actor")
        cases=[lambda r:r["observation"].update(background_profiles={"T12":"informed"}),
            lambda r:r["observation"]["public_orders"][0].update(private_signal=104),
            lambda r:r["observation"]["public_trades"][0].update(round=5),
            lambda r:r["observation"]["public_trades"][0].update(round=0),
            lambda r:r["observation"]["public_activity"][0].update(last_round=5),
            lambda r:r["observation"]["public_activity"][0].update(trader="informed_maker"),
            lambda r:r["observation"].update(role_count=2),
            lambda r:r["observation"].update(game="orderbook_v2"),
            lambda r:r.update(player=4)]
        for mutate in cases:
            raw=add_public_history(request("reject",5,0,rounds=16));mutate(raw)
            with self.assertRaises(ValueError):p._request(raw)
        raw=add_public_history(request("direct",5,0,rounds=16))
        raw["observation"]["public_orders"][0]["private_goal"]=100
        with self.assertRaises(ValueError):public.action_prompt(raw["observation"],raw["actions"],p.labels)
        self.assertEqual(p.model.model.calls,[])

    def test_last_round_retains_whole_game_memory_without_inventing_private_profiles(self):
        p=TinyV5("actor");raw=add_public_history(request("memory",127,3,rounds=128))
        p._check_frozen_horizon=lambda row:SelfplayPolicy._check_frozen_horizon(p,row)
        memory=raw["observation"]["public_memory"][0]
        memory.update(sell_submitted=40,sold=15,canceled=12,submission_rounds=32,last_submission_round=124,
                      submission_gap_sum=124,submission_gap_squared_sum=496,last_trade_round=126,sell_notional=1515)
        prepared=p._request(raw)
        self.assertIn("ALL completed rounds",prepared["prompt"])
        self.assertIn("inferred strategies are uncertain",prepared["prompt"])
        encoded=public.compact_observation(raw["observation"])["public_memory"]
        self.assertEqual(dict(zip(encoded["columns"],encoded["rows"][0],strict=True)),memory)
        self.assertEqual(memory["submission_gap_sum"]/(memory["submission_rounds"]-1),4)
        self.assertEqual(raw["observation"]["public_activity"][0]["sell_submitted"],3)
        mutations=(lambda m:m.update(strategy="DCA"),lambda m:m.update(last_trade_round=127),
            lambda m:m.update(last_submission_round=127),lambda m:m.update(submission_gap_sum=125),
            lambda m:m.update(submission_gap_squared_sum=1),lambda m:m.update(sold=0),
            lambda m:m.update(sell_submitted=1))
        for mutate in mutations:
            bad=deepcopy(raw);mutate(bad["observation"]["public_memory"][0])
            with self.assertRaises(ValueError):p._request(bad)
        bad=deepcopy(raw);bad["observation"]["public_memory"]=[]
        with self.assertRaises(ValueError):p._request(bad)
        bad=deepcopy(raw);bad["observation"]["rounds_remaining"]=2
        with self.assertRaises(ValueError):p._request(bad)
        self.assertEqual(p.model.model.calls,[])

    def test_native_horizon_is_frozen_128_while_generic_prompt_supports_256(self):
        p=TinyV5("actor")
        p._check_frozen_horizon=lambda row:SelfplayPolicy._check_frozen_horizon(p,row)
        p._request(request("declared",0,0,rounds=128))
        for horizon in (16,64,127,129,256):
            raw=request("other",0,0,rounds=horizon)
            public.validate_public_request(raw)
            with self.subTest(horizon=horizon),self.assertRaisesRegex(ValueError,"frozen episode horizon"):
                p._request(raw)
        public.validate_public_request(request("maximum",255,3,rounds=256))
        for turn,horizon in ((0,257),(256,257),(256,256)):
            with self.subTest(turn=turn,horizon=horizon),self.assertRaises(ValueError):
                public.validate_public_request(request("unsupported",turn,3,rounds=horizon))
        self.assertEqual(p.model.model.calls,[])

    def test_native_tokenizer_path_has_no_truncation_and_supports_width4096(self):
        p=TinyV5("actor",batch_size=8)
        p.config=default_config("d"*32,batch_size=8,token_width=4096)
        class LongTokenizer(Tokenizer):
            def encode(self,prompt,**kwargs):
                self.last_kwargs=kwargs;return [1]*1200
        p.tokenizer=LongTokenizer()
        row=p._request(request("long",0,3,rounds=16));plans=batch_plan([row],p.config)
        self.assertIs(p.tokenizer.last_kwargs["truncation"],False)
        self.assertEqual(len(row["input_ids"]),1200)
        self.assertEqual(plans[0]["token_width"],4096)
        tokens,mask,positions,lengths,counts=p.arrays([row])
        self.assertEqual(tuple(tokens.shape),(8,4096));self.assertEqual(lengths.tolist(),[1200]*8)
        self.assertEqual(int(mask.sum()),9600);self.assertEqual(int(positions[0,1199]),1199)
        self.assertEqual(int(mask[:,1200:].sum()),0)
        self.assertEqual(p.log_probs([row]).shape[0],1)

    def test_context_overflow_fails_without_dropping_public_rows_or_running_model(self):
        p=TinyV5("actor")
        class OverflowTokenizer(Tokenizer):
            def encode(self,prompt,**kwargs):
                if kwargs.get("truncation") is not False:raise AssertionError("Truncation enabled")
                return [1]*(p.config["max_context_tokens"]+1)
        p.tokenizer=OverflowTokenizer()
        with self.assertRaisesRegex(ValueError,"truncation"):
            p.choose([add_public_history(request("overflow",1,3))],p.binding)
        self.assertEqual(p.model.model.calls,[])

    def test_stale_prompt_and_prepared_token_provenance_is_rejected(self):
        p=TinyV5();prepared=p._request(add_public_history(request("hashes",1,3)))
        for key,value in (("public_observation_sha256","0"*64),("prompt_contract_sha256","0"*64),
                          ("input_ids",[1]),("prompt","two-player fallback")):
            bad=deepcopy(prepared);bad[key]=value
            with self.assertRaisesRegex(ValueError,"provenance"):p._request(bad)

    def test_full_cohort_weights_and_actual_adam_step_use_every_seat(self):
        learner=TinyV5(batch_size=8);cohort,scores=make_cohort(learner,episodes=GAMES_PER_COHORT,rounds=ROUNDS)
        native,rewards,weights=_cohort_rows(cohort)
        self.assertEqual(len(native),DECISIONS_PER_COHORT)
        self.assertEqual(weights,[1/DECISIONS_PER_COHORT]*DECISIONS_PER_COHORT)
        for episode in cohort["episodes"]:
            for seat in range(4):
                selected=[(r,w,reward) for r,w,reward in zip(native,weights,rewards,strict=True)
                          if r["episode_id"]==episode["episode_id"] and r["player"]==seat]
                self.assertEqual(len(selected),ROUNDS)
                self.assertAlmostEqual(sum(w for _,w,_ in selected),1/(GAMES_PER_COHORT*4))
                self.assertTrue(all(reward==episode["returns"][seat] for _,_,reward in selected))
        report=learner.rl_step(cohort,learner.binding,scores,learner.rl_intent(cohort,scores,"all-four"))
        self.assertEqual(report["transitions"],DECISIONS_PER_COHORT);self.assertEqual(report["episodes"],GAMES_PER_COHORT)
        self.assertEqual(report["physical_forward_calls"],2*math.ceil(DECISIONS_PER_COHORT/8))
        self.assertEqual(report["backward_calls"],math.ceil(DECISIONS_PER_COHORT/8))
        self.assertEqual(report["optimizer_steps"],1);self.assertEqual(report["weight_changing_updates"],1)
        self.assertIn("four_seats",report["objective"]["normalization"])

    def test_uneven_physical_batches_match_independent_four_seat_gradient(self):
        learner=TinyV5(batch_size=5);oracle=TinyV5(batch_size=32)
        cohort,scores=make_cohort(learner,episodes=2,rounds=3)
        native,rewards,weights=_cohort_rows(cohort)
        rows=[oracle._request({k:v for k,v in row.items() if k in public.RAW_KEYS}) for row in native]
        oracle.model.train();lp=oracle.log_probs(rows)
        expected=sum(-w*r*lp[i,row["action_index"]]
                     for i,(row,r,w) in enumerate(zip(native,rewards,weights,strict=True)))
        expected.backward();oracle.optimizer.step()
        report=learner.rl_step(cohort,learner.binding,scores,learner.rl_intent(cohort,scores,"uneven"))
        self.assertAlmostEqual(report["loss"],float(expected.detach()),places=7)
        for name,parameter in learner.parameters.items():
            self.assertTrue(torch.allclose(parameter,oracle.parameters[name],atol=1e-7,rtol=1e-5))
        self.assertEqual(report["backward_calls"],5)
        self.assertEqual(report["plans"][-1]["active_count"],4)

    def test_missing_seat_or_wrong_reward_never_reaches_optimizer(self):
        for mutate in (lambda c:c["episodes"][0]["transitions"].pop(),
                       lambda c:c["episodes"][0].update(learner_seats=[0,1]),
                       lambda c:c["episodes"][0]["returns"].__setitem__(3,.9),
                       lambda c:c["episodes"][0].update(pnl=[1,2])):
            p=TinyV5();cohort,scores=make_cohort(p);mutate(cohort)
            with self.assertRaises(ValueError):p.rl_step(cohort,p.binding,scores,p.rl_intent(cohort,scores,"invalid"))
            self.assertEqual(p._optimizer_identity()["step"],0)

    def test_production_admission_invokes_full_replay_before_any_forward(self):
        p=TinyV5();cohort,scores=make_cohort(p)
        # The deliberately minimal numerical fixture has no causal seal or
        # simulator snapshots. Production replay must reject it immediately.
        p._verify_training_cohort=lambda c:SelfplayPolicy._verify_training_cohort(p,c)
        calls=len(p.model.model.calls)
        with self.assertRaises((ValueError,KeyError)):
            p.rl_step(cohort,p.binding,scores,p.rl_intent(cohort,scores,"not-causal"))
        self.assertEqual(len(p.model.model.calls),calls);self.assertEqual(p._optimizer_identity()["step"],0)

    def test_four_seat_derivative_contract_restores_and_detects_wrong_backward(self):
        for corrupt in (False,True):
            p=TinyV5();cohort,scores=make_cohort(p,split="calibration");before=p._state_identity()
            if corrupt:
                for parameter in p.parameters.values():parameter.register_hook(lambda grad:2*grad)
            report=p.derivative_check(cohort,p.binding,scores,
                p.rl_intent(cohort,scores,"directional",operation="derivative_check"))
            self.assertIs(report["passed"],not corrupt)
            self.assertEqual(report["contract"]["relative_tolerance"],.002)
            self.assertEqual(report["contract"]["epsilon"],.001)
            self.assertEqual(report["optimizer_steps"],0);self.assertEqual(p._state_identity(),before)

    def test_zero_return_for_all_four_seats_is_consumed_honestly(self):
        p=TinyV5();cohort,scores=make_cohort(p,pnls=[0,0,0,0]);before=p.adapter_identity()
        report=p.rl_step(cohort,p.binding,scores,p.rl_intent(cohort,scores,"zero"))
        self.assertEqual(report["optimizer_steps"],1);self.assertEqual(p._optimizer_identity()["step"],1)
        self.assertTrue(report["zero_gradient"]);self.assertTrue(report["no_parameter_movement"])
        self.assertEqual(report["weight_changing_updates"],0);self.assertEqual(p.adapter_identity(),before)

    def test_second_temporary_profile_is_rejected_before_any_update(self):
        p=TinyV5();cohort,scores=make_cohort(p,split="calibration")
        p._profile_ids.add("already-consumed")
        before=p._state_identity();calls=len(p.model.model.calls)
        with self.assertRaisesRegex(ValueError,"Only one"):
            p.temporary_profile(cohort,p.binding,scores,
                p.rl_intent(cohort,scores,"another-profile",operation="temporary_profile"),"unused")
        self.assertEqual(p._state_identity(),before)
        self.assertEqual(len(p.model.model.calls),calls)


if __name__=="__main__":unittest.main()


