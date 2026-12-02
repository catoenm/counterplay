"""Fresh CPU mixed-precision and reward-learning checks; never loads Qwen/CUDA."""
from copy import deepcopy
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from selfplay.orderbook_selfplay_v4.policy import (
    ARITHMETIC, SelfplayPolicy, _cohort_rows, default_config, digest,
    configure_fp32_suffix, enable_suffix_checkpointing, fp32_suffix_inputs,
    reinforce_loss, rl_requests, tensor_guard, validate_config,
)
from selfplay.arena_mixed import cuda_policy as shared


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


class TinyV4(SelfplayPolicy):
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
        self.base_identity={"synthetic_only":True}
        self._frozen=shared.identity.frozen_fingerprints(self.model,self.parameters)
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
        "turn":turn,"player":seat,"menu_seed":turn*2+seat,"sample_seed":10000+turn*2+seat,
        "actions":[{"type":"hold"},{"type":"limit","side":"buy","price":98,"quantity":1}],
        "observation":{"game":"orderbook_v2","player":seat,"round":turn,"rounds_remaining":rounds-turn,
            "role_count":2,"private_signal":97+seat,
            "rules":{"objective":"synthetic objective","terminal_reward":"p/(128+abs(p))",
                "settlement":"synthetic hidden settlement","signal":"synthetic private signal","value_prior":[90,110],
                "execution":"synthetic execution","background":"synthetic background",
                "public_price_anchor":100,"fee_per_unit_per_side":0},
            "account":{"cash":1000,"inventory":4,"reserved_cash":0,"reserved_inventory":0},
            "book":{"bids":[],"asks":[]},"own_orders":[],"recent_trades":[]}}


def make_cohort(learner,split="train",tag="one",episodes=2,rounds=3,pnls=None):
    actor=TinyV4("actor",learner.config["inference_batch_size"],learner.config["entropy_coefficient"])
    with torch.no_grad():
        for name,parameter in actor.parameters.items():parameter.copy_(learner.parameters[name])
    actor.bind_for_test(learner.binding["version"])
    # Sampling grouping intentionally differs from canonical learner replay.
    requests=[request(f"{tag}-{i}",t,p,rounds) for t in range(rounds) for i in range(episodes) for p in (0,1)]
    sampled=actor.choose(requests,actor.binding)
    result=[]
    for i in range(episodes):
        name=f"{tag}-{i}";pnl=pnls if pnls is not None else [10+i,-4-i]
        returns=[p/(128+abs(p)) for p in pnl]
        rows=[{**r,"terminal_return":returns[r["player"]]} for r in sampled if r["episode_id"]==name]
        result.append({"episode_id":name,"scenario_family_id":"family:"+name,"learner_seats":[0,1],
                       "pnl":list(pnl),"returns":returns,"transitions":rows})
    cohort={"kind":"orderbook_selfplay_v4_training_cohort","split":split,
        "behavior_binding":deepcopy(actor.binding),"opponent_binding":deepcopy(actor.binding),"episodes":result}
    scores=actor.score_requests(rl_requests(cohort),actor.binding)
    return cohort,scores


def resign(report):
    report.pop("report_sha256",None);report["report_sha256"]=digest(report);return report


class FastPolicyTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("transformers") and importlib.util.find_spec("peft"),
                         "Optional exact-version synthetic Qwen dependencies unavailable")
    def test_actual_qwen3_mixed_suffix_checkpoint_forward_backward_and_derivative(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from peft import LoraConfig, get_peft_model
        from importlib.metadata import version
        self.assertEqual(version("transformers"),"5.20.2");self.assertEqual(version("peft"),"0.21.2")
        def fresh(role):
            p=TinyV4(role,batch_size=2)
            config=Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=64,
                num_hidden_layers=9,num_attention_heads=4,num_key_value_heads=2,
                head_dim=8,max_position_embeddings=64,attention_dropout=0.,pad_token_id=0,
                tie_word_embeddings=False)
            config._attn_implementation="sdpa"
            with torch.random.fork_rng():
                torch.manual_seed(1297)
                raw=Qwen3ForCausalLM(config).to(torch.bfloat16)
                layers=list(range(1,9));configure_fp32_suffix(raw,layers)
                p.model=get_peft_model(raw,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,
                    target_modules=["q_proj","v_proj"],layers_to_transform=layers,
                    layers_pattern="layers",bias="none",task_type="CAUSAL_LM"))
                enable_suffix_checkpointing(raw,layers)
            p.model.eval();p._label_weights=None
            p.parameters={n:v for n,v in p.model.named_parameters() if v.requires_grad}
            p.optimizer=torch.optim.Adam(p.parameters.values(),lr=.001)
            p._frozen=shared.identity.frozen_fingerprints(p.model,p.parameters)
            p._frozen_guard=p._current_frozen_guard();p.bind_for_test(0)
            p.prefix_observed=[];p.suffix_observed=[]
            raw.model.layers[0].register_forward_hook(lambda m,a,o:p.prefix_observed.append((o.requires_grad,o.dtype)))
            raw.model.layers[-1].register_forward_hook(lambda m,a,o:p.suffix_observed.append((o.requires_grad,o.dtype)))
            self.assertFalse(raw.model.layers[0].gradient_checkpointing)
            self.assertTrue(all(raw.model.layers[i].gradient_checkpointing for i in layers))
            self.assertFalse(getattr(raw,"_require_grads_hooks",[]))
            return p
        actor,learner=fresh("actor"),fresh("learner")
        native=actor.choose([request("qwen",0,seat,rounds=1) for seat in (0,1)],actor.binding)
        pnl=[10,-4];returns=[v/(128+abs(v)) for v in pnl]
        cohort={"kind":"orderbook_selfplay_v4_training_cohort","split":"calibration",
            "behavior_binding":deepcopy(actor.binding),"opponent_binding":deepcopy(actor.binding),
            "episodes":[{"episode_id":"qwen","scenario_family_id":"family:qwen","learner_seats":[0,1],
                "pnl":pnl,"returns":returns,"transitions":[{**r,"terminal_return":returns[r["player"]]} for r in native]}]}
        scores=actor.score_requests(rl_requests(cohort),actor.binding)
        before=learner._state_identity()
        report=learner.derivative_check(cohort,learner.binding,scores,
            learner.rl_intent(cohort,scores,"actual-qwen-derivative",operation="derivative_check"))
        self.assertTrue(report["passed"],report)
        self.assertEqual(learner._state_identity(),before)
        self.assertTrue(learner.prefix_observed)
        self.assertTrue(all(item==(False,torch.bfloat16) for item in learner.prefix_observed))
        self.assertTrue(any(item==(True,torch.float32) for item in learner.suffix_observed))
        self.assertTrue(all(v.dtype==torch.float32 for v in learner.parameters.values()))
        learner._assert_bound(learner.binding)

    def test_import_is_runtime_free_and_arithmetic_contract_is_immutable(self):
        subprocess.run([sys.executable,"-c",
            "import sys;import selfplay.orderbook_selfplay_v4.policy;"
            "assert 'torch' not in sys.modules;assert 'transformers' not in sys.modules"],
            check=True,capture_output=True,env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"})
        config=default_config("f"*32)
        self.assertEqual(config["likelihood_tolerance"],.002)
        self.assertEqual(config["arithmetic_contract"],ARITHMETIC)
        for field,value in (("attention","eager"),("trainable_suffix_dtype","bfloat16")):
            other=deepcopy(config);other["arithmetic_contract"][field]=value
            with self.assertRaises(ValueError):validate_config(other)

    def test_suffix_boundary_preserves_indices_and_fp32_gradient(self):
        x=torch.tensor([.125,.5],dtype=torch.bfloat16,requires_grad=True)
        positions=torch.tensor([1,2]);mask=torch.tensor([True,False])
        args,kwargs=fp32_suffix_inputs(None,(x,),{
            "position_ids":positions,"attention_mask":mask,
            "position_embeddings":(x.detach(),x.detach()),
            "floating_mask":torch.tensor([0.,-1e9],dtype=torch.bfloat16)})
        self.assertEqual(args[0].dtype,torch.float32)
        self.assertIs(kwargs["position_ids"],positions);self.assertIs(kwargs["attention_mask"],mask)
        self.assertTrue(all(v.dtype==torch.float32 for v in kwargs["position_embeddings"]))
        self.assertEqual(kwargs["floating_mask"].dtype,torch.float32)
        args[0].square().sum().backward()
        self.assertTrue(torch.equal(x.grad,2*x.detach()))

    def test_selected_label_projection_matches_full_vocabulary_and_backward(self):
        p=TinyV4();rows=[p._request(request("head",0,s)) for s in (0,1)]
        actual=p.log_probs(rows)
        tokens,mask,positions,lengths,counts=p.arrays(rows)
        hidden=p.model.model(tokens,mask,positions,False,True).last_hidden_state
        last=hidden[torch.arange(tokens.shape[0]),lengths-1].float()
        full=torch.nn.functional.linear(last,p.model.head.weight.float())[:,p.label_ids]
        legal=torch.arange(len(p.labels))[None,:]<counts[:,None]
        expected=torch.log_softmax(full.masked_fill(~legal,-1e9),-1)[:len(rows)]
        self.assertTrue(torch.allclose(actual,expected,atol=1e-6,rtol=1e-6))
        actual[:,0].sum().backward();observed={n:v.grad.clone() for n,v in p.parameters.items()}
        p.optimizer.zero_grad(set_to_none=True);expected[:,0].sum().backward()
        for n,v in p.parameters.items():self.assertTrue(torch.allclose(observed[n],v.grad,atol=1e-6,rtol=1e-6))
        self.assertIsNone(p.model.head.weight.grad);self.assertIsNone(p.model.model.embedding.weight.grad)

    def test_scoring_uses_no_adapter_or_optimizer_byte_hashes(self):
        actor=TinyV4("actor")
        with patch.object(actor,"adapter_identity",side_effect=AssertionError("hotpath hash")), \
             patch.object(actor,"_optimizer_identity",side_effect=AssertionError("hotpath Adam hash")), \
             patch.object(shared.identity,"frozen_fingerprints",side_effect=AssertionError("hotpath base hash")):
            result=actor.score_requests([request("hotpath",0,0)],actor.binding)
        self.assertTrue(result["state_unchanged"]);self.assertEqual(result["physical_forward_calls"],1)
        self.assertEqual(actor.model.model.calls[-1],((5,8),False,False))

    def test_bound_adapter_and_frozen_base_mutations_fail_before_forward(self):
        for target in ("adapter","base"):
            actor=TinyV4("actor")
            parameter=(next(iter(actor.parameters.values())) if target=="adapter" else actor.model.head.weight)
            with torch.no_grad():parameter.add_(1)
            with self.assertRaisesRegex(ValueError,"identity/version"):
                actor.score_requests([request(target,0,0)],actor.binding)
            self.assertEqual(actor.model.model.calls,[])

    def test_guard_detects_replacement_and_full_byte_check_remains_available(self):
        p=TinyV4();original=p.model.head.weight
        p.model.head.weight=torch.nn.Parameter(original.detach().clone(),requires_grad=False)
        with self.assertRaises(ValueError):p.verify_frozen()
        p=TinyV4();self.assertEqual(p.verify_frozen_bytes(),p._frozen["sha256"])
        # Raw .data writes bypass PyTorch version counters: the publication
        # byte verification must still catch them before persisting a binding.
        p.model.head.weight.data.add_(1)
        p.verify_frozen()
        with self.assertRaises(ValueError):p.verify_frozen_bytes()

    def test_real_reward_update_matches_independent_full_batch_gradient(self):
        learner=TinyV4(batch_size=5);oracle=TinyV4(batch_size=16)
        cohort,scores=make_cohort(learner)
        native,rewards,weights=_cohort_rows(cohort)
        rows=[oracle._request({k:v for k,v in row.items() if k in {
            "episode_id","scenario_family_id","environment","turn","player", "menu_seed",
            "sample_seed","actions","observation"}}) for row in native]
        oracle.model.train();lp=oracle.log_probs(rows)
        expected=sum(-w*r*lp[i,row["action_index"]]
                     for i,(row,r,w) in enumerate(zip(native,rewards,weights,strict=True)))
        expected.backward();oracle.optimizer.step()
        report=learner.rl_step(cohort,learner.binding,scores,learner.rl_intent(cohort,scores,"fresh-step"))
        self.assertAlmostEqual(report["loss"],float(expected.detach()),places=7)
        for n,p in learner.parameters.items():self.assertTrue(torch.allclose(p,oracle.parameters[n],atol=1e-7,rtol=1e-5))
        self.assertEqual(report["optimizer_steps"],1);self.assertEqual(report["pending_version"],1)
        self.assertEqual(report["physical_forward_calls"],6);self.assertEqual(report["backward_calls"],3)
        self.assertEqual(report["tolerance"],.002);self.assertIsNone(learner.binding)

    def test_fixed_derivative_probe_restores_and_reseals_guard(self):
        p=TinyV4();cohort,scores=make_cohort(p,split="calibration")
        before=p._state_identity()
        report=p.derivative_check(cohort,p.binding,scores,
            p.rl_intent(cohort,scores,"directional",operation="derivative_check"))
        self.assertTrue(report["passed"]);self.assertEqual(report["contract"]["relative_tolerance"],.002)
        self.assertEqual(report["contract"]["epsilon"],.001)
        self.assertEqual(report["optimizer_steps"],0);self.assertEqual(p._state_identity(),before)
        p._assert_bound(p.binding)

    def test_zero_reward_cohort_is_consumed_with_honest_zero_movement_report(self):
        p=TinyV4();cohort,scores=make_cohort(p,pnls=[0,0]);binding=deepcopy(p.binding)
        before=p.adapter_identity()
        intent=p.rl_intent(cohort,scores,"zero-reward")
        report=p.rl_step(cohort,binding,scores,intent)
        self.assertEqual(report["optimizer_steps"],1);self.assertEqual(p._optimizer_identity()["step"],1)
        self.assertTrue(report["zero_gradient"]);self.assertTrue(report["no_parameter_movement"])
        self.assertEqual(report["weight_changing_updates"],0);self.assertEqual(p.adapter_identity(),before)
        self.assertEqual(report["nonzero_reward_rows"],0);self.assertFalse(p.poisoned)
        self.assertEqual(len(p._trained_families),2)
        with self.assertRaises(ValueError):p.rl_step(cohort,binding,scores,intent)

    def test_wrong_gradient_is_rejected_without_retained_training(self):
        p=TinyV4();cohort,scores=make_cohort(p,split="calibration")
        before=p._state_identity()
        for parameter in p.parameters.values():parameter.register_hook(lambda grad:2*grad)
        report=p.derivative_check(cohort,p.binding,scores,
            p.rl_intent(cohort,scores,"wrong-derivative",operation="derivative_check"))
        self.assertFalse(report["passed"]);self.assertGreater(report["absolute_error"],report["allowed_error"])
        self.assertEqual(p._state_identity(),before);self.assertTrue(p.poisoned)

    def test_train_vector_mismatch_stops_before_optimizer_at_same_tolerance(self):
        p=TinyV4();cohort,scores=make_cohort(p);original=p.log_probs
        def altered(rows):
            result=original(rows)
            return torch.log_softmax(result+torch.arange(result.shape[1])*.1,-1) if p.model.training else result
        p.log_probs=altered
        with self.assertRaisesRegex(ValueError,".002"):
            p.rl_step(cohort,p.binding,scores,p.rl_intent(cohort,scores,"mismatch"))
        self.assertEqual(p._optimizer_identity()["step"],0);self.assertTrue(p.poisoned)

    def test_hidden_observation_or_forged_terminal_return_cannot_train(self):
        for mutate in (lambda c:c["episodes"][0]["transitions"][0]["observation"].update(terminal_value=101),
                       lambda c:c["episodes"][0]["returns"].__setitem__(0,.9)):
            p=TinyV4();cohort,scores=make_cohort(p);mutate(cohort)
            with self.assertRaises(ValueError):p.rl_step(cohort,p.binding,scores,p.rl_intent(cohort,scores,"bad"))
            self.assertEqual(p._optimizer_identity()["step"],0)


if __name__ == "__main__":unittest.main()


