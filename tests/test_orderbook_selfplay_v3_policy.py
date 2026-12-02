"""New synthetic CPU reward-learning/restore checks; no pretrained runtime."""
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

import torch

from selfplay.orderbook_selfplay_v3.policy import (
    SelfplayPolicy, _cohort_rows, default_config, digest, reinforce_loss, rl_requests, validate_config,
)


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 0
    def apply_chat_template(self,messages,**kwargs): return "synthetic:"+messages[0]["content"]
    def encode(self,prompt,**kwargs):
        h=hashlib.sha256(prompt.encode()).digest()
        return [1+x%30 for x in h[:3+h[0]%4]]


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__();self.embedding=torch.nn.Embedding(32,6);self.calls=[]
    def forward(self,input_ids,attention_mask,position_ids,use_cache,return_dict):
        self.calls.append((tuple(input_ids.shape),self.training,torch.is_grad_enabled()))
        return SimpleNamespace(last_hidden_state=(self.embedding(input_ids)*attention_mask[:,:,None]).cumsum(1))


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__();self.model=Backbone();self.head=torch.nn.Linear(6,32,bias=False)
    def get_base_model(self):return self
    def get_output_embeddings(self):return self.head


class TinyV3(SelfplayPolicy):
    def __init__(self,role="learner",batch_size=5,entropy=0.):
        self.torch,self.device,self.role=torch,"cpu",role
        self.config=default_config("c"*32,batch_size=batch_size,token_width=8,
            learning_rate=.001,gradient_clip=1000.,entropy_coefficient=entropy)
        with torch.random.fork_rng():
            torch.manual_seed(49211);self.model=Model()
        self.model.eval();self.tokenizer=Tokenizer()
        self.labels=list("ABCDEFGHIJKLMNOP");self.label_ids=list(range(1,17))
        self.parameters=dict(self.model.named_parameters())
        self.optimizer=torch.optim.Adam(self.parameters.values(),lr=.001)
        self.base_identity={"synthetic_only":True};self._frozen={"sha256":"synthetic"}
        self.poisoned=False;self.pending_version=None;self.last_failure=None
        self._attempted_versions,self._attempted_intents=set(),set()
        self._profile_ids,self._derivative_ids=set(),set()
        self._profile_families,self._trained_families=set(),set()
        self.bind_for_test(0)
    def bind_for_test(self,version):
        self.binding={"checkpoint_id":"base" if version==0 else f"cycle{version}","version":version,
            "adapter_sha256":digest(self.adapter_identity()),"base_identity":deepcopy(self.base_identity)}
        self.bound_adapter=self.adapter_identity();self.pending_version=None
    def _optimizer_identity(self):
        states=self.optimizer.state_dict()["state"]
        steps={int(s["step"].item()) for s in states.values()}
        if len(steps)>1:raise ValueError("Synthetic Adam step mismatch")
        moments={str(k):{n:(v.tolist() if isinstance(v,torch.Tensor) else v) for n,v in s.items()} for k,s in states.items()}
        return {"step":next(iter(steps),0),"moments_sha256":digest(moments)}
    def _state_identity(self):
        # Production identity requires exactly one CUDA RNG; this CPU fixture
        # explicitly records its sole CPU RNG instead of pretending CUDA ran.
        gradients={n:None if p.grad is None else hashlib.sha256(p.grad.detach().numpy().tobytes()).hexdigest()
                   for n,p in self.parameters.items()}
        return {"adapter":self.adapter_identity(),"optimizer":self._optimizer_identity(),
                "rng":hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                "gradients":gradients,"binding":deepcopy(self.binding),"pending_version":self.pending_version,
                "mode":self.model.training,"config_sha256":digest(self.config),
                "attempted_versions":sorted(self._attempted_versions),"attempted_intents":sorted(self._attempted_intents),
                "trained_families":sorted(self._trained_families)}
    def verify_frozen(self):return "synthetic"
    def save_checkpoint(self,folder,checkpoint_id=None,version=None):
        # Deliberate fake publication boundary: tests exercise restoration,
        # NOT CUDA model loading or the separately inherited disk serializer.
        self.saved_checkpoint_weights={n:p.detach().clone() for n,p in self.parameters.items()}
        self.saved_checkpoint_optimizer=deepcopy(self.optimizer.state_dict())
        self.bind_for_test(version)
        self.saved_checkpoint={"step":version,"policy":{"binding":deepcopy(self.binding)},
            "files":{"adapter.safetensors":self.binding["adapter_sha256"],"optimizer.pt":digest(self._optimizer_identity()),"policy.json":"1"*64}}
        return deepcopy(self.saved_checkpoint)
    def checkpoint_state(self,folder):return deepcopy(self.saved_checkpoint)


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
    actor=TinyV3("actor",learner.config["inference_batch_size"],learner.config["entropy_coefficient"])
    actor.model.load_state_dict(learner.model.state_dict());actor.bind_for_test(learner.binding["version"])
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
    cohort={"kind":"orderbook_selfplay_v3_training_cohort","split":split,
        "behavior_binding":deepcopy(actor.binding),"opponent_binding":deepcopy(actor.binding),"episodes":result}
    scores=actor.score_requests(rl_requests(cohort),actor.binding)
    return cohort,scores


def resign(report):
    report.pop("report_sha256",None);report["report_sha256"]=digest(report);return report


class SelfplayPolicyTests(unittest.TestCase):
    def test_import_without_runtime(self):
        script="import sys;import selfplay.orderbook_selfplay_v3.policy;assert 'torch' not in sys.modules;assert 'transformers' not in sys.modules"
        subprocess.run([sys.executable,"-c",script],check=True,capture_output=True,
                       env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"})

    def test_analytical_reward_and_entropy_derivative(self):
        logits=torch.tensor([[.2,-.7,.1],[.3,.8,-.4],[-.4,.2,.9]],dtype=torch.float64,requires_grad=True)
        picks=torch.tensor([0,2,1]);rewards=torch.tensor([.3,-.2,0.],dtype=torch.float64)
        weights=torch.tensor([.2,.3,.5],dtype=torch.float64);counts=torch.tensor([3,3,3]);beta=.01
        lp=torch.log_softmax(logits,-1);loss,_,_=reinforce_loss(lp,picks,rewards,weights,counts,beta);loss.backward()
        p=lp.detach().exp();onehot=torch.nn.functional.one_hot(picks,3)
        expected=weights[:,None]*rewards[:,None]*(p-onehot)+beta*weights[:,None]*p*(lp.detach()-(p*lp.detach()).sum(-1,keepdim=True))
        self.assertTrue(torch.allclose(logits.grad,expected,atol=1e-12,rtol=1e-12))

    def test_globally_normalized_uneven_batches_match_full_batch_update(self):
        learner=TinyV3(batch_size=5);oracle=TinyV3(batch_size=16)
        cohort,scores=make_cohort(learner)
        native,rewards,weights=_cohort_rows(cohort)
        # Independent one-forward oracle, without the implementation's batching.
        raw=[{k:v for k,v in r.items() if k in {"episode_id","scenario_family_id","environment","turn","player","menu_seed","sample_seed","actions","observation"}} for r in native]
        rows=[oracle._request(r) for r in raw];oracle.model.train()
        lp=oracle.log_probs(rows);terms=[]
        for i,r in enumerate(native):terms.append(-weights[i]*rewards[i]*lp[i,r["action_index"]])
        expected=torch.stack(terms).sum();expected.backward();oracle.optimizer.step()
        report=learner.rl_step(cohort,learner.binding,scores,learner.rl_intent(cohort,scores,"reward-step"))
        self.assertAlmostEqual(report["loss"],float(expected.detach()),places=7)
        for n,p in learner.parameters.items():self.assertTrue(torch.allclose(p,oracle.parameters[n],atol=1e-7,rtol=1e-5),n)
        self.assertEqual(report["physical_forward_calls"],6);self.assertEqual(report["backward_calls"],3)
        self.assertEqual(report["optimizer_after"]["step"],1);self.assertEqual(report["pending_version"],1)
        self.assertEqual(len(report["sampling_rescore_checks"]),12);self.assertEqual(len(report["gate_records"]),24)
        self.assertIsNone(learner.binding)

    def test_reward_integrity_complete_both_seats_and_hidden_input(self):
        for mutate in (lambda c:c["episodes"][0]["returns"].__setitem__(0,.8),
                       lambda c:c["episodes"][0]["transitions"].pop(),
                       lambda c:c["episodes"][0].update(learner_seats=[0]),
                       lambda c:c["episodes"][0]["transitions"][0]["observation"].update(terminal_value=101)):
            p=TinyV3();c,s=make_cohort(p);mutate(c)
            with self.assertRaises(ValueError):p.rl_step(c,p.binding,s,p.rl_intent(c,s,"malformed"))
            self.assertEqual(p._optimizer_identity()["step"],0)

    def test_native_sampling_seed_and_batch_provenance_verified(self):
        for mutate in (lambda r:r.update(action_index=1-r["action_index"]),
                       lambda r:r["execution_batch"].update(plan_sha256="0"*64)):
            p=TinyV3();c,s=make_cohort(p);mutate(c["episodes"][0]["transitions"][0])
            with self.assertRaises(ValueError):p.rl_step(c,p.binding,s,p.rl_intent(c,s,"bad-native"))
            self.assertEqual(p._optimizer_identity()["step"],0)

    def test_rescore_full_vector_mismatch_not_substituted_for_sampling(self):
        p=TinyV3();c,s=make_cohort(p);s["rows"][0]["log_probs"].reverse();resign(s)
        with self.assertRaisesRegex(ValueError,"Sampling and re-score"):
            p.rl_step(c,p.binding,s,p.rl_intent(c,s,"mismatch"))
        self.assertEqual(p._optimizer_identity()["step"],0)

    def test_train_vector_mismatch_stops_before_adam(self):
        p=TinyV3();c,s=make_cohort(p);original=p.log_probs
        def altered(rows):
            lp=original(rows)
            return torch.log_softmax(lp+torch.arange(lp.shape[1])*.1,-1) if p.model.training else lp
        p.log_probs=altered
        with self.assertRaisesRegex(ValueError,".002"):p.rl_step(c,p.binding,s,p.rl_intent(c,s,"train-gate"))
        self.assertEqual(p._optimizer_identity()["step"],0);self.assertTrue(p.poisoned)

    def test_zero_reward_stops_without_claiming_update(self):
        p=TinyV3();c,s=make_cohort(p,pnls=[0,0])
        with self.assertRaisesRegex(ValueError,"Zero cohort gradient"):
            p.rl_step(c,p.binding,s,p.rl_intent(c,s,"zero"))
        self.assertEqual(p._optimizer_identity()["step"],0)
        self.assertEqual(p.last_failure["optimizer_steps"],0)

    def test_derivative_once_fixed_epsilon_and_exact_restore(self):
        p=TinyV3();c,s=make_cohort(p,split="calibration")
        before=p._state_identity()
        intent=p.rl_intent(c,s,"directional",operation="derivative_check")
        result=p.derivative_check(c,p.binding,s,intent)
        self.assertTrue(result["passed"]);self.assertEqual(result["contract"]["epsilon"],.01)
        self.assertEqual(result["physical_forward_calls"],3);self.assertEqual(result["backward_calls"],1)
        self.assertEqual(result["optimizer_steps"],0);self.assertEqual(p._state_identity(),before)
        self.assertTrue(result["state_restored"])
        self.assertEqual(result["probe_advantages"],[1.]*result["nominated_rows"])
        self.assertFalse(result["training_use"])
        with self.assertRaisesRegex(ValueError,"One fresh-base"):p.derivative_check(c,p.binding,s,intent)

    def test_zero_profit_does_not_disable_numerical_probe_or_change_rl_rewards(self):
        p=TinyV3();c,s=make_cohort(p,split="calibration",pnls=[0,0]);before=p._state_identity()
        report=p.derivative_check(c,p.binding,s,p.rl_intent(c,s,"zero-profit-probe",operation="derivative_check"))
        self.assertTrue(report["passed"]);self.assertEqual(report["actual_nonzero_reward_rows"],0)
        self.assertEqual(report["probe_advantages"],[1.]*report["nominated_rows"])
        self.assertEqual(report["actual_terminal_rewards_sha256"],digest([0.]*report["nominated_rows"]))
        self.assertEqual(p._state_identity(),before);self.assertEqual(p._optimizer_identity()["step"],0)
        training,scores=make_cohort(p,split="train",tag="zero-profit-training",pnls=[0,0])
        with self.assertRaisesRegex(ValueError,"Zero cohort gradient"):
            p.rl_step(training,p.binding,scores,p.rl_intent(training,scores,"still-actual-rewards"))
        self.assertEqual(p._optimizer_identity()["step"],0)

    def test_wrong_backward_fails_directional_check_and_restores(self):
        p=TinyV3();c,s=make_cohort(p,split="calibration");before=p._state_identity()
        for parameter in p.parameters.values():parameter.register_hook(lambda gradient:2*gradient)
        report=p.derivative_check(c,p.binding,s,p.rl_intent(c,s,"wrong-backward",operation="derivative_check"))
        self.assertFalse(report["passed"]);self.assertTrue(report["state_restored"])
        self.assertGreater(report["absolute_error"],report["allowed_error"])
        self.assertTrue(p.poisoned);self.assertEqual(p._state_identity(),before)

    def test_three_distinct_profiles_restore_weights_adam_rng_and_counters(self):
        p=TinyV3();before=p._state_identity();before_rng=torch.get_rng_state().clone()
        original={n:v.detach().clone() for n,v in p.parameters.items()}
        with tempfile.TemporaryDirectory() as folder:
            for i in range(3):
                c,s=make_cohort(p,split="calibration",tag=f"cal-{i}")
                intent=p.rl_intent(c,s,f"profile-{i}",operation="temporary_profile")
                report=p.temporary_profile(c,p.binding,s,intent,Path(folder)/f"profile-{i}")
                self.assertTrue(report["passed"]);self.assertTrue(report["state_restored"])
                self.assertEqual(report["temporary_optimizer_steps"],1);self.assertEqual(report["retained_optimizer_steps"],0)
                self.assertEqual(report["checkpoint"]["optimizer_step"],1)
                self.assertEqual(p._state_identity(),before);self.assertEqual(len(p._profile_ids),i+1)
                self.assertTrue(torch.equal(torch.get_rng_state(),before_rng))
                for n,v in p.parameters.items():self.assertTrue(torch.equal(v,original[n]))
            c,s=make_cohort(p,split="calibration",tag="fourth")
            with self.assertRaisesRegex(ValueError,"three distinct"):
                p.temporary_profile(c,p.binding,s,p.rl_intent(c,s,"fourth",operation="temporary_profile"),Path(folder)/"fourth")

    def test_profile_same_cohort_cannot_be_repeated_with_new_operation_id(self):
        p=TinyV3();c,s=make_cohort(p,split="calibration")
        with tempfile.TemporaryDirectory() as folder:
            p.temporary_profile(c,p.binding,s,p.rl_intent(c,s,"p1",operation="temporary_profile"),folder)
            with self.assertRaises(ValueError):
                p.temporary_profile(c,p.binding,s,p.rl_intent(c,s,"p2",operation="temporary_profile"),folder)

    def test_ambiguous_optimizer_is_poisoned_without_retry(self):
        p=TinyV3();c,s=make_cohort(p);binding=deepcopy(p.binding);original=p.optimizer.step
        def ambiguous():original();raise RuntimeError("synthetic after Adam")
        p.optimizer.step=ambiguous;intent=p.rl_intent(c,s,"ambiguous")
        with self.assertRaises(RuntimeError):p.rl_step(c,binding,s,intent)
        self.assertTrue(p.poisoned);self.assertIsNone(p.binding);self.assertIsNone(p.last_failure["optimizer_steps"])
        self.assertEqual(p._optimizer_identity()["step"],1)
        with self.assertRaises(ValueError):p.rl_step(c,binding,s,intent)

    def test_profile_error_restores_but_keeps_poison_and_consumed_id(self):
        p=TinyV3();c,s=make_cohort(p,split="calibration");before=p._state_identity()
        def fail(*a,**kw):raise RuntimeError("synthetic checkpoint failure")
        p.save_checkpoint=fail;intent=p.rl_intent(c,s,"failed-profile",operation="temporary_profile")
        with self.assertRaises(RuntimeError):p.temporary_profile(c,p.binding,s,intent,"unused")
        self.assertEqual(p._state_identity(),before);self.assertTrue(p.poisoned)
        self.assertIn("failed-profile",p._profile_ids)

    def test_nonfinite_gradient_no_adam(self):
        p=TinyV3();c,s=make_cohort(p)
        next(iter(p.parameters.values())).register_hook(lambda g:g*float("nan"))
        with self.assertRaises(FloatingPointError):p.rl_step(c,p.binding,s,p.rl_intent(c,s,"nan-gradient"))
        self.assertEqual(p._optimizer_identity()["step"],0);self.assertTrue(p.poisoned)

    def test_nonfinite_vector_keeps_raw_evidence(self):
        p=TinyV3();c,s=make_cohort(p);original=p.log_probs
        def bad(rows):
            out=original(rows)
            return out*float("nan") if p.model.training else out
        p.log_probs=bad
        with self.assertRaises(ValueError):p.rl_step(c,p.binding,s,p.rl_intent(c,s,"nan-vector"))
        self.assertEqual(p.last_failure["raw_numerical_failure"]["raw_log_probs"][0],{"nonfinite_float":"nan"})
        self.assertEqual(p.last_failure["optimizer_steps"],0)

    def test_stale_bindings_and_reused_causal_scenarios_rejected(self):
        p=TinyV3();c,s=make_cohort(p);old=deepcopy(p.binding)
        p.rl_step(c,p.binding,s,p.rl_intent(c,s,"first"));p.bind_for_test(1)
        with self.assertRaises(ValueError):p.rl_step(c,old,s,p.rl_intent(c,s,"stale"))
        fresh_draws,scores=make_cohort(p,tag="one")
        with self.assertRaisesRegex(ValueError,"fresh causal"):
            p.rl_step(fresh_draws,p.binding,scores,p.rl_intent(fresh_draws,scores,"reused-scenario"))
        self.assertEqual(p._optimizer_identity()["step"],1)

    def test_old_study_and_sft_entrypoints_rejected(self):
        p=TinyV3();config=deepcopy(p.config);config["study"]="orderbook_throughput_v1"
        with self.assertRaises(ValueError):validate_config(config)
        with self.assertRaises(ValueError):p.supervised_step()
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/"policy.json").write_text(json.dumps({"config":config}))
            actor=TinyV3("actor")
            with self.assertRaises(ValueError):SelfplayPolicy.load_checkpoint(actor,folder,{})


if __name__ == "__main__":unittest.main()
