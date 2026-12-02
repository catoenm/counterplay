"""Synthetic CPU contracts only: no pretrained models, downloads, or CUDA."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

from selfplay.orderbook_throughput_v1.policy import (
    BatchedOrderbookPolicy, batch_plan, default_config, digest, semantic_targets,
    validate_config, validate_public_request,
)


def public_request(index=0):
    return {"episode_id": f"synthetic-{index}", "environment": "market",
        "scenario_family_id": f"synthetic-family-{index}", "turn": 0, "player": index % 2,
        "menu_seed": index, "sample_seed": 1000+index,
        "actions": [{"type": "hold"}, {"type": "limit", "side": "buy", "price": 98, "quantity": 1}],
        "observation": {"game": "orderbook_v2", "player": index % 2, "round": 0,
            "rounds_remaining": 8, "role_count": 2, "private_signal": 97+index,
            "rules": {"objective": "synthetic objective", "terminal_reward": "synthetic reward",
                "settlement": "synthetic settlement", "signal": "synthetic signal", "value_prior": [92,108],
                "execution": "synthetic execution", "background": "synthetic background",
                "public_price_anchor": 100, "fee_per_unit_per_side": 1},
            "account": {"cash": 1000, "inventory": 4, "reserved_cash": 0, "reserved_inventory": 0},
            "book": {"bids": [], "asks": []}, "own_orders": [], "recent_trades": []}}


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return "synthetic-chat:"+messages[0]["content"]

    def encode(self, prompt, **kwargs):
        raw = hashlib.sha256(prompt.encode()).digest()
        return [1+x%30 for x in raw[:3+raw[0]%4]]


class TinyBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(32, 6)
        self.calls = []

    def forward(self, input_ids, attention_mask, position_ids, use_cache, return_dict):
        self.calls.append({"tokens": input_ids.detach().clone(), "mask": attention_mask.detach().clone(),
                           "positions": position_ids.detach().clone(), "training": self.training,
                           "grad_enabled": torch.is_grad_enabled()})
        hidden = (self.embedding(input_ids)*attention_mask[:, :, None]).cumsum(1)
        return SimpleNamespace(last_hidden_state=hidden)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = TinyBackbone()
        self.head = torch.nn.Linear(6, 32, bias=False)

    def get_base_model(self):
        return self

    def get_output_embeddings(self):
        return self.head


class TinyPolicy(BatchedOrderbookPolicy):
    """Bypasses ONLY real runtime construction/identity; uses actual primitives."""
    def __init__(self, role="actor", batch_size=2, token_width=8):
        self.torch, self.device, self.role = torch, "cpu", role
        self.config = default_config("a"*32, batch_size=batch_size, token_width=token_width,
                                     learning_rate=.001, gradient_clip=1000.)
        with torch.random.fork_rng():
            torch.manual_seed(77001)
            self.model = TinyModel()
        self.model.eval()
        self.tokenizer = TinyTokenizer()
        self.labels = list("ABCDEFGHIJKLMNOP")
        self.label_ids = list(range(1, 17))
        self.parameters = dict(self.model.named_parameters())
        self.optimizer = torch.optim.Adam(self.parameters.values(), lr=self.config["learning_rate"])
        self.base_identity = {"synthetic_cpu_test_only": True}
        self.poisoned, self.pending_version = False, None
        self._attempted_versions, self._attempted_intents = set(), set()
        self.last_failure = None
        self.bind_for_test(0)

    def bind_for_test(self, version):
        """Synthetic binding only; this does not test disk publication."""
        self.binding = {"checkpoint_id": "base" if version == 0 else f"cycle{version}",
                        "version": version, "adapter_sha256": digest(self.adapter_identity()),
                        "base_identity": deepcopy(self.base_identity)}
        self.bound_adapter = self.adapter_identity()
        self.pending_version = None

    def _optimizer_identity(self):
        states = self.optimizer.state_dict()["state"]
        steps = {int(s["step"].item()) for s in states.values()}
        if len(steps) > 1: raise ValueError("Synthetic Adam chain differs")
        moments = {str(k): {n: (v.tolist() if isinstance(v, torch.Tensor) else v) for n,v in s.items()}
                   for k,s in states.items()}
        return {"step": next(iter(steps), 0), "moments_sha256": digest(moments)}

    def _state_identity(self):
        return {"adapter": self.adapter_identity(), "optimizer": self._optimizer_identity(),
                "binding": deepcopy(self.binding), "pending_version": self.pending_version,
                "training": self.model.training, "config": digest(self.config),
                "rng": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()}

    def verify_frozen(self):
        return "synthetic-no-frozen-backbone"


def make_policy(role="actor", batch_size=2, token_width=8):
    return TinyPolicy(role, batch_size, token_width)


def examples(count=5):
    result = []
    for i in range(count):
        request = public_request(i)
        result.append({"example_id": f"example-{i}", "split": "sft_train", "request": request,
            "target_action": deepcopy(request["actions"][i%2]), "target_index": i%2, "weight": i+1.})
    return result


def resign(report):
    report.pop("report_sha256", None)
    report["report_sha256"] = digest(report)
    return report


class ThroughputPolicyTests(unittest.TestCase):
    def reference(self, learner, data):
        actor = make_policy("actor", learner.config["inference_batch_size"], learner.config["max_context_tokens"])
        actor.model.load_state_dict(learner.model.state_dict()); actor.bind_for_test(learner.binding["version"])
        return actor.score_requests([e["request"] for e in data], actor.binding)

    def test_import_loads_no_neural_runtime(self):
        script = "import sys; import selfplay.orderbook_throughput_v1.policy; assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules"
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        subprocess.run([sys.executable, "-c", script], check=True, env=env, capture_output=True)

    def test_fixed_real_batches_and_tail_masks(self):
        policy = make_policy()
        requests = [public_request(i) for i in range(5)]
        report = policy.score_requests(requests, policy.binding)
        calls = policy.model.model.calls
        self.assertEqual(len(calls), 3)
        self.assertEqual([p["active_count"] for p in report["plans"]], [2,2,1])
        self.assertEqual([tuple(c["tokens"].shape) for c in calls], [(2,8)]*3)
        self.assertTrue(torch.equal(calls[-1]["tokens"][0], calls[-1]["tokens"][1]))
        self.assertEqual(len(report["rows"]), 5)
        for call in calls:
            self.assertFalse(call["grad_enabled"])
            self.assertTrue(torch.equal(call["positions"], (call["mask"].long().cumsum(-1)-1).clamp(min=0)))
        for row in report["rows"]:
            self.assertAlmostEqual(sum(__import__('math').exp(v) for v in row["log_probs"]), 1., places=6)

    def test_native_choose_matches_seed_and_keeps_full_provenance(self):
        policy = make_policy()
        requests = [public_request(i) for i in range(5)]
        before = torch.get_rng_state().clone()
        rows = policy.choose(requests, policy.binding)
        self.assertEqual(len(policy.model.model.calls), 3)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        for request, row in zip(requests, rows):
            for key,value in request.items(): self.assertEqual(row[key], value)
            p = torch.softmax(torch.tensor(row["old_log_probs"], dtype=torch.float64), -1)
            g = torch.Generator(device="cpu").manual_seed(request["sample_seed"])
            self.assertEqual(row["action_index"], int(torch.multinomial(p,1,generator=g)))
            self.assertEqual(row["action"], request["actions"][row["action_index"]])
            self.assertEqual(row["checkpoint"], policy.binding)
            self.assertFalse(row["thinking"])
            self.assertEqual(row["execution_batch"]["physical_batch_size"],2)

    def test_weighted_mean_matches_independent_single_batch_gradient(self):
        learner, oracle = make_policy("learner",2), make_policy("learner",8)
        data = examples(5)
        ref = self.reference(learner,data)
        # Independent mathematical oracle: one B=8 forward and one mean loss,
        # versus implementation B=2 microbatches with a partial final batch.
        oracle.model.train()
        prepared = [oracle._request(e["request"]) for e in data]
        lp = oracle.log_probs(prepared)
        losses = torch.stack([-lp[i,e["target_index"]]*e["weight"] for i,e in enumerate(data)])
        expected_loss = losses.sum()/sum(e["weight"] for e in data)
        expected_loss.backward(); oracle.optimizer.step()
        intent = learner.optimizer_intent(data,ref,"weighted-step")
        report = learner.supervised_step(data,learner.binding,ref,intent)
        self.assertAlmostEqual(report["loss"], float(expected_loss.detach()), places=6)
        for name,param in learner.parameters.items():
            self.assertTrue(torch.allclose(param,oracle.parameters[name],atol=1e-7,rtol=1e-6), name)
        self.assertEqual(report["physical_forward_calls"],6)
        self.assertEqual(report["backward_calls"],3)
        self.assertEqual(len(report["gate_records"]),10)
        self.assertIsNone(learner.binding)
        self.assertEqual(learner.pending_version,1)
        self.assertEqual(report["optimizer_after"]["step"],1)

    def test_semantic_permutation_resolves_target_and_rejects_stale_index(self):
        data = examples(1)
        data[0]["request"]["actions"].reverse()
        with self.assertRaisesRegex(ValueError,"semantic"): semantic_targets(data)
        data[0]["target_index"] = 1
        self.assertEqual(semantic_targets(data)[0],[1])

    def test_paired_same_state_menu_presentations_score_and_train(self):
        learner = make_policy("learner")
        first = examples(1)[0]
        second = deepcopy(first)
        second["example_id"] = "paired-presentation"
        second["request"]["actions"].reverse()
        second["request"]["menu_seed"] += 10
        second["target_index"] = 1
        data = [first, second]
        self.assertEqual(semantic_targets(data)[0], [0,1])
        self.assertEqual(first["request"]["observation"],second["request"]["observation"])
        ref = self.reference(learner,data)
        self.assertEqual(len(ref["rows"]),2)
        report = learner.supervised_step(data,learner.binding,ref,learner.optimizer_intent(data,ref,"paired"))
        self.assertEqual(report["target_indices"],[0,1])
        self.assertEqual(report["optimizer_steps"],1)
        actor = make_policy("actor")
        with self.assertRaisesRegex(ValueError,"duplicate a decision"):
            actor.choose([e["request"] for e in data],actor.binding)

    def test_hidden_fields_and_nontraining_splits_rejected(self):
        for location in ("request","observation","rules","account"):
            request = public_request()
            obj = request if location == "request" else request["observation"] if location == "observation" else request["observation"][location]
            obj["terminal_value"] = 101
            with self.subTest(location=location), self.assertRaises(ValueError): validate_public_request(request)
        data=examples(1);data[0]["split"]="validation"
        with self.assertRaises(ValueError): semantic_targets(data)
        request=public_request();request["observation"]["rules"]["objective"]={"terminal_value":101}
        with self.assertRaises(ValueError):validate_public_request(request)

    def test_tampered_prompt_or_duplicate_decision_rejected(self):
        policy=make_policy()
        request=public_request();request["prompt"]="target is BUY"
        with self.assertRaises(ValueError): policy.score_requests([request],policy.binding)
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            policy.score_requests([public_request(),public_request()],policy.binding)

    def test_reference_digest_and_geometry_rejected_before_attempt(self):
        for mutate in (lambda r:r["plans"][0].update(token_width=7),
                       lambda r:r.update(run_id="b"*32),
                       lambda r:r["rows"].reverse(),
                       lambda r:r.update(source_role="learner")):
            learner=make_policy("learner");data=examples(3);ref=self.reference(learner,data)
            mutate(ref);resign(ref)
            intent=learner.optimizer_intent(data,ref,"invalid-ref")
            with self.assertRaises(ValueError):learner.supervised_step(data,learner.binding,ref,intent)
            self.assertEqual(learner._optimizer_identity()["step"],0)
            self.assertFalse(learner._attempted_versions)

    def test_full_vector_mismatch_poisons_before_adam(self):
        learner=make_policy("learner");data=examples(3);ref=self.reference(learner,data)
        ref["rows"][0]["log_probs"].reverse();resign(ref)
        intent=learner.optimizer_intent(data,ref,"mismatch")
        before=learner.adapter_identity()
        with self.assertRaisesRegex(ValueError,".002"):
            learner.supervised_step(data,learner.binding,ref,intent)
        self.assertEqual(before,learner.adapter_identity())
        self.assertEqual(learner.last_failure["optimizer_steps"],0)
        self.assertTrue(learner.poisoned)
        with self.assertRaises(ValueError): learner.score_requests([public_request()],learner.binding)

    def test_train_mode_mismatch_passes_no_optimizer(self):
        learner=make_policy("learner");data=examples(3);ref=self.reference(learner,data)
        original=learner.log_probs
        def divergent(rows):
            lp=original(rows)
            return torch.log_softmax(lp+torch.arange(lp.shape[1])*.1,dim=-1) if learner.model.training else lp
        learner.log_probs=divergent
        with self.assertRaises(ValueError):
            learner.supervised_step(data,learner.binding,ref,learner.optimizer_intent(data,ref,"train-mismatch"))
        self.assertEqual(learner._optimizer_identity()["step"],0)
        self.assertFalse(learner.last_failure["optimizer_step_attempted"])

    def test_ambiguous_step_keeps_no_action_ready_policy_and_no_retry(self):
        learner=make_policy("learner");data=examples(3);ref=self.reference(learner,data)
        binding=deepcopy(learner.binding);original=learner.optimizer.step
        def ambiguous():
            original()
            raise RuntimeError("synthetic post-mutation error")
        learner.optimizer.step=ambiguous
        intent=learner.optimizer_intent(data,ref,"ambiguous")
        with self.assertRaises(RuntimeError): learner.supervised_step(data,binding,ref,intent)
        self.assertEqual(learner._optimizer_identity()["step"],1)
        self.assertTrue(learner.poisoned)
        self.assertIsNone(learner.last_failure["optimizer_steps"])
        with self.assertRaises(ValueError): learner.supervised_step(data,binding,ref,intent)
        with self.assertRaises(ValueError): learner.score_requests([public_request()],binding)

    def test_nonfinite_training_raw_evidence_survives(self):
        learner=make_policy("learner");data=examples(3);ref=self.reference(learner,data)
        original=learner.log_probs
        def nonfinite(rows):
            out=original(rows)
            return out*float("nan") if learner.model.training else out
        learner.log_probs=nonfinite
        with self.assertRaises(ValueError):
            learner.supervised_step(data,learner.binding,ref,learner.optimizer_intent(data,ref,"nan"))
        raw=learner.last_failure["raw_numerical_failure"]["raw_log_probs"]
        self.assertEqual(raw[0],{"nonfinite_float":"nan"})
        self.assertEqual(learner.last_failure["optimizer_steps"],0)

    def test_nonfinite_gradient_is_rejected_before_adam(self):
        learner=make_policy("learner");data=examples(3);ref=self.reference(learner,data)
        next(iter(learner.parameters.values())).register_hook(lambda grad:grad*float("nan"))
        with self.assertRaisesRegex(FloatingPointError,"gradients"):
            learner.supervised_step(data,learner.binding,ref,learner.optimizer_intent(data,ref,"nan-grad"))
        self.assertEqual(learner._optimizer_identity()["step"],0)
        self.assertTrue(learner.poisoned)

    def test_duplicate_intent_and_stale_binding_rejected(self):
        learner=make_policy("learner");data=examples(3);ref=self.reference(learner,data)
        old=deepcopy(learner.binding)
        learner.supervised_step(data,old,ref,learner.optimizer_intent(data,ref,"once"))
        learner.bind_for_test(1)
        with self.assertRaises(ValueError):learner.supervised_step(data,old,ref,learner.optimizer_intent(data,ref,"stale"))
        fresh=self.reference(learner,data)
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            learner.supervised_step(data,learner.binding,fresh,learner.optimizer_intent(data,fresh,"once"))

    def test_old_checkpoint_rejected_before_tensor_loading(self):
        policy=make_policy()
        with tempfile.TemporaryDirectory() as folder:
            config=deepcopy(policy.config);config["study"]="orderbook_learning_v1"
            (Path(folder)/"policy.json").write_text(json.dumps({"config":config}))
            with self.assertRaises(ValueError):policy.load_checkpoint(folder,{})
            config=deepcopy(policy.config);config["run_id"]="b"*32
            (Path(folder)/"policy.json").write_text(json.dumps({"config":config}))
            with self.assertRaises(ValueError):policy.load_checkpoint(folder,{})
        learner=make_policy("learner")
        with self.assertRaisesRegex(ValueError,"resume"):learner.load_checkpoint("missing",{})

    def test_zero_dropout_and_legacy_entrypoints(self):
        policy=make_policy()
        policy.model.dropout=torch.nn.Dropout(.1)
        with self.assertRaisesRegex(ValueError,"dropout"):policy.score_requests([public_request()],policy.binding)
        for method in ("train_cohort","profile_cohort","full_likelihood_gate","gate_at_checkpoint", "numerical_smoke",
                       "mechanics_smoke", "sample_batch"):
            with self.assertRaises(ValueError):getattr(policy,method)()

    def test_configuration_never_silently_falls_back(self):
        config=default_config("a"*32,batch_size=8)
        for mutate in (lambda c:c.update(likelihood_tolerance=.02),
                       lambda c:c.update(microbatch_size=2),
                       lambda c:c.update(physical_execution_contract={"physical_batch_size":1}),
                       lambda c:c.update(study="orderbook_learning_v1")):
            c=deepcopy(config);mutate(c)
            with self.assertRaises(ValueError):validate_config(c)


if __name__ == "__main__":
    unittest.main()
