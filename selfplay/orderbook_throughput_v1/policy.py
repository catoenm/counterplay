"""Unlaunched true-batch menu-policy primitives; imports load no neural runtime.

The Qwen loader/identity code is reused from ``arena_mixed``, NEVER its scalar
subclass. Runtime arithmetic remains NF4/FP32/eager/TF32-off. Every forward has
the run's fixed B x T geometry, including a partial final batch. Inactive rows
repeat the first active request and contribute neither output nor loss.

This is not a runner or a CUDA admission certificate. The caller must durably
commit an exact optimizer intent and independent actor receipt BEFORE calling
``supervised_step``, commit the result, then publish ``cycleN`` with inherited
``save_checkpoint``. Ambiguous calls cannot be retried; learner resume is not
implemented. The old RL/profile/gate entry points are deliberately disabled.
CPU synthetic tests cannot establish Qwen/CUDA batch equivalence at .002.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import re
import time

from selfplay.arena_mixed import cuda_policy as shared

STUDY = "orderbook_throughput_v1"
TOLERANCE = .002
digest = shared.digest
RAW_KEYS = {"episode_id", "environment", "scenario_family_id", "turn", "player",
            "observation", "actions", "menu_seed", "sample_seed"}
PREPARED_KEYS = {"prompt", "rendered_prompt", "input_ids", "input_ids_sha256",
                 "prompt_sha256", "menu_sha256", "labels_sha256", "actor_config_sha256",
                 "base_identity", "throughput_contract_sha256"}
OBSERVATION_KEYS = {"game", "player", "round", "rounds_remaining", "rules",
                    "private_signal", "account", "book", "own_orders", "recent_trades", "role_count"}
RULE_KEYS = {"objective", "terminal_reward", "settlement", "signal", "value_prior",
             "execution", "background", "public_price_anchor", "fee_per_unit_per_side"}


def execution_contract(batch_size, token_width):
    if (type(batch_size) is not int or not 1 <= batch_size <= 64
            or type(token_width) is not int or not 1 <= token_width <= 1170):
        raise ValueError("Explicit batch size 1..64 and token width 1..1170 required")
    return {"version": 1, "physical_batch_size": batch_size, "token_width": token_width,
            "padding": "right", "inactive_rows": "repeat_first_active_masked_from_loss_and_outputs",
            "likelihood_tolerance": TOLERANCE}


def validate_config(config):
    result = shared.validate_config(config)
    contract = execution_contract(result.get("inference_batch_size"), result.get("max_context_tokens"))
    if (result.get("study") != STUDY or not isinstance(result.get("run_id"), str)
            or not re.fullmatch(r"[0-9a-f]{32}", result["run_id"])
            or result.get("execution_contract") != contract
            or result.get("microbatch_size") != contract["physical_batch_size"]
            or result.get("likelihood_tolerance") != TOLERANCE
            or result.get("environment_weights") != {"market": 1.0}
            or "physical_execution_contract" in result):
        raise ValueError("Fresh run-specific throughput geometry and unchanged .002 gate required")
    return result


def default_config(run_id, *, batch_size=8, token_width=1170, **overrides):
    return validate_config(shared.default_config({"market": 1.0}, **{
        "study": STUDY, "run_id": run_id, "seed": 973117,
        "inference_batch_size": batch_size, "microbatch_size": batch_size,
        "max_context_tokens": token_width, "execution_contract": execution_contract(batch_size, token_width),
        **overrides}))


def _exact_keys(value, keys, name):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError("Unexpected fields in public " + name)


def validate_public_request(request):
    """Reject undeclared/teacher/terminal fields, including nested view fields.

    This checks the public schema, not whether a caller invented a field's
    value. A future collector still has to bind the observation to its replay.
    """
    if (not isinstance(request, dict) or not RAW_KEYS <= set(request)
            or set(request) - RAW_KEYS - PREPARED_KEYS):
        raise ValueError("Exact public request schema required")
    if (request["environment"] != "market"
            or any(not isinstance(request[k], str) or not request[k] for k in ("episode_id", "scenario_family_id"))
            or type(request["player"]) is not int or request["player"] not in (0, 1)
            or type(request["turn"]) is not int or request["turn"] < 0
            or any(type(request[k]) is not int or not 0 <= request[k] < 2**63 for k in ("menu_seed", "sample_seed"))):
        raise ValueError("Invalid public decision identity")
    obs = request["observation"]
    _exact_keys(obs, OBSERVATION_KEYS, "observation")
    if (obs["game"] != "orderbook_v2" or obs["player"] != request["player"]
            or obs["round"] != request["turn"] or obs["role_count"] != 2):
        raise ValueError("Observation and public decision identity differ")
    _exact_keys(obs["rules"], RULE_KEYS, "rules")
    for key in ("objective", "terminal_reward", "settlement", "signal", "execution", "background"):
        if not isinstance(obs["rules"][key], str):
            raise ValueError("Public rule descriptions must be text, not hidden objects")
    prior = obs["rules"]["value_prior"]
    if not isinstance(prior, list) or len(prior) != 2 or any(type(x) is not int for x in prior):
        raise ValueError("Public value-prior bounds required")
    for value in (obs["private_signal"], obs["round"], obs["rounds_remaining"], obs["player"], obs["role_count"],
                  obs["rules"]["public_price_anchor"], obs["rules"]["fee_per_unit_per_side"]):
        if type(value) is not int:
            raise ValueError("Public orderbook scalar fields must be integers")
    _exact_keys(obs["account"], {"cash", "inventory", "reserved_cash", "reserved_inventory"}, "account")
    if any(type(v) is not int for v in obs["account"].values()):
        raise ValueError("Public account fields must be integers")
    _exact_keys(obs["book"], {"bids", "asks"}, "book")
    for side in ("bids", "asks"):
        if not isinstance(obs["book"][side], list):
            raise ValueError("Book levels must be a list")
        for row in obs["book"][side]:
            _exact_keys(row, {"price", "quantity"}, "book level")
            if any(type(v) is not int for v in row.values()):
                raise ValueError("Public book levels must contain integer values")
    for key, fields in (("own_orders", {"id", "side", "price", "quantity"}),
                        ("recent_trades", {"round", "price", "quantity"})):
        if not isinstance(obs[key], list):
            raise ValueError("Public order/trade collection must be a list")
        for row in obs[key]:
            _exact_keys(row, fields, key)
            if any(type(row[k]) is not int for k in fields-{"side"}):
                raise ValueError("Public orders/trades must contain integer scalar values")
            if "side" in row and row["side"] not in {"buy", "sell"}:
                raise ValueError("Invalid public order side")
    actions = request["actions"]
    if (not isinstance(actions, list) or not 1 <= len(actions) <= 14
            or len({shared.canonical(a) for a in actions}) != len(actions)
            or {"type": "hold"} not in actions):
        raise ValueError("Unique legal menu with hold required")
    for action in actions:
        if not isinstance(action, dict) or action.get("type") not in {"hold", "cancel", "limit"}:
            raise ValueError("Unknown action")
        if action["type"] == "limit":
            _exact_keys(action, {"type", "side", "price", "quantity"}, "limit action")
            if (action["side"] not in {"buy", "sell"} or type(action["price"]) is not int
                    or type(action["quantity"]) is not int or action["quantity"] < 1):
                raise ValueError("Invalid limit action")
        else:
            _exact_keys(action, {"type"}, "action")
    # Forbid non-finite JSON and non-JSON hidden payloads before prompt rendering.
    shared.canonical(request)
    return request


def semantic_targets(examples):
    if not isinstance(examples, list) or not examples:
        raise ValueError("Nonempty supervised examples required")
    seen, targets, weights = set(), [], []
    for example in examples:
        if (not isinstance(example, dict) or example.get("split") != "sft_train"
                or not isinstance(example.get("example_id"), str) or not example["example_id"]
                or example["example_id"] in seen):
            raise ValueError("Unique sft_train examples only; held-out data cannot train")
        seen.add(example["example_id"])
        request = validate_public_request(example["request"])
        matches = [i for i, action in enumerate(request["actions"]) if action == example.get("target_action")]
        if len(matches) != 1 or ("target_index" in example and
                (type(example["target_index"]) is not int or example["target_index"] != matches[0])):
            raise ValueError("Teacher index must match the semantic action in this exact menu")
        weight = example.get("weight", 1.0)
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("Finite positive example weight required")
        targets.append(matches[0]); weights.append(float(weight))
    if not math.isfinite(sum(weights)):
        raise ValueError("Total example weight must be finite")
    return targets, weights


def batch_plan(rows, config):
    config = validate_config(config)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Nonempty prepared request list required")
    # Counterfactual menu presentations of the SAME visible state are valid
    # diagnostic/training rows; exact duplicate presentations are not.
    keys = [(r["episode_id"], r["turn"], r["player"], r["menu_seed"], digest(r["actions"])) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate presented request identity in batch")
    b, width = config["inference_batch_size"], config["max_context_tokens"]
    plans = []
    for offset in range(0, len(rows), b):
        active = rows[offset:offset+b]
        if any(not isinstance(r.get("input_ids"), list) or not 1 <= len(r["input_ids"]) <= width
               or any(type(x) is not int or x < 0 for x in r["input_ids"]) for r in active):
            raise ValueError("Prepared tokens exceed the fixed geometry")
        plan = {"batch_index": len(plans), "start": offset, "active_count": len(active),
                "physical_batch_size": b, "token_width": width,
                "contract_sha256": digest(config["execution_contract"]),
                "request_sha256s": [digest(r) for r in active],
                "input_lengths": [len(r["input_ids"]) for r in active]}
        plans.append({**plan, "plan_sha256": digest(plan)})
    return plans


def validate_vector(vector, width):
    if (not isinstance(vector, list) or len(vector) != width or not vector
            or any(type(x) not in (int, float) or not math.isfinite(x) or x > 1e-5 for x in vector)
            or abs(sum(math.exp(x) for x in vector)-1.) > 1e-5):
        raise ValueError("Finite normalized full-menu vector required")
    return vector


class BatchedOrderbookPolicy(shared.CudaActionPolicy):
    def __init__(self, model_dir, config, role="learner"):
        super().__init__(model_dir, validate_config(config), role)
        self._attempted_versions = set()
        self._attempted_intents = set()
        self.runtime["execution_contract"] = deepcopy(config["execution_contract"])
        self.runtime["cuda_batch_equivalence_verified"] = False

    def _request(self, request):
        validate_config(self.config); validate_public_request(request)
        row = super()._request(request)
        contract_sha = digest(self.config["execution_contract"])
        if "throughput_contract_sha256" in row and row["throughput_contract_sha256"] != contract_sha:
            raise ValueError("Request execution contract differs")
        return {**row, "throughput_contract_sha256": contract_sha}

    def arrays(self, rows):
        """Fixed physical B x T, with nonempty dummy inputs and no dummy loss."""
        config = validate_config(self.config)
        b, width = config["inference_batch_size"], config["max_context_tokens"]
        if not rows or len(rows) > b:
            raise ValueError("Exactly one nonempty physical batch required")
        padded = list(rows) + [rows[0]]*(b-len(rows))
        inputs = [r["input_ids"] for r in padded]
        if any(not 1 <= len(ids) <= width for ids in inputs):
            raise ValueError("Input outside fixed token width")
        torch = self.torch
        pad = self.tokenizer.pad_token_id
        if pad is None: pad = self.tokenizer.eos_token_id
        tokens = torch.tensor([ids+[pad]*(width-len(ids)) for ids in inputs], device=self.device, dtype=torch.long)
        lengths = torch.tensor([len(ids) for ids in inputs], device=self.device, dtype=torch.long)
        mask = torch.arange(width, device=self.device)[None, :] < lengths[:, None]
        positions = (mask.long().cumsum(-1)-1).clamp(min=0)
        counts = torch.tensor([len(r["actions"]) for r in padded], device=self.device, dtype=torch.long)
        return tokens, mask, positions, lengths, counts

    def log_probs(self, rows):
        """ONE transformer forward per physical batch; never a scalar loop."""
        torch = self.torch
        tokens, mask, positions, lengths, counts = self.arrays(rows)
        base = self.model.get_base_model()
        hidden = base.model(input_ids=tokens, attention_mask=mask, position_ids=positions,
                            use_cache=False, return_dict=True).last_hidden_state
        last = hidden[torch.arange(tokens.shape[0], device=self.device), lengths-1]
        logits = base.get_output_embeddings()(last).float()
        logits = logits[:, torch.tensor(self.label_ids, dtype=torch.long, device=self.device)]
        legal = torch.arange(len(self.labels), device=self.device)[None, :] < counts[:, None]
        return torch.log_softmax(logits.masked_fill(~legal, -1e9), dim=-1)[:len(rows)]

    def _vector(self, tensor, row, context):
        vector = tensor[:len(row["actions"])].detach().cpu().tolist()
        try:
            return validate_vector(vector, len(row["actions"]))
        except Exception:
            self.last_failure = {"kind": "throughput_invalid_vector", "context": context,
                "request_sha256": digest(row), "raw_log_probs": [v if math.isfinite(v)
                    else {"nonfinite_float": repr(v)} for v in vector]}
            raise

    def _prepared(self, requests):
        if not isinstance(requests, list) or not requests:
            raise ValueError("Nonempty public request list required")
        rows = [self._request(r) for r in requests]
        return rows, batch_plan(rows, self.config)

    def _assert_configured_mode(self):
        validate_config(self.config)
        if any(isinstance(module, self.torch.nn.Dropout) and module.p for module in self.model.modules()):
            raise ValueError("Zero dropout is required in actor and learner")

    def score_requests(self, requests, binding):
        self._assert_configured_mode(); self._assert_bound(binding)
        rows, plans = self._prepared(requests)
        before, mode = self._state_identity(), self.model.training
        started, scores = time.monotonic(), []
        try:
            self.model.eval()
            with self.torch.no_grad():
                for plan in plans:
                    batch = rows[plan["start"]:plan["start"]+plan["active_count"]]
                    actual = self.log_probs(batch)
                    scores.extend({"request_sha256": digest(row), "log_probs": self._vector(actual[i], row, "score"),
                                   "plan_sha256": plan["plan_sha256"], "batch_row_index": i}
                                  for i, row in enumerate(batch))
        finally:
            self.model.train(mode)
        if self._state_identity() != before:
            self.poisoned = True
            raise ValueError("Scoring changed bound policy state")
        report = {"kind": "throughput_scores_v1", "source_role": self.role,
            "run_id": self.config["run_id"], "config_sha256": digest(self.config),
            "binding": deepcopy(binding), "plans": plans, "rows": scores,
            "state_unchanged": True, "optimizer_steps": 0, "sampled_actions": 0,
            "physical_forward_calls": len(plans), "active_rows": len(rows),
            "elapsed_seconds": time.monotonic()-started}
        return {**report, "report_sha256": digest(report)}

    def choose(self, requests, checkpointbinding):
        if self.role != "actor":
            raise ValueError("Native sampling requires the bound actor")
        rows, plans = self._prepared(requests)
        keys = [(r["episode_id"], r["turn"], r["player"]) for r in rows]
        if len(keys) != len(set(keys)):
            raise ValueError("Sampling cannot duplicate a decision with another menu presentation")
        scores = self.score_requests(requests, checkpointbinding)
        result = []
        for index, (row, score) in enumerate(zip(rows, scores["rows"], strict=True)):
            old = score["log_probs"]
            probabilities = self.torch.softmax(self.torch.tensor(old, dtype=self.torch.float64), dim=-1)
            generator = self.torch.Generator(device="cpu").manual_seed(row["sample_seed"])
            pick = int(self.torch.multinomial(probabilities, 1, generator=generator).item())
            plan = plans[index // self.config["inference_batch_size"]]
            result.append({**row, "action_index": pick, "action": deepcopy(row["actions"][pick]),
                "action_label": self.labels[pick], "action_token_id": self.label_ids[pick],
                "old_log_prob": old[pick], "old_log_probs": old,
                "entropy": float(-(probabilities*probabilities.clamp_min(1e-300).log()).sum()),
                "checkpoint": deepcopy(checkpointbinding), "policy_version": checkpointbinding["version"],
                "actor_snapshot_sha256": checkpointbinding["adapter_sha256"], "thinking": False,
                "execution_batch": deepcopy(plan), "batch_row_index": score["batch_row_index"],
                "score_report_sha256": scores["report_sha256"]})
        return result

    def optimizer_intent(self, examples, actor_scores, operation_id):
        """Return exact intent payload. CALLER must commit it before step."""
        if not isinstance(operation_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", operation_id):
            raise ValueError("Explicit unique operation ID required")
        return {"kind": "throughput_supervised_intent_v1", "operation_id": operation_id,
                "run_id": self.config["run_id"], "source": deepcopy(self.binding),
                "examples_sha256": digest(examples), "actor_scores_sha256": digest(actor_scores)}

    def _reference(self, rows, plans, actor_scores, binding):
        reference = deepcopy(actor_scores)
        committed = reference.pop("report_sha256", None)
        if (committed != digest(reference) or reference.get("kind") != "throughput_scores_v1"
                or reference.get("source_role") != "actor" or reference.get("binding") != binding
                or reference.get("run_id") != self.config["run_id"]
                or reference.get("config_sha256") != digest(self.config)
                or reference.get("plans") != plans or reference.get("optimizer_steps") != 0
                or reference.get("sampled_actions") != 0 or reference.get("state_unchanged") is not True
                or reference.get("physical_forward_calls") != len(plans)
                or reference.get("active_rows") != len(rows)
                or not isinstance(reference.get("rows"), list) or len(reference["rows"]) != len(rows)):
            raise ValueError("Independent actor reference/config/binding/batch geometry differs")
        for index, (row, score) in enumerate(zip(rows, reference["rows"], strict=True)):
            plan = plans[index // self.config["inference_batch_size"]]
            if (set(score) != {"request_sha256", "log_probs", "plan_sha256", "batch_row_index"}
                    or score["request_sha256"] != digest(row) or score["plan_sha256"] != plan["plan_sha256"]
                    or score["batch_row_index"] != index-plan["start"]):
                raise ValueError("Actor vector row order or batch membership differs")
            validate_vector(score["log_probs"], len(row["actions"]))
        return reference["rows"]

    def supervised_step(self, examples, binding, actor_scores, intent):
        """One globally weighted teacher-CE step; no scalar fallback or retry.

        Eval and gradient-bearing train vectors each pass the same full .002
        comparison with the independently saved actor, in the identical plan.
        Training gate forwards are reused for backward (no redundant third
        learner pass). All comparisons finish before optimizer.step().
        """
        self._assert_configured_mode(); self._assert_bound(binding)
        if self.role != "learner": raise ValueError("Only learner may update")
        targets, weights = semantic_targets(examples)
        rows, plans = self._prepared([e["request"] for e in examples])
        reference = self._reference(rows, plans, actor_scores, binding)
        if (not isinstance(intent, dict) or intent != self.optimizer_intent(examples, actor_scores, intent.get("operation_id"))):
            raise ValueError("Exact caller-committed optimizer intent required")
        version = binding["version"]+1
        if version in self._attempted_versions or intent["operation_id"] in self._attempted_intents:
            raise ValueError("Duplicate or previously ambiguous optimizer attempt")
        before = self._optimizer_identity()
        if before["step"] != binding["version"]: raise ValueError("Adam and published version differ")
        self._attempted_versions.add(version); self._attempted_intents.add(intent["operation_id"])
        self.last_failure = None
        original = {n: p.detach().clone() for n, p in self.parameters.items()}
        total_weight, losses, gate_records = sum(weights), [], []
        attempted, started = False, time.monotonic()
        try:
            self.optimizer.zero_grad(set_to_none=True)
            for training in (False, True):
                self.model.train(training)
                for plan in plans:
                    start, count = plan["start"], plan["active_count"]
                    batch = rows[start:start+count]
                    with self.torch.set_grad_enabled(training):
                        actual = self.log_probs(batch)
                        for i, row in enumerate(batch):
                            vector = self._vector(actual[i], row, "train_gate" if training else "eval_gate")
                            error = max(abs(a-b) for a,b in zip(vector, reference[start+i]["log_probs"], strict=True))
                            gate_records.append({"index": start+i, "mode": "train" if training else "eval",
                                "plan_sha256": plan["plan_sha256"], "actual_log_probs": vector,
                                "max_error": error, "passed": error <= TOLERANCE})
                            if error > TOLERANCE: raise ValueError("Full vector differs by more than .002")
                        if training:
                            selected = self.torch.tensor(targets[start:start+count], device=self.device, dtype=self.torch.long)
                            w = self.torch.tensor([x/total_weight for x in weights[start:start+count]], device=self.device)
                            loss = -(actual.gather(1, selected[:, None]).squeeze(1)*w).sum()
                            if not bool(self.torch.isfinite(loss)): raise FloatingPointError("Nonfinite supervised loss")
                            loss.backward(); losses.append(float(loss.detach()))
            if any(p.grad is None or not bool(self.torch.isfinite(p.grad).all()) for p in self.parameters.values()):
                raise FloatingPointError("Missing or nonfinite gradients")
            norm = self.torch.nn.utils.clip_grad_norm_(list(self.parameters.values()), self.config["gradient_clip"], error_if_nonfinite=True)
            if float(norm) <= 0: raise ValueError("Zero gradient cannot claim an optimizer update")
            attempted = True
            self.optimizer.step()
            if any(not bool(self.torch.isfinite(p).all()) for p in self.parameters.values()):
                raise FloatingPointError("Nonfinite adapter after step")
            after = self._optimizer_identity()
            if after["step"] != before["step"]+1: raise ValueError("Adam did not advance exactly once")
            delta = math.sqrt(sum(float((p.detach()-original[n]).double().square().sum()) for n,p in self.parameters.items()))
            if not math.isfinite(delta) or delta <= 0: raise ValueError("No finite genuine parameter change")
            self.verify_frozen()
            self.binding = None; self.bound_adapter = None; self.pending_version = version
            report = {"kind": "throughput_supervised_step_v1", "passed": True, "source": deepcopy(binding),
                "intent_sha256": digest(intent), "actor_scores_sha256": digest(actor_scores),
                "examples_sha256": digest(examples), "objective": "globally_weighted_teacher_cross_entropy",
                "examples": len(rows), "total_weight": total_weight, "target_indices": targets,
                "plans": plans, "gate_records": gate_records, "tolerance": TOLERANCE,
                "physical_forward_calls": 2*len(plans), "backward_calls": len(plans),
                "optimizer_steps": 1, "optimizer_before": before, "optimizer_after": after,
                "pending_version": version, "loss": sum(losses), "batch_losses": losses,
                "gradient_norm_before_clip": float(norm), "parameter_delta_l2": delta,
                "elapsed_seconds": time.monotonic()-started}
            return {**report, "report_sha256": digest(report)}
        except BaseException as error:
            prior = deepcopy(self.last_failure)
            self.poisoned = True
            if attempted:
                self.binding = None; self.bound_adapter = None; self.pending_version = None
            self.last_failure = {"kind": "throughput_supervised_failure_v1", "passed": False,
                "source": deepcopy(binding), "intent_sha256": digest(intent),
                "optimizer_step_attempted": attempted, "optimizer_steps": None if attempted else 0,
                "error_type": type(error).__name__, "gate_records": gate_records,
                "batch_losses": losses, "raw_numerical_failure": prior}
            raise
        finally:
            self.optimizer.zero_grad(set_to_none=True); self.model.eval()

    def checkpoint_state(self, folder):
        metadata = Path(folder)/"policy.json"
        if metadata.exists():
            config = validate_config(json.loads(metadata.read_text())["config"])
            if config != self.config: raise ValueError("Checkpoint belongs to another run/config")
        return super().checkpoint_state(folder)

    def save_checkpoint(self, folder, checkpoint_id=None, version=None):
        validate_config(self.config)
        if self.role != "learner":
            raise ValueError("Only the current learner may publish throughput checkpoints")
        return super().save_checkpoint(folder, checkpoint_id=checkpoint_id, version=version)

    def load_checkpoint(self, folder, hashes):
        if self.role != "actor": raise ValueError("Learner resume/discard is not implemented")
        metadata = Path(folder)/"policy.json"
        config = validate_config(json.loads(metadata.read_text())["config"])
        if config != self.config: raise ValueError("Old or cross-run checkpoint rejected before tensor loading")
        self.checkpoint_state(folder)
        return super().load_checkpoint(folder, hashes)

    def train_cohort(self, *args, **kwargs):
        raise ValueError("RL replay needs its own batch-plan protocol; legacy entry point disabled")

    profile_cohort = train_cohort
    numerical_smoke = train_cohort
    mechanics_smoke = train_cohort
    sample_batch = train_cohort
    full_likelihood_gate = train_cohort
    gate_at_checkpoint = train_cohort
