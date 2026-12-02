"""Fresh batched on-policy reward learning, distinct from the SFT control.

No runtime/model/provider is loaded by import. The unchanged throughput tensor
path is reused; all saved bindings/configs carry the NEW study and run identity.
The caller commits exact intents and native actor receipts before invoking an
operation, commits results before checkpoint publication, and never retries an
ambiguous operation. There is no learner resume or old-checkpoint migration.

Objective: mean over games and both seats of the mean decision log probability
times that seat's terminal p/(128+abs(p)), with fixed zero baseline. Optional
entropy is a separately reported frozen coefficient. No teacher or outcome-
dependent normalization is used. The collector must establish causal replay;
this module independently checks reward arithmetic, completeness and provenance.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace
import time

from selfplay.orderbook_throughput_v1 import policy as throughput
from selfplay.arena_mixed import cuda_policy as shared

STUDY = "orderbook_selfplay_v3"
TOLERANCE = .002
OBJECTIVE = {"kind": "on_policy_reinforce", "baseline": 0.0, "reward_scale": 128,
             "reward": "own_terminal_profit/(128+abs(own_terminal_profit))",
             "normalization": "equal_games_then_both_seats_then_decisions",
             "opponent": "same_current_checkpoint", "optimizer_steps_per_cohort": 1}
DERIVATIVE = {"kind": "central_directional_difference", "epsilon": .01,
              "relative_tolerance": .002, "scale_floor": .001,
              "direction": "unit_full_parameter_gradient", "nomination": "first_physical_batch",
              "probe_advantage": "fixed_plus_one_for_every_nominated_native_action",
              "objective": "negative_weighted_native_action_log_probability_plus_frozen_entropy_term",
              "training_use": False}
digest = shared.digest


def _geometry_config(config):
    """Read-only projection solely for the existing fixed B x T helper."""
    return {**deepcopy(config), "study": throughput.STUDY}


def validate_config(config):
    if not isinstance(config, dict) or config.get("study") != STUDY:
        raise ValueError("Fresh self-play v3 configuration required")
    throughput.validate_config(_geometry_config(config))
    if (config.get("reward_objective") != OBJECTIVE or config.get("derivative_contract") != DERIVATIVE
            or config.get("kl_coefficient") != 0. or config.get("maximum_policy_lag") != 1):
        raise ValueError("Frozen v3 on-policy objective/derivative contract required")
    return deepcopy(config)


def default_config(run_id, *, batch_size=8, token_width=1170, **overrides):
    config = throughput.default_config(run_id, batch_size=batch_size, token_width=token_width,
        seed=984117, learning_rate=3e-4, entropy_coefficient=0., kl_coefficient=0.)
    config.update(study=STUDY, reward_objective=deepcopy(OBJECTIVE), derivative_contract=deepcopy(DERIVATIVE))
    config.update(overrides)
    return validate_config(config)


def _cohort_rows(cohort, allowed_split=None):
    if (not isinstance(cohort, dict) or cohort.get("kind") != "orderbook_selfplay_v3_training_cohort"
            or cohort.get("split") not in {"train", "calibration"}
            or (allowed_split is not None and cohort["split"] != allowed_split)
            or not isinstance(cohort.get("episodes"), list) or not cohort["episodes"]):
        raise ValueError("Fresh complete training/calibration cohort required")
    binding = cohort.get("behavior_binding")
    shared.validate_binding(binding)
    if cohort.get("opponent_binding") != binding:
        raise ValueError("Both seats must use the exact same current checkpoint")
    episodes = sorted(cohort["episodes"], key=lambda e: e["episode_id"])
    identifiers, families, rows, rewards, weights = set(), set(), [], [], []
    for episode in episodes:
        identifier, family = episode.get("episode_id"), episode.get("scenario_family_id")
        if (not isinstance(identifier, str) or not identifier or identifier in identifiers
                or not isinstance(family, str) or not family or family in families
                or episode.get("learner_seats") != [0, 1]):
            raise ValueError("Unique causal episodes and both strategic learner seats required")
        identifiers.add(identifier); families.add(family)
        returns, pnl = episode.get("returns"), episode.get("pnl")
        if (not isinstance(returns, list) or len(returns) != 2 or not isinstance(pnl, list) or len(pnl) != 2
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in returns+pnl)):
            raise ValueError("Both finite causal terminal profits and returns required")
        for profit, reward in zip(pnl, returns, strict=True):
            if abs(reward-profit/(128+abs(profit))) > 1e-12 or not -1 < reward < 1:
                raise ValueError("Terminal reward differs from the fixed bounded-profit transform")
        native = episode.get("transitions")
        if not isinstance(native, list) or not native or len(native) % 2:
            raise ValueError("Both seats' complete native transitions required")
        ordered = sorted(native, key=lambda r: (r["turn"], r["player"]))
        rounds = len(ordered)//2
        if [(r.get("turn"), r.get("player")) for r in ordered] != [(t,p) for t in range(rounds) for p in (0,1)]:
            raise ValueError("Missing, duplicate or noncontiguous strategic decisions")
        for row in ordered:
            if (row.get("episode_id") != identifier or row.get("scenario_family_id") != family
                    or row.get("environment") != "market" or row.get("checkpoint") != binding
                    or row.get("policy_version") != binding["version"]
                    or row.get("actor_snapshot_sha256") != binding["adapter_sha256"]
                    or row.get("thinking") is not False
                    or row.get("terminal_return") != returns[row["player"]]
                    or row["observation"].get("rounds_remaining") != rounds-row["turn"]):
                raise ValueError("Native row identity/checkpoint/causal terminal reward differs")
            rows.append(row); rewards.append(float(returns[row["player"]]))
            weights.append(1./(len(episodes)*2*rounds))
    return rows, rewards, weights


def rl_requests(cohort):
    """Canonical learner re-score order: episode ID, then turn/player.

    Keep prepared token/provenance fields for independent identity validation;
    never move terminal returns or full simulator state into a model request.
    """
    rows, _, _ = _cohort_rows(cohort)
    return [{k: deepcopy(row[k]) for k in throughput.RAW_KEYS | throughput.PREPARED_KEYS if k in row}
            for row in rows]


def reinforce_loss(log_probs, picks, rewards, weights, legal_counts, entropy_coefficient=0.):
    """Differentiable sum of globally normalized row contributions."""
    import torch
    selected = log_probs.gather(1, picks[:, None]).squeeze(1)
    legal = torch.arange(log_probs.shape[1], device=log_probs.device)[None, :] < legal_counts[:, None]
    entropy = -torch.where(legal, log_probs.exp()*log_probs, 0.).sum(-1)
    policy = -(weights*rewards*selected).sum()
    entropy_loss = -entropy_coefficient*(weights*entropy).sum()
    return policy+entropy_loss, policy, entropy_loss


class SelfplayPolicy(throughput.BatchedOrderbookPolicy):
    def __init__(self, model_dir, config, role="learner"):
        # Skip only the throughput constructor's hard-coded STUDY validator.
        shared.CudaActionPolicy.__init__(self, model_dir, validate_config(config), role)
        self._attempted_versions, self._attempted_intents = set(), set()
        self._profile_ids, self._derivative_ids = set(), set()
        self._profile_families, self._trained_families = set(), set()
        self.runtime.update(execution_contract=deepcopy(config["execution_contract"]),
                            study=STUDY, cuda_batch_equivalence_verified=False)

    def _request(self, request):
        validate_config(self.config); throughput.validate_public_request(request)
        row = shared.CudaActionPolicy._request(self, request)
        contract = digest(self.config["execution_contract"])
        if row.get("throughput_contract_sha256", contract) != contract:
            raise ValueError("V3 request execution geometry differs")
        return {**row, "throughput_contract_sha256": contract}

    def arrays(self, rows):
        validate_config(self.config)
        proxy = SimpleNamespace(config=_geometry_config(self.config), torch=self.torch,
                                tokenizer=self.tokenizer, device=self.device)
        return throughput.BatchedOrderbookPolicy.arrays(proxy, rows)

    def _prepared(self, requests):
        if not isinstance(requests, list) or not requests:
            raise ValueError("Nonempty public request list required")
        rows = [self._request(r) for r in requests]
        return rows, throughput.batch_plan(rows, _geometry_config(self.config))

    def _assert_configured_mode(self):
        validate_config(self.config)
        if any(isinstance(m, self.torch.nn.Dropout) and m.p for m in self.model.modules()):
            raise ValueError("Zero dropout required")

    def _capture(self):
        saved = shared.CudaActionPolicy._capture(self)
        saved["attempted_versions"] = deepcopy(self._attempted_versions)
        saved["attempted_intents"] = deepcopy(self._attempted_intents)
        saved["trained_families"] = deepcopy(self._trained_families)
        return saved

    def _restore(self, saved):
        shared.CudaActionPolicy._restore(self, saved)
        self._attempted_versions = deepcopy(saved["attempted_versions"])
        self._attempted_intents = deepcopy(saved["attempted_intents"])
        self._trained_families = deepcopy(saved["trained_families"])

    def _state_identity(self):
        return {**shared.CudaActionPolicy._state_identity(self),
                "attempted_versions": sorted(self._attempted_versions),
                "attempted_intents": sorted(self._attempted_intents),
                "trained_families": sorted(self._trained_families)}

    def rl_intent(self, cohort, actor_scores, operation_id, *, operation="rl_step"):
        if (operation not in {"rl_step", "temporary_profile", "derivative_check"}
                or not isinstance(operation_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", operation_id)):
            raise ValueError("Declared operation and unique operation ID required")
        return {"kind": STUDY+"_"+operation+"_intent", "operation_id": operation_id,
                "run_id": self.config["run_id"], "config_sha256": digest(self.config),
                "source": deepcopy(self.binding), "cohort_sha256": digest(cohort),
                "actor_scores_sha256": digest(actor_scores)}

    def _intent(self, cohort, actor_scores, intent, operation):
        if (not isinstance(intent, dict) or intent != self.rl_intent(cohort, actor_scores,
                intent.get("operation_id"), operation=operation)):
            raise ValueError("Exact caller-committed operation intent required")

    def _native_row(self, row, prepared, binding):
        menu = prepared["actions"]
        lp, pick = row.get("old_log_probs"), row.get("action_index")
        throughput.validate_vector(lp, len(menu))
        if (type(pick) is not int or not 0 <= pick < len(menu) or row.get("action") != menu[pick]
                or row.get("old_log_prob") != lp[pick] or row.get("action_label") != self.labels[pick]
                or row.get("action_token_id") != self.label_ids[pick] or row.get("checkpoint") != binding):
            raise ValueError("Native sampled action/label/vector/binding differs")
        g = self.torch.Generator(device="cpu").manual_seed(prepared["sample_seed"])
        probabilities = self.torch.softmax(self.torch.tensor(lp, dtype=self.torch.float64), dim=-1)
        if int(self.torch.multinomial(probabilities, 1, generator=g)) != pick:
            raise ValueError("Saved action differs from its native categorical seed")
        entropy = float(-(probabilities*probabilities.clamp_min(1e-300).log()).sum())
        if (type(row.get("entropy")) not in (int,float) or not math.isfinite(row["entropy"])
                or abs(row["entropy"]-entropy) > 1e-10):
            raise ValueError("Native categorical entropy differs")
        plan, slot = row.get("execution_batch"), row.get("batch_row_index")
        if not isinstance(plan, dict): raise ValueError("Missing original sampling batch provenance")
        raw_plan = {k:v for k,v in plan.items() if k != "plan_sha256"}
        if (plan.get("plan_sha256") != digest(raw_plan)
                or set(raw_plan) != {"batch_index","start","active_count","physical_batch_size","token_width",
                                     "contract_sha256","request_sha256s","input_lengths"}
                or plan.get("contract_sha256") != digest(self.config["execution_contract"])
                or plan.get("physical_batch_size") != self.config["inference_batch_size"]
                or plan.get("token_width") != self.config["max_context_tokens"]
                or type(plan.get("batch_index")) is not int or plan["batch_index"] < 0
                or type(plan.get("start")) is not int or plan["start"] != plan["batch_index"]*plan["physical_batch_size"]
                or type(plan.get("active_count")) is not int or not 1 <= plan["active_count"] <= plan["physical_batch_size"]
                or not isinstance(plan.get("request_sha256s"),list) or len(plan["request_sha256s"]) != plan["active_count"]
                or not isinstance(plan.get("input_lengths"),list) or len(plan["input_lengths"]) != plan["active_count"]
                or type(slot) is not int or not 0 <= slot < plan["active_count"]
                or plan["request_sha256s"][slot] != digest(prepared)
                or plan["input_lengths"][slot] != len(prepared["input_ids"])):
            raise ValueError("Original sampling batch plan membership differs")
        if not isinstance(row.get("score_report_sha256"),str) or not re.fullmatch(r"[0-9a-f]{64}",row["score_report_sha256"]):
            raise ValueError("Original sampling score receipt hash required")

    def _admit(self, cohort, binding, actor_scores, allowed_split):
        self._assert_configured_mode(); self._assert_bound(binding)
        if self.role != "learner": raise ValueError("Only learner may optimize or profile")
        native, rewards, weights = _cohort_rows(cohort, allowed_split)
        if cohort["behavior_binding"] != binding: raise ValueError("Stale/off-policy cohort")
        rows, plans = self._prepared(rl_requests(cohort))
        reference = self._reference(rows, plans, actor_scores, binding)
        sampling_checks = []
        for i, (row, prepared, score) in enumerate(zip(native, rows, reference, strict=True)):
            self._native_row(row, prepared, binding)
            error = max(abs(a-b) for a,b in zip(row["old_log_probs"], score["log_probs"], strict=True))
            sampling_checks.append({"index": i, "sampling_plan_sha256": row["execution_batch"]["plan_sha256"],
                "rescore_plan_sha256": score["plan_sha256"], "sampling_vector_sha256": digest(row["old_log_probs"]),
                "rescore_vector_sha256": digest(score["log_probs"]), "max_error": error, "passed": error <= TOLERANCE})
            if error > TOLERANCE:
                self.last_failure = {"kind": "sampling_rescore_gate_failed", "records": sampling_checks,
                    "sampling_vector": row["old_log_probs"], "rescore_vector": score["log_probs"], "optimizer_steps": 0}
                raise ValueError("Sampling and re-score full vectors differ by more than .002")
        return native, rows, plans, reference, rewards, weights, sampling_checks

    def _loss(self, actual, native, rewards, weights):
        t = self.torch
        tensor = lambda values, dtype=t.float32: t.tensor(values, device=self.device, dtype=dtype)
        return reinforce_loss(actual, tensor([r["action_index"] for r in native], t.long),
            tensor(rewards), tensor(weights), tensor([len(r["actions"]) for r in native], t.long),
            self.config["entropy_coefficient"])

    def rl_step(self, cohort, binding, actor_scores, intent):
        return self._update(cohort, binding, actor_scores, intent, "train", "rl_step")

    def _update(self, cohort, binding, actor_scores, intent, split, operation):
        native, rows, plans, reference, rewards, weights, sampling_checks = self._admit(cohort, binding, actor_scores, split)
        self._intent(cohort, actor_scores, intent, operation)
        before = self._optimizer_identity()
        version = binding["version"]+1
        if before["step"] != binding["version"]: raise ValueError("Adam step and cohort version differ")
        if version in self._attempted_versions or intent["operation_id"] in self._attempted_intents:
            raise ValueError("Duplicate optimizer attempt; no retry")
        families = {e["scenario_family_id"] for e in cohort["episodes"]}
        if split == "train" and families & self._trained_families:
            raise ValueError("Training requires fresh causal scenarios at every cohort")
        self._attempted_versions.add(version); self._attempted_intents.add(intent["operation_id"])
        if split == "train": self._trained_families.update(families)
        original = {n:p.detach().clone() for n,p in self.parameters.items()}
        records, losses, policy_losses, entropy_losses = [], [], [], []
        started, attempted, self.last_failure = time.monotonic(), False, None
        try:
            self.optimizer.zero_grad(set_to_none=True)
            for training in (False, True):
                self.model.train(training)
                for plan in plans:
                    start, count = plan["start"], plan["active_count"]
                    batch = rows[start:start+count]
                    with self.torch.set_grad_enabled(training):
                        actual = self.log_probs(batch)
                        for i,row in enumerate(batch):
                            vector = self._vector(actual[i], row, "rl_train_gate" if training else "rl_eval_gate")
                            error = max(abs(a-b) for a,b in zip(vector, reference[start+i]["log_probs"], strict=True))
                            records.append({"index":start+i, "mode":"train" if training else "eval",
                                "plan_sha256":plan["plan_sha256"], "actual_log_probs":vector,
                                "max_error":error, "passed":error <= TOLERANCE})
                            if error > TOLERANCE: raise ValueError("RL actor/eval/train full vector exceeds .002")
                        if training:
                            loss, pg, ent = self._loss(actual, native[start:start+count], rewards[start:start+count], weights[start:start+count])
                            if not bool(self.torch.isfinite(loss)): raise FloatingPointError("Nonfinite reward-learning loss")
                            loss.backward()
                            losses.append(float(loss.detach())); policy_losses.append(float(pg.detach())); entropy_losses.append(float(ent.detach()))
            if any(p.grad is None or not bool(self.torch.isfinite(p.grad).all()) for p in self.parameters.values()):
                raise FloatingPointError("Missing/nonfinite reward-learning gradients")
            norm = self.torch.nn.utils.clip_grad_norm_(list(self.parameters.values()), self.config["gradient_clip"], error_if_nonfinite=True)
            if float(norm) <= 0: raise ValueError("Zero cohort gradient: stop, no resampling or update claim")
            attempted = True; self.optimizer.step()
            if any(not bool(self.torch.isfinite(p).all()) for p in self.parameters.values()):
                raise FloatingPointError("Nonfinite updated adapter")
            after = self._optimizer_identity()
            if after["step"] != before["step"]+1: raise ValueError("Adam chain must advance once")
            delta = math.sqrt(sum(float((p.detach()-original[n]).double().square().sum()) for n,p in self.parameters.items()))
            if not math.isfinite(delta) or delta <= 0: raise ValueError("No genuine finite adapter update")
            self.verify_frozen()
            self.binding = None; self.bound_adapter = None; self.pending_version = version
            report = {"kind": STUDY+"_rl_update", "passed":True, "training_use":split == "train",
                "source":deepcopy(binding), "intent_sha256":digest(intent), "cohort_sha256":digest(cohort),
                "actor_scores_sha256":digest(actor_scores), "objective":deepcopy(OBJECTIVE),
                "entropy_coefficient":self.config["entropy_coefficient"], "episodes":len(cohort["episodes"]),
                "transitions":len(rows), "nonzero_reward_rows":sum(r != 0 for r in rewards),
                "weights_sha256":digest(weights), "rewards_sha256":digest(rewards), "plans":plans,
                "sampling_rescore_checks":sampling_checks, "gate_records":records, "tolerance":TOLERANCE,
                "physical_forward_calls":2*len(plans), "backward_calls":len(plans),
                "optimizer_steps":1, "optimizer_before":before, "optimizer_after":after,
                "pending_version":version, "loss":sum(losses), "policy_loss":sum(policy_losses),
                "entropy_loss":sum(entropy_losses), "batch_losses":losses,
                "gradient_norm_before_clip":float(norm), "parameter_delta_l2":delta,
                "elapsed_seconds":time.monotonic()-started}
            return {**report, "report_sha256":digest(report)}
        except BaseException as error:
            prior = deepcopy(self.last_failure)
            self.poisoned = True
            if attempted: self.binding = None; self.bound_adapter = None; self.pending_version = None
            self.last_failure = {"kind":STUDY+"_update_failure", "source":deepcopy(binding),
                "intent_sha256":digest(intent), "optimizer_step_attempted":attempted,
                "optimizer_steps":None if attempted else 0, "error_type":type(error).__name__,
                "sampling_rescore_checks":sampling_checks, "gate_records":records, "batch_losses":losses,
                "raw_numerical_failure":prior}
            raise
        finally:
            self.optimizer.zero_grad(set_to_none=True); self.model.eval()

    def derivative_check(self, cohort, binding, actor_scores, intent):
        data = self._admit(cohort,binding,actor_scores,"calibration")
        self._intent(cohort,actor_scores,intent,"derivative_check")
        if self._derivative_ids or binding["version"] != 0:
            raise ValueError("One fresh-base directional check only; no retry")
        self._derivative_ids.add(intent["operation_id"])
        native, rows, plans, reference, rewards, weights, sampling = data
        count = plans[0]["active_count"]
        native, rows, rewards, weights = native[:count], rows[:count], rewards[:count], weights[:count]
        scale = sum(weights); weights = [w/scale for w in weights]
        # This declared admission-only surrogate exercises the exact backward
        # path even if the nominated game's terminal profit is zero. It never
        # changes the genuine reward vector used by retained/profile Adam steps.
        probe_advantages = [1.] * count
        saved, before = self._capture(), self._state_identity()
        started, report = time.monotonic(), None
        try:
            self.optimizer.zero_grad(set_to_none=True); self.model.train()
            actual = self.log_probs(rows)
            for i,row in enumerate(rows):
                vector = self._vector(actual[i],row,"directional_train")
                if max(abs(a-b) for a,b in zip(vector,reference[i]["log_probs"],strict=True)) > TOLERANCE:
                    raise ValueError("Directional check full-vector gate failed")
            loss = self._loss(actual,native,probe_advantages,weights)[0]
            loss.backward()
            if any(p.grad is None or not bool(self.torch.isfinite(p.grad).all()) for p in self.parameters.values()):
                raise FloatingPointError("Missing/nonfinite directional gradient")
            norm = math.sqrt(sum(float(p.grad.double().square().sum()) for p in self.parameters.values()))
            if not math.isfinite(norm) or norm <= 0: raise ValueError("Directional gradient must be finite and nonzero")
            direction = {n:p.grad.detach().clone()/norm for n,p in self.parameters.items()}
            analytic = sum(float((p.grad.double()*direction[n].double()).sum()) for n,p in self.parameters.items())
            epsilon, observed, displacements = DERIVATIVE["epsilon"], [], []
            for sign in (1.,-1.):
                with self.torch.no_grad():
                    for n,p in self.parameters.items(): p.copy_(saved["adapter"][n]+sign*epsilon*direction[n])
                    displacement = math.sqrt(sum(float((p.double()-saved["adapter"][n].double()).square().sum()) for n,p in self.parameters.items()))
                    if not math.isfinite(displacement) or displacement <= 0: raise ValueError("Finite difference perturbation vanished")
                    displacements.append(displacement)
                    lp = self.log_probs(rows)
                    for i,row in enumerate(rows): self._vector(lp[i],row,"directional_perturbed")
                    observed.append(float(self._loss(lp,native,probe_advantages,weights)[0]))
            numerical = (observed[0]-observed[1])/(2*epsilon)
            error = abs(numerical-analytic)
            threshold = DERIVATIVE["relative_tolerance"]*max(abs(numerical),abs(analytic),DERIVATIVE["scale_floor"])
            if not all(math.isfinite(x) for x in observed+[numerical,analytic,error]):
                raise FloatingPointError("Nonfinite directional difference")
            report = {"kind":STUDY+"_directional_derivative", "passed":error <= threshold,
                "intent_sha256":digest(intent), "cohort_sha256":digest(cohort), "actor_scores_sha256":digest(actor_scores),
                "contract":deepcopy(DERIVATIVE), "nominated_rows":count, "plan":plans[0],
                "probe_advantages":probe_advantages, "probe_weights":weights,
                "actual_terminal_rewards_sha256":digest(rewards),
                "actual_nonzero_reward_rows":sum(r != 0 for r in rewards),
                "training_use":False,
                "analytic_directional_derivative":analytic, "finite_difference":numerical,
                "absolute_error":error, "allowed_error":threshold, "loss_plus_minus":observed,
                "actual_parameter_displacement_l2":displacements, "gradient_norm":norm,
                "physical_forward_calls":3, "backward_calls":1, "optimizer_steps":0}
        except BaseException:
            self.poisoned = True
            raise
        finally:
            self._restore(saved)
        after = self._state_identity()
        report.update(state_before=before,state_after=after,state_restored=before == after,
                      elapsed_seconds=time.monotonic()-started)
        report["passed"] = report["passed"] and report["state_restored"] and not self.poisoned
        if not report["passed"]: self.poisoned = True
        return {**report,"report_sha256":digest(report)}

    def temporary_profile(self, cohort, binding, actor_scores, intent, checkpoint_folder):
        self._admit(cohort,binding,actor_scores,"calibration")
        self._intent(cohort,actor_scores,intent,"temporary_profile")
        families = {e["scenario_family_id"] for e in cohort["episodes"]}
        if (binding["version"] != 0 or len(self._profile_ids) >= 3 or intent["operation_id"] in self._profile_ids
                or families & self._profile_families or self.pending_version is not None):
            raise ValueError("Only three distinct predeclared fresh-base calibration profiles; no retry")
        self._profile_ids.add(intent["operation_id"])
        self._profile_families.update(families)
        saved, before, started = self._capture(), self._state_identity(), time.monotonic()
        try:
            update = self._update(cohort,binding,actor_scores,intent,"calibration","temporary_profile")
            checkpoint_started = time.monotonic()
            state = self.save_checkpoint(checkpoint_folder,version=1)
            inspected = self.checkpoint_state(checkpoint_folder)
            if state != inspected: raise ValueError("Temporary checkpoint readback differs")
            checkpoint = {"folder":str(checkpoint_folder), "files":state["files"],
                "binding":state["policy"]["binding"], "optimizer_step":state["step"]}
            report = {"kind":STUDY+"_temporary_profile", "passed":True, "intent_sha256":digest(intent),
                "cohort_sha256":digest(cohort), "temporary_update":update, "checkpoint":checkpoint,
                "checkpoint_seconds":time.monotonic()-checkpoint_started,
                "temporary_optimizer_steps":1, "retained_optimizer_steps":0, "training_use":False,
                "physical_forward_calls":update["physical_forward_calls"], "backward_calls":update["backward_calls"],
                "profile_ordinal":len(self._profile_ids), "profile_ids_consumed":sorted(self._profile_ids)}
        except BaseException:
            self.poisoned = True
            raise
        finally:
            self._restore(saved)
        after = self._state_identity()
        report.update(state_before=before,state_after=after,state_restored=before == after,
                      elapsed_seconds=time.monotonic()-started)
        report["passed"] = report["state_restored"] and not self.poisoned
        if not report["passed"]: self.poisoned = True
        return {**report,"report_sha256":digest(report)}

    def checkpoint_state(self, folder):
        metadata = Path(folder)/"policy.json"
        if metadata.exists():
            config = validate_config(json.loads(metadata.read_text())["config"])
            if config != self.config: raise ValueError("Checkpoint belongs to another v3 run/config")
        return shared.CudaActionPolicy.checkpoint_state(self,folder)

    def save_checkpoint(self, folder, checkpoint_id=None, version=None):
        validate_config(self.config)
        if self.role != "learner": raise ValueError("Only learner may publish")
        return shared.CudaActionPolicy.save_checkpoint(self,folder,checkpoint_id,version)

    def load_checkpoint(self, folder, hashes):
        if self.role != "actor": raise ValueError("Learner resume/discard is not implemented")
        metadata = json.loads((Path(folder)/"policy.json").read_text())
        if validate_config(metadata["config"]) != self.config:
            raise ValueError("Old/cross-run checkpoint rejected before tensor loading")
        return shared.CudaActionPolicy.load_checkpoint(self,folder,hashes)

    def supervised_step(self,*args,**kwargs):
        raise ValueError("Teacher imitation is not the v3 reward-learning objective")

    optimizer_intent = supervised_step
