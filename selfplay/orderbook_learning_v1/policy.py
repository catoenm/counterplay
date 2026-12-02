"""Fresh orderbook learning backend; importing this module loads no model.

The caller must persist a once-only operation intent before ``supervised_step``
and persist its returned report before publishing ``checkpoints/cycleN`` using
``save_checkpoint``. A completed step invalidates the old checkpoint binding.
Any ambiguous failure poisons the learner and must not be retried. This module
does not start processes, contact providers, select examples, or write journals.

Scoring does not sample an action. It returns every legal-label likelihood so
that diagnostic menu permutations can be compared in semantic action space.
The supervised control optimizes teacher cross entropy, not trading reward.
"""
from __future__ import annotations

from copy import deepcopy
import math
import time

from selfplay.arena_mixed_scalar import cuda_policy as scalar

STUDY = "orderbook_learning_v1"
ARMS = ("supervised_control", "fixed_opponent_rl")
TOLERANCE = .002
digest = scalar.digest


def validate_config(config):
    result = scalar.validate_config(config)
    if (result.get("study") != STUDY or result.get("learning_arm") not in ARMS
            or result["environment_weights"] != {"market": 1.0}):
        raise ValueError("Fresh orderbook study and declared learning arm required")
    return result


def default_config(learning_arm="supervised_control", **overrides):
    return validate_config(scalar.default_config({"market": 1.0}, **{
        "study": STUDY, "learning_arm": learning_arm, "seed": 962012,
        **overrides,
    }))


def validate_vector(vector, width):
    if (not isinstance(vector, list) or len(vector) != width or not vector
            or any(type(v) not in (int, float) or not math.isfinite(v) or v > 1e-5 for v in vector)
            or abs(sum(math.exp(v) for v in vector) - 1.0) > 1e-5):
        raise ValueError("Finite normalized full legal log-probability vector required")
    return vector


def supervised_targets(examples, allowed_split="sft_train"):
    """Resolve teacher actions semantically; never trust a stale menu index."""
    if not isinstance(examples, list) or not examples:
        raise ValueError("A nonempty explicitly labelled supervised batch is required")
    seen, targets = set(), []
    for example in examples:
        if (not isinstance(example, dict) or example.get("split") != allowed_split
                or not isinstance(example.get("example_id"), str) or not example["example_id"]
                or example["example_id"] in seen):
            raise ValueError("Distinct sft_train examples required; no validation/test training")
        seen.add(example["example_id"])
        request = example.get("request", {})
        actions = request.get("actions", [])
        if (request.get("environment") != "market" or not actions
                or len({scalar.canonical(a) for a in actions}) != len(actions)):
            raise ValueError("Market request with a distinct legal menu required")
        if any(k in request for k in ("target_action", "target_index", "teacher_action",
                                      "teacher_index", "terminal_return", "terminal_value")):
            raise ValueError("Training target or hidden terminal information entered request")
        matches = [i for i, a in enumerate(actions) if a == example.get("target_action")]
        if len(matches) != 1:
            raise ValueError("Teacher action must occur exactly once in the legal menu")
        if "target_index" in example and (type(example["target_index"]) is not int
                                          or example["target_index"] != matches[0]):
            raise ValueError("Teacher index differs from semantic target action")
        targets.append(matches[0])
    return targets


def probability_change(before, after, targets):
    """Descriptive fixed-state movement; no claim of better trading returns."""
    if not before or not (len(before) == len(after) == len(targets)):
        raise ValueError("Matched nonempty pre/post vectors and targets required")
    records = []
    for old, new, target in zip(before, after, targets, strict=True):
        validate_vector(old, len(old)); validate_vector(new, len(old))
        if type(target) is not int or not 0 <= target < len(old):
            raise ValueError("Illegal teacher target")
        p, q = [math.exp(v) for v in old], [math.exp(v) for v in new]
        records.append({"target_index": target,
                        "target_probability_before": p[target],
                        "target_probability_after": q[target],
                        "cross_entropy_before": -old[target],
                        "cross_entropy_after": -new[target],
                        "total_variation": .5 * sum(abs(a-b) for a, b in zip(p, q, strict=True)),
                        "kl_before_after": sum(a*(u-v) for a, u, v in zip(p, old, new, strict=True))})
    keys = ("target_probability_before", "target_probability_after", "cross_entropy_before",
            "cross_entropy_after", "total_variation", "kl_before_after")
    return {"records": records, **{"mean_" + key: sum(r[key] for r in records)/len(records)
                                     for key in keys},
            "interpretation": "Same-state teacher fit and distribution movement; not a profit estimate."}


class OrderbookLearningPolicy(scalar.CudaActionPolicy):
    """Scalar physical execution with a distinct checkpoint configuration."""

    def __init__(self, model_dir, config, role="learner"):
        super().__init__(model_dir, validate_config(config), role)
        self._supervised_attempted_versions = set()

    def _capture(self):
        saved = super()._capture()
        saved["supervised_attempted_versions"] = deepcopy(getattr(self, "_supervised_attempted_versions", set()))
        return saved

    def _restore(self, saved):
        super()._restore(saved)
        self._supervised_attempted_versions = deepcopy(saved["supervised_attempted_versions"])

    def _state_identity(self):
        return {**super()._state_identity(), "supervised_attempted_versions":
                sorted(getattr(self, "_supervised_attempted_versions", set()))}

    def _request(self, request):
        validate_config(self.config)
        return super()._request(request)

    def checkpoint_state(self, folder):
        state = super().checkpoint_state(folder)
        if "policy" in state:
            validate_config(state["policy"]["config"])
        return state

    def load_checkpoint(self, folder, hashes):
        validate_config(self.config)
        self.checkpoint_state(folder)
        return super().load_checkpoint(folder, hashes)

    def _observed_vector(self, vector, row, context):
        """Keep failed numerical evidence JSON-safe without repairing a value."""
        try:
            return validate_vector(vector, len(row["actions"]))
        except ValueError:
            self.last_failure = {
                "kind": "orderbook_observed_vector_failure_v1", "passed": False,
                "context": context, "binding": deepcopy(self.binding),
                "request": deepcopy(row),
                "raw_log_probs": [v if math.isfinite(v) else {"nonfinite_float": repr(v)}
                                  for v in vector],
                "nonfinite_encoding": "Tagged values preserve NaN/+inf/-inf; no substitution or repair.",
            }
            raise

    def _score_prepared(self, rows):
        result = []
        with self.torch.no_grad():
            for offset in range(0, len(rows), self.config["microbatch_size"]):
                batch = rows[offset:offset+self.config["microbatch_size"]]
                actual = self.log_probs(batch)
                for i, row in enumerate(batch):
                    result.append(self._observed_vector(actual[i, :len(row["actions"])].cpu().tolist(),
                                                        row, "no_grad_scoring"))
        return result

    def score_requests(self, requests, binding):
        """Return immutable-checkpoint scores without categorical sampling."""
        started = time.monotonic()
        self._assert_bound(binding)
        if not isinstance(requests, list) or not requests:
            raise ValueError("A nonempty request list is required")
        rows = [self._request(r) for r in requests]
        before, mode = self._state_identity(), self.model.training
        rng = self.torch.get_rng_state().clone()
        cuda_rng = [s.clone() for s in self.torch.cuda.get_rng_state_all()]
        try:
            self.model.eval()
            vectors = self._score_prepared(rows)
        finally:
            self.model.train(mode)
            self.torch.set_rng_state(rng); self.torch.cuda.set_rng_state_all(cuda_rng)
        after = self._state_identity()
        if before != after:
            self.poisoned = True
            raise ValueError("Scoring changed learner state")
        return {"kind": "orderbook_learning_scores_v1", "binding": deepcopy(binding),
                "rows": [{"request": row, "log_probs": lp} for row, lp in zip(rows, vectors, strict=True)],
                "optimizer_steps": 0, "sampled_actions": 0,
                "work_counts": {"forward_requests": len(rows), "backward_requests": 0},
                "elapsed_seconds": time.monotonic()-started,
                "state_before": before, "state_after": after, "state_unchanged": True}

    def _score_rows(self, reference):
        if (reference.get("kind") != "orderbook_learning_scores_v1"
                or reference.get("binding") != self.binding
                or reference.get("optimizer_steps") != 0 or reference.get("sampled_actions") != 0
                or reference.get("state_unchanged") is not True
                or reference.get("state_before") != reference.get("state_after")
                or not isinstance(reference.get("rows"), list) or not reference["rows"]):
            raise ValueError("Exact current-checkpoint score reference required")
        for item in reference["rows"]:
            if set(item) != {"request", "log_probs"} or self._request(item["request"]) != item["request"]:
                raise ValueError("Score request provenance differs")
            validate_vector(item["log_probs"], len(item["request"]["actions"]))
        return reference["rows"]

    def score_likelihood_gate(self, reference):
        """Independent eval/train full-vector check at the unchanged .002 gate."""
        started = time.monotonic()
        self._assert_bound(self.binding)
        items = self._score_rows(reference)
        before, mode = self._state_identity(), self.model.training
        rng = self.torch.get_rng_state().clone()
        cuda_rng = [s.clone() for s in self.torch.cuda.get_rng_state_all()]
        records = []
        try:
            for training in (False, True):
                self.model.train(training)
                for index, item in enumerate(items):
                    with self.torch.set_grad_enabled(training):
                        actual = self.log_probs([item["request"]])
                    vector = actual[0, :len(item["log_probs"])].detach().cpu().tolist()
                    self._observed_vector(vector, item["request"], "train_gate" if training else "eval_gate")
                    error = max(abs(a-b) for a, b in zip(vector, item["log_probs"], strict=True))
                    records.append({"index": index, "mode": "train" if training else "eval",
                                    "grad_enabled": training, "row_sha256": digest(item),
                                    "actual_log_probs": vector, "max_error": error,
                                    "passed": error <= TOLERANCE})
        finally:
            self.model.train(mode)
            self.torch.set_rng_state(rng); self.torch.cuda.set_rng_state_all(cuda_rng)
        after = self._state_identity()
        if before != after:
            self.poisoned = True
            raise ValueError("Score likelihood gate changed learner state")
        return {"kind": "orderbook_learning_score_gate_v1", "binding": deepcopy(self.binding),
                "reference_sha256": digest(reference), "score_rows": deepcopy(items),
                "records": records, "optimizer_steps": 0, "tolerance": TOLERANCE,
                "work_counts": {"forward_requests": 2*len(items), "backward_requests": 0},
                "elapsed_seconds": time.monotonic()-started,
                "state_before": before, "state_after": after, "state_unchanged": True,
                "passed": all(r["passed"] for r in records)}

    def _supervised_gate(self, examples, gate, allowed_split="sft_train"):
        targets = supervised_targets(examples, allowed_split)
        rows = [self._request(e["request"]) for e in examples]
        items = gate.get("score_rows", [])
        if (gate.get("kind") != "orderbook_learning_score_gate_v1"
                or gate.get("binding") != self.binding or gate.get("passed") is not True
                or gate.get("optimizer_steps") != 0 or gate.get("tolerance") != TOLERANCE
                or gate.get("state_unchanged") is not True
                or gate.get("state_before") != gate.get("state_after")
                or gate.get("state_after") != self._state_identity()
                or len(items) != len(rows) or len(gate.get("records", [])) != 2*len(rows)
                or [i.get("request") for i in items] != rows):
            raise ValueError("Missing exact supervised full-vector score gate")
        for index, (row, item) in enumerate(zip(rows, items, strict=True)):
            validate_vector(item["log_probs"], len(row["actions"]))
            for mode in ("eval", "train"):
                records = [r for r in gate["records"] if r["index"] == index and r["mode"] == mode]
                if (len(records) != 1 or records[0]["row_sha256"] != digest(item)
                        or records[0].get("passed") is not True
                        or records[0].get("grad_enabled") != (mode == "train")):
                    raise ValueError("Supervised score gate coverage differs")
                vector = validate_vector(records[0]["actual_log_probs"], len(row["actions"]))
                if max(abs(a-b) for a, b in zip(vector, item["log_probs"], strict=True)) > TOLERANCE:
                    raise ValueError("Supervised score gate vector error exceeds .002")
        return rows, targets, [i["log_probs"] for i in items]

    def supervised_step(self, examples, binding, gate):
        """One mean teacher-CE Adam step; caller must publish before any action."""
        return self._supervised_step(examples, binding, gate, "sft_train")

    def _supervised_step(self, examples, binding, gate, allowed_split):
        validate_config(self.config)
        if self.role != "learner" or self.config["learning_arm"] != "supervised_control":
            raise ValueError("Only the separate supervised-control learner may imitate targets")
        self._assert_bound(binding)
        rows, targets, pre = self._supervised_gate(examples, gate, allowed_split)
        version = binding["version"] + 1
        attempted_versions = getattr(self, "_supervised_attempted_versions", set())
        if version in attempted_versions:
            raise ValueError("Supervised version already attempted; no retry")
        self._supervised_attempted_versions = attempted_versions | {version}
        torch, source = self.torch, deepcopy(binding)
        before = self._optimizer_identity()
        if before["step"] != source["version"]:
            self.poisoned = True
            raise ValueError("Supervised optimizer step and published version differ")
        original = {n: p.detach().clone() for n, p in self.parameters.items()}
        rng = torch.get_rng_state().clone()
        cuda_rng = [s.clone() for s in torch.cuda.get_rng_state_all()]
        started, attempted, losses, vectors = time.monotonic(), False, [], []
        try:
            self.optimizer.zero_grad(set_to_none=True); self.model.train()
            for offset in range(0, len(rows), self.config["microbatch_size"]):
                batch = rows[offset:offset+self.config["microbatch_size"]]
                actual = self.log_probs(batch)
                for i, row in enumerate(batch):
                    vector = self._observed_vector(actual[i, :len(row["actions"])].detach().cpu().tolist(),
                                                   row, "supervised_train")
                    if max(abs(a-b) for a, b in zip(vector, pre[offset+i], strict=True)) > TOLERANCE:
                        raise ValueError("Training vector differs from admitted scores by more than .002")
                    vectors.append(vector)
                pick = torch.tensor(targets[offset:offset+len(batch)], dtype=torch.long, device=self.device)
                loss = -actual.gather(1, pick[:, None]).sum()/len(rows)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite supervised cross entropy")
                loss.backward(); losses.append(float(loss.detach()))
            missing = [n for n, p in self.parameters.items() if p.grad is None]
            if missing or any(not bool(torch.isfinite(p.grad).all()) for p in self.parameters.values()):
                raise FloatingPointError("Missing or nonfinite supervised gradients")
            norm = torch.nn.utils.clip_grad_norm_(list(self.parameters.values()), self.config["gradient_clip"],
                                                error_if_nonfinite=True)
            if float(norm) <= 0:
                raise ValueError("Zero supervised gradient; no update may be claimed")
            attempted = True; self.optimizer.step()
            if any(not bool(torch.isfinite(p).all()) for p in self.parameters.values()):
                raise FloatingPointError("Nonfinite supervised adapter")
            after = self._optimizer_identity()
            if after["step"] != before["step"] + 1:
                raise ValueError("Supervised Adam did not advance exactly once")
            delta = math.sqrt(sum(float((p.detach()-original[n]).double().square().sum())
                                  for n, p in self.parameters.items()))
            if not math.isfinite(delta) or delta <= 0:
                raise ValueError("No genuine supervised parameter update")
            self.verify_frozen()
            self.binding = None; self.bound_adapter = None; self.pending_version = version
            self.model.eval()
            post = self._score_prepared(rows)
            return {"kind": "orderbook_supervised_step_v1", "passed": True, "source": source,
                    "objective": "mean_teacher_cross_entropy", "training_use": allowed_split == "sft_train",
                    "examples_sha256": digest(examples), "gate_sha256": digest(gate),
                    "example_ids": [e["example_id"] for e in examples], "examples": len(rows),
                    "target_indices": targets, "optimizer_steps": 1, "adam_step_before": before["step"],
                    "adam_step_after": after["step"], "optimizer_before": before, "optimizer_after": after,
                    "parameter_delta_l2": delta, "gradient_norm_before_clip": float(norm),
                    "gradient_clip": self.config["gradient_clip"], "loss": sum(losses),
                    "microbatch_losses": losses, "pre_update_log_probs": vectors,
                    "post_update_log_probs": post, "probability_change": probability_change(pre, post, targets),
                    "work_counts": {"forward_requests": 2*len(rows), "backward_requests": len(rows)},
                    "pending_version": version, "elapsed_seconds": time.monotonic()-started}
        except BaseException as error:
            self.poisoned = True
            numerical_failure = deepcopy(getattr(self, "last_failure", None))
            self.last_failure = {"kind": "orderbook_supervised_step_failure_v1", "passed": False,
                                 "source": source, "optimizer_step_attempted": attempted,
                                 "optimizer_steps": None if attempted else 0,
                                 "error_type": type(error).__name__, "microbatch_losses": losses,
                                 "pre_update_log_probs": vectors,
                                 "numerical_failure": numerical_failure}
            raise
        finally:
            self.optimizer.zero_grad(set_to_none=True); self.model.eval()
            torch.set_rng_state(rng); torch.cuda.set_rng_state_all(cuda_rng)

    def supervised_profile(self, examples, binding, gate, checkpoint_folder=None):
        """One fresh 32-example calibration update followed by exact restoration.

        The optional temporary checkpoint is a new evidence artifact. Its write
        and readback are timed, and it must never become a retained checkpoint.
        The operational profile-attempt marker stays spent even after restore.
        """
        validate_config(self.config)
        if (self.role != "learner" or self.config["learning_arm"] != "supervised_control"
                or binding.get("version") != 0 or self.binding != binding
                or getattr(self, "_supervised_profile_attempted", False)
                or not isinstance(examples, list) or len(examples) != 32):
            raise ValueError("One fresh-base supervised profile of exactly32 calibration examples required")
        self._assert_bound(binding)
        self._supervised_gate(examples, gate, "calibration")
        self._supervised_profile_attempted = True
        saved, before, started = self._capture(), self._state_identity(), time.monotonic()
        report = {"kind": "orderbook_supervised_profile_v1", "passed": False,
                  "training_use": False, "retained_optimizer_steps": 0,
                  "examples_sha256": digest(examples), "gate_sha256": digest(gate),
                  "state_before": before, "profile_attempt_consumed": True,
                  "work_counts": {"forward_requests": 64, "backward_requests": 32,
                                  "checkpoint_export_operations": int(checkpoint_folder is not None)},
                  "work_count_scope": "Profile call only; preceding score and score gate are separately timed."}
        try:
            temporary = self._supervised_step(examples, binding, gate, "calibration")
            report.update(temporary_update=temporary, temporary_optimizer_steps=temporary["optimizer_steps"])
            if checkpoint_folder is not None:
                checkpoint_started = time.monotonic()
                state = self.save_checkpoint(checkpoint_folder, version=1)
                inspected = self.checkpoint_state(checkpoint_folder)
                if state != inspected:
                    raise ValueError("Temporary supervised checkpoint readback differs")
                report["temporary_checkpoint"] = {"folder": str(checkpoint_folder),
                                                  "files": inspected["files"],
                                                  "binding": inspected["policy"]["binding"],
                                                  "optimizer_step": inspected["step"]}
                report["checkpoint_seconds"] = time.monotonic()-checkpoint_started
            report["passed"] = True
        except BaseException as error:
            self.poisoned = True
            report.update(error_type=type(error).__name__, temporary_optimizer_steps=None,
                          temporary_update=getattr(self, "last_failure", None))
        finally:
            self._restore(saved)
        report["state_after"] = self._state_identity()
        report["state_restored"] = before == report["state_after"]
        report["passed"] = report["passed"] and report["state_restored"] and not self.poisoned
        report["elapsed_seconds"] = time.monotonic()-started
        return report

    def train_cohort(self, episodes, behavior_binding, gate_report):
        if self.config.get("learning_arm") != "fixed_opponent_rl":
            raise ValueError("Supervised control cannot consume reinforcement-learning outcomes")
        return super().train_cohort(episodes, behavior_binding, gate_report)
