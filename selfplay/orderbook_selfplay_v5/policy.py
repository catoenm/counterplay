"""Fresh batched on-policy reward learning, distinct from the SFT control.

No runtime/model/provider is loaded by import. The language model uses a BF16
frozen prefix and FP32 trainable suffix with SDPA; all saved bindings/configs
carry the NEW study, arithmetic contract, and run identity.
The caller commits exact intents and native actor receipts before invoking an
operation, commits results before checkpoint publication, and never retries an
ambiguous operation. There is no learner resume or old-checkpoint migration.

Objective: mean over games and all four seats of the mean decision log probability
times that seat's terminal p/(128+abs(p)), with fixed zero baseline. Optional
entropy is a separately reported frozen coefficient. No teacher or outcome-
dependent normalization is used. The collector must establish causal replay;
this module independently checks reward arithmetic, completeness and provenance.
"""
from __future__ import annotations

from copy import deepcopy
import importlib.metadata
import hashlib
import json
import math
from pathlib import Path
import re
import time

from selfplay.orderbook_throughput_v1 import policy as throughput
from selfplay.arena_mixed import cuda_policy as shared
from selfplay.orderbook_selfplay_v5 import prompt as public
from selfplay.orderbook_selfplay_v5 import model as pretrained
from selfplay.orderbook_selfplay_v5.schedule import ROUNDS

STUDY = "orderbook_selfplay_v5"
ARITHMETIC = {"frozen_prefix_dtype": "bfloat16", "trainable_suffix_dtype": "float32",
              "trainable_suffix_layers": 8, "attention": "sdpa", "quantization": "none",
              "head": "selected_label_rows_float32", "tf32": False,
              "gradient_checkpointing": "nonreentrant_suffix_only"}
TOLERANCE = .002
OBJECTIVE = {"kind": "on_policy_reinforce", "baseline": 0.0, "reward_scale": 128,
             "reward": "own_terminal_profit/(128+abs(own_terminal_profit))",
             "normalization": "equal_games_then_four_seats_then_decisions",
             "opponents": "three_other_strategic_seats_same_current_checkpoint",
             "strategic_seats":4, "optimizer_steps_per_cohort": 1}
DERIVATIVE = {"kind": "central_directional_difference", "epsilon": .001,
              "relative_tolerance": .002, "scale_floor": .001,
              "direction": "unit_full_parameter_gradient", "nomination": "first_physical_batch",
              "probe_advantage": "fixed_plus_one_for_every_nominated_native_action",
              "objective": "negative_weighted_native_action_log_probability_plus_frozen_entropy_term",
              "training_use": False}
digest = shared.digest
CHECKPOINT_KIND = STUDY + "_action_policy_v1"
CHECKPOINT_FILES = (*shared.identity.CHECKPOINT_FILES, "policy.json")


def fp32_suffix_inputs(module, args, kwargs):
    """Keep every floating suffix input, including RoPE/mask tensors, FP32.

    Casting the full differentiable suffix avoids BF16 rounding of small LoRA
    perturbations. Integer token/position indices and boolean masks stay exact.
    This hook also runs during nonreentrant checkpoint recomputation.
    """
    def convert(value):
        if hasattr(value, "is_floating_point") and value.is_floating_point():
            return value.float()
        if isinstance(value, tuple): return tuple(convert(v) for v in value)
        if isinstance(value, list): return [convert(v) for v in value]
        if isinstance(value, dict): return {k:convert(v) for k,v in value.items()}
        return value
    return convert(args), convert(kwargs)


def tensor_guard(named_tensors):
    """Cheap in-process mutation guard; byte hashes remain checkpoint evidence.

    The supported mutation paths use ordinary Tensor operations, which advance
    PyTorch version counters. Pointer, schema and object identity detect tensor
    replacement. This is not advertised as a hash or as protection from code
    deliberately bypassing PyTorch with .data or raw memory writes.
    """
    return {n:(id(p), p.data_ptr(), p._version, tuple(p.shape), str(p.dtype),
               str(p.device), p.requires_grad) for n,p in named_tensors}


def configure_fp32_suffix(model, layers):
    """Freeze the pretrained base and promote exactly the chosen suffix."""
    model.requires_grad_(False)
    for index in layers:
        model.model.layers[index].float()
        model.model.layers[index].register_forward_pre_hook(fp32_suffix_inputs, with_kwargs=True)
    model.model.norm.float()


def validate_tied_embeddings(model, torch):
    """Keep Qwen3-1.7B's shared embedding frozen and BF16, including the head.

    The selected action-label rows are copied into FP32 during scoring; casting
    the whole tied head would silently promote the input embedding as well.
    """
    embedding, head = model.get_input_embeddings(), model.get_output_embeddings()
    if (embedding.weight is not head.weight or embedding.weight.dtype != torch.bfloat16
            or embedding.weight.requires_grad or getattr(head, "bias", None) is not None):
        raise ValueError("Pinned tied input/output embedding must remain frozen BF16 and bias-free")
    return {"tied_word_embeddings":True,"embedding_dtype":str(embedding.weight.dtype),
            "selected_label_head_dtype":"torch.float32"}


def enable_suffix_checkpointing(model, layers):
    """Checkpoint LoRA layers without backpropagating through frozen prefix."""
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # Transformers 5.20 installs this hook for every input_ids model, even
    # with nonreentrant checkpointing. Remove it explicitly.
    model.disable_input_require_grads()
    if getattr(model, "_require_grads_hooks", None) or getattr(model, "_require_grads_hook", None):
        raise ValueError("Frozen prefix must not require embedding output gradients")
    for index, layer in enumerate(model.model.layers):
        if not hasattr(layer, "gradient_checkpointing"):
            raise ValueError("Expected Qwen3 per-layer checkpointing support")
        layer.gradient_checkpointing = index in layers


RAW_KEYS = public.RAW_KEYS
PREPARED_KEYS = public.PREPARED_KEYS
validate_public_request = public.validate_public_request
INTERFACE = {"game":"orderbook_v3", "strategic_seats":4, "background_traders":12, "history_rounds":4,
             "episode_rounds":ROUNDS, "public_memory":"all_completed_rounds_public_cadence_and_flows_v1",
             "prompt_format":"compact_identified_market_v2", "token_truncation":False}


def source_identity():
    """Bind the local policy and public prompt sources without loading a model."""
    root=Path(__file__).resolve().parents[2]
    causal=("selfplay/arena/orderbook_v3.py","selfplay/orderbook_selfplay_v5/experiment.py",
            "selfplay/orderbook_selfplay_v5/schedule.py","selfplay/orderbook_selfplay_v5/model.py","selfplay/arena/market.py",
            "selfplay/orderbook_screen.py")
    return {"policy_source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "prompt_source_sha256":hashlib.sha256(Path(public.__file__).read_bytes()).hexdigest(),
            "causal_source_sha256":{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in causal}}


def execution_contract(batch_size, token_width):
    if (type(batch_size) is not int or not 1 <= batch_size <= 64
            or type(token_width) is not int or not 1 <= token_width <= 4096):
        raise ValueError("V5 physical batch 1..64 and token width 1..4096 required")
    return {"version":5,"physical_batch_size":batch_size,"token_width":token_width,
            "padding":"right","inactive_rows":"repeat_first_active_masked_from_loss_and_outputs",
            "likelihood_tolerance":TOLERANCE,"interface_contract_sha256":digest(INTERFACE)}


def validate_config(config):
    if not isinstance(config, dict) or config.get("study") != STUDY:
        raise ValueError("Fresh four-seat self-play v5 configuration required")
    result = deepcopy(config)
    if result.get("model") != pretrained.MODEL or result.get("revision") != pretrained.REVISION:
        raise ValueError("Pinned V5 Qwen3-1.7B configuration required")
    for key in ("learning_rate", "gradient_clip", "likelihood_tolerance"):
        value=result.get(key)
        if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
            raise ValueError("Invalid positive V5 configuration: "+key)
    for key in ("entropy_coefficient", "kl_coefficient"):
        value=result.get(key)
        if type(value) not in (int,float) or not math.isfinite(value) or value<0:
            raise ValueError("Invalid nonnegative V5 configuration: "+key)
    if (type(result.get("seed")) is not int or not 0<=result["seed"]<2**63
            or result.get("thinking") is not False or result.get("clip_ratio") != .2
            or type(result.get("microbatch_size")) is not int
            or type(result.get("maximum_policy_lag")) is not int
            or not isinstance(result.get("environment_weights"),dict)
            or type(result["environment_weights"].get("market")) not in (int,float)
            or "model_index_sha256" in result):
        raise ValueError("V5 native seed, one-token mode and model-manifest identity required")
    for key in ("model_manifest_sha256", "tokenizer_files_sha256"):
        if key in result and (not isinstance(result[key],str) or not re.fullmatch(r"[0-9a-f]{64}",result[key])):
            raise ValueError("Invalid pinned input identity: "+key)
    contract = execution_contract(result.get("inference_batch_size"),result.get("max_context_tokens"))
    if (not isinstance(result.get("run_id"),str) or not re.fullmatch(r"[0-9a-f]{32}",result["run_id"])
            or result.get("execution_contract") != contract
            or result.get("microbatch_size") != contract["physical_batch_size"]
            or result.get("likelihood_tolerance") != TOLERANCE
            or result.get("environment_weights") != {"market":1.0}
            or result.get("interface_contract") != INTERFACE
            or result.get("reward_objective") != OBJECTIVE
            or result.get("derivative_contract") != DERIVATIVE
            or result.get("arithmetic_contract") != ARITHMETIC
            or result.get("kl_coefficient") != 0. or result.get("maximum_policy_lag") != 1
            or "physical_execution_contract" in result
            or any(result.get(k) != v for k,v in source_identity().items())):
        raise ValueError("Fresh V5 sources, four-seat interface, objective and fixed .002 geometry required")
    return result


def default_config(run_id, *, batch_size=8, token_width=4096, **overrides):
    values={"model":pretrained.MODEL,"revision":pretrained.REVISION,
        "study":STUDY,"run_id":run_id,"seed":1005117,"learning_rate":3e-4,
        "gradient_clip":1.,"likelihood_tolerance":TOLERANCE,"clip_ratio":.2,
        "maximum_policy_lag":1,"thinking":False,"environment_weights":{"market":1.0},
        "entropy_coefficient":0.,"kl_coefficient":0.,"inference_batch_size":batch_size,
        "microbatch_size":batch_size,"max_context_tokens":token_width,
        "execution_contract":execution_contract(batch_size,token_width),
        "reward_objective":deepcopy(OBJECTIVE),"derivative_contract":deepcopy(DERIVATIVE),
        "arithmetic_contract":deepcopy(ARITHMETIC),"interface_contract":deepcopy(INTERFACE),
        **source_identity(),**overrides}
    return validate_config(values)


def checkpoint_state(folder, expected_learning_rate=None):
    """Inspect V5 metadata using model-neutral exact tensor/Adam identities."""
    folder=Path(folder)
    metadata=json.loads((folder/"policy.json").read_text())
    config=validate_config(metadata["config"])
    shared.validate_binding(metadata["binding"])
    if metadata.get("kind")!=CHECKPOINT_KIND:
        raise ValueError("Fresh V5 checkpoint metadata required")
    base=metadata["binding"]["base_identity"]
    if any(base.get(k)!=config[k] for k in ("model","revision","model_manifest_sha256","tokenizer_files_sha256")
           if k in config):
        raise ValueError("V5 checkpoint pretrained-model identity differs")
    state=shared.identity.checkpoint_state(folder,expected_learning_rate)
    if (metadata["binding"]["adapter_sha256"]!=state["files"]["adapter.safetensors"]
            or metadata["binding"]["base_identity"].get("frozen_state_sha256")!=state["frozen_state_sha256"]
            or metadata["optimizer_sha256"]!=state["files"]["optimizer.pt"]
            or metadata["config_sha256"]!=digest(config)
            or metadata["labels_sha256"]!=digest([metadata["labels"],metadata["label_token_ids"]])):
        raise ValueError("V5 checkpoint metadata binding differs")
    return {**state,"files":{**state["files"],"policy.json":shared.file_sha(folder/"policy.json")},
            "policy":metadata}


def batch_plan(rows, config):
    config = validate_config(config)
    if not isinstance(rows,list) or not rows: raise ValueError("Nonempty prepared request list required")
    keys=[(r["episode_id"],r["turn"],r["player"],r["menu_seed"],digest(r["actions"])) for r in rows]
    if len(keys)!=len(set(keys)):raise ValueError("Duplicate presented request identity in batch")
    batch_size,width=config["inference_batch_size"],config["max_context_tokens"]
    plans=[]
    for offset in range(0,len(rows),batch_size):
        active=rows[offset:offset+batch_size]
        if any(not isinstance(r.get("input_ids"),list) or not 1<=len(r["input_ids"])<=width
               or any(type(x) is not int or x<0 for x in r["input_ids"]) for r in active):
            raise ValueError("Prepared tokens exceed fixed V5 geometry; truncation forbidden")
        plan={"batch_index":len(plans),"start":offset,"active_count":len(active),
            "physical_batch_size":batch_size,"token_width":width,
            "contract_sha256":digest(config["execution_contract"]),
            "request_sha256s":[digest(r) for r in active],
            "input_lengths":[len(r["input_ids"]) for r in active]}
        plans.append({**plan,"plan_sha256":digest(plan)})
    return plans


def _cohort_rows(cohort, allowed_split=None):
    if (not isinstance(cohort, dict) or cohort.get("kind") != "orderbook_selfplay_v5_training_cohort"
            or cohort.get("split") not in {"train", "calibration"}
            or (allowed_split is not None and cohort["split"] != allowed_split)
            or not isinstance(cohort.get("episodes"), list) or not cohort["episodes"]):
        raise ValueError("Fresh complete training/calibration cohort required")
    binding = cohort.get("behavior_binding")
    shared.validate_binding(binding)
    if cohort.get("opponent_binding") != binding:
        raise ValueError("All four seats must use the exact same current checkpoint")
    episodes = sorted(cohort["episodes"], key=lambda e: e["episode_id"])
    identifiers, families, rows, rewards, weights = set(), set(), [], [], []
    for episode in episodes:
        identifier, family = episode.get("episode_id"), episode.get("scenario_family_id")
        if (not isinstance(identifier, str) or not identifier or identifier in identifiers
                or not isinstance(family, str) or not family or family in families
                or episode.get("learner_seats") != [0, 1, 2, 3]):
            raise ValueError("Unique causal episodes and all four strategic learner seats required")
        identifiers.add(identifier); families.add(family)
        returns, pnl = episode.get("returns"), episode.get("pnl")
        if (not isinstance(returns, list) or len(returns) != 4 or not isinstance(pnl, list) or len(pnl) != 4
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in returns+pnl)):
            raise ValueError("Four finite causal terminal profits and returns required")
        for profit, reward in zip(pnl, returns, strict=True):
            if abs(reward-profit/(128+abs(profit))) > 1e-12 or not -1 < reward < 1:
                raise ValueError("Terminal reward differs from the fixed bounded-profit transform")
        native = episode.get("transitions")
        if not isinstance(native, list) or not native or len(native) % 4:
            raise ValueError("All four seats' complete native transitions required")
        ordered = sorted(native, key=lambda r: (r["turn"], r["player"]))
        rounds = len(ordered)//4
        if [(r.get("turn"), r.get("player")) for r in ordered] != [(t,p) for t in range(rounds) for p in range(4)]:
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
            weights.append(1./(len(episodes)*4*rounds))
    return rows, rewards, weights


def rl_requests(cohort):
    """Canonical learner re-score order: episode ID, then turn/player.

    Keep prepared token/provenance fields for independent identity validation;
    never move terminal returns or full simulator state into a model request.
    """
    rows, _, _ = _cohort_rows(cohort)
    return [{k: deepcopy(row[k]) for k in RAW_KEYS | PREPARED_KEYS if k in row}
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
        import torch
        import transformers
        from peft import LoraConfig, get_peft_model
        if role not in {"actor", "learner"}: raise ValueError("Actor or learner role required")
        self.torch, self.config, self.role = torch, validate_config(config), role
        if any(config.get(k) != v for k,v in pretrained.local_input_identity(model_dir).items()):
            raise ValueError("Pinned V5 local tokenizer/model-manifest identity differs")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one visible CUDA device required")
        if not torch.cuda.is_bf16_supported(): raise RuntimeError("Native BF16 CUDA support required")
        torch.manual_seed(config["seed"]); torch.cuda.manual_seed_all(config["seed"])
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        self.device = "cuda"
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir, local_files_only=True,
                                                                    trust_remote_code=False)
        model_config = transformers.AutoConfig.from_pretrained(model_dir, local_files_only=True,
                                                               trust_remote_code=False)
        pretrained.validate_architecture(model_config)
        model = transformers.AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
            trust_remote_code=False, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": 0})
        layers = list(range(model_config.num_hidden_layers-8, model_config.num_hidden_layers))
        configure_fp32_suffix(model,layers)
        embedding_contract=validate_tied_embeddings(model,torch)
        self.model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.,
            target_modules=["q_proj", "v_proj"], layers_to_transform=layers,
            layers_pattern="layers", bias="none", task_type="CAUSAL_LM"))
        enable_suffix_checkpointing(model,layers)
        validate_tied_embeddings(model,torch)
        self.parameters = {n:p for n,p in self.model.named_parameters() if p.requires_grad}
        if not self.parameters or any(p.dtype != torch.float32 for p in self.parameters.values()):
            raise ValueError("Nonempty FP32 LoRA parameters required")
        self.optimizer = torch.optim.Adam(self.parameters.values(), lr=config["learning_rate"])
        self.model.eval()
        self.labels, self.label_ids = shared.select_labels(self.tokenizer)
        self.runtime = {"versions":{p:importlib.metadata.version(p) for p in
            ("torch", "transformers", "peft", "accelerate", "safetensors", "tokenizers")},
            "role":role, "gpu":torch.cuda.get_device_name(0), "cuda":torch.version.cuda,
            "arithmetic":"BF16 frozen prefix; FP32 final eight layers and LoRA; SDPA; FP32 label head; TF32 off",
            "arithmetic_contract":deepcopy(ARITHMETIC), "thinking":False,
            "lora_last_layers":layers, "lora_rank":8, "lora_alpha":16,
            "embedding_contract":embedding_contract,
            "trainable_parameters":sum(p.numel() for p in self.parameters.values()),
            "base_validation":"full byte hash at initialization/publication; tensor version guards per operation"}
        self._initialize_identity()
        actual_layers = sorted({int(n.split(".layers.")[1].split(".")[0]) for n in self.parameters})
        if actual_layers != layers or self.runtime["full_attention_lora_module_counts"] != {"q_proj":8,"v_proj":8}:
            raise ValueError("Expected exactly final eight q/v LoRA layers")
        self.base_identity = {"model":pretrained.MODEL, "revision":pretrained.REVISION,
            "model_manifest_sha256":config["model_manifest_sha256"],
            "tokenizer_files_sha256":config["tokenizer_files_sha256"],
            "quantization":"none-bf16-prefix-fp32-suffix8-sdpa",
            "arithmetic_contract_sha256":digest(ARITHMETIC), "frozen_state_sha256":self._frozen["sha256"]}
        self.binding, self.poisoned, self.pending_version, self.bound_adapter = None, False, None, None
        self._frozen_guard = self._current_frozen_guard()
        self._bound_guard = None
        self._label_weights = None
        self._attempted_versions, self._attempted_intents = set(), set()
        self._profile_ids, self._derivative_ids = set(), set()
        self._profile_families, self._trained_families = set(), set()
        self.runtime.update(execution_contract=deepcopy(config["execution_contract"]),
                            study=STUDY, cuda_batch_equivalence_verified=False)

    def _current_frozen_guard(self):
        tensors = [(n,p) for n,p in self.model.named_parameters() if n not in self.parameters]
        tensors.extend(("buffer:"+n,p) for n,p in self.model.named_buffers())
        return tensor_guard(tensors)

    def verify_frozen(self):
        if (set(self.parameters) != {n for n,p in self.model.named_parameters() if p.requires_grad}
                or self._current_frozen_guard() != self._frozen_guard):
            raise ValueError("Frozen tensor identity/version changed")
        return self._frozen["sha256"]

    def verify_frozen_bytes(self):
        self.verify_frozen()
        return shared.CudaActionPolicy.verify_frozen(self)

    def _seal_bound_guard(self):
        self._bound_guard = tensor_guard(self.parameters.items()) if self.binding is not None else None

    def _assert_bound(self, binding):
        shared.validate_binding(binding)
        if self.poisoned or self.binding != binding:
            raise ValueError("Policy poisoned or exact checkpoint not loaded")
        if self._bound_guard != tensor_guard(self.parameters.items()):
            raise ValueError("Live adapter identity/version changed since checkpoint binding")
        self.verify_frozen()

    def _score_guard(self):
        optimizer = self.optimizer.state_dict()
        tensors = [(str(slot)+":"+name,value) for slot,state in optimizer["state"].items()
                   for name,value in state.items() if self.torch.is_tensor(value)]
        return {"adapter":tensor_guard(self.parameters.items()), "optimizer":tensor_guard(tensors),
            "groups":digest(optimizer["param_groups"]), "config":digest(self.config),
            "rng":self._sampling_rng_identity(),
            "binding":deepcopy(self.binding), "pending":self.pending_version}

    def _sampling_rng_identity(self):
        return shared.identity._rng_identity({"rng":self.torch.get_rng_state(),
                                             "cuda_rng":self.torch.cuda.get_rng_state_all()})

    def log_probs(self, rows):
        """One transformer batch; only the 256 label rows reach the FP32 head."""
        torch = self.torch
        tokens, mask, positions, lengths, counts = self.arrays(rows)
        base = self.model.get_base_model()
        hidden = base.model(input_ids=tokens, attention_mask=mask, position_ids=positions,
                            use_cache=False, return_dict=True).last_hidden_state
        last = hidden[torch.arange(tokens.shape[0], device=self.device), lengths-1].float()
        if self._label_weights is None:
            head = base.get_output_embeddings()
            if head.weight.requires_grad or head.bias is not None:
                raise ValueError("Frozen bias-free language-model output embedding required")
            ids = torch.tensor(self.label_ids, dtype=torch.long, device=self.device)
            self._label_weights = head.weight.detach().index_select(0,ids).float().contiguous()
        logits = torch.nn.functional.linear(last, self._label_weights)
        legal = torch.arange(len(self.labels),device=self.device)[None,:] < counts[:,None]
        return torch.log_softmax(logits.masked_fill(~legal,-1e9),dim=-1)[:len(rows)]

    def score_requests(self, requests, binding):
        self._assert_configured_mode(); self._assert_bound(binding)
        rows, plans = self._prepared(requests)
        before, mode = self._score_guard(), self.model.training
        started, scores = time.monotonic(), []
        try:
            self.model.eval()
            with self.torch.no_grad():
                for plan in plans:
                    batch = rows[plan["start"]:plan["start"]+plan["active_count"]]
                    # One device-to-host transfer per physical batch.
                    actual = self.log_probs(batch).detach().cpu()
                    scores.extend({"request_sha256":digest(row), "log_probs":self._vector(actual[i],row,"score"),
                        "plan_sha256":plan["plan_sha256"], "batch_row_index":i} for i,row in enumerate(batch))
        finally:
            self.model.train(mode)
        self.verify_frozen()
        if self._score_guard() != before:
            self.poisoned = True
            raise ValueError("Scoring changed policy/Adam/RNG state")
        report = {"kind":STUDY+"_scores", "source_role":self.role,
            "run_id":self.config["run_id"], "config_sha256":digest(self.config),
            "binding":deepcopy(binding), "plans":plans, "rows":scores,
            "state_unchanged":True, "optimizer_steps":0, "sampled_actions":0,
            "physical_forward_calls":len(plans), "active_rows":len(rows),
            "elapsed_seconds":time.monotonic()-started}
        return {**report,"report_sha256":digest(report)}

    def _check_frozen_horizon(self, request):
        """Native policy requests must match this run's declared full horizon."""
        observation=request["observation"]
        if observation["round"]+observation["rounds_remaining"]!=self.config["interface_contract"]["episode_rounds"]:
            raise ValueError("V5 native request differs from the frozen episode horizon")

    def _request(self, request):
        validate_config(self.config); public.validate_public_request(request)
        self._check_frozen_horizon(request)
        row=deepcopy(request)
        text=public.action_prompt(row["observation"],row["actions"],self.labels)
        rendered,ids=self.tokens(text)
        expected={"prompt":text,"rendered_prompt":rendered,"input_ids":ids,
            "input_ids_sha256":digest(ids),"prompt_sha256":hashlib.sha256(text.encode()).hexdigest(),
            "menu_sha256":digest(row["actions"]),"labels_sha256":digest([self.labels,self.label_ids]),
            "actor_config_sha256":digest(self.config),"base_identity":self.base_identity,
            "throughput_contract_sha256":digest(self.config["execution_contract"]),
            "public_observation_sha256":digest(row["observation"]),
            "prompt_contract_sha256":digest(INTERFACE)}
        for key,value in expected.items():
            if key in row and row[key]!=value:raise ValueError("V5 request provenance differs: "+key)
        row.update(expected)
        return row

    def tokens(self, prompt):
        rendered=self.tokenizer.apply_chat_template([{"role":"user","content":prompt}],
            tokenize=False,add_generation_prompt=True,enable_thinking=False)
        ids=self.tokenizer.encode(rendered,add_special_tokens=False,truncation=False)
        if not ids or len(ids)>self.config["max_context_tokens"]:
            raise ValueError("Prompt exceeds V5 context cap; tokenizer truncation is forbidden")
        return rendered,ids

    def arrays(self, rows):
        """Fixed physical B x T including masked inactive rows; no truncation."""
        config=validate_config(self.config)
        batch_size,width=config["inference_batch_size"],config["max_context_tokens"]
        if not rows or len(rows)>batch_size:raise ValueError("One nonempty physical batch required")
        padded=list(rows)+[rows[0]]*(batch_size-len(rows));inputs=[r["input_ids"] for r in padded]
        if any(not 1<=len(ids)<=width for ids in inputs):raise ValueError("Input exceeds V5 geometry")
        pad=self.tokenizer.pad_token_id
        if pad is None:pad=self.tokenizer.eos_token_id
        t=self.torch
        tokens=t.tensor([ids+[pad]*(width-len(ids)) for ids in inputs],device=self.device,dtype=t.long)
        lengths=t.tensor([len(ids) for ids in inputs],device=self.device,dtype=t.long)
        mask=t.arange(width,device=self.device)[None,:]<lengths[:,None]
        positions=(mask.long().cumsum(-1)-1).clamp(min=0)
        counts=t.tensor([len(r["actions"]) for r in padded],device=self.device,dtype=t.long)
        return tokens,mask,positions,lengths,counts

    def _prepared(self, requests):
        if not isinstance(requests,list) or not requests:raise ValueError("Nonempty public request list required")
        rows=[self._request(r) for r in requests]
        return rows,batch_plan(rows,self.config)

    def _reference(self, rows, plans, actor_scores, binding):
        reference = deepcopy(actor_scores)
        committed = reference.pop("report_sha256", None)
        if (committed != digest(reference) or reference.get("kind") != STUDY+"_scores"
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
            throughput.validate_vector(score["log_probs"], len(row["actions"]))
        return reference["rows"]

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
        self._seal_bound_guard()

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
        self._verify_training_cohort(cohort)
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

    def _verify_training_cohort(self, cohort):
        """The production learner independently replays the complete fixed cohort.

        Source hashes in this policy's config bind the exact new environment,
        collector and schedule implementations used by this verification.
        Synthetic CPU fixtures override this explicit boundary; production
        never accepts the collector's scripted-test evidence tag.
        """
        from selfplay.orderbook_selfplay_v5.experiment import verify_training_cohort
        from selfplay.orderbook_selfplay_v5.schedule import DECISIONS_PER_COHORT, GAMES_PER_COHORT, ROUNDS, SEATS
        report=verify_training_cohort(cohort)
        if (report.get("kind")!="orderbook_selfplay_v5_replay_verification"
                or report.get("passed") is not True or report.get("episodes")!=GAMES_PER_COHORT
                or report.get("decisions")!=DECISIONS_PER_COHORT or report.get("evidence")!="saved_native_policy"
                or report.get("collection_sha256")!=digest(cohort)):
            raise ValueError(f"Production V5 learner requires complete native replay of {GAMES_PER_COHORT} games x {ROUNDS} rounds x {len(SEATS)} seats")
        return report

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
                        actual_cpu = actual.detach().cpu()
                        for i,row in enumerate(batch):
                            vector = self._vector(actual_cpu[i], row, "rl_train_gate" if training else "rl_eval_gate")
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
            if not math.isfinite(float(norm)) or float(norm) < 0:
                raise FloatingPointError("Invalid gradient norm")
            attempted = True; self.optimizer.step()
            if any(not bool(self.torch.isfinite(p).all()) for p in self.parameters.values()):
                raise FloatingPointError("Nonfinite updated adapter")
            after = self._optimizer_identity()
            if after["step"] != before["step"]+1: raise ValueError("Adam chain must advance once")
            delta = math.sqrt(sum(float((p.detach()-original[n]).double().square().sum()) for n,p in self.parameters.items()))
            if not math.isfinite(delta): raise FloatingPointError("Nonfinite adapter displacement")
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
                "zero_gradient":float(norm) == 0., "no_parameter_movement":delta == 0.,
                "weight_changing_updates":int(delta > 0.),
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
        if (binding["version"] != 0 or len(self._profile_ids) >= 1 or intent["operation_id"] in self._profile_ids
                or families & self._profile_families or self.pending_version is not None):
            raise ValueError("Only one predeclared fresh-base calibration profile; no retry")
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
            if config != self.config: raise ValueError("Checkpoint belongs to another v5 run/config")
            return checkpoint_state(folder,self.config["learning_rate"])
        # The model-neutral writer asks for the two-file state before the V5
        # metadata exists. Never delegate to the old 8B metadata inspector.
        return shared.identity.checkpoint_state(folder,self.config["learning_rate"])

    def save_checkpoint(self, folder, checkpoint_id=None, version=None):
        validate_config(self.config)
        if self.role != "learner": raise ValueError("Only learner may publish")
        if self.poisoned:raise ValueError("Cannot publish an ambiguous update")
        expected_version=self.pending_version if self.pending_version is not None else (0 if self.binding is None else self.binding["version"])
        version=expected_version if version is None else version
        if type(version) is not int or version!=expected_version:
            raise ValueError("Checkpoint version must match the completed V5 cohort")
        checkpoint_id=("base" if version==0 else f"cycle{version}") if checkpoint_id is None else checkpoint_id
        shared.validate_binding({"checkpoint_id":checkpoint_id,"version":version,"adapter_sha256":"0"*64,
                                 "base_identity":self.base_identity})
        self.verify_frozen_bytes()
        files=shared.identity.CardinalCudaPolicy.save_checkpoint(self,folder)
        binding={"checkpoint_id":checkpoint_id,"version":version,
                 "adapter_sha256":files["adapter.safetensors"],"base_identity":deepcopy(self.base_identity)}
        metadata={"kind":CHECKPOINT_KIND,"binding":binding,"optimizer_sha256":files["optimizer.pt"],
                  "config":self.config,"config_sha256":digest(self.config),"labels":self.labels,
                  "label_token_ids":self.label_ids,"labels_sha256":digest([self.labels,self.label_ids])}
        with (Path(folder)/"policy.json").open("x") as handle:handle.write(shared.canonical(metadata)+"\n")
        self.binding=binding;self.bound_adapter=self.adapter_identity();self.pending_version=None
        result=self.checkpoint_state(folder)
        self._seal_bound_guard()
        return result

    def load_checkpoint(self, folder, hashes):
        if self.role != "actor": raise ValueError("Learner resume/discard is not implemented")
        if self.poisoned:raise ValueError("Cannot resume an ambiguous in-process update")
        if set(hashes)!=set(CHECKPOINT_FILES) or any(shared.file_sha(Path(folder)/name)!=h for name,h in hashes.items()):
            raise ValueError("Exact three-file V5 checkpoint hashes required")
        metadata=json.loads((Path(folder)/"policy.json").read_text())
        if (validate_config(metadata["config"])!=self.config or metadata.get("kind")!=CHECKPOINT_KIND
                or metadata["labels"]!=self.labels or metadata["label_token_ids"]!=self.label_ids
                or metadata["binding"]["base_identity"]!=self.base_identity):
            raise ValueError("Old/cross-run checkpoint identity rejected before tensor loading")
        result=checkpoint_state(folder,self.config["learning_rate"])
        shared.identity.CardinalCudaPolicy.load_checkpoint(self,folder,
            {name:hashes[name] for name in shared.identity.CHECKPOINT_FILES})
        self.binding=deepcopy(metadata["binding"]);self.bound_adapter=result["adapter_tensors"];self.pending_version=None
        self._seal_bound_guard()
        return result

    def supervised_step(self,*args,**kwargs):
        raise ValueError("Teacher imitation is not the v5 reward-learning objective")

    optimizer_intent = supervised_step
