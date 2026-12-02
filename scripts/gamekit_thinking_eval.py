"""Score frozen game-kit adapters with and without Qwen native thinking on RunPod.

Run one checkpoint with python -m scripts.gamekit_thinking_eval <label>. Both modes
receive the same user text and per-draw random seeds and can use the available context.
The local report can reconstruct strategies from each reply and its token IDs.
"""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import struct
import sys
import time

from selfplay.gamekit import engine, named
from selfplay.gamekit.run import point_name
from selfplay.poker.game import Rules


ROOT = Path("runs/gamekit-thinking-transfer-v2")
BASE = "Qwen/Qwen3.5-2B"
BASE_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
TEMPLATE_SHA256 = "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"
WEIGHTS = {
    "original": "9164479cdfd1386a6306886d57eed644124f9a31450041b46056d8285f086a9e",
    "warm": "0b7fc0caba4ff14de180fb932942af0a66991467640bf6131bcdd587ba2cbb95",
    "selfplay-7201": "169d80300c46b626c8a792235694244ab2c1adbc3107eb913faf1dc1f03d2f3d",
    "selfplay-7202": "57f14eb07aa0da3ce281811171632ce452f9b37f773a67289acb555b7c973cde",
    "selfplay-7203": "e0406cafbf74fb6ea5137b09480bac948483a58f96396702c068d310f9814812",
}
LABELS = tuple(WEIGHTS)
REQUESTS_PER_BATCH = 192


def panel():
    return [
        (named._poker("ante-two-kuhn", Rules(ranks=4, suits=1, ante=2, bets=(3,), raises=1)), 24),
        (named._poker("asymmetric-leduc", Rules(ranks=3, suits=2, ante=2, bets=(2, 7), raises=1)), 8),
        (named._liars_dice("double-rising-dice", 3, increment=2), 8),
    ]


def sample_seed(game_index, point_index, draw_index):
    return 8_120_000 + 100_000 * game_index + 100 * point_index + draw_index


def token_digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def parse_reply(table, point, reply, thinking):
    """The model's opening think tag is in its input. Only the final answer can name a move."""
    if reply["finish_reason"] != "stop":
        return None, "truncated" if reply["finish_reason"] == "length" else "unfinished"
    content = reply["text"]
    if "<think>" in content or content.count("</think>") != int(thinking):
        return None, "malformed_thinking"
    if thinking:
        content = content.partition("</think>")[2]
    action, answered = table.read(content, point, "brief")
    if not answered:
        return None, "missing_action"
    if action not in engine.legal(table.game, point[3]):
        return None, "illegal_action"
    return action, "valid"


def load_engine(adapter, expected):
    """Use the same PEFT-to-vLLM synchronization path as the warm-start trial, without training."""
    import datasets
    import torch
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    from trl import GRPOConfig, GRPOTrainer
    from transformers import set_seed

    from selfplay.gamekit.config import Config

    if file_digest(adapter / "adapter_model.safetensors") != expected:
        raise ValueError(f"Unexpected checkpoint contents in {adapter}")
    config = Config()
    model = config.model
    if BASE != model.name:
        raise ValueError(f"Expected {BASE}, received {model.name}")
    source = Path(snapshot_download(BASE, revision=BASE_REVISION))
    if source.name != BASE_REVISION or file_digest(source / "chat_template.jinja") != TEMPLATE_SHA256:
        raise ValueError("Source model or prompt template differs from the frozen revision")
    set_seed(817991)
    args = GRPOConfig(
        output_dir="/workspace/thinking-eval-inference", max_steps=1, seed=817991,
        per_device_train_batch_size=128, num_generations=2, gradient_accumulation_steps=1,
        max_completion_length=None, beta=0.0, use_vllm=True, vllm_mode="colocate",
        # vLLM's -1 selects the largest supported context that fits on this GPU.
        vllm_gpu_memory_utilization=0.60, vllm_max_model_length=-1, vllm_enable_sleep_mode=False,
        report_to="none", save_strategy="no", disable_tqdm=True, shuffle_dataset=False,
    )
    lora = LoraConfig(
        r=model.lora_rank, lora_alpha=model.lora_alpha, task_type="CAUSAL_LM",
        target_modules="all-linear" if list(model.lora_targets) == ["all-linear"] else list(model.lora_targets),
        exclude_modules=model.lora_exclude or None,
    )

    def forbidden_reward(*args, **kwargs):
        raise RuntimeError("This worker is evaluation-only")

    # This is the production colocated engine factory. GRPOTrainer needs a dataset at initialization.
    dataset = datasets.Dataset.from_list([{"prompt": [{"role": "user", "content": "Initialization"}]}] * 2)
    trainer = GRPOTrainer(model=str(source), args=args, train_dataset=dataset, reward_funcs=forbidden_reward,
                          peft_config=lora)
    weights = load_file(str(adapter / "adapter_model.safetensors"))
    set_peft_model_state_dict(trainer.model, weights)
    actual = get_peft_model_state_dict(trainer.model)
    if (len(weights) != 372 or weights.keys() != actual.keys() or
            any(not torch.equal(value, actual[key].detach().cpu()) for key, value in weights.items())):
        raise ValueError("In-memory adapter tensors differ from the saved checkpoint")
    trainer.model.eval()
    trainer.vllm_generation.sync_weights()
    if trainer.state.global_step != 0:
        raise ValueError("Unexpected optimizer step during evaluation setup")
    tokenizer = getattr(trainer.processing_class, "tokenizer", trainer.processing_class)
    return trainer, tokenizer, {
        "base_repo": BASE, "base_revision": BASE_REVISION, "template_sha256": TEMPLATE_SHA256,
        "adapter_sha256": expected, "adapter_tensors_checked": len(weights),
        "gpu": torch.cuda.get_device_name(), "eos_token_id": tokenizer.eos_token_id,
        "base_weight_files": {p.name: p.resolve().name for p in sorted(source.glob("*.safetensors"))},
        "versions": {pkg: metadata.version(pkg) for pkg in ("torch", "transformers", "trl", "vllm", "peft")},
    }


def prompt_ids(tokenizer, prompt, thinking, context):
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    suffix = "<|im_start|>assistant\n<think>\n" if thinking else "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    if not template.endswith(suffix):
        raise ValueError("Thinking mode was not applied by the tokenizer")
    ids = tokenizer(template, add_special_tokens=False)["input_ids"]
    if len(ids) >= context:
        raise ValueError(f"Prompt of {len(ids)} tokens leaves no space in the {context}-token context")
    return ids


def evaluate_game(llm, tokenizer, game_index, table, draws, thinking, folder):
    from vllm import SamplingParams

    points = list(engine.infosets(table.game))
    points_per_batch = max(1, REQUESTS_PER_BATCH // draws)
    dest = folder / (table.name + ".jsonl.gz")
    pending = dest.with_suffix(".partial.gz")
    counts = Counter()
    total_tokens = 0
    started = time.monotonic()
    with gzip.open(pending, "xt", compresslevel=3) as out:
        for first in range(0, len(points), points_per_batch):
            batch = points[first:first+points_per_batch]
            prompts = [table.show(pt, "brief") for pt in batch]
            inputs = [prompt_ids(tokenizer, prompt, thinking, llm.model_config.max_model_len) for prompt in prompts]
            requests = [{"prompt_token_ids": ids} for ids in inputs for _ in range(draws)]
            seeds = [sample_seed(game_index, first+j, d) for j in range(len(batch)) for d in range(draws)]
            # Explicit None gives each request the remaining context. Omitting it defaults to 16.
            params = [SamplingParams(n=1, temperature=1.0, top_p=1.0, top_k=-1, max_tokens=None,
                                     seed=seed, stop_token_ids=[tokenizer.eos_token_id]) for seed in seeds]
            outputs = llm.generate(requests, sampling_params=params, use_tqdm=False)
            if len(outputs) != len(requests):
                raise ValueError("Incomplete inference batch")
            for j, (pt, prompt, ids) in enumerate(zip(batch, prompts, inputs, strict=True)):
                replies = []
                for d in range(draws):
                    idx = j * draws + d
                    item = outputs[idx]
                    if list(item.prompt_token_ids) != ids or len(item.outputs) != 1:
                        raise ValueError("Generation was not bound to the requested prompt")
                    raw = item.outputs[0]
                    token_ids = list(raw.token_ids)
                    ending = token_ids[-1:] == [tokenizer.eos_token_id]
                    reply = {
                        "text": tokenizer.decode(token_ids[:-1] if ending else token_ids, skip_special_tokens=False),
                        "finish_reason": raw.finish_reason, "stop_reason": raw.stop_reason,
                        "tokens": len(token_ids), "token_ids": token_ids, "output_token_ids_sha256": token_digest(token_ids),
                        "finished": raw.finish_reason == "stop", "seed": seeds[idx],
                    }
                    reply["action"], reply["status"] = parse_reply(table, pt, reply, thinking)
                    counts[reply["status"]] += 1
                    total_tokens += len(token_ids)
                    replies.append(reply)
                line = {"point": point_name(table.game, pt), "prompt": prompt, "prompt_tokens": len(ids),
                        "prompt_ids_sha256": token_digest(ids), "replies": replies}
                out.write(json.dumps(line, ensure_ascii=False, separators=(",", ":")) + "\n")
            print(f"{folder.name}/{table.name}: {min(first + len(batch),len(points))}/{len(points)} points", flush=True)
    expected = draws * len(points)
    if sum(counts.values()) != expected:
        raise ValueError("Incomplete decision table")
    os.replace(pending, dest)
    return {"file": dest.name, "sha256": file_digest(dest), "point_count": len(points), "draws_per_point": draws,
            "responses": expected, "status_counts": dict(counts), "generated_tokens": total_tokens,
            "seconds": time.monotonic() - started}


def run(label):
    if label not in LABELS:
        raise ValueError(f"Expected one of {LABELS}")
    dest = ROOT / label
    dest.mkdir()
    trainer, tokenizer, source = load_engine(ROOT / "inputs" / label, WEIGHTS[label])
    order = ("off", "on") if LABELS.index(label) % 2 == 0 else ("on", "off")
    result = {"label": label, "adapter_sha256": WEIGHTS[label], "base_revision": BASE_REVISION, "source": source,
              "max_tokens": None, "context": trainer.vllm_generation.llm.model_config.max_model_len,
              "mode_order": order, "modes": {}, "files": {}}
    for mode in order:
        folder = dest / mode
        folder.mkdir()
        tables = {}
        for game_index, (table, draws) in enumerate(panel()):
            obs = evaluate_game(trainer.vllm_generation.llm, tokenizer, game_index, table, draws, mode == "on", folder)
            result["files"][f"{mode}/{obs['file']}"] = obs["sha256"]
            tables[table.name] = obs
        mode_result = {"label": label, "mode": mode, "adapter_sha256": WEIGHTS[label], "games": tables}
        save(folder / "complete.json", mode_result)
        result["files"][f"{mode}/complete.json"] = file_digest(folder / "complete.json")
        result["modes"][mode] = mode_result
    if trainer.state.global_step != 0:
        raise RuntimeError("An evaluation changed the optimizer step counter")
    save(dest / "complete.json", result)
    print(f"Complete {label}", flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
