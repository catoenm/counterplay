"""The training stage: TRL's GRPO trainer over situations from the exchange game.

    python -m selfplay.exchange_grpo.trainer CONFIG.toml --seed 1 --out runs/grpo/NAME-s1

Runs in its own process so that the GPU is free again when it ends. Needs the
``trl[vllm]`` environment; nothing else in this package imports torch.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import os

# vLLM's default sampler builds a component at start-up with tools a rented pod does not have; its built-in one needs nothing.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

from .config import Config, load  # noqa: E402
from .rewards import dataset_rows, make_reward  # noqa: E402


def train(cfg: Config, seed: int, out: Path, *, model: Any = None, processing_class: Any = None,
          use_vllm: bool = True, extra: dict[str, Any] | None = None, reward: Any = None, base: str | None = None,
          situations: Path | None = None, players: Any = None, echo=print) -> dict[str, Any]:
    """Train an adapter and save it to ``out/adapter``. ``base`` is the model folder to start from in place
    of the configured model (the imitation stage's result, or the last generation). ``situations`` is a file
    of situations to train on in place of ones from scripted games, and ``players`` an actor that writes every
    seat's turns in the replays: together they make the stage self-play. ``model`` and ``processing_class``
    replace the model altogether (a tiny one, for tests); ``extra`` overrides trainer settings and ``reward``
    the reward function."""
    import datasets
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    out = Path(out)
    t, m = cfg.train, cfg.model
    targets = "all-linear" if list(m.lora_targets) == ["all-linear"] else list(m.lora_targets)
    needed = t.steps * t.situations_per_step
    if situations is not None:
        from selfplay.exchange_lab.decisions import Situation
        from .rewards import situation_rows
        rows = situation_rows([Situation.from_json(line) for line in Path(situations).read_text().splitlines() if line])
        echo(f"{len(rows)} situations from the model's own games; {t.steps} steps of "
             f"{t.situations_per_step} situations x {t.generations} answers ({needed} situations needed)")
    else:
        rows = dataset_rows(cfg, seed)
        echo(f"{len(rows)} situations from {cfg.situations.games} scripted games; {t.steps} steps of "
             f"{t.situations_per_step} situations x {t.generations} answers ({needed} situations needed)")
    settings = dict(
        output_dir=str(out / "trainer"), max_steps=t.steps, seed=seed,
        # One situation's answers per forward pass; a step accumulates over situations_per_step of them.
        per_device_train_batch_size=t.generations, gradient_accumulation_steps=t.situations_per_step,
        num_generations=t.generations, max_completion_length=m.max_completion_tokens,
        learning_rate=t.learning_rate, lr_scheduler_type="constant", loss_type=t.loss_type, epsilon=t.epsilon,
        beta=t.beta, entropy_coef=t.entropy_coef, scale_rewards=t.scale_rewards,
        temperature=t.temperature, top_p=t.top_p, top_k=t.top_k, mask_truncated_completions=t.mask_truncated,
        chat_template_kwargs={"enable_thinking": m.thinking},
        use_vllm=use_vllm, vllm_mode="colocate", vllm_gpu_memory_utilization=t.engine_memory,
        vllm_max_model_length=m.context_tokens, vllm_enable_sleep_mode=t.engine_sleeps,
        # No progress bar: it writes without ending its line, which glues the next line printed to it in a log.
        logging_steps=1, report_to="none", log_completions=True, save_strategy="no", disable_tqdm=True)
    settings.update(extra or {})
    history: list[dict[str, Any]] = []
    started = time.time()

    class Echo(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs or "reward" not in logs:
                return
            history.append({"step": state.global_step, "seconds": time.time() - started, **logs})
            echo(f"step {state.global_step}: reward ${logs['reward']:+.2f} (spread {logs.get('reward_std', 0.0):.2f}), "
                 f"{logs.get('completions/mean_length', 0.0):.0f} tokens an answer, "
                 f"{logs.get('completions/clipped_ratio', 0.0):.0%} cut off, "
                 f"{logs.get('answers/lines', 0.0):.1f} lines, {logs.get('answers/unfinished_share', 0.0):.0%} without orders, "
                 f"{logs.get('step_time', 0.0):.0f}s")

        def on_step_end(self, args, state, control, **kwargs):
            # A rented GPU has a deadline: better to stop early and score what was learned than to be cut off.
            if t.max_minutes and time.time() - started > t.max_minutes * 60 and state.global_step < t.steps:
                echo(f"Stopping after {state.global_step} of {t.steps} steps: the training stage's "
                     f"{t.max_minutes:g} minutes are used up")
                control.should_training_stop = True

    trainer = GRPOTrainer(
        model=model if model is not None else (base or m.name), reward_funcs=reward or make_reward(cfg, players, seed),
        args=GRPOConfig(**settings),
        train_dataset=datasets.Dataset.from_list(rows), processing_class=processing_class, callbacks=[Echo()],
        peft_config=LoraConfig(r=m.lora_rank, lora_alpha=m.lora_alpha, target_modules=targets,
                               exclude_modules=m.lora_exclude or None, task_type="CAUSAL_LM"))
    adapted = sorted({name.rsplit(".lora_A", 1)[0].rsplit(".", 1)[-1] for name, _ in trainer.model.named_parameters()
                      if ".lora_A" in name})
    echo(f"Adapters on {sum('.lora_A' in name for name, _ in trainer.model.named_parameters())} layers "
         f"({', '.join(adapted)}); {sum(p.numel() for p in trainer.model.parameters() if p.requires_grad):,} trainable weights")
    trainer.train()
    trainer.save_model(str(out / "adapter"))
    (out / "training.json").write_text(json.dumps(history, indent=2, sort_keys=True, default=str))
    result = {"steps": trainer.state.global_step, "seconds": time.time() - started, "history": history, "trainer": trainer}
    return result


def export_merged(cfg: Config, adapter: Path, destination: Path, echo=print, base: str | None = None) -> None:
    """Write a model with the adapter folded in, as a plain model folder a server can load. The adapter
    sits on the configured model, or on ``base`` when it was trained from another folder."""
    import torch
    import transformers
    from peft import PeftModel

    source = base or cfg.model.name
    config = transformers.AutoConfig.from_pretrained(source)
    model = getattr(transformers, config.architectures[0]).from_pretrained(source, dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    merged.save_pretrained(str(destination))
    transformers.AutoProcessor.from_pretrained(source).save_pretrained(str(destination))
    echo(f"Merged model written to {destination}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--set", action="append", default=[], metavar="section.key=value")
    parser.add_argument("--merged", type=Path, help="also write the merged model to this folder, for serving")
    parser.add_argument("--base", help="a model folder to start from in place of the configured model")
    parser.add_argument("--situations", type=Path, help="train on the situations in this file (one JSON per line)")
    parser.add_argument("--players-url", help="a server whose model writes every seat's turns in the replays (self-play)")
    args = parser.parse_args(argv)
    cfg = load(args.config, args.set)
    args.out.mkdir(parents=True, exist_ok=True)
    players = None
    if args.players_url:
        from selfplay.exchange_lab.remote import endpoint_actor
        from .server import SERVED_NAME
        players = endpoint_actor(args.players_url, SERVED_NAME, thinking=cfg.model.thinking,
                                 max_tokens=cfg.model.max_completion_tokens, concurrency=cfg.server.concurrency)
    result = train(cfg, args.seed, args.out, base=args.base, situations=args.situations, players=players,
                   echo=lambda text: print(text, flush=True))   # a pipe would hold lines back until its buffer filled
    if players is not None:
        used = players.usage
        print(f"Replay players: {used['requests']} turns written in {used['seconds']:.0f}s, {used['refused']} refused", flush=True)
    print(f"Training finished: {result['steps']} steps in {result['seconds'] / 60:.1f} minutes", flush=True)
    del result
    if args.merged:
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
        export_merged(cfg, args.out / "adapter", args.merged, base=args.base)


if __name__ == "__main__":
    main()
