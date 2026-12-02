"""The imitation stage: teach the model to write what a scripted strategy writes.

    python -m selfplay.exchange_grpo.imitation train CONFIG.toml --seed 1 --out runs/grpo/NAME-s1 --merged /workspace/merged/NAME-s1-start
    python -m selfplay.exchange_grpo.imitation merge CONFIG.toml --adapter runs/grpo/OTHER-s1/imitation --merged /workspace/merged/NAME-s1-start

Learning from profit needs a start whose orders are worth comparing. An untrained
model's orders lose money on average, so that training's first and only lesson
was to stop trading (docs/exchange.md). This stage gives it a start that trades
like the teacher: plain supervised training on (situation, teacher's answer)
pairs, with the same adapters the profit stage trains.

Each example is tokenized exactly as the model will meet it when it plays: the
chat prompt with the answer slot opened, then the teacher's lines and the
end-of-turn token. Only the answer is learned from.

Runs in its own process so that the GPU is free again when it ends.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time
from typing import Any

from selfplay.exchange_lab import decisions

from .config import Config, load


def examples(cfg: Config, seed: int) -> list[dict[str, str]]:
    """(prompt, answer) pairs: turns met in scripted games, each with what the teacher would write there."""
    i = cfg.imitation
    games = i.games or -(-i.steps * i.batch * i.accumulate // i.per_game)
    # Game seeds are drawn far from the ones the profit stage's situations use, so no game serves both stages.
    seeds = decisions.training_seeds(seed, games, start=1_000_000)
    situations = decisions.collect(cfg.market, seeds, cfg.situations.lineup, per_game=i.per_game,
                                   rng=random.Random(decisions.derive_seed("imitation-situations", seed)),
                                   rotate_seats=cfg.situations.rotate_seats)
    rows = []
    for situation in situations:
        market, last = situation.rebuild()
        seen = market.observation(situation.seat)
        rows.append({"prompt": decisions.render(seen, last),
                     "answer": decisions.to_text(decisions.STRATEGIES[i.teacher](seen))})
    return rows


def encode(tokenizer: Any, prompt: str, answer: str, thinking: bool = False) -> dict[str, list[int]]:
    """Token ids for one example, and labels that count only the answer and the end-of-turn token."""
    opened = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=thinking)
    prompt_ids = tokenizer(opened, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    return {"input_ids": prompt_ids + answer_ids, "labels": [-100] * len(prompt_ids) + answer_ids}


def train(cfg: Config, seed: int, out: Path, *, model: Any = None, tokenizer: Any = None,
          extra: dict[str, Any] | None = None, echo=print) -> dict[str, Any]:
    """Train the adapter and save it to ``out/imitation``. ``model`` and ``tokenizer`` replace the
    configured model (a tiny one, for tests); ``extra`` overrides trainer settings."""
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model

    out, i, m = Path(out), cfg.imitation, cfg.model
    started = time.time()
    if model is None:
        config = transformers.AutoConfig.from_pretrained(m.name)
        model = getattr(transformers, config.architectures[0]).from_pretrained(m.name, dtype=torch.bfloat16)
        tokenizer = transformers.AutoTokenizer.from_pretrained(m.name)
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer has no end-of-turn token to teach")
    targets = "all-linear" if list(m.lora_targets) == ["all-linear"] else list(m.lora_targets)
    if i.checkpointing:
        # Before the adapters go on, so that they are set up for it. The profit stage's trainer does this by default.
        model.gradient_checkpointing_enable()
    model = get_peft_model(model, LoraConfig(r=m.lora_rank, lora_alpha=m.lora_alpha, target_modules=targets,
                                             exclude_modules=m.lora_exclude or None, task_type="CAUSAL_LM"))
    adapted = sorted({name.rsplit(".lora_A", 1)[0].rsplit(".", 1)[-1] for name, _ in model.named_parameters()
                      if ".lora_A" in name})
    echo(f"Adapters on {sum('.lora_A' in name for name, _ in model.named_parameters())} layers "
         f"({', '.join(adapted)}); {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable weights")

    rows = examples(cfg, seed)
    data = [encode(tokenizer, row["prompt"], row["answer"], m.thinking) for row in rows]
    lengths = sorted(len(item["input_ids"]) for item in data)
    echo(f"{len(data)} imitation examples of the '{i.teacher}' strategy; {i.steps} steps of {i.batch * i.accumulate}; "
         f"examples run to {lengths[-1]} tokens (median {lengths[len(lengths) // 2]})")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def collate(batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        width = max(len(item["input_ids"]) for item in batch)
        return {"input_ids": torch.tensor([item["input_ids"] + [pad] * (width - len(item["input_ids"])) for item in batch]),
                "attention_mask": torch.tensor([[1] * len(item["input_ids"]) + [0] * (width - len(item["input_ids"])) for item in batch]),
                "labels": torch.tensor([item["labels"] + [-100] * (width - len(item["labels"])) for item in batch])}

    history: list[dict[str, Any]] = []

    class Echo(transformers.TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                history.append({"step": state.global_step, "seconds": time.time() - started, "loss": float(logs["loss"])})
                echo(f"imitation step {state.global_step}: loss {float(logs['loss']):.4f} per answer token, "
                     f"{(time.time() - started) / 60:.1f} minutes in")

        def on_step_end(self, args, state, control, **kwargs):
            if i.max_minutes and time.time() - started > i.max_minutes * 60 and state.global_step < i.steps:
                echo(f"Stopping imitation after {state.global_step} of {i.steps} steps: its {i.max_minutes:g} minutes are used up")
                control.should_training_stop = True

    settings = dict(output_dir=str(out / "imitation-trainer"), max_steps=i.steps, seed=seed,
                    per_device_train_batch_size=i.batch, gradient_accumulation_steps=i.accumulate,
                    learning_rate=i.learning_rate, warmup_steps=i.warmup_steps,
                    lr_scheduler_type="constant_with_warmup", weight_decay=0.0, max_grad_norm=1.0,
                    logging_steps=max(1, i.steps // 25), save_strategy="no", report_to="none", disable_tqdm=True,
                    bf16=True, dataloader_num_workers=0, remove_unused_columns=False)
    settings.update(extra or {})
    trainer = transformers.Trainer(model=model, args=transformers.TrainingArguments(**settings), train_dataset=data,
                                   data_collator=collate, callbacks=[Echo()])
    trainer.train()
    model.save_pretrained(str(out / "imitation"))
    (out / "imitation.json").write_text(json.dumps(history, indent=2, sort_keys=True))
    return {"steps": trainer.state.global_step, "seconds": time.time() - started, "history": history, "model": model}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "merge"):
        command = commands.add_parser(name)
        command.add_argument("config", type=Path)
        command.add_argument("--set", action="append", default=[], metavar="section.key=value")
        command.add_argument("--merged", type=Path, required=name == "merge",
                             help="write the base model with the adapter folded in to this folder, for serving and as the next stage's start")
    commands.choices["train"].add_argument("--seed", type=int, default=1)
    commands.choices["train"].add_argument("--out", type=Path, required=True)
    commands.choices["merge"].add_argument("--adapter", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = load(args.config, args.set)
    from .trainer import export_merged
    if args.command == "train":
        args.out.mkdir(parents=True, exist_ok=True)
        result = train(cfg, args.seed, args.out, echo=lambda text: print(text, flush=True))   # a pipe would hold lines back
        print(f"Imitation finished: {result['steps']} steps in {result['seconds'] / 60:.1f} minutes", flush=True)
        del result
        if args.merged:
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
            export_merged(cfg, args.out / "imitation", args.merged)
    else:
        export_merged(cfg, args.adapter, args.merged)


if __name__ == "__main__":
    main()
