"""Experiment configuration: plain dataclasses loaded from a TOML file.

Every knob that distinguishes one experiment from another lives here, so an
experiment is fully described by (config file, overrides, seed).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
import json
from pathlib import Path
import tomllib
from typing import Any, get_type_hints

CONTROLLERS = ("learner", "past", "hold", "random", "signal")
BOTS = ("hold", "random", "signal")


@dataclass
class EnvConfig:
    max_rounds: int = 32          # decisions per seat per game (environment supports 1..256)
    background_count: int = 12    # scripted traders; multiple of six
    regime: str = "train"         # "ood" adds fees, noisier signals and a wider value range


@dataclass
class PromptConfig:
    detail: str = "compact"       # "compact": book, own orders, recent trades. "full": adds per-trader tables
    menu: str = "canonical"       # "canonical": fixed action order. "shuffled": reshuffled every decision


@dataclass
class ModelConfig:
    name: str = "Qwen/Qwen3-1.7B"  # Hugging Face id, local folder, or "toy" (tiny random model, no download)
    revision: str = ""
    device: str = "auto"           # auto -> cuda, then mps, then cpu
    dtype: str = "auto"            # auto -> bfloat16 on cuda, float32 elsewhere
    trainable: str = "lora"        # "lora" or "all"
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_layers: int = 8           # adapt the last N transformer blocks; 0 adapts every block
    lora_targets: list[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    max_prompt_tokens: int = 4096  # longer prompts are an error, never truncated
    infer_batch_tokens: int = 65536  # padded tokens per forward pass while playing
    train_batch_tokens: int = 16384  # padded tokens per forward/backward pass while learning


@dataclass
class TrainConfig:
    mode: str = "rl"              # "rl" (policy gradient from profit) or "sft" (imitate a scripted teacher)
    updates: int = 64             # optimizer steps
    games_per_update: int = 4     # fresh games collected before each step
    lineup: list[str] = field(default_factory=lambda: ["learner"] * 4)  # who sits in the four seats
    rotate_seats: bool = True     # rotate the lineup by one seat per game
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    steps_per_update: int = 1     # optimizer steps per update; the update's examples are split evenly between them
    init_from: str = ""           # checkpoint folder to start from (e.g. an SFT run's final checkpoint)
    checkpoint_every: int = 16    # updates between resumable checkpoints; 0 saves only at the end
    # --- rl ---
    credit: str = "reward_to_go"  # "reward_to_go": profit from this round onward. "terminal": whole-game profit
    discount: float = 1.0         # per-round discount for reward_to_go
    reward: str = "linear"        # "linear": profit / reward_scale. "bounded": p / (128 + |p|)
    reward_scale: float = 16.0
    baseline: str = "time"        # "time": same-round mean over the other games in the batch. "none"
    normalize_advantage: bool = True
    entropy_coef: float = 0.01
    snapshot_every: int = 0       # updates between frozen snapshots for "past" seats; 0 disables
    # --- sft ---
    teacher: str = "signal"
    examples_per_update: int = 256


@dataclass
class EvalConfig:
    every: int = 16               # updates between development evaluations; 0 evaluates only at start and end
    dev_families: int = 8         # scenario seeds, inspected during training
    final_families: int = 32      # scenario seeds, used once for base and once for the final checkpoint
    opponents: list[str] = field(default_factory=lambda: ["signal", "random"])
    candidate_seats: list[int] = field(default_factory=lambda: [0, 1, 2, 3])
    greedy: bool = False          # False samples with seeds shared by every checkpoint
    bootstrap: int = 10000


@dataclass
class Config:
    env: EnvConfig = field(default_factory=EnvConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce(value: Any, hint: Any, where: str) -> Any:
    if hint is float and type(value) is int:
        return float(value)
    expected = {int: int, float: float, str: str, bool: bool}.get(hint, list)
    if type(value) is not expected:
        raise ValueError(f"{where} must be {expected.__name__}, got {value!r}")
    return value


def _build(cls, data: dict[str, Any], where: str):
    if not isinstance(data, dict):
        raise ValueError(f"[{where}] must be a table")
    hints = get_type_hints(cls)
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown setting(s) in [{where}]: {sorted(unknown)}")
    result = cls()
    for item in fields(cls):
        if item.name not in data:
            continue
        hint, path = hints[item.name], f"{where}.{item.name}"
        setattr(result, item.name, _build(hint, data[item.name], path) if is_dataclass(hint)
                else _coerce(data[item.name], hint, path))
    return result


def validate(cfg: Config) -> Config:
    def choice(value, allowed, name):
        if value not in allowed:
            raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
    t, e, m = cfg.train, cfg.eval, cfg.model
    choice(cfg.prompt.detail, ("compact", "full"), "prompt.detail")
    choice(cfg.prompt.menu, ("canonical", "shuffled"), "prompt.menu")
    choice(m.trainable, ("lora", "all"), "model.trainable")
    choice(t.mode, ("rl", "sft"), "train.mode")
    choice(t.credit, ("reward_to_go", "terminal"), "train.credit")
    choice(t.reward, ("linear", "bounded"), "train.reward")
    choice(t.baseline, ("time", "none"), "train.baseline")
    choice(t.teacher, BOTS, "train.teacher")
    if len(t.lineup) != 4 or any(c not in CONTROLLERS for c in t.lineup):
        raise ValueError(f"train.lineup needs four of {CONTROLLERS}")
    if t.mode == "rl" and "learner" not in t.lineup:
        raise ValueError("train.lineup needs at least one learner seat for rl")
    if "past" in t.lineup and t.snapshot_every < 1:
        raise ValueError("'past' seats need train.snapshot_every >= 1")
    if any(o not in BOTS for o in e.opponents) or not e.opponents:
        raise ValueError(f"eval.opponents must be chosen from {BOTS}")
    if not e.candidate_seats or any(s not in range(4) for s in e.candidate_seats):
        raise ValueError("eval.candidate_seats must be seats 0..3")
    for name, value, low in (("train.updates", t.updates, 0), ("train.games_per_update", t.games_per_update, 1),
                             ("eval.dev_families", e.dev_families, 1), ("eval.final_families", e.final_families, 1),
                             ("model.lora_rank", m.lora_rank, 1), ("model.lora_layers", m.lora_layers, 0),
                             ("train.steps_per_update", t.steps_per_update, 1)):
        if value < low:
            raise ValueError(f"{name} must be at least {low}")
    if not 0.0 < t.discount <= 1.0 or t.reward_scale <= 0 or t.learning_rate <= 0:
        raise ValueError("train.discount must be in (0, 1]; reward_scale and learning_rate must be positive")
    return cfg


def _assign(data: dict[str, Any], dotted: str, raw: str) -> None:
    section, _, key = dotted.partition(".")
    if not key:
        raise ValueError(f"Override must look like section.key=value, got {dotted!r}")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    data.setdefault(section, {})[key] = value


def load(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Read a TOML file, then apply ``section.key=value`` overrides (values parsed as JSON)."""
    data = tomllib.loads(Path(path).read_text()) if path else {}
    for override in overrides or []:
        dotted, sep, raw = override.partition("=")
        if not sep:
            raise ValueError(f"Override must look like section.key=value, got {override!r}")
        _assign(data, dotted.strip(), raw.strip())
    return validate(_build(Config, data, "config"))


def from_dict(data: dict[str, Any]) -> Config:
    return validate(_build(Config, data, "config"))
