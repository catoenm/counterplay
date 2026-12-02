"""Experiment configuration for the exchange lab: dataclasses loaded from a TOML file.

An experiment is fully described by (config file, overrides, seed). ``[market]``
changes any setting of the game (``selfplay.exchange.market.MarketConfig``); the
lab plays 32-round games unless told otherwise.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
import json
from pathlib import Path
import tomllib
from typing import Any

from selfplay.exchange.market import MarketConfig
from selfplay.exchange.traders import STRATEGIES
from selfplay.orderbook_lab.config import ModelConfig as _BaseModelConfig
from selfplay.orderbook_lab.config import _assign, _build

LAB_ROUNDS = 32


@dataclass
class ModelConfig(_BaseModelConfig):
    max_new_tokens: int = 160      # an answer longer than this is cut off


@dataclass
class TrainConfig:
    mode: str = "sft"             # "sft": imitate a scripted teacher. (Learning from profit is not built for this game yet.)
    updates: int = 64
    games_per_update: int = 8     # fresh games played before each update; their turns are the examples
    lineup: list[str] = field(default_factory=lambda: ["both", "taker", "maker", "sniper"])   # who plays those games
    rotate_seats: bool = True     # rotate the lineup by one seat per game
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    steps_per_update: int = 1     # optimizer steps per update; the update's examples are split evenly between them
    init_from: str = ""           # checkpoint folder to start from
    checkpoint_every: int = 16    # updates between resumable checkpoints; 0 saves only at the end
    teacher: str = "both"         # the scripted strategy whose orders the model learns to write
    examples_per_update: int = 256


@dataclass
class EvalConfig:
    every: int = 16               # updates between development evaluations; 0 evaluates only at start and end
    dev_families: int = 4         # game seeds, inspected during training
    final_families: int = 16      # game seeds, used once for the starting model and once for the final one
    opponents: list[str] = field(default_factory=lambda: ["both", "taker", "maker"])   # three copies fill the other seats
    candidate_seats: list[int] = field(default_factory=lambda: [0, 2])
    greedy: bool = True           # write the most likely answer; False samples
    bootstrap: int = 10000


@dataclass
class Config:
    market: MarketConfig = field(default_factory=lambda: MarketConfig(rounds=LAB_ROUNDS))
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self)))    # plain JSON types, so a saved copy compares equal


def _market(data: dict[str, Any]) -> MarketConfig:
    defaults = MarketConfig(rounds=LAB_ROUNDS)
    known = {f.name for f in fields(MarketConfig)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown setting(s) in [market]: {sorted(unknown)}")
    changes = {}
    for name, value in data.items():
        current = getattr(defaults, name)
        if isinstance(current, tuple):
            if not isinstance(value, list) or any(type(v) is not int for v in value):
                raise ValueError(f"market.{name} must be a list of whole numbers")
            value = tuple(value)
        elif isinstance(current, float) and type(value) is int:
            value = float(value)
        elif type(value) is not type(current):
            raise ValueError(f"market.{name} must be {type(current).__name__}, got {value!r}")
        changes[name] = value
    return replace(defaults, **changes)


def validate(cfg: Config) -> Config:
    t, e, m = cfg.train, cfg.eval, cfg.model
    if m.trainable not in ("lora", "all"):
        raise ValueError("model.trainable must be 'lora' or 'all'")
    if t.mode != "sft":
        raise ValueError("train.mode must be 'sft': learning from profit is not built for this game yet")
    seats = cfg.market.agents
    if len(t.lineup) != seats or any(c != "learner" and c not in STRATEGIES for c in t.lineup):
        raise ValueError(f"train.lineup needs {seats} of 'learner' or {sorted(STRATEGIES)}")
    if t.teacher not in STRATEGIES:
        raise ValueError(f"train.teacher must be one of {sorted(STRATEGIES)}")
    if not e.opponents or any(o not in STRATEGIES for o in e.opponents):
        raise ValueError(f"eval.opponents must be chosen from {sorted(STRATEGIES)}")
    if not e.candidate_seats or any(s not in range(seats) for s in e.candidate_seats):
        raise ValueError(f"eval.candidate_seats must be seats 0..{seats - 1}")
    for name, value, low in (("train.updates", t.updates, 0), ("train.games_per_update", t.games_per_update, 1),
                             ("train.examples_per_update", t.examples_per_update, 1),
                             ("train.steps_per_update", t.steps_per_update, 1),
                             ("eval.dev_families", e.dev_families, 1), ("eval.final_families", e.final_families, 1),
                             ("model.lora_rank", m.lora_rank, 1), ("model.lora_layers", m.lora_layers, 0),
                             ("model.max_new_tokens", m.max_new_tokens, 1)):
        if value < low:
            raise ValueError(f"{name} must be at least {low}")
    if t.learning_rate <= 0:
        raise ValueError("train.learning_rate must be positive")
    return cfg


def _from(data: dict[str, Any]) -> Config:
    data = dict(data)
    market = _market(data.pop("market", {}))
    unknown = set(data) - {"model", "train", "eval"}
    if unknown:
        raise ValueError(f"Unknown section(s): {sorted(unknown)}")
    return validate(Config(market=market,
                           model=_build(ModelConfig, data.get("model", {}), "model"),
                           train=_build(TrainConfig, data.get("train", {}), "train"),
                           eval=_build(EvalConfig, data.get("eval", {}), "eval")))


def load(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Read a TOML file, then apply ``section.key=value`` overrides (values parsed as JSON)."""
    data = tomllib.loads(Path(path).read_text()) if path else {}
    for override in overrides or []:
        dotted, sep, raw = override.partition("=")
        if not sep:
            raise ValueError(f"Override must look like section.key=value, got {override!r}")
        _assign(data, dotted.strip(), raw.strip())
    return _from(data)


def from_dict(data: dict[str, Any]) -> Config:
    return _from(data)
