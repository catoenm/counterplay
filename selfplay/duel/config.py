"""Settings for the duel: a challenger and a solver, one model, on tiny programs."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import tomllib
from typing import Any

from selfplay.exchange_grpo.config import ModelConfig
from selfplay.orderbook_lab.config import _assign, _build
from selfplay.poker.config import BatteryConfig


@dataclass
class TrainConfig:
    challenger: str = "latest"         # who writes the programs the solver practises on. "latest": the model itself, as it
                                       # is now, rewarded for programs its solver gets right about half the time
                                       # (self-play). "frozen": nobody after the start; practice is drawn only from the
                                       # pool the untrained model wrote before training (the control)
    steps: int = 200
    max_minutes: float = 0.0           # stop early after this long, loading included (0: no limit)
    answers: int = 8                   # answers sampled per prompt
    challenger_prompts: int = 6        # prompts per step asking for a program ("latest" only)
    solver_prompts: int = 14           # prompts per step asking what a program from the pool prints
    solver_samples: int = 8            # extra solver answers to each new program, to score the challenger; not trained on
    start_pool: int = 200              # programs the untrained model writes, and is scored on, before the first step
    pool: int = 300                    # practice is drawn from this many of the most recent programs worth practising: the
                                       # start pool, then new ones the solver got right some of the time ("latest" only)
    floor: float = 0.05                # how often practice draws a program the solver always or never gets right, against
                                       # 1 for one it gets right half the time. A draw is also what refreshes a program's
                                       # figure, so a pool far larger than a run can ask needs more than the default
    pool_from: str = ""                # a JSON file of programs that join the pool before the first step, each checked
                                       # again and put to the solver as the start pool is: a list of {"source": "..."}
                                       # (scripts/duel_programs.py writes one). "frozen" only: a control whose pool other
                                       # runs' challengers wrote
    learning_rate: float = 3e-5
    refused_cost: float = 0.0          # how far below zero a challenger answer scores when it is no valid program. At 1.0 the
                                       # first run learned that a trivial program is the safe answer and stopped writing
                                       # hard ones; at 0 a trivial program and no program are worth the same, nothing
    save_every: int = 0                # also save the adapter every this many steps (0: only at the end)
    loss_type: str = "dapo"
    epsilon: float = 0.2
    temperature: float = 1.0
    engine_memory: float = 0.35
    engine_sleeps: bool = False
    init_from: str = ""                # start from the adapter an earlier run saved (a folder under runs/duel). With
                                       # steps = 0 the run is one measurement of that adapter


@dataclass
class MeasureConfig:
    every: int = 20                    # steps between measurements
    per_level: int = 40                # ladder programs per level (selfplay/duel/ladder.py)
    levels: int = 10                   # how far up the ladder to ask: 10 is the ladder of the first runs, 15 adds the upper
                                       # ladder, whose answers need about 3,000 tokens of room
    proposals: int = 64                # programs asked of the challenger at each measurement, from fixed examples
    keep_all: bool = False             # keep every ladder reply at every measurement, not only the first and last
    battery_thinking: bool = False     # ask the battery with the model's own reasoning channel on, and without the "step by
                                       # step, briefly" lead. Training never uses that channel; this is for measuring how
                                       # much of a gain on the battery the channel alone would give
    battery_lead: str = ""             # words put before every battery question in place of "Work it out step by step,
                                       # briefly. " (empty: that lead). For measuring how much of a gain on the battery a
                                       # differently worded question alone would give
    programs_from: str = ""            # a JSON file of programs to ask in place of the ladder: a list of {"level": n,
                                       # "source": "..."}, each checked again when read. For asking a saved model about
                                       # programs another run's challenger wrote (scripts/duel_programs.py writes one)


@dataclass
class Config:
    model: ModelConfig = field(default_factory=lambda: ModelConfig(thinking=False, max_completion_tokens=512, context_tokens=2048))
    train: TrainConfig = field(default_factory=TrainConfig)
    measure: MeasureConfig = field(default_factory=MeasureConfig)
    battery: BatteryConfig = field(default_factory=BatteryConfig)

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self)))


SECTIONS = {"model": ModelConfig, "train": TrainConfig, "measure": MeasureConfig, "battery": BatteryConfig}


def validate(cfg: Config) -> Config:
    t, m, b = cfg.train, cfg.measure, cfg.battery
    if t.challenger not in ("latest", "frozen"):
        raise ValueError('train.challenger must be "latest" (self-play) or "frozen" (the control)')
    if t.steps < 0 or t.answers < 2 or t.solver_prompts < 1 or t.learning_rate <= 0 or t.max_minutes < 0 or t.save_every < 0:
        raise ValueError("train needs non-negative steps, at least 2 answers, at least 1 solver prompt and a positive learning rate")
    if t.challenger == "latest" and t.challenger_prompts < 1:
        raise ValueError('train.challenger = "latest" needs at least 1 challenger prompt a step')
    if t.pool_from and t.challenger != "frozen":
        raise ValueError('train.pool_from needs train.challenger = "frozen": self-play practises only its newest programs')
    if t.floor <= 0:
        raise ValueError("train.floor must be positive: at 0 a program never solved would never be asked again")
    if t.solver_samples < 2 or t.start_pool < 0 or t.pool < t.solver_prompts or t.refused_cost < 0:
        raise ValueError("train.solver_samples must be at least 2, start_pool non-negative, pool at least solver_prompts, "
                         "refused_cost non-negative")
    if m.every < 1 or m.per_level < 1 or m.proposals < 0 or not 0 < t.engine_memory < 1 or not 1 <= m.levels <= 15:
        raise ValueError("measure.every and measure.per_level must be positive, measure.proposals non-negative, "
                         "measure.levels from 1 to 15, train.engine_memory between 0 and 1")
    if cfg.model.thinking:
        raise ValueError("model.thinking must be false: both roles answer in the model's ordinary mode")
    if b.version not in (1, 2) or b.every < 0 or b.per_family < 0 or b.standard < 0 or b.bbh < 0 or b.max_tokens < 16 or b.temperature < 0:
        raise ValueError("battery: version 1 or 2, and non-negative sizes, every and temperature")
    return cfg


def prompts_per_step(cfg: Config) -> int:
    return cfg.train.solver_prompts + (cfg.train.challenger_prompts if cfg.train.challenger == "latest" else 0)


def load(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Read a TOML file, then apply ``section.key=value`` overrides (values parsed as JSON)."""
    data = tomllib.loads(Path(path).read_text()) if path else {}
    for override in overrides or []:
        dotted, sep, raw = override.partition("=")
        if not sep:
            raise ValueError(f"Override must look like section.key=value, got {override!r}")
        _assign(data, dotted.strip(), raw.strip())
    unknown = set(data) - set(SECTIONS)
    if unknown:
        raise ValueError(f"Unknown section(s): {sorted(unknown)}")
    defaults = Config()
    built = {name: _build(cls, data.get(name, {}), name) for name, cls in SECTIONS.items()}
    for key in ("max_completion_tokens", "context_tokens", "thinking"):
        if key not in data.get("model", {}):
            setattr(built["model"], key, getattr(defaults.model, key))
    return validate(Config(**built))
