"""Settings for self-play on games put together from the kit."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import tomllib
from typing import Any

from selfplay.exchange_grpo.config import ModelConfig
from selfplay.orderbook_lab.config import _assign, _build

from . import family, named


@dataclass
class TrainConfig:
    practice: str = ""                 # paired practice experiment: "random" or "targeted"
    steps: int = 300
    max_minutes: float = 0.0           # stop early after this long, loading included (0: no limit)
    answers: int = 8                   # answers sampled per decision point
    points_per_step: int = 24          # decision points behind each step. A step is one game, all of it; a game with
                                       # fewer decision points has some of them asked twice. No game drawn has more
    shapes: list[str] = field(default_factory=lambda: list(family.SHAPES))   # the shapes of game drawn: "bet", "claims"
    learning_rate: float = 3e-5
    style: str = "brief"               # "brief": a few sentences of reasoning in the reply, then "Action: X".
                                       # "steps": the same with step-by-step reasoning asked for
    min_reason_words: int = 25         # an answer with fewer words of reasoning before its action is scored like one
                                       # naming no legal action (0: no floor)
    rival: str = "latest"              # who the scores are computed against: the model's own play at this game
                                       # ("latest": self-play), or a fixed opponent that never changes: "random" play
                                       # or the "solver" (controls: not self-play)
    pull: float = 0.5                  # units of reward per unit of surprise for a rarely chosen action: a pull toward
                                       # mixed play, as in selfplay/poker
    illegal_cost: float = 2.0          # units below the worst legal action for an answer that names no legal action
    save_every: int = 0                # also save the adapter every this many steps (0: only at the end)
    loss_type: str = "dapo"
    epsilon: float = 0.2
    temperature: float = 1.0
    engine_memory: float = 0.35
    engine_sleeps: bool = False
    init_from: str = ""                # an adapter folder to start from (an earlier run's adapter/ or adapter-NNNN/
                                       # under runs/gamekit/). With steps = 0 the run only measures it


@dataclass
class MeasureConfig:
    panel: str = "standard"            # "skill-screen" measures the two separate checkpoint calibration panels
    every: int = 30                    # steps between measurements at the fixed games
    games: int = 12                    # fixed games drawn from the family, never trained on (family.evaluation)
    table_samples: int = 24            # answers sampled per decision point to read the strategy at a fixed game
    named: list[str] = field(default_factory=lambda: ["kuhn", "liars-dice", "leduc-1-raise"])
                                       # games from named.GAMES, never trained at and outside the family
    named_every: int = 100             # steps between measurements at the named games (also at the first and last)
    named_samples: int = 16            # answers sampled per decision point at a named game
    named_answers: int = 768           # and at least this many answers a named game in all: a game with few decision
                                       # points (Kuhn has 12) is otherwise read from too few to compare two readings
    keep_all: bool = False             # keep one whole reply per decision point at every measurement (to read)
    solver_iterations: int = 300       # for the near-unexploitable reference each game is compared with


@dataclass
class Config:
    model: ModelConfig = field(default_factory=lambda: ModelConfig(thinking=False, max_completion_tokens=400, context_tokens=2048))
    train: TrainConfig = field(default_factory=TrainConfig)
    measure: MeasureConfig = field(default_factory=MeasureConfig)

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self)))


SECTIONS = {"model": ModelConfig, "train": TrainConfig, "measure": MeasureConfig}


def validate(cfg: Config) -> Config:
    t, m = cfg.train, cfg.measure
    if t.steps < 0 or t.answers < 2 or t.learning_rate <= 0 or t.max_minutes < 0 or t.save_every < 0:
        raise ValueError("train needs non-negative steps, minutes and save_every, at least 2 answers and a positive learning rate")
    if not 12 <= t.points_per_step <= 64:
        raise ValueError("train.points_per_step is the most decision points a game may have: between 12 and 64")
    if not t.shapes or any(shape not in family.SHAPES for shape in t.shapes):
        raise ValueError(f"train.shapes lists shapes from {list(family.SHAPES)}")
    if t.rival not in ("latest", "random", "solver") or t.pull < 0 or t.illegal_cost < 0 or t.min_reason_words < 0:
        raise ValueError('train.rival must be "latest", "random" or "solver"; pull, illegal_cost and min_reason_words cannot be negative')
    if t.style not in ("brief", "steps") or cfg.model.thinking:
        raise ValueError('train.style must be "brief" or "steps", with model.thinking = false: the reasoning is in the reply')
    if any(name not in named.GAMES for name in m.named) or len(set(m.named)) != len(m.named):
        raise ValueError(f"measure.named lists different games from {sorted(named.GAMES)}")
    if m.panel not in ("standard", "skill-screen", "practice-endpoints"):
        raise ValueError("Unknown game-kit measurement panel")
    if m.panel != "standard" and (m.games != 12 or t.points_per_step != 24):
        raise ValueError("The practice comparison uses fixed twelve-game panels and 24 prompts per step")
    if m.panel == "skill-screen" and m.named:
        raise ValueError("Named endpoint games must stay out of checkpoint calibration")
    if t.practice not in ("", "random", "targeted") or bool(t.practice) != (m.panel == "practice-endpoints"):
        raise ValueError("Choose a practice arm together with the practice-endpoints panel")
    if m.every < 1 or m.named_every < 1 or m.games < 1 or m.table_samples < 1 or m.named_samples < 1 or m.named_answers < 0 or m.solver_iterations < 1:
        raise ValueError("measure settings must be positive")
    if not 0 < t.engine_memory < 1:
        raise ValueError("train.engine_memory must be between 0 and 1")
    return cfg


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
