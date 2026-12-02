"""Settings for self-play on a small betting game."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import tomllib
from typing import Any

from selfplay.exchange_grpo.config import ModelConfig
from selfplay.orderbook_lab.config import _assign, _build

from .game import Rules

# The games by name. Training uses one; the others can be measured without ever being trained on.
GAMES: dict[str, Rules] = {
    "kuhn": Rules(suits=1, bets=(1,), raises=1),
    "leduc": Rules(),
    "leduc-4-ranks": Rules(ranks=4),
    "leduc-5-ranks": Rules(ranks=5),
    "leduc-small-bets": Rules(bets=(1, 2)),
    "leduc-big-bets": Rules(bets=(4, 8)),
    "leduc-3-raises": Rules(raises=3),
    "leduc-1-raise": Rules(raises=1),
}


@dataclass
class TrainConfig:
    game: str = "leduc"                # a game from GAMES, or "stakes": a new table at every step, with other cards
                                       # and other stakes (selfplay/poker/stakes.py; needs reasoning)
    cards: int = 5                     # stakes only: cards in the deck at the tables trained on
    steps: int = 200
    max_minutes: float = 0.0           # stop early after this long, loading included (0: no limit)
    answers: int = 8                   # answers sampled per decision point
    points_per_step: int = 16          # decision points behind each step
    learning_rate: float = 1e-5
    reasoning: bool = False            # False: one-word answers, the strategy read from answer probabilities (train.py).
                                       # True: the model reasons before its answer, and its strategy is read by sampling
                                       # (reason.py); model.thinking must then be true
    style: str = "think"               # reasoning only. "think": the model's own reasoning channel (model.thinking = true),
                                       # then the one-word answer. "brief": the ordinary mode (model.thinking = false) with a
                                       # prompt that asks for a few sentences of reasoning and a final "Action: X" line.
                                       # "steps": like "brief", but the prompt asks for step-by-step reasoning
    min_reason_words: int = 0          # reasoning only: an answer with fewer words of reasoning than this before its action
                                       # is scored like one naming no legal action. Without a floor the model learns to
                                       # skip the reasoning: only the action is rewarded (0: no floor)
    table_samples: int = 16            # reasoning only: answers sampled per decision point to read the strategy for scoring
    save_every: int = 0                # also save the adapter every this many steps (0: only at the end)
    rival: str = "latest"              # who the scores are computed against: the model's "latest" strategy (self-play),
                                       # the "average" of its strategies at every refresh so far, or a fixed opponent that
                                       # never changes: "random" play or the "solver" (controls: not self-play)
    refresh: int = 1                   # steps between re-reading the model's strategy and recomputing the scores
    pull: float = 0.3                  # chips of reward per unit of surprise for a rarely chosen action: a pull toward
                                       # mixed play. Without it self-play in these games cycles (see docs/poker.md)
    illegal_cost: float = 2.0          # chips below the worst legal action for an answer that names no legal action
    loss_type: str = "dapo"
    epsilon: float = 0.2
    temperature: float = 1.0
    engine_memory: float = 0.3
    engine_sleeps: bool = False
    init_from: str = ""                # reasoning only: an adapter folder to start from (an earlier run's adapter/ or
                                       # adapter-NNNN/ under runs/poker/). With steps = 0 the run only measures it


@dataclass
class BatteryConfig:
    """Questions unrelated to the game, asked at every measurement: what carries over."""
    per_family: int = 0                # generated questions per family (selfplay/battery/questions.py); 0: no battery
    standard: int = 0                  # problems from GSM8K's test set, as a link to a published benchmark; 0: none
    bbh: int = 0                       # rows of each of BIG-Bench Hard's 27 tasks (250 is all of it); 0: none. The duel only
    max_tokens: int = 1024             # room for a reply, reasoning included
    temperature: float = 0.0           # 0: the model's single most likely reply, the same every time for the same weights
    seed: int = 1                      # which generated questions
    every: int = 0                     # ask it only at measurements whose step is a multiple of this, and at the last
                                       # one (0: at every measurement). The battery is the slow part of a measurement
    version: int = 1                   # 1: one template per family. 2: several different templates per family, and two
                                       # more families far from any game (selfplay/battery/questions.py)


@dataclass
class MeasureConfig:
    table_samples: int = 48            # reasoning only: answers sampled per decision point when measuring the strategy
    every: int = 10                    # steps between measurements (each is exact and takes a few seconds)
    held_out: list[str] = field(default_factory=lambda: ["kuhn", "leduc-4-ranks", "leduc-small-bets", "leduc-3-raises"])
    tables: int = 4                    # stakes only: fixed tables of the trained deck size the strategy is measured at
    other_cards: list[int] = field(default_factory=list)   # stakes only: deck sizes never trained on, one fixed table each
    other_games: list[str] = field(default_factory=list)   # reasoning only: games from GAMES that are never trained on,
                                       # measured at every measurement with the same kind of answer (held_out is the
                                       # one-word trainer's list)
    retold: bool = False               # stakes only: also measure at the fixed tables told as another story, with none
                                       # of the words of a card game (stakes.describe_story)
    keep_all: bool = False             # reasoning only: keep every battery reply and one game reply per decision point at
                                       # every measurement, not only the first and last (to read, and to show)
    solver_iterations: int = 300       # for the near-unexploitable reference each game is compared with


@dataclass
class Config:
    model: ModelConfig = field(default_factory=lambda: ModelConfig(thinking=False, max_completion_tokens=6, context_tokens=1024))
    train: TrainConfig = field(default_factory=TrainConfig)
    measure: MeasureConfig = field(default_factory=MeasureConfig)
    battery: BatteryConfig = field(default_factory=BatteryConfig)

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self)))


SECTIONS = {"model": ModelConfig, "train": TrainConfig, "measure": MeasureConfig, "battery": BatteryConfig}


def validate(cfg: Config) -> Config:
    t, m = cfg.train, cfg.measure
    varying = t.game == "stakes"
    for name in (*(() if varying else (t.game,)), *m.held_out):
        if name not in GAMES:
            raise ValueError(f"Unknown game {name!r}; choose from {sorted(GAMES)} or \"stakes\"")
    if varying:
        if not t.reasoning or m.held_out or t.rival == "average":
            raise ValueError('train.game = "stakes" needs train.reasoning, an empty measure.held_out (use measure.other_cards) '
                             'and a rival of "latest", "random" or "solver"')
        if not 3 <= t.cards <= 9 or t.points_per_step != 4 * t.cards:
            raise ValueError(f"A stakes table with {t.cards} cards has {4 * t.cards} decision points and a step covers one "
                             f"table: set train.points_per_step = {4 * t.cards} (and train.cards between 3 and 9)")
        if m.tables < 1 or any(not 3 <= n <= 9 or n == t.cards for n in m.other_cards):
            raise ValueError("measure.tables must be positive; measure.other_cards lists deck sizes from 3 to 9 other than train.cards")
    if t.game in m.held_out:
        raise ValueError("measure.held_out lists games that are never trained on; it cannot include train.game")
    if t.steps < 0 or t.answers < 2 or t.points_per_step < 1 or t.learning_rate <= 0 or t.refresh < 1 or t.max_minutes < 0:
        raise ValueError("train needs non-negative steps, at least 2 answers, and positive points, learning rate and refresh")
    if t.rival not in ("latest", "average", "random", "solver") or t.pull < 0 or t.illegal_cost < 0:
        raise ValueError('train.rival must be "latest", "average", "random" or "solver"; pull and illegal_cost cannot be negative')
    if t.style not in ("think", "brief", "steps"):
        raise ValueError('train.style must be "think", "brief" or "steps"')
    if cfg.model.thinking != (t.reasoning and t.style == "think"):
        raise ValueError("model.thinking must be true exactly when train.reasoning is on with train.style = \"think\": "
                         "the brief and steps styles and the one-word trainer all use the model's ordinary mode")
    b = cfg.battery
    if t.min_reason_words < 0 or (t.min_reason_words and not (t.reasoning and t.style in ("brief", "steps"))):
        raise ValueError("train.min_reason_words needs train.reasoning with the brief or steps style, where the reasoning is in the reply")
    if b.version not in (1, 2) or b.every < 0:
        raise ValueError("battery.version must be 1 or 2, and battery.every cannot be negative")
    if t.table_samples < 1 or m.table_samples < 1 or t.save_every < 0 or b.per_family < 0 or b.standard < 0 or b.max_tokens < 16 \
            or b.temperature < 0:
        raise ValueError("table_samples must be positive; save_every, battery sizes and temperature non-negative")
    if m.every < 1 or m.solver_iterations < 1 or not 0 < t.engine_memory < 1:
        raise ValueError("measure.every and measure.solver_iterations must be positive; train.engine_memory between 0 and 1")
    if (t.init_from or m.other_games or m.retold) and not t.reasoning:
        raise ValueError("train.init_from, measure.other_games and measure.retold need train.reasoning")
    if any(name not in GAMES or name == t.game for name in m.other_games) or len(set(m.other_games)) != len(m.other_games):
        raise ValueError(f"measure.other_games lists different games from {sorted(GAMES)}, never train.game")
    if m.retold and not varying:
        raise ValueError('measure.retold needs train.game = "stakes"')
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
    if "model" not in data or "max_completion_tokens" not in data.get("model", {}):
        built["model"].max_completion_tokens = defaults.model.max_completion_tokens
    if "context_tokens" not in data.get("model", {}):
        built["model"].context_tokens = defaults.model.context_tokens
    if "thinking" not in data.get("model", {}):
        built["model"].thinking = False
    return validate(Config(**built))
