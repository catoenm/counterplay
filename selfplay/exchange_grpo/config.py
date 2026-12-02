"""Experiment configuration for single-decision GRPO on the exchange game."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import tomllib
from typing import Any

from selfplay.exchange.market import MarketConfig
from selfplay.exchange.traders import STRATEGIES
from selfplay.exchange_lab import config as lab
from selfplay.orderbook_lab.config import _assign, _build


@dataclass
class ModelConfig:
    name: str = "Qwen/Qwen3.5-2B"
    thinking: bool = True              # let the model reason before its orders, in training and by default in scoring
    max_completion_tokens: int = 768   # reasoning and orders together; an answer still reasoning at this point has no orders
    context_tokens: int = 3072         # prompt plus answer; sizes the inference engine's memory
    lora_rank: int = 16
    lora_alpha: float = 32.0
    # Which layers get an adapter. "all-linear" takes every linear layer, whatever the architecture calls them:
    # Qwen3.5 mixes ordinary attention (6 of its 24 blocks) with linear attention, so a list of the usual
    # attention names would miss most of the model. A list of names is also accepted.
    lora_targets: list[str] = field(default_factory=lambda: ["all-linear"])
    lora_exclude: str = r".*(visual|mtp)\..*"    # leave out the image tower and the draft head, unused for text
    end_of_turn: str = ""              # for a model whose own end-of-text token does not end a chat turn (a "-Base" model:
                                       # pre-trained only, its tokenizer ends on "<|endoftext|>"): the token that does, such as
                                       # "<|im_end|>". Empty: the tokenizer's own. Used by selfplay/poker/reason.py


@dataclass
class SituationConfig:
    games: int = 64                    # scripted games the situations are drawn from
    per_game: int = 8                  # turns drawn from each game
    lineup: list[str] = field(default_factory=lambda: ["both", "taker", "maker", "sniper"])
    rotate_seats: bool = True


@dataclass
class RewardConfig:
    kind: str = "trading"              # "trading": gain from trading after the decision. "profit": with the position marked too
    horizon: int = 2                   # rounds replayed after the decision; -1 replays to the end of the game
    futures: int = 4                   # alternative futures each answer is averaged over
    continuation: str = "both"         # the scripted strategy that plays the seat after the answer
    redraw_round: bool = False         # alternative futures also redraw the scripted turns left in the current round
    unreadable_cost: float = 0.0       # dollars taken off an answer for each line that is not an order (a malformed answer
                                       # otherwise scores exactly like doing nothing, and training drifts into writing them)


@dataclass
class ImitationConfig:
    """An optional first stage: teach the model to write what a scripted strategy writes, before learning from profit."""
    steps: int = 0                     # optimizer steps; 0 leaves the stage out
    max_minutes: float = 0.0           # stop the stage early after this long, loading included (0: no limit)
    batch: int = 8                     # examples per forward pass
    accumulate: int = 2                # forward passes per optimizer step: a step learns from batch x accumulate examples
    checkpointing: bool = True         # recompute activations on the way back instead of keeping them all in memory;
                                       # without it 16 examples of 1,200 tokens did not fit in 44 GB
    learning_rate: float = 1e-4
    warmup_steps: int = 20
    teacher: str = "both"              # the scripted strategy whose answers are imitated
    games: int = 0                     # scripted games the examples are drawn from; 0 takes as many as the steps need
    per_game: int = 16                 # turns drawn from each game


@dataclass
class TrainConfig:
    steps: int = 10                    # optimizer steps
    max_minutes: float = 0.0           # stop the training stage early after this long, loading included (0: no limit)
    generations: int = 8               # answers sampled per situation
    situations_per_step: int = 4
    learning_rate: float = 1e-5
    loss_type: str = "dapo"
    epsilon: float = 0.2               # how far one step may move the probability of a sampled token
    beta: float = 0.0                  # weight of the penalty for drifting from the starting model (costs a second copy)
    entropy_coef: float = 0.0
    scale_rewards: str = "batch"       # "batch", "group" or "none": what the advantages are divided by
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    mask_truncated: bool = True        # leave answers that ran out of room out of the loss
    engine_memory: float = 0.3         # share of the GPU given to the inference engine while training
    engine_sleeps: bool = True         # move the inference engine off the GPU during each optimizer step
    init_from: str = ""                # an adapter folder under runs/grpo/ to start from (an earlier run's imitation/ or adapter/)


@dataclass
class SelfPlayConfig:
    """Training in generations where the model is its own opponent. Each generation: the current model plays
    every seat of some games; training starts from it, on situations from those games, with the frozen current
    model writing every seat's turns in the replays; the result is the next generation. ``train.steps`` is the
    number of steps per generation. Needs a start that trades (``train.init_from``)."""
    generations: int = 0               # 0: no self-play (the run trains once, against scripted traders)
    games: int = 20                    # self-play games per generation that the situations are drawn from
    per_game: int = 8                  # turns drawn from each
    play_temperature: float = 1.0      # how the model samples in those games; scoring is always its single best answer
    max_minutes: float = 0.0           # do not start a generation that would run past this many minutes (0: no limit)
    players_memory: float = 0.2        # share of the GPU for the frozen model that plays the replays during training
    rival_memory: float = 0.4          # share for the previous generation while it is played against (scoring then
                                       # runs two models at once: server.memory + rival_memory must stay under 1)
    first_versus_last: bool = True     # finish by playing the last generation against the first
    promote: bool = False              # keep a best model: a new generation replaces it only if it earns more than the
                                       # best did in the best's own seat (by more than promote_margin dollars a game);
                                       # otherwise it is dropped and the next generation trains from the best again
    promote_margin: float = 0.0
    null_check: bool = False           # also play generation 0 against itself, served twice: what the comparison
                                       # between generations reads when nothing has changed
    versus_families: int = 0           # game seeds for generation-against-generation games (0: eval.dev_families). These
                                       # games take about as long for 16 seeds as for 8, and the comparison needs the numbers


@dataclass
class ServerConfig:
    port: int = 18000                  # the first of three neighbouring ports (rival +1, replay players +2); kept away
                                       # from 8000-8001, where a rented pod runs a proxy of its own
    memory: float = 0.85               # share of the GPU given to the server while scoring
    start_seconds: int = 900           # how long to wait for the server to come up
    concurrency: int = 64


@dataclass
class EvalConfig:
    dev_families: int = 4
    final_families: int = 16
    opponents: list[str] = field(default_factory=lambda: ["both", "taker", "maker"])
    candidate_seats: list[int] = field(default_factory=lambda: [0, 2])
    before: list[str] = field(default_factory=lambda: ["plain", "thinking"])   # how to score the untrained model
    after: list[str] = field(default_factory=lambda: ["thinking"])              # how to score the model after each trained stage
    plain_tokens: int = 192            # room for an answer without reasoning
    final_panel: bool = False          # also score the trained stages on the larger final panel


@dataclass
class Config:
    market: MarketConfig = field(default_factory=lambda: MarketConfig(rounds=lab.LAB_ROUNDS))
    model: ModelConfig = field(default_factory=ModelConfig)
    situations: SituationConfig = field(default_factory=SituationConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    imitation: ImitationConfig = field(default_factory=ImitationConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    selfplay: SelfPlayConfig = field(default_factory=SelfPlayConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    shifted_market: MarketConfig | None = None    # [shifted_market]: market settings changed from [market], never trained on

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self)))

    def lab(self, shifted: bool = False) -> lab.Config:
        """The exchange lab's view of this experiment, for its evaluation panels (``shifted``: on the changed market)."""
        return lab.Config(market=self.shifted_market if shifted else self.market,
                          train=lab.TrainConfig(teacher=self.reward.continuation),
                          eval=lab.EvalConfig(dev_families=self.eval.dev_families, final_families=self.eval.final_families,
                                              opponents=list(self.eval.opponents),
                                              candidate_seats=list(self.eval.candidate_seats)))


SECTIONS = {"model": ModelConfig, "situations": SituationConfig, "reward": RewardConfig, "imitation": ImitationConfig,
            "train": TrainConfig, "selfplay": SelfPlayConfig, "server": ServerConfig, "eval": EvalConfig}


def validate(cfg: Config) -> Config:
    t, r, s, e, m, i = cfg.train, cfg.reward, cfg.situations, cfg.eval, cfg.model, cfg.imitation
    seats = cfg.market.agents
    if len(s.lineup) != seats or any(name not in STRATEGIES for name in s.lineup):
        raise ValueError(f"situations.lineup needs {seats} of {sorted(STRATEGIES)}")
    if r.kind not in ("trading", "profit") or r.continuation not in STRATEGIES:
        raise ValueError("reward.kind must be 'trading' or 'profit' and reward.continuation a scripted strategy")
    if r.horizon < -1 or r.futures < 1:
        raise ValueError("reward.horizon must be -1 (to the end) or more, and reward.futures at least 1")
    if t.scale_rewards not in ("batch", "group", "none"):
        raise ValueError("train.scale_rewards must be 'batch', 'group' or 'none'")
    if t.generations < 2 or t.situations_per_step < 1 or t.steps < 0 or s.games < 1 or s.per_game < 1:
        raise ValueError("train.generations must be at least 2; steps, situations and games must be positive")
    if t.max_minutes < 0:
        raise ValueError("train.max_minutes must be 0 (no limit) or more")
    if t.learning_rate <= 0 or not 0 < t.engine_memory < 1 or not 0 < cfg.server.memory <= 1:
        raise ValueError("train.learning_rate must be positive and the memory shares between 0 and 1")
    if t.top_p < 1 and t.top_k <= 0:
        raise ValueError("train.top_p below 1 needs train.top_k above 0 (the trainer's rule for corrected sampling)")
    if m.max_completion_tokens < 16 or m.context_tokens <= m.max_completion_tokens or m.lora_rank < 1:
        raise ValueError("model.context_tokens must exceed model.max_completion_tokens, and model.lora_rank be positive")
    for name, modes in (("eval.before", e.before), ("eval.after", e.after)):
        if any(mode not in ("plain", "thinking") for mode in modes):
            raise ValueError(f"{name} entries must be 'plain' or 'thinking'")
    if not e.opponents or any(o not in STRATEGIES for o in e.opponents):
        raise ValueError(f"eval.opponents must be chosen from {sorted(STRATEGIES)}")
    if not e.candidate_seats or any(seat not in range(seats) for seat in e.candidate_seats):
        raise ValueError(f"eval.candidate_seats must be seats 0..{seats - 1}")
    if r.unreadable_cost < 0:
        raise ValueError("reward.unreadable_cost must be 0 or more")
    if i.steps < 0 or i.max_minutes < 0 or i.batch < 1 or i.accumulate < 1 or i.learning_rate <= 0 or i.warmup_steps < 0 \
            or i.games < 0 \
            or i.per_game < 1 or i.teacher not in STRATEGIES:
        raise ValueError("imitation needs non-negative steps and minutes, a positive batch and learning rate, "
                         "and a scripted strategy as its teacher")
    if i.steps and m.thinking:
        raise ValueError("imitation needs model.thinking = false: a scripted teacher has no reasoning to imitate")
    if i.steps and t.init_from:
        raise ValueError("choose one start: an imitation stage (imitation.steps) or an earlier adapter (train.init_from)")
    p = cfg.selfplay
    if p.generations < 0 or p.games < 1 or p.per_game < 1 or p.play_temperature < 0 or p.max_minutes < 0 \
            or p.versus_families < 0:
        raise ValueError("selfplay needs non-negative generations and minutes, and at least one game and turn")
    if p.generations:
        if t.steps < 1 or i.steps:
            raise ValueError("self-play trains train.steps steps per generation and has no imitation stage of its own "
                             "(start it from an earlier run's adapter with train.init_from)")
        if m.thinking:
            raise ValueError("self-play is set up for model.thinking = false")
        if p.games * p.per_game < t.steps * t.situations_per_step:
            raise ValueError("selfplay.games x selfplay.per_game must cover train.steps x train.situations_per_step")
        if not 0 < p.players_memory < 1 or not 0 < p.rival_memory < 1 or cfg.server.memory + p.rival_memory >= 1 \
                or p.players_memory + t.engine_memory >= 0.6:
            raise ValueError("selfplay memory shares: server.memory + selfplay.rival_memory must stay under 1, and "
                             "selfplay.players_memory + train.engine_memory under 0.6 (the trainer needs the rest)")
        if set(e.after) != {"plain"}:
            raise ValueError('self-play scores every generation without reasoning: eval.after must be ["plain"]')
    return cfg


def _from(data: dict[str, Any]) -> Config:
    data = dict(data)
    table = data.pop("market", {})
    market = lab._market(table)
    changed = data.pop("shifted_market", None)
    shifted = lab._market({**table, **changed}) if changed else None
    if shifted is not None and (shifted.agents, shifted.rounds) != (market.agents, market.rounds):
        raise ValueError("[shifted_market] may change the market's behaviour, not its seats or its length")
    unknown = set(data) - set(SECTIONS)
    if unknown:
        raise ValueError(f"Unknown section(s): {sorted(unknown)}")
    return validate(Config(market=market, shifted_market=shifted,
                           **{name: _build(cls, data.get(name, {}), name) for name, cls in SECTIONS.items()}))


def load(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Read a TOML file, then apply ``section.key=value`` overrides (values parsed as JSON)."""
    data = tomllib.loads(Path(path).read_text()) if path else {}
    for override in overrides or []:
        dotted, sep, raw = override.partition("=")
        if not sep:
            raise ValueError(f"Override must look like section.key=value, got {override!r}")
        _assign(data, dotted.strip(), raw.strip())
    return _from(data)
