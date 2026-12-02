"""Local-only declarations and accounting for a future batched LLM benchmark.

Importing this module does not execute a model, write files, or contact a provider.
Callables passed to ``measure_unit`` run only when that function is explicitly
called. A forecast is a planning envelope, never spending/launch authorization or
evidence of CUDA correctness, successful training, or scientific improvement.

Timings cover complete declared work units, not a representative RPC scaled by
tokens. Every operation has a disjoint timer. A validation forward belongs to
``validate``; it must not also appear inside a timed ``model`` wrapper. Callers
must review the operation declaration against the actual backend. These pure
functions cannot establish that an omitted backend operation did not occur.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import time
from typing import Callable, Mapping


TEACHER_CE_WORK_CONTRACT = "batched_teacher_ce_actor_eval_train_v1"
_KINDS = {"sample", "score", "gradient", "validate", "diagnostic", "publish", "io", "load", "other"}
_MODEL_KINDS = {"sample", "score", "gradient", "validate", "diagnostic"}
_PHASES = {"startup", "calibration", "training_cycle", "evaluation", "checkpoint", "shutdown"}
_COMPONENT = {"sample": "model", "score": "model", "gradient": "model",
              "validate": "validation", "diagnostic": "validation", "publish": "io", "io": "io", "load": "load", "other": "other"}


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _number(value, name, minimum=0.):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")
    return float(value)


def _name(value, name):
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{name} must be a nonempty name")


@dataclass(frozen=True)
class BatchLayout:
    physical_batch_size: int
    token_width: int
    active_count: int
    token_lengths: tuple[int, ...]

    def validate(self):
        _integer(self.physical_batch_size, "physical_batch_size")
        _integer(self.token_width, "token_width")
        _integer(self.active_count, "active_count")
        if self.active_count > self.physical_batch_size or len(self.token_lengths) != self.active_count:
            raise ValueError("Active rows must fit the physical batch and name every active token length")
        for length in self.token_lengths:
            _integer(length, "token_length")
            if length > self.token_width:
                raise ValueError("Token length exceeds the declared fixed token width")


@dataclass(frozen=True)
class Operation:
    name: str
    kind: str
    calls: int = 1
    layout: BatchLayout | None = None
    policy_group: str = "none"

    def validate(self):
        _name(self.name, "operation name")
        if self.kind not in _KINDS:
            raise ValueError("Unknown operation kind")
        _integer(self.calls, "operation calls")
        _name(self.policy_group, "policy group")
        if self.kind in _MODEL_KINDS:
            if self.layout is None or self.policy_group == "none":
                raise ValueError("Model work requires an exact batch layout and policy group")
            self.layout.validate()
        elif self.layout is not None or self.policy_group != "none":
            raise ValueError("Non-model work must not masquerade as model batch coverage")

    @property
    def active_rows(self):
        return self.calls * self.layout.active_count if self.layout else 0


@dataclass(frozen=True)
class WorkUnit:
    phase: str
    operations: tuple[Operation, ...]
    optimizer_steps: int = 0

    def validate(self):
        if self.phase not in _PHASES or not self.operations:
            raise ValueError("A known phase and complete nonempty operation list are required")
        _integer(self.optimizer_steps, "optimizer_steps", 0)
        names = [op.name for op in self.operations]
        if len(set(names)) != len(names):
            raise ValueError("Operation timer names must be unique; overlapping wrappers are not allowed")
        for operation in self.operations:
            operation.validate()
        if self.phase != "training_cycle" and self.optimizer_steps:
            raise ValueError("Only retained training cycles count as optimizer updates")

    @property
    def signature(self):
        self.validate()
        raw = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(raw.encode()).hexdigest()


@dataclass(frozen=True)
class FixedSchedule:
    training_cycles: int
    games_per_cycle: int
    rounds_per_game: int
    neural_players_per_training_game: int
    optimizer_steps_per_cycle: int
    gradient_epochs: int
    evaluation_cycles: tuple[int, ...]
    evaluation_games_per_panel: int
    checkpoint_cycles: tuple[int, ...]
    evaluation_neural_players_per_game: int = 1

    def validate(self):
        for field in ("training_cycles", "games_per_cycle", "rounds_per_game",
                      "optimizer_steps_per_cycle", "gradient_epochs", "evaluation_games_per_panel"):
            _integer(getattr(self, field), field)
        if type(self.neural_players_per_training_game) is not int or self.neural_players_per_training_game not in (1, 2):
            raise ValueError("One learner seat and one optional neural opponent are supported")
        if type(self.evaluation_neural_players_per_game) is not int or self.evaluation_neural_players_per_game not in (1, 2):
            raise ValueError("Evaluation must explicitly price one or two neural players per game")
        for field in ("evaluation_cycles", "checkpoint_cycles"):
            values = getattr(self, field)
            if not values or tuple(sorted(set(values))) != tuple(values):
                raise ValueError("Cadences must be nonempty, sorted, and unique")
            for value in values:
                _integer(value, field, 0)
                if value > self.training_cycles:
                    raise ValueError("Cadence exceeds the fixed training endpoint")
            if values[0] != 0 or values[-1] != self.training_cycles:
                raise ValueError("Both the initial and fixed final endpoints must be recorded")


@dataclass(frozen=True)
class BenchmarkPlan:
    schedule: FixedSchedule
    physical_batch_size: int
    token_width: int
    units: tuple[WorkUnit, ...]
    execution_identity: str
    work_contract: str
    headroom: float = 1.5
    minimum_repetitions: int = 3

    def validate(self):
        self.schedule.validate()
        _integer(self.physical_batch_size, "physical_batch_size")
        _integer(self.token_width, "token_width")
        _integer(self.minimum_repetitions, "minimum_repetitions", 3)
        _number(self.headroom, "headroom", 1.)
        if self.headroom <= 1.:
            raise ValueError("Positive timing headroom above the measured envelope is required")
        _name(self.execution_identity, "execution_identity")
        if self.work_contract != TEACHER_CE_WORK_CONTRACT:
            raise ValueError("Only the implemented actor-reference/eval/train teacher-CE contract is priced; RL is unimplemented")
        if self.schedule.gradient_epochs != 1 or self.schedule.optimizer_steps_per_cycle != 1:
            raise ValueError("The implemented contract supports one unique-example pass and one optimizer step per fresh cycle")
        by_phase = {unit.phase: unit for unit in self.units}
        if len(by_phase) != len(self.units) or set(by_phase) != _PHASES:
            raise ValueError("Declare exactly startup, calibration, training_cycle, evaluation, checkpoint and shutdown")
        for unit in self.units:
            unit.validate()
            for op in unit.operations:
                if op.layout and (op.layout.physical_batch_size != self.physical_batch_size or op.layout.token_width != self.token_width):
                    raise ValueError("All calls must use the fixed physical execution geometry")
        cycle, evaluation = by_phase["training_cycle"], by_phase["evaluation"]
        learner_rows = self.schedule.games_per_cycle * self.schedule.rounds_per_game
        rows = lambda unit, kind: sum(op.active_rows for op in unit.operations if op.kind == kind)
        if rows(cycle, "sample") != learner_rows * self.schedule.neural_players_per_training_game:
            raise ValueError("Complete training rollout work must cover both declared neural players")
        if rows(cycle, "gradient") != learner_rows * self.schedule.gradient_epochs:
            raise ValueError("Gradient work must cover the declared examples and reuse exactly")
        # The implemented supervised primitive obtains actor-reference scores,
        # a learner evaluation forward, then a gradient-bearing training forward
        # for EVERY presented example. The latter is reused for backward. Other
        # diagnostic forwards have their own kind and cannot replace these.
        presented_rows = learner_rows * self.schedule.gradient_epochs
        if rows(cycle, "score") != presented_rows or rows(cycle, "validate") != presented_rows:
            raise ValueError("Teacher-CE work requires one actor reference and one learner evaluation forward per gradient presentation")
        if cycle.optimizer_steps != self.schedule.optimizer_steps_per_cycle:
            raise ValueError("Optimizer step count differs from the fixed schedule")
        if not any(op.kind == "publish" for op in cycle.operations):
            raise ValueError("Each retained update requires separately priced policy publication")
        if rows(evaluation, "sample") != self.schedule.evaluation_games_per_panel * self.schedule.rounds_per_game * self.schedule.evaluation_neural_players_per_game:
            raise ValueError("Evaluation work must cover the entire panel including neural opponents")
        if not any(op.kind == "load" for op in by_phase["startup"].operations):
            raise ValueError("Cold model startup/load work must be declared separately")
        if not any(op.kind == "io" for op in by_phase["checkpoint"].operations):
            raise ValueError("Checkpoint publication/save work must be declared")
        # Coverage is physical: no caller-supplied 'tail tested' boolean qualifies.
        kinds = {op.kind for unit in self.units for op in unit.operations if op.kind in _MODEL_KINDS}
        for kind in kinds:
            layouts = [op.layout for unit in self.units for op in unit.operations if op.kind == kind]
            if not any(g.active_count == self.physical_batch_size for g in layouts):
                raise ValueError(f"Missing full-batch coverage for {kind}")
            if self.physical_batch_size > 1 and not any(g.active_count < self.physical_batch_size for g in layouts):
                raise ValueError(f"Missing padded tail-batch coverage for {kind}")
            long_layouts = [g for g in layouts if all(n == self.token_width for n in g.token_lengths)]
            if not any(g.active_count == self.physical_batch_size for g in long_layouts):
                raise ValueError(f"Missing full batch at longest permitted contexts for {kind}")
            if self.physical_batch_size > 1 and not any(g.active_count < self.physical_batch_size for g in long_layouts):
                raise ValueError(f"Missing padded tail at longest permitted contexts for {kind}")
        return by_phase


@dataclass(frozen=True)
class Measurement:
    unit_signature: str
    repetition_id: str
    operation_seconds: Mapping[str, float]
    timing_mode: str
    execution_identity: str
    wall_seconds: float


def measure_unit(unit: WorkUnit, operations: Mapping[str, Callable[[], object]], *,
                 repetition_id: str, timing_mode: str, execution_identity: str,
                 synchronize: Callable[[], object] | None = None,
                 clock: Callable[[], float] = time.perf_counter) -> Measurement:
    """Time explicit complete, sequential operation groups; never time children twice.

    Each callable must execute *all* ``Operation.calls`` in its declared group.
    Device timing requires a synchronization callback; this API does not certify
    that callback, GPU geometry, numerical agreement, or operation completeness.
    ``cpu_synchronous`` is for genuinely synchronous work, including fake tests.
    """
    unit.validate()
    _name(repetition_id, "repetition_id")
    _name(execution_identity, "execution_identity")
    expected = {op.name for op in unit.operations}
    if set(operations) != expected or not all(callable(fn) for fn in operations.values()):
        raise ValueError("One callable per complete declared operation group is required")
    if timing_mode not in {"cpu_synchronous", "synchronized_device"}:
        raise ValueError("An explicit synchronous timing mode is required")
    if timing_mode == "synchronized_device" and not callable(synchronize):
        raise ValueError("Device work requires explicit synchronization")
    if timing_mode == "cpu_synchronous" and synchronize is not None:
        raise ValueError("CPU timing must not disguise a device synchronization callback")
    timings = {}
    wall_start = _number(clock(), "clock")
    for op in unit.operations:
        if synchronize is not None:
            synchronize()
        before = _number(clock(), "clock")
        operations[op.name]()
        if synchronize is not None:
            synchronize()
        elapsed = _number(clock(), "clock") - before
        timings[op.name] = _number(elapsed, "elapsed seconds")
        if elapsed == 0:
            raise ValueError("Zero-duration operation cannot establish a timing bound")
    wall_seconds = _number(_number(clock(), "clock") - wall_start, "wall_seconds")
    if wall_seconds + 1e-9 < sum(timings.values()):
        raise ValueError("Whole-unit wall time cannot be less than disjoint operation time")
    return Measurement(unit.signature, repetition_id, timings, timing_mode, execution_identity, wall_seconds)


@dataclass(frozen=True)
class CostModel:
    compute_usd_per_hour: float
    guard_usd_per_hour: float
    storage_usd_per_hour: float
    already_elapsed_seconds: float = 0.
    already_incurred_usd: float = 0.
    additional_fixed_usd: float = 0.
    protected_seconds: float = 0.
    startup_remaining: bool = True

    def validate(self):
        for name, value in asdict(self).items():
            if name != "startup_remaining":
                _number(value, name)
        if type(self.startup_remaining) is not bool:
            raise ValueError("startup_remaining must be explicit boolean")


def forecast(plan: BenchmarkPlan, measurements: tuple[Measurement, ...], costs: CostModel) -> dict:
    """Price a fixed schedule from maxima of complete repeated operation groups.

    No median, token extrapolation or one-RPC scaling is used. The envelope sums
    each group's observed maximum then applies fixed headroom. It is conservative
    relative to these observations, not a statistical guarantee about future
    runtime. Every supplied benchmark repetition has already consumed wall time;
    its total is an elapsed-time floor, never free calibration. Additional elapsed
    time (such as idle/setup time) belongs in ``already_elapsed_seconds``. The
    elapsed charge floor is the current declared aggregate hourly rate, so the
    result is a conservative commitment projection, not an actual/settled bill.
    ``startup_remaining`` prices one additional cold startup only when required.
    Calibration is already measured and is not counted again as future work.
    """
    units = plan.validate()
    costs.validate()
    expected = {unit.signature: unit for unit in plan.units}
    grouped = {signature: [] for signature in expected}
    timing_modes = set()
    seen = set()
    for measurement in measurements:
        if measurement.unit_signature not in expected:
            raise ValueError("Measurement describes different work, policy groups, or batch layouts")
        if measurement.execution_identity != plan.execution_identity:
            raise ValueError("Measurement belongs to a different backend/model/device execution condition")
        _name(measurement.repetition_id, "repetition_id")
        identity = (measurement.unit_signature, measurement.repetition_id)
        if identity in seen:
            raise ValueError("Duplicated measurements are not independent repetitions")
        seen.add(identity)
        if measurement.timing_mode not in {"cpu_synchronous", "synchronized_device"}:
            raise ValueError("Missing synchronous timing mode")
        timing_modes.add(measurement.timing_mode)
        unit = expected[measurement.unit_signature]
        if set(measurement.operation_seconds) != {op.name for op in unit.operations}:
            raise ValueError("Measurement must time every declared operation exactly once")
        for value in measurement.operation_seconds.values():
            if _number(value, "operation seconds") == 0:
                raise ValueError("Zero-duration operation cannot establish a timing bound")
        wall = _number(measurement.wall_seconds, "measurement wall_seconds")
        if wall == 0 or wall + 1e-9 < sum(measurement.operation_seconds.values()):
            raise ValueError("Complete unit wall time must include all disjoint operation timings")
        grouped[measurement.unit_signature].append(measurement)
    if len(timing_modes) != 1:
        raise ValueError("Do not combine CPU and device timings into one performance forecast")
    schedule = plan.schedule
    counts = {"startup": int(costs.startup_remaining), "calibration": 0,
              "training_cycle": schedule.training_cycles,
              "evaluation": len(schedule.evaluation_cycles),
              "checkpoint": len(schedule.checkpoint_cycles), "shutdown": 1}
    phases = {}
    totals = {key: 0. for key in ("model", "validation", "io", "load", "other")}
    for phase, unit in units.items():
        samples = grouped[unit.signature]
        if len(samples) < plan.minimum_repetitions:
            raise ValueError(f"Insufficient complete measured repetitions for {phase}")
        maxima = {op.name: max(float(m.operation_seconds[op.name]) for m in samples) for op in unit.operations}
        overhead = max(max(0., m.wall_seconds-sum(m.operation_seconds.values())) for m in samples)
        components = {key: 0. for key in totals}
        for op in unit.operations:
            components[_COMPONENT[op.kind]] += maxima[op.name]
        components["other"] += overhead
        physical_calls = sum(op.calls for op in unit.operations if op.layout)
        phases[phase] = {"unit_signature": unit.signature, "count": counts[phase],
                         "complete_repetitions": len(samples), "operation_max_seconds": maxima,
                         "untimed_overhead_max_seconds": overhead,
                         "component_seconds_per_unit": components,
                         "observed_max_complete_unit_seconds": max(m.wall_seconds for m in samples),
                         "envelope_seconds_per_unit": sum(maxima.values())+overhead,
                         "physical_model_calls_per_unit": physical_calls,
                         "forecast_seconds_with_headroom": (sum(maxima.values())+overhead) * counts[phase] * plan.headroom}
        for component, value in components.items():
            totals[component] += value * counts[phase] * plan.headroom
    work_seconds = sum(totals.values())
    remaining_seconds = work_seconds + costs.protected_seconds
    rate = costs.compute_usd_per_hour + costs.guard_usd_per_hour + costs.storage_usd_per_hour
    measured_benchmark_seconds = sum(m.wall_seconds for m in measurements)
    elapsed_floor_seconds = max(costs.already_elapsed_seconds, measured_benchmark_seconds)
    elapsed_cost_floor = elapsed_floor_seconds / 3600. * rate
    conservative_elapsed_cost = max(costs.already_incurred_usd, elapsed_cost_floor)
    remaining_cost = remaining_seconds / 3600. * rate + costs.additional_fixed_usd
    updates = schedule.training_cycles * schedule.optimizer_steps_per_cycle
    cycle_seconds = phases["training_cycle"]["forecast_seconds_with_headroom"]
    training_games = schedule.training_cycles * schedule.games_per_cycle
    learner_decisions = training_games * schedule.rounds_per_game
    evaluation_games = len(schedule.evaluation_cycles) * schedule.evaluation_games_per_panel
    publications_per_cycle = sum(op.calls for op in units["training_cycle"].operations if op.kind == "publish")
    update_publications = publications_per_cycle * schedule.training_cycles
    checkpoint_publications = len(schedule.checkpoint_cycles)
    result = {"kind": "orderbook_throughput_v1_planning_forecast", "planning_only": True,
              "spending_authorized": False, "launch_authorized": False,
              "cuda_geometry_validated": False, "scientific_success_established": False,
              "timing_mode": next(iter(timing_modes)), "schedule": asdict(schedule),
              "execution_identity": plan.execution_identity,
              "work_contract": plan.work_contract,
              "training_objective": "supervised_teacher_cross_entropy",
              "rl_training_forecast_available": False,
              "execution_geometry": {"physical_batch_size": plan.physical_batch_size, "token_width": plan.token_width},
              "declared_work_units": {phase: asdict(unit) for phase, unit in units.items()},
              "headroom": plan.headroom, "phase_forecasts": phases,
              "component_seconds_with_headroom": totals,
              "fresh_training_games": training_games, "learner_training_decisions": learner_decisions,
              "training_policy_decisions": learner_decisions * schedule.neural_players_per_training_game,
              "gradient_example_presentations": learner_decisions * schedule.gradient_epochs,
              "optimizer_updates": updates, "evaluation_games": evaluation_games,
              "evaluation_learner_decisions": evaluation_games * schedule.rounds_per_game,
              "evaluation_policy_decisions": evaluation_games * schedule.rounds_per_game * schedule.evaluation_neural_players_per_game,
              "policy_publications_per_training_cycle": publications_per_cycle,
              "per_update_policy_publications": update_publications,
              "scheduled_checkpoint_publications": checkpoint_publications,
              "total_checkpoint_and_policy_publications": update_publications + checkpoint_publications,
              "physical_model_calls": sum(p["physical_model_calls_per_unit"] * p["count"] for p in phases.values()),
              "training_updates_per_hour": updates * 3600. / cycle_seconds,
              "measured_benchmark_wall_seconds": measured_benchmark_seconds,
              "accounted_elapsed_seconds": elapsed_floor_seconds,
              "elapsed_cost_floor_usd": elapsed_cost_floor,
              "conservative_elapsed_cost_usd": conservative_elapsed_cost,
              "actual_or_settled_cost_claimed": False,
              "end_to_end_updates_per_hour": updates * 3600. / (elapsed_floor_seconds + remaining_seconds),
              "forecast_remaining_seconds": remaining_seconds,
              "forecast_total_seconds": elapsed_floor_seconds + remaining_seconds,
              "forecast_remaining_usd": remaining_cost,
              "forecast_all_in_usd": conservative_elapsed_cost + remaining_cost,
              "cost_assumptions": asdict(costs),
              "limitations": ["A declaration and observed timing envelope, not a future-runtime guarantee.",
                              "Operation completeness and device synchronization require separate review.",
                              "No CUDA geometry certificate, numerical correctness, optimizer correctness or learning result is inferred.",
                              "All declared compute, guard, storage, fixed and incurred costs are included; unprovided liabilities are not inferred."]}
    # Overflow in arithmetic is a failure, not an infinite/NaN forecast receipt.
    json.dumps(result, allow_nan=False)
    return result
