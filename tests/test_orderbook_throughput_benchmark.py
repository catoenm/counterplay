"""Synthetic CPU-only tests; no pretrained models, providers or optimizer calls."""
from dataclasses import replace
import unittest

from selfplay.orderbook_throughput_v1.benchmark import (
    BatchLayout, BenchmarkPlan, CostModel, FixedSchedule, Measurement, Operation,
    TEACHER_CE_WORK_CONTRACT, WorkUnit, forecast, measure_unit,
)


def fixture(cycles=1000):
    full = BatchLayout(4, 16, 4, (16, 16, 16, 16))
    tail = BatchLayout(4, 16, 1, (16,))
    op = lambda name, kind, calls=1, layout=full: Operation(name, kind, calls, layout, "learner")
    schedule = FixedSchedule(cycles, 2, 8, 2, 1, 1, (0, cycles), 3, (0, cycles))
    units = (
        WorkUnit("startup", (Operation("load_base", "load"),)),
        WorkUnit("calibration", tuple(op(kind+"_tail", kind, layout=tail) for kind in ("sample", "score", "gradient", "validate"))),
        WorkUnit("training_cycle", (op("rollout_both_players", "sample", 8),
                                    op("actor_reference", "score", 4),
                                    op("gradient_unique_examples", "gradient", 4),
                                    op("behavior_validation", "validate", 4),
                                    Operation("publish_updated_policy", "publish")), 1),
        WorkUnit("evaluation", (op("complete_panel", "sample", 6),)),
        WorkUnit("checkpoint", (Operation("save_and_publish", "io"),)),
        WorkUnit("shutdown", (Operation("export", "io"), Operation("cleanup", "other"))),
    )
    plan = BenchmarkPlan(schedule, 4, 16, units, "synthetic_cpu_fixture_v1", TEACHER_CE_WORK_CONTRACT, headroom=1.5)
    measurements = tuple(Measurement(unit.signature, str(i), {op.name: float(i+1) for op in unit.operations},
                                     "cpu_synchronous", plan.execution_identity,
                                     float(i+1)*len(unit.operations)) for unit in units for i in range(3))
    return plan, measurements


class BenchmarkTests(unittest.TestCase):
    def test_complete_work_maxima_cadence_and_cold_start_cost(self):
        plan, samples = fixture()
        result = forecast(plan, samples, CostModel(2., .1, .02, additional_fixed_usd=3, protected_seconds=60))
        # All benchmark repeats have already consumed 84 seconds. Calibration
        # is not repeated; startup is explicitly one additional future load.
        seconds = (3+15000+6+6+6)*1.5+60
        self.assertEqual(result["forecast_total_seconds"], seconds+84)
        self.assertAlmostEqual(result["forecast_all_in_usd"], (seconds+84)/3600*2.12+3)
        self.assertEqual(result["fresh_training_games"], 2000)
        self.assertEqual(result["learner_training_decisions"], 16000)
        self.assertEqual(result["training_policy_decisions"], 32000)
        self.assertEqual(result["gradient_example_presentations"], 16000)
        self.assertEqual(result["optimizer_updates"], 1000)
        self.assertEqual(result["evaluation_games"], 6)
        self.assertEqual(result["evaluation_policy_decisions"], 48)
        self.assertEqual(result["phase_forecasts"]["startup"]["count"], 1)
        self.assertEqual(result["physical_model_calls"], 20012)
        self.assertTrue(result["planning_only"])
        for field in ("spending_authorized", "launch_authorized", "cuda_geometry_validated", "scientific_success_established"):
            self.assertFalse(result[field])

    def test_completed_startup_elapsed_and_charges_not_counted_twice(self):
        plan, samples = fixture(100)
        cold = forecast(plan, samples, CostModel(2, 0, 0))
        warm = forecast(plan, samples, CostModel(2, 0, 0, already_elapsed_seconds=50,
                        already_incurred_usd=7, startup_remaining=False))
        self.assertEqual(warm["phase_forecasts"]["startup"]["count"], 0)
        self.assertEqual(warm["forecast_remaining_seconds"], cold["forecast_remaining_seconds"]-4.5)
        self.assertEqual(warm["forecast_total_seconds"], warm["forecast_remaining_seconds"]+84)
        self.assertAlmostEqual(warm["forecast_all_in_usd"], 7+warm["forecast_remaining_seconds"]/3600*2)

    def test_sequential_timer_prices_complete_groups_once(self):
        unit = WorkUnit("shutdown", (Operation("write", "io"), Operation("other", "other")))
        ticks = iter([0., 10., 12., 20., 23., 30.])
        called = []
        sample = measure_unit(unit, {"write": lambda: called.append("write"), "other": lambda: called.append("other")},
                              repetition_id="cpu-1", timing_mode="cpu_synchronous", execution_identity="cpu_fixture",
                              clock=lambda: next(ticks))
        self.assertEqual(called, ["write", "other"])
        self.assertEqual(sample.operation_seconds, {"write": 2., "other": 3.})
        self.assertEqual(sample.wall_seconds, 30.)
        self.assertEqual(sample.unit_signature, unit.signature)

    def test_device_timing_requires_synchronization_and_bounds_calls(self):
        unit = WorkUnit("startup", (Operation("load", "load"),))
        with self.assertRaises(ValueError):
            measure_unit(unit, {"load": lambda: None}, repetition_id="x", timing_mode="synchronized_device",
                         execution_identity="synthetic_device_timer")
        events = []
        ticks = iter([0., 1., 2., 3.])
        measure_unit(unit, {"load": lambda: events.append("work")}, repetition_id="x",
                     timing_mode="synchronized_device", synchronize=lambda: events.append("sync"),
                     execution_identity="synthetic_device_timer",
                     clock=lambda: next(ticks))
        self.assertEqual(events, ["sync", "work", "sync"])

    def test_no_median_or_single_rpc_extrapolation(self):
        plan, samples = fixture()
        cycle = next(unit for unit in plan.units if unit.phase == "training_cycle")
        altered = tuple(replace(m, operation_seconds={name: (100. if m.repetition_id == "2" else 1.)
                         for name in m.operation_seconds}, wall_seconds=(500. if m.repetition_id == "2" else 5.))
                         if m.unit_signature == cycle.signature else m for m in samples)
        result = forecast(plan, altered, CostModel(1, 0, 0))
        self.assertEqual(result["phase_forecasts"]["training_cycle"]["envelope_seconds_per_unit"], 500.)
        with self.assertRaises(ValueError):
            forecast(plan, samples[:-1], CostModel(1, 0, 0))

    def test_missing_changed_or_duplicate_work_rejected(self):
        plan, samples = fixture()
        for altered in (samples[1:], samples+(samples[0],),
                        (replace(samples[0], operation_seconds={}),)+samples[1:],
                        (replace(samples[0], unit_signature="different-layout"),)+samples[1:]):
            with self.subTest(altered=altered[:1]), self.assertRaises(ValueError):
                forecast(plan, altered, CostModel(1, 0, 0))

    def test_invalid_timings_and_costs_fail_closed(self):
        plan, samples = fixture()
        for value in (-1, 0, float("nan"), float("inf"), True):
            sample = replace(samples[0], operation_seconds={"load_base": value})
            with self.subTest(value=value), self.assertRaises(ValueError):
                forecast(plan, (sample,)+samples[1:], CostModel(1, 0, 0))
        for value in (-1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                forecast(plan, samples, CostModel(value, 0, 0))

    def test_full_tail_long_context_and_geometry_required(self):
        plan, samples = fixture()
        variants = []
        for issue in ("tail", "long", "geometry"):
            units = []
            for unit in plan.units:
                operations = []
                for op in unit.operations:
                    if op.layout:
                        layout = op.layout
                        if issue == "tail" and unit.phase == "calibration":
                            layout = replace(layout, active_count=4, token_lengths=(16,)*4)
                        if issue == "long":
                            layout = replace(layout, token_lengths=(8,)*layout.active_count)
                        if issue == "geometry":
                            layout = replace(layout, token_width=17)
                        op = replace(op, layout=layout)
                    operations.append(op)
                units.append(replace(unit, operations=tuple(operations)))
            variants.append(replace(plan, units=tuple(units)))
        for variant in variants:
            with self.assertRaises(ValueError):
                forecast(variant, samples, CostModel(1, 0, 0))

    def test_incomplete_rollout_gradient_eval_and_cadence_rejected(self):
        plan, _ = fixture()
        for field, value in (("neural_players_per_training_game", 1), ("gradient_epochs", 3),
                             ("evaluation_games_per_panel", 4), ("optimizer_steps_per_cycle", 2),
                             ("evaluation_cycles", (0, 100, 100)), ("checkpoint_cycles", (0,))):
            with self.subTest(field=field), self.assertRaises(ValueError):
                replace(plan, schedule=replace(plan.schedule, **{field: value})).validate()

    def test_no_double_timer_names_or_mixed_hardware_timings(self):
        with self.assertRaises(ValueError):
            WorkUnit("startup", (Operation("same", "load"), Operation("same", "other"))).validate()
        plan, samples = fixture()
        with self.assertRaises(ValueError):
            forecast(plan, (replace(samples[0], timing_mode="synchronized_device"),)+samples[1:], CostModel(1, 0, 0))

    def test_execution_identity_and_positive_headroom_required(self):
        plan, samples = fixture()
        with self.assertRaises(ValueError):
            forecast(plan, (replace(samples[0], execution_identity="different_model"),)+samples[1:], CostModel(1, 0, 0))
        for value in ("", " "):
            with self.assertRaises(ValueError):
                replace(plan, execution_identity=value).validate()
        for value in (1., .99, float("nan")):
            with self.assertRaises(ValueError):
                replace(plan, headroom=value).validate()

    def test_one_long_row_does_not_certify_complete_long_batch(self):
        plan, _ = fixture()
        units = tuple(replace(unit, operations=tuple(
            replace(op, layout=replace(op.layout, token_lengths=(16, 8, 8, 8)))
            if op.layout and op.layout.active_count == 4 else op for op in unit.operations)) for unit in plan.units)
        with self.assertRaises(ValueError):
            replace(plan, units=units).validate()

    def test_elapsed_and_benchmark_cost_floor_is_not_free(self):
        plan, samples = fixture(100)
        result = forecast(plan, samples, CostModel(3, .5, .1, already_elapsed_seconds=3600,
                          already_incurred_usd=0, startup_remaining=False))
        self.assertEqual(result["conservative_elapsed_cost_usd"], 3.6)
        self.assertAlmostEqual(result["forecast_all_in_usd"], result["forecast_remaining_usd"]+3.6)
        self.assertEqual(result["phase_forecasts"]["calibration"]["count"], 0)
        self.assertFalse(result["actual_or_settled_cost_claimed"])
        floor = forecast(plan, samples, CostModel(3.6, 0, 0, startup_remaining=False))
        self.assertEqual(floor["accounted_elapsed_seconds"], 84.)
        self.assertAlmostEqual(floor["elapsed_cost_floor_usd"], .084)

    def test_neural_evaluation_opponent_must_be_priced(self):
        plan, samples = fixture()
        schedule = replace(plan.schedule, evaluation_neural_players_per_game=2)
        with self.assertRaises(ValueError):
            replace(plan, schedule=schedule).validate()
        old = next(unit for unit in plan.units if unit.phase == "evaluation")
        new = replace(old, operations=(replace(old.operations[0], calls=12),))
        changed_plan = replace(plan, schedule=schedule, units=tuple(new if unit == old else unit for unit in plan.units))
        changed_samples = tuple(replace(m, unit_signature=new.signature) if m.unit_signature == old.signature else m for m in samples)
        result = forecast(changed_plan, changed_samples, CostModel(1, 0, 0))
        self.assertEqual(result["evaluation_learner_decisions"], 48)
        self.assertEqual(result["evaluation_policy_decisions"], 96)

    def test_outer_wall_time_overhead_counted_once_and_missing_time_rejected(self):
        plan, samples = fixture(100)
        old = forecast(plan, samples, CostModel(1, 0, 0))
        changed = tuple(replace(m, wall_seconds=m.wall_seconds+2) for m in samples)
        new = forecast(plan, changed, CostModel(1, 0, 0))
        # Extra outer overhead once per future unit; calibration is already paid.
        future_units = 1+100+2+2+1
        self.assertEqual(new["forecast_remaining_seconds"]-old["forecast_remaining_seconds"], 2*future_units*1.5)
        self.assertEqual(new["measured_benchmark_wall_seconds"]-old["measured_benchmark_wall_seconds"], 2*len(samples))
        for value in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                forecast(plan, (replace(samples[0], wall_seconds=value),)+samples[1:], CostModel(1, 0, 0))

    def test_implemented_teacher_ce_prices_all_three_passes_and_rejects_rl(self):
        plan, _ = fixture()
        cycle = next(unit for unit in plan.units if unit.phase == "training_cycle")
        for kind in ("score", "validate"):
            incomplete = replace(cycle, operations=tuple(replace(op, calls=2) if op.kind == kind else op for op in cycle.operations))
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                replace(plan, units=tuple(incomplete if unit == cycle else unit for unit in plan.units)).validate()
        absent = replace(cycle, operations=tuple(op for op in cycle.operations if op.kind != "score"))
        with self.assertRaises(ValueError):
            replace(plan, units=tuple(absent if unit == cycle else unit for unit in plan.units)).validate()
        for contract in ("", "ppo", "selfplay_rl", "generic"):
            with self.assertRaises(ValueError):
                replace(plan, work_contract=contract).validate()

    def test_reuse_multiple_updates_and_missing_publication_are_unsupported(self):
        plan, _ = fixture()
        for changes in ({"gradient_epochs": 2}, {"optimizer_steps_per_cycle": 2},
                        {"gradient_epochs": 2, "optimizer_steps_per_cycle": 2}):
            with self.assertRaises(ValueError):
                replace(plan, schedule=replace(plan.schedule, **changes)).validate()
        cycle = next(unit for unit in plan.units if unit.phase == "training_cycle")
        missing = replace(cycle, operations=tuple(op for op in cycle.operations if op.kind != "publish"))
        with self.assertRaises(ValueError):
            replace(plan, units=tuple(missing if unit == cycle else unit for unit in plan.units)).validate()

    def test_policy_publications_and_scheduled_checkpoints_are_separate(self):
        plan, samples = fixture()
        cycle = next(unit for unit in plan.units if unit.phase == "training_cycle")
        multiple = replace(cycle, operations=tuple(replace(op, calls=3) if op.kind == "publish" else op
                                                   for op in cycle.operations))
        changed_plan = replace(plan, units=tuple(multiple if unit == cycle else unit for unit in plan.units))
        changed_samples = tuple(replace(m, unit_signature=multiple.signature) if m.unit_signature == cycle.signature else m
                                for m in samples)
        result = forecast(changed_plan, changed_samples, CostModel(1, 0, 0))
        self.assertEqual(result["policy_publications_per_training_cycle"], 3)
        self.assertEqual(result["per_update_policy_publications"], 3000)
        self.assertEqual(result["scheduled_checkpoint_publications"], 2)
        self.assertEqual(result["total_checkpoint_and_policy_publications"], 3002)
        self.assertNotIn("checkpoint_publications", result)


if __name__ == "__main__":
    unittest.main()
