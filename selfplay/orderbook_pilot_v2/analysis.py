"""Paired exploratory analysis; the independent unit is a market scenario.

All four role/opponent combinations are averaged inside each scenario before
resampling. The same scenario indices are used for each checkpoint difference.
Intervals describe validation-scenario variation for this single training run,
not uncertainty across training seeds or a confirmatory final test.
"""
from __future__ import annotations

import math
import random
from statistics import mean, stdev

from ..orderbook_rollouts import canonical, digest
from .experiment import verify_eval_games
from .schedule import EVALUATION_VERSIONS, OPPONENT_PANEL, validate_schedule


BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 330_772


def _percentile(sorted_values, probability):
    location = (len(sorted_values) - 1) * probability
    lower = math.floor(location); upper = math.ceil(location)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (location - lower)


def paired_estimate(current, reference):
    """Inputs map the identical scenario IDs to pre-aggregated numeric scores."""
    if set(current) != set(reference) or len(current) < 2:
        raise ValueError("Paired inference needs identical, nontrivial scenario sets")
    families = sorted(current)
    differences = [current[k] - reference[k] for k in families]
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in differences):
        raise ValueError("Nonfinite paired scenario score")
    rng = random.Random(BOOTSTRAP_SEED)
    n = len(differences)
    means = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(BOOTSTRAP_REPLICATES))
    return {"scenario_count": n, "mean_change": mean(differences),
            "paired_standard_error": stdev(differences) / math.sqrt(n),
            "percentile_bootstrap_95_interval": [_percentile(means, .025), _percentile(means, .975)],
            "scenario_changes": [{"scenario_family_id": k, "change": d}
                                  for k, d in zip(families, differences, strict=True)]}


def _scenario_scores(records, metric, opponent=None):
    grouped = {}
    for record in records:
        if opponent is None or record["opponent"] == opponent:
            grouped.setdefault(record["scenario_family_id"], []).append(record[metric])
    expected = 4 if opponent is None else 2
    if len(grouped) != 16 or any(len(v) != expected for v in grouped.values()):
        raise ValueError("Scenario is missing a fixed opponent or swapped role")
    return {k: mean(v) for k, v in grouped.items()}


def _checkpoint_summary(records):
    def own(record, key):
        return record["diagnostics"]["metrics"][key][record["learner_seat"]]
    # Record completeness was independently replayed before aggregation.
    return {"games": len(records), "scenario_count": 16,
            "mean_pnl": mean(r["pnl"] for r in records),
            "mean_bounded_reward": mean(r["reward"] for r in records),
            "positive_profit_fraction": mean(r["pnl"] > 0 for r in records),
            "mean_opponent_pnl": mean(own(r, "absolute_pnl") - own(r, "relative_pnl") for r in records),
            "mean_relative_pnl": mean(own(r, "relative_pnl") for r in records),
            "mean_fees": mean(own(r, "fees") for r in records),
            "mean_filled_quantity": mean(own(r, "filled_units") for r in records),
            "mean_max_inventory_change": mean(r["diagnostics"]["max_inventory_change"][r["learner_seat"]]
                                               for r in records),
            "mean_background_pnl": mean(r["diagnostics"]["pnl_by_counterparty"][r["learner_seat"]]["background"]
                                        for r in records),
            "mean_other_player_pnl": mean(r["diagnostics"]["pnl_by_counterparty"][r["learner_seat"]]["other_player"]
                                          for r in records),
            "by_opponent": {opponent: {"mean_pnl": mean(r["pnl"] for r in records if r["opponent"] == opponent),
                                       "mean_bounded_reward": mean(r["reward"] for r in records if r["opponent"] == opponent)}
                            for opponent in OPPONENT_PANEL}}


def analyze_evaluations(evaluations_by_version, schedule, *, expected_records_sha256=None,
                        allow_test_doubles=False):
    """Require every predeclared endpoint; never select the best checkpoint.

An optional externally committed record-hash mapping checks durable provenance.
The caller must separately verify the native categorical draws and CUDA action
likelihood gates. Test doubles are rejected unless explicitly requested, and an
explicit test run cannot be labeled neural learning evidence.
"""
    verification = validate_schedule(schedule)
    evaluations = {int(k): v for k, v in evaluations_by_version.items()}
    if len(evaluations) != len(evaluations_by_version) or set(evaluations) != set(EVALUATION_VERSIONS):
        raise ValueError("All and only predeclared checkpoint evaluations are required")
    committed = None if expected_records_sha256 is None else {int(k): v for k, v in expected_records_sha256.items()}
    if committed is not None and set(committed) != set(EVALUATION_VERSIONS):
        raise ValueError("All checkpoint record commitments are required")
    audits, identities, is_test = {}, set(), False
    for version in EVALUATION_VERSIONS:
        records = evaluations[version]
        if not isinstance(records, list) or not records:
            raise ValueError("Missing evaluation records")
        binding = records[0]["checkpoint_binding"]
        if binding["version"] != version:
            raise ValueError("Checkpoint key/version differs")
        identities.add(canonical(binding["base_identity"]))
        audits[str(version)] = verify_eval_games(records, binding, schedule["evaluation_specs"],
                                                 None if committed is None else committed[version])
        is_test |= any(row.get("test_double") is True for r in records for row in r["native_rows"])
    if len(identities) != 1:
        raise ValueError("Evaluation checkpoints have different starting model identities")
    if is_test and not allow_test_doubles:
        raise ValueError("Test-double trajectories cannot become neural learning evidence")
    summaries = {str(v): _checkpoint_summary(evaluations[v]) for v in EVALUATION_VERSIONS}
    comparisons = {}
    for current, reference in ((1, 0), (2, 0), (4, 0), (2, 1), (4, 1)):
        label = f"v{current}_minus_v{reference}"
        comparisons[label] = {"current_version": current, "reference_version": reference,
            "raw_profit": paired_estimate(_scenario_scores(evaluations[current], "pnl"),
                                           _scenario_scores(evaluations[reference], "pnl")),
            "bounded_reward": paired_estimate(_scenario_scores(evaluations[current], "reward"),
                                               _scenario_scores(evaluations[reference], "reward")),
            "raw_profit_by_opponent": {name: paired_estimate(_scenario_scores(evaluations[current], "pnl", name),
                                                               _scenario_scores(evaluations[reference], "pnl", name))
                                       for name in OPPONENT_PANEL}}
    return {"kind": "orderbook_pilot_v2_exploratory_analysis",
            "evidence_kind": "test_double_validation_only" if is_test else "actor_records_require_separate_neural_audit",
            "neural_audit_performed": False,
            "schedule_sha256": verification["schedule_sha256"],
            "record_sha256": {str(v): digest(evaluations[v]) for v in EVALUATION_VERSIONS},
            "external_record_commitments_verified": committed is not None,
            "replay_verification": audits, "checkpoint_summaries": summaries,
            "comparisons": comparisons,
            "primary_comparisons": ["v4_minus_v0", "v4_minus_v1"],
            "starting_checkpoint_comparison": {"baseline_version": 0, "endpoint_version": 4,
                "primary_profit_comparison": "v4_minus_v0",
                "design": "Same scenario families, fixed-opponent panel, both seats, and sampling seeds; performance comparison, not extra head-to-head games."},
            "uncertainty": {"method": "paired scenario-cluster percentile bootstrap",
                            "bootstrap_replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED,
                            "independent_clusters": 16, "confidence_level": .95,
                            "multiple_comparison_adjustment": "none; exploratory validation only",
                            "scope": "Validation market variation conditional on this single training run; not training-seed uncertainty."},
            "interpretation": "Report endpoint v4 versus base and round1 without checkpoint selection. A small flat pilot does not reject learnability; no fixed-opponent training control or real-market transfer claim is supported."}
