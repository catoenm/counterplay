"""Fresh v2 schedule with matched starting-checkpoint and trained evaluations."""
from __future__ import annotations

from copy import deepcopy

from ..orderbook_rollouts import canonical, cohort_specs, digest


EVALUATION_VERSIONS = (0, 1, 2, 4)
OPPONENT_VERSIONS = (0, 1, 0, 2)
OPPONENT_PANEL = ("random", "signal")
ENVIRONMENT_OPTIONS = {"max_rounds": 8, "background_count": 8,
                       "background_ttl": 2, "background_cash": 2400,
                       "background_inventory": 24, "fee": 0}
# Reserve fresh deterministic blocks inside each collector split. The closed
# v1 study used indices 1..4; v2 uses 65..68 and never resumes their RNG streams.
FIRST_COHORT_INDEX = 65


def calibration_specs():
    return cohort_specs(FIRST_COHORT_INDEX, episodes=4, split="calibration",
                        **ENVIRONMENT_OPTIONS)


def pilot_schedule():
    """No data-dependent shortening, checkpoint selection, or seed replacement."""
    training = []
    for index, opponent in enumerate(OPPONENT_VERSIONS, 1):
        training.append({"round": index, "learner_version": index - 1,
                         "opponent_version": opponent, "optimizer_steps": 1,
                         "specs": cohort_specs(FIRST_COHORT_INDEX + index - 1,
                                               episodes=16, **ENVIRONMENT_OPTIONS)})
    families = cohort_specs(FIRST_COHORT_INDEX, episodes=16, split="eval", **ENVIRONMENT_OPTIONS)
    evaluation = []
    for index, source in enumerate(families):
        for opponent in OPPONENT_PANEL:
            for seat in (0, 1):
                spec = deepcopy(source)
                # Identity omits checkpoint version: sampling streams and menu
                # permutations are paired across counterfactual checkpoints.
                spec.update(episode_id=f"orderbook-pilot-v2-validation-{index}-{opponent}-seat{seat}",
                            learner_seats=[seat], opponent=opponent)
                evaluation.append(spec)
    return {"kind": "orderbook_pilot_v2_four_round_neural_schedule",
            "environment": deepcopy(training[0]["specs"][0]["configuration"]),
            "training": training, "evaluation_versions": list(EVALUATION_VERSIONS),
            "calibration_specs": calibration_specs(),
            "starting_checkpoint_version": 0, "endpoint_checkpoint_version": 4,
            "evaluation_specs": evaluation,
            "counts": {"retained_optimizer_steps": 4, "training_games": 64,
                       "training_learner_decisions": 512,
                       "training_opponent_decisions": 512,
                       "evaluation_games_per_checkpoint": 64,
                       "evaluation_games": 256, "evaluation_learner_decisions": 2048,
                       "independent_validation_scenarios": 16},
            "interpretation": "Compare starting checkpoint v0 and trained v1/v2/v4 on identical fixed opponents, scenario families, both seats, and sampling seeds. Exploratory repeated validation; no confirmatory held-out claim, checkpoint selection, or added head-to-head panel."}


def validate_schedule(schedule):
    expected = pilot_schedule()
    if canonical(schedule) != canonical(expected):
        raise ValueError("Pilot differs from the predeclared four-round schedule")
    training = [s for stage in schedule["training"] for s in stage["specs"]]
    evaluation = schedule["evaluation_specs"]
    train_ids = {s["scenario_sha256"] for s in training}
    eval_ids = {s["scenario_sha256"] for s in evaluation}
    calibration_ids = {s["scenario_sha256"] for s in schedule["calibration_specs"]}
    if (len(train_ids) != 64 or len(eval_ids) != 16 or len(calibration_ids) != 4
            or train_ids & eval_ids or calibration_ids & (train_ids | eval_ids)):
        raise ValueError("Training/validation scenario families overlap or repeat")
    return {"schedule_sha256": digest(schedule), **deepcopy(schedule["counts"])}


def validate_evaluation_specs(specs):
    expected = pilot_schedule()["evaluation_specs"]
    if canonical(specs) != canonical(expected):
        raise ValueError("The complete fixed 16-scenario, two-opponent, two-seat panel is required")
    return digest(specs)


def training_round(schedule, round_index):
    validate_schedule(schedule)
    if type(round_index) is not int or round_index not in (1, 2, 3, 4):
        raise ValueError("Invalid retained optimizer round")
    return deepcopy(schedule["training"][round_index - 1])
