"""Durable paired economic endpoints for the developmental SFT control.

The caller supplies a checkpoint-bound actor and an exclusive-write Journal.
Every native actor response is saved before validation. CPU bots use only their
declared observation and menu; omniscient states are replay evidence only.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import PurePosixPath
import random

from ..arena_mixed_scalar.cuda_policy import validate_binding
from ..orderbook_rollouts import _check_draw, _same
from ..arena.orderbook_v2 import OrderBookEnvV2
from ..orderbook_screen import scenario_fingerprint
from .diagnostics import make_request, _seed, digest
from ..orderbook_screen import bot_action
from .protocol import schedule, STEPS

EVALUATION_VERSIONS = (0, STEPS)


def economic_specs(seeds):
    """The fixed 16 fresh families, each evaluated with both candidate seats."""
    expected = schedule()['seeds']['economics']
    if not isinstance(seeds, list) or seeds != expected or any(type(s) is not int for s in seeds):
        raise ValueError('Exact predeclared economic seed panel required')
    specs, seen = [], set()
    for seed in seeds:
        env = OrderBookEnvV2(seed, regime='eval', max_rounds=8)
        initial = env.snapshot(); fingerprint = scenario_fingerprint(initial)
        if fingerprint in seen:
            raise ValueError('Economic panel repeats a causal scenario')
        seen.add(fingerprint)
        for seat in (0, 1):
            specs.append({'episode_id':f'orderbook-learning-v1-economics-{seed}-seat{seat}',
                'environment':'market', 'split':'economics', 'seed':seed,
                'configuration':env.configuration(), 'learner_seats':[seat], 'opponent':'random',
                'scenario_sha256':fingerprint, 'initial_state_sha256':digest(initial),
                'scenario_family_id':'orderbook-learning-v1:'+fingerprint})
    return specs


def _environment(spec):
    env = OrderBookEnvV2(spec['seed'], regime='eval', max_rounds=8)
    _same(env.configuration(), spec['configuration'], 'Economic environment configuration differs')
    if (digest(env.snapshot()) != spec['initial_state_sha256']
            or scenario_fingerprint(env.snapshot()) != spec['scenario_sha256']):
        raise ValueError('Economic scenario identity differs')
    return env


def _request(env, spec, player):
    return make_request(env, split='economics', family_id=spec['scenario_family_id'],
                        episode_id=spec['episode_id'], player=player)


def _bot(request, name):
    # Reset from this decision's paired seed rather than consuming a mutable
    # stream whose position could depend on the candidate's prior decisions.
    view = {"observation": deepcopy(request["observation"]),
            "legal_actions": deepcopy(request["actions"])}
    rng = random.Random(_seed("fixed-bot-" + name, request["episode_id"],
                              request["turn"], request["player"]))
    return bot_action(name, view, rng)


def _diagnostics(env, snapshots):
    metrics = env.metrics()
    attribution = [{"background": 0, "other_player": 0} for _ in (0, 1)]
    for trade in env._trades:
        for player, other, direction in ((trade["buyer"], trade["seller"], 1),
                                         (trade["seller"], trade["buyer"], -1)):
            if player in (0, 1):
                counterparty = "other_player" if other in (0, 1) else "background"
                attribution[player][counterparty] += (
                    direction * (env._terminal_value - trade["price"]) - env.fee
                ) * trade["quantity"]
    if [sum(a.values()) for a in attribution] != metrics["absolute_pnl"]:
        raise ValueError("Profit attribution differs from terminal account wealth")
    inventory = [[snapshot["accounts"].get(p, snapshot["accounts"].get(str(p)))["inventory"]
                  for p in (0, 1)] for snapshot in snapshots]
    return {"metrics": metrics, "pnl_by_counterparty": attribution,
            "round_boundary_inventory": inventory,
            "max_inventory_change": [max(abs(row[p] - env.INITIAL_INVENTORY)
                                         for row in inventory) for p in (0, 1)]}


def _record(spec, binding, env, initial, events, native_rows):
    seat = spec["learner_seats"][0]
    final = env.snapshot()
    diagnostics = _diagnostics(env, [initial] + [e["after"] for e in events])
    return {"kind": "orderbook_learning_v1_economic_game", "spec": deepcopy(spec),
            "scenario_family_id": spec["scenario_family_id"],
            "learner_seat": seat, "opponent": spec["opponent"],
            "checkpoint_binding": deepcopy(binding), "policy_version": binding["version"],
            "pnl": diagnostics["metrics"]["absolute_pnl"][seat],
            "reward": env.returns()[seat], "returns": env.returns(),
            "initial_state": initial, "final_state": final, "events": events,
            "native_rows": native_rows, "diagnostics": diagnostics}


def collect_economic_games(decide, checkpoint_binding, seeds, journal, prefix):
    """Collect 32 games/256 actor decisions, preserving native raw before checks.

    ``decide([request], binding)`` is the bound actor's native choose interface.
    This collector never selects, regenerates, repairs, or resamples its result.
    A failure leaves the immutable intent and any returned raw evidence in place.
    Prefix reuse fails through the journal's exclusive write contract.
    """
    validate_binding(checkpoint_binding)
    if checkpoint_binding["version"] not in EVALUATION_VERSIONS:
        raise ValueError("Checkpoint is not a predeclared evaluation endpoint")
    specs = economic_specs(seeds)
    specs_sha = digest(specs)
    path = PurePosixPath(prefix)
    if not prefix or path.is_absolute() or ".." in path.parts or "." == str(path) or str(path) != prefix:
        raise ValueError("Evaluation journal prefix must be a relative run directory")
    journal.intent(prefix + "/collection-intent.json", "orderbook_learning_v1_economic_intent",
                   {"specs_sha256": specs_sha, "checkpoint_binding": checkpoint_binding})
    records = []
    for index, spec in enumerate(specs):
        journal.admit()
        env = _environment(spec)
        initial, events, native_rows = env.snapshot(), [], []
        seat = spec["learner_seats"][0]
        episode_prefix = prefix + f"/games/{index:03d}"
        journal.write(episode_prefix + "/initial.json", {"spec": spec, "state": initial})
        while not env.done:
            journal.admit()
            requests = [_request(env, spec, player) for player in (0, 1)]
            turn_prefix = episode_prefix + f"/turn-{env.turn:02d}"
            intent = journal.intent(turn_prefix + "-intent.json", "orderbook_learning_v1_economic_draw_intent",
                                    {"request": requests[seat], "checkpoint_binding": checkpoint_binding})
            raw = decide([deepcopy(requests[seat])], deepcopy(checkpoint_binding))
            # Save exactly what the actor returned before inspecting or copying
            # fields. A malformed/ambiguous response must not be retried.
            journal.write(turn_prefix + "-raw.json", {"intent_sha256": intent, "rows": raw})
            if not isinstance(raw, list) or len(raw) != 1:
                raise ValueError("Evaluation actor must return exactly one native row")
            _check_draw(raw[0], requests[seat], checkpoint_binding)
            row = deepcopy(raw[0])
            other_action = _bot(requests[1 - seat], spec["opponent"])
            actions = {seat: deepcopy(row["action"]), 1 - seat: other_action}
            env.step(actions)
            event = {"requests": requests, "candidate_draw": row,
                     "bot_action": deepcopy(other_action), "after": env.snapshot()}
            journal.write(turn_prefix + "-step.json", event)
            events.append(event); native_rows.append(row)
        record = _record(spec, checkpoint_binding, env, initial, events, native_rows)
        journal.write(episode_prefix + "/completed.json", record)
        records.append(record)
    journal.write(prefix + "/records.json", records)
    verification = verify_economic_games(records, checkpoint_binding, seeds)
    journal.write(prefix + "/replay-verification.json", verification)
    journal.write(prefix + "/seal.json", {"kind": "orderbook_learning_v1_economic_seal",
                  "specs_sha256": specs_sha, "checkpoint_binding": checkpoint_binding,
                  "records_sha256": digest(records)})
    return records


def verify_economic_games(records, checkpoint_binding, seeds, expected_records_sha256=None):
    validate_binding(checkpoint_binding)
    if checkpoint_binding["version"] not in EVALUATION_VERSIONS:
        raise ValueError("Unexpected evaluation checkpoint")
    specs = economic_specs(seeds)
    if not isinstance(records, list) or len(records) != len(specs):
        raise ValueError("Incomplete fixed evaluation panel")
    if expected_records_sha256 is not None and digest(records) != expected_records_sha256:
        raise ValueError("Evaluation differs from externally committed records")
    for spec, record in zip(specs, records, strict=True):
        _same(record["spec"], spec, "Evaluation scenario/order differs")
        env = _environment(spec); initial = env.snapshot()
        _same(record["initial_state"], initial, "Evaluation initial replay differs")
        seat = spec["learner_seats"][0]
        events, native = [], []
        for event in record["events"]:
            if env.done:
                raise ValueError("Evaluation has extra decision events")
            requests = [_request(env, spec, player) for player in (0, 1)]
            _same(event["requests"], requests, "Evaluation simultaneous views differ")
            _check_draw(event["candidate_draw"], requests[seat], checkpoint_binding)
            other_action = _bot(requests[1 - seat], spec["opponent"])
            _same(event["bot_action"], other_action, "Fixed opponent action differs")
            env.step({seat: deepcopy(event["candidate_draw"]["action"]), 1 - seat: other_action})
            _same(event["after"], env.snapshot(), "Evaluation step replay differs")
            events.append(event); native.append(event["candidate_draw"])
        if not env.done:
            raise ValueError("Evaluation episode is incomplete")
        expected = _record(spec, checkpoint_binding, env, initial, events, native)
        _same(record, expected, "Evaluation summary/raw rows differ from replay")
    return {"kind": "orderbook_learning_v1_economic_replay", "episodes": len(records),
            "candidate_decisions": sum(len(r["native_rows"]) for r in records),
            "scenario_count": len({r["scenario_family_id"] for r in records}),
            "records_sha256": digest(records), "cuda_likelihood_validation_performed": False}
