"""Batched current-current self-play and fixed bot panels with replay evidence.

Only public decision views reach the policy. Initial/final simulator states and
one compact causal frame per completed round are retained separately. This
module never loads a model, launches a worker, or retries a draw.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import math
from pathlib import Path, PurePosixPath
import random

from selfplay.orderbook_screen import bot_action
from .prompt import PREPARED_KEYS, validate_public_request
from .schedule import (
    BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, DEVELOPMENT_VERSIONS, FINAL_VERSIONS,
    UPDATES, SEATS, canonical, digest, environment, validate_evaluation_specs, validate_training_specs,
)

REPLAY_SCHEMA = "initial-final-and-completed-round-frames-v1"


def replay_snapshot(env):
    """Omniscient completed-round frame, never a policy input.

    Static configuration, profiles and the pre-sampled execution schedule are
    bound by the initial state. The full final state binds every cumulative
    history. A frame retains the new public/private round-start views, submitted
    intentions, execution events and trades exactly once, plus current account
    and order state. Repeating the entire growing history every turn would make
    64-round replay evidence quadratic in episode length.
    """
    if env.turn < 1 or len(env._rounds) != env.turn or len(env._activity) != env.turn:
        raise ValueError("Replay frame requires one fully committed completed round")
    return {"kind": "orderbook_selfplay_v5_replay_frame_v1",
            "game": env.name, "turn": env.turn, "done": env.done,
            "accounts": {p: asdict(account) for p, account in env._accounts.items()},
            "background_states": {p: env._background_private(p) for p in env.background_ids},
            "orders": [asdict(order) for order in env._orders],
            "completed_round": deepcopy(env._rounds[-1]),
            "public_activity_delta": deepcopy(env._activity[-1]),
            "metrics": env.metrics()}

def source_identity():
    """Causal simulator, collector, fixed-bot and public-interface source bytes."""
    root = Path(__file__).resolve().parents[2]
    names = ("selfplay/arena/orderbook_v3.py", "selfplay/arena/market.py",
             "selfplay/orderbook_screen.py", "selfplay/orderbook_selfplay_v5/schedule.py",
             "selfplay/orderbook_selfplay_v5/experiment.py", "selfplay/orderbook_selfplay_v5/prompt.py")
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}

def _identical_json_tree(actual, expected, depth=0):
    """Sufficient proof of canonical equality without serializing two trees.

    Only exact builtin, finite JSON values are accepted by this fast path.
    Different mapping order, persisted string keys, tuple/list normalization,
    subclasses and unusual inputs fall back to the unchanged canonical codec.
    In particular Python's ``True == 1 == 1.0`` and signed zero are not evidence
    of identical JSON. Bounded integers/depth keep codec errors observable.
    """
    kind = type(actual)
    if depth > 100 or kind is not type(expected):
        return False
    if kind in (str, bool, type(None)):
        return actual == expected
    if kind is int:
        return -(2**63) <= actual < 2**63 and actual == expected
    if kind is float:
        return (math.isfinite(actual) and math.isfinite(expected)
                and actual.hex() == expected.hex())
    if kind in (list, tuple):
        return (len(actual) == len(expected)
                and all(_identical_json_tree(a, b, depth+1) for a, b in zip(actual, expected)))
    if kind is dict:
        return (len(actual) == len(expected)
                and all(type(ak) in (str, int, float, bool, type(None))
                        and _identical_json_tree(ak, bk, depth+1)
                        and _identical_json_tree(av, bv, depth+1)
                        for (ak, av), (bk, bv) in zip(actual.items(), expected.items())))
    return False


def _same(actual, expected, message):
    if not _identical_json_tree(actual, expected) and canonical(actual) != canonical(expected):
        raise ValueError(message)



def _validate_binding(binding):
    if (not isinstance(binding, dict)
            or set(binding) != {"checkpoint_id", "version", "adapter_sha256", "base_identity"}
            or type(binding["version"]) is not int or binding["version"] < 0
            or binding["checkpoint_id"] != ("base" if binding["version"] == 0
                                             else f"cycle{binding['version']}")
            or not isinstance(binding["base_identity"], dict)):
        raise ValueError("Invalid immutable checkpoint binding")
    value = binding["adapter_sha256"]
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Invalid adapter byte hash")



def _decision_key(row):
    if (not isinstance(row, dict) or not isinstance(row.get("episode_id"), str)
            or type(row.get("turn")) is not int or row["turn"] < 0
            or type(row.get("player")) is not int or row["player"] not in SEATS):
        raise ValueError("Malformed decision identity")
    return row["episode_id"], row["turn"], row["player"]



def _check_draw(row, request, binding):
    if not isinstance(row, dict) or "terminal_return" in row:
        raise ValueError("Policy returned a non-record or a terminal reward")
    for key, value in request.items():
        _same(row.get(key), value, "Policy changed its requested decision view")
    _same(row.get("checkpoint"), binding, "Action used an incorrect checkpoint")
    if (type(row.get("policy_version")) is not int or row["policy_version"] != binding["version"]
            or row.get("actor_snapshot_sha256") != binding["adapter_sha256"]
            or row.get("thinking") is not False):
        raise ValueError("Action checkpoint provenance differs")
    pick, values = row.get("action_index"), row.get("old_log_probs")
    if (type(pick) is not int or not 0 <= pick < len(request["actions"])
            or not isinstance(values, list) or len(values) != len(request["actions"])
            or any(type(value) not in (int, float) or not math.isfinite(value) or value > 0
                   for value in values)
            or abs(sum(math.exp(value) for value in values) - 1) > 1e-5
            or type(row.get("old_log_prob")) not in (int, float)
            or row["old_log_prob"] != values[pick]):
        raise ValueError("Malformed original action probability vector")
    _same(row.get("action"), request["actions"][pick], "Sampled action differs from exact menu")



def _batch_record(requests, binding):
    return {"binding_sha256": digest(binding),
            "decisions": [list(_decision_key(request)) for request in requests],
            "requests_sha256": digest(requests)}



def _seed(kind, episode_id, turn, player):
    return int(digest(["orderbook-selfplay-v5", kind, episode_id, turn, player])[:15], 16)


def _request(env, spec, player):
    observation = deepcopy(env.observation(player))
    if observation.get("role_count") != len(SEATS):
        raise ValueError("Exactly four public strategic seats required")
    actions = deepcopy(env.legal_actions(player))
    menu_seed = _seed("menu", spec["episode_id"], env.turn, player)
    random.Random(menu_seed).shuffle(actions)
    request = {"episode_id": spec["episode_id"], "environment": "market",
            "scenario_family_id": spec["scenario_family_id"], "turn": env.turn,
            "player": player, "observation": observation, "actions": actions,
            "menu_seed": menu_seed,
            "sample_seed": _seed("action", spec["episode_id"], env.turn, player)}
    validate_public_request(request)
    return request


def _bot(request, name):
    view = {"observation": deepcopy(request["observation"]),
            "legal_actions": deepcopy(request["actions"])}
    return bot_action(name, view, random.Random(_seed("fixed-bot-" + name,
        request["episode_id"], request["turn"], request["player"])))


def _diagnostics(env, snapshots):
    metrics = env.metrics()
    profits = [{"background": 0, "strategic": 0} for _ in SEATS]
    quantities = [{"background": 0, "strategic": 0} for _ in SEATS]
    counts = [{"background": 0, "strategic": 0} for _ in SEATS]
    for trade in env._trades:
        for player, other, direction in ((trade["buyer"], trade["seller"], 1),
                                         (trade["seller"], trade["buyer"], -1)):
            if player in SEATS:
                category = "strategic" if other in SEATS else "background"
                profits[player][category] += (direction * (env._terminal_value - trade["price"])
                                              - env.fee) * trade["quantity"]
                quantities[player][category] += trade["quantity"]
                counts[player][category] += 1
    if [sum(row.values()) for row in profits] != metrics["absolute_pnl"]:
        raise ValueError("Counterparty profit attribution differs from settlement")
    inventory = [[snapshot["accounts"].get(p, snapshot["accounts"].get(str(p)))["inventory"]
                  for p in SEATS] for snapshot in snapshots]
    return {"metrics": metrics, "pnl_by_counterparty": profits,
            "filled_units_by_counterparty": quantities, "fill_count_by_counterparty": counts,
            "round_boundary_inventory": inventory,
            "max_inventory_change": [max(abs(row[p] - env.INITIAL_INVENTORY)
                                          for row in inventory) for p in SEATS]}


def _native_batch(rows, requests, binding, test_double):
    if not isinstance(rows, list) or len(rows) != len(requests):
        raise ValueError("Exactly one unmodified result per decision is required")
    expected = {_decision_key(request): request for request in requests}
    found = {}
    for row in rows:
        key = _decision_key(row)
        if key not in expected or key in found:
            raise ValueError("Unknown or duplicate draw; no repair or retry")
        _check_draw(row, expected[key], binding)
        found[key] = deepcopy(row)
    ordered = [found[_decision_key(request)] for request in requests]
    if test_double:
        return found
    prepared = []
    for row, request in zip(ordered, requests, strict=True):
        if not PREPARED_KEYS <= row.keys():
            raise ValueError("Native prompt/token provenance is required")
        candidate = {**request, **{key: row[key] for key in PREPARED_KEYS}}
        tokens = row["input_ids"]
        if (not isinstance(tokens, list) or not tokens
                or any(type(token) is not int or token < 0 for token in tokens)
                or row["input_ids_sha256"] != digest(tokens)
                or row["menu_sha256"] != digest(request["actions"])
                or row["public_observation_sha256"] != digest(request["observation"])
                or not isinstance(row["prompt_contract_sha256"], str)
                or len(row["prompt_contract_sha256"]) != 64
                or not isinstance(row["prompt"], str) or not isinstance(row["rendered_prompt"], str)
                or row["prompt_sha256"] != hashlib.sha256(row["prompt"].encode()).hexdigest()
                or row["base_identity"] != binding["base_identity"]
                or not isinstance(row.get("score_report_sha256"), str)
                or len(row["score_report_sha256"]) != 64
                or not isinstance(row.get("action_label"), str)
                or type(row.get("action_token_id")) is not int):
            raise ValueError("Malformed native token/action provenance")
        prepared.append(candidate)
    geometry = None
    for index, row in enumerate(ordered):
        plan = row.get("execution_batch")
        if not isinstance(plan, dict):
            raise ValueError("Missing native physical batch plan")
        unsigned = {k: v for k, v in plan.items() if k != "plan_sha256"}
        b, width = plan.get("physical_batch_size"), plan.get("token_width")
        if (type(b) is not int or not 1 <= b <= 64 or type(width) is not int or not 1 <= width <= 4096
                or plan.get("plan_sha256") != digest(unsigned)):
            raise ValueError("Invalid native physical batch geometry")
        current_geometry = (b, width, plan.get("contract_sha256"))
        if geometry is not None and current_geometry != geometry:
            raise ValueError("Native physical geometry changed inside one call")
        geometry = current_geometry
        start = (index // b) * b
        chunk = prepared[start:start+b]
        if (plan.get("batch_index") != index // b or plan.get("start") != start
                or plan.get("active_count") != len(chunk) or row.get("batch_row_index") != index - start
                or plan.get("request_sha256s") != [digest(value) for value in chunk]
                or plan.get("input_lengths") != [len(value["input_ids"]) for value in chunk]
                or any(value["throughput_contract_sha256"] != plan.get("contract_sha256") for value in chunk)
                or any(len(value["input_ids"]) > width for value in chunk)):
            raise ValueError("Native batch membership differs from the exact callback order")
    return found


def validate_stopping_receipt(receipt, completed):
    """A final panel may only follow a published, non-performance stopping rule."""
    if (type(completed) is not int or not 0 <= completed <= UPDATES
            or not isinstance(receipt, dict) or receipt.get("kind") != "orderbook_selfplay_v5_training_stop"
            or receipt.get("completed_training_updates") != completed
            or receipt.get("target_updates") != UPDATES
            or receipt.get("checkpoint_selection") is not False
            or receipt.get("training_may_resume") is not False
            or receipt.get("latest_checkpoint_version") != completed
            or receipt.get("reason") not in ("target_reached", "resource_cutoff")):
        raise ValueError("A durable resource-or-target stopping receipt is required")
    if receipt["reason"] == "target_reached" and completed != UPDATES:
        raise ValueError("Target completion requires all 256 updates")
    for key in ("checked_unix", "training_cutoff_unix", "hard_deadline_unix",
                "next_cycle_reserve_seconds", "evaluation_reserve_seconds"):
        value = receipt.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid stopping clock or reserve")
    for key in ("analysis_reserve_seconds", "cleanup_reserve_seconds"):
        value = receipt.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid explicit analysis or cleanup reserve")
    if (receipt["training_cutoff_unix"] + receipt["evaluation_reserve_seconds"]
            + receipt["analysis_reserve_seconds"] + receipt["cleanup_reserve_seconds"]
            > receipt["hard_deadline_unix"] + 1e-6):
        raise ValueError("Final evaluation, analysis and cleanup reserves must precede the hard deadline")
    if receipt["reason"] == "resource_cutoff" and (
            completed >= UPDATES or receipt["checked_unix"] + receipt["next_cycle_reserve_seconds"]
            < receipt["training_cutoff_unix"]):
        raise ValueError("Resource stopping requires insufficient time for the next complete cycle")
    return digest(receipt)


def _access(panel, version, completed, stopping_receipt=None):
    if type(completed) is not int or not 0 <= completed <= UPDATES:
        raise ValueError("Invalid completed retained-update count")
    if panel == "final":
        validate_stopping_receipt(stopping_receipt, completed)
        if version not in (0, completed):
            raise ValueError("Final panel uses only the base and latest stopped checkpoint")
    elif panel == "development":
        if version not in DEVELOPMENT_VERSIONS or completed < version:
            raise ValueError("Checkpoint is not an available fixed development endpoint")
    elif panel == "calibration":
        if version != 0 or completed != 0:
            raise ValueError("Evaluation calibration uses only the initial base checkpoint")
    else:
        raise ValueError("Unknown evaluation panel")


def _seal(payload):
    return {"kind": "orderbook_selfplay_v5_collection_seal",
            "payload_sha256": digest({k: v for k, v in payload.items() if k != "seal"})}


def _counters(batches, episodes, training):
    sizes = [len(batch["decisions"]) for batch in batches]
    games = [len({decision[0] for decision in batch["decisions"]}) for batch in batches]
    return {"policy_calls": len(batches), "native_decisions": sum(sizes),
            "learner_decisions": sum(sizes) if training else 0,
            "candidate_decisions": 0 if training else sum(sizes),
            "scripted_bot_decisions": 0 if training else (len(SEATS)-1)*sum(len(e["events"]) for e in episodes),
            "environment_steps": sum(len(e["events"]) for e in episodes),
            "batch_sizes": sizes, "games_per_batch": games,
            "max_batch_size_observed": max(sizes, default=0),
            "cross_game_batches": sum(n > 1 for n in games)}


def _record(spec, binding, env, initial, events, training):
    diagnostics = _diagnostics(env, [initial] + [event["after"] for event in events])
    result = {"episode_id": spec["episode_id"], "environment": "market", "spec": deepcopy(spec),
              "scenario_family_id": spec["scenario_family_id"], "learner_seats": spec["learner_seats"],
              "pnl": diagnostics["metrics"]["absolute_pnl"], "returns": env.returns(),
              "behavior_binding": deepcopy(binding), "opponent_binding": deepcopy(binding) if training else None,
              "initial_state": initial, "final_state": env.snapshot(), "events": events,
              "diagnostics": diagnostics}
    if training:
        result["transitions"] = [{**draw, "terminal_return": result["returns"][draw["player"]]}
                                 for event in events for draw in event["draws"]]
    else:
        seat = spec["learner_seats"][0]
        result.update({"learner_seat": seat, "opponent": spec["opponent"],
                       "candidate_pnl": result["pnl"][seat], "reward": result["returns"][seat],
                       "native_rows": [event["candidate_draw"] for event in events]})
    return result


def _collect(specs, policy, binding, *, training, panel, completed_training_updates, stopping_receipt,
             max_batch_size, game_order, journal, prefix, allow_test_doubles):
    specs, binding = deepcopy(specs), deepcopy(binding)
    _validate_binding(binding)
    if type(allow_test_doubles) is not bool:
        raise ValueError("Explicit test-double flag required")
    if training:
        stage = validate_training_specs(specs)
        expected = stage["index"] - 1 if stage["split"] == "train" else 0
        if binding["version"] != expected:
            raise ValueError("Fresh cohort must use its predeclared current checkpoint")
    else:
        validate_evaluation_specs(specs, panel)
        _access(panel, binding["version"], completed_training_updates, stopping_receipt)
    if type(max_batch_size) is not int or not 1 <= max_batch_size <= 64:
        raise ValueError("Callback batch size must be 1..64")
    if journal is None and not allow_test_doubles:
        raise ValueError("Native collection requires a durable exclusive-write journal")
    path = PurePosixPath(prefix)
    if not prefix or path.is_absolute() or ".." in path.parts or str(path) == ".":
        raise ValueError("Collection prefix must be a relative journal directory")
    identifiers = [spec["episode_id"] for spec in specs]
    order = identifiers if game_order is None else deepcopy(game_order)
    if not isinstance(order, list) or len(order) != len(identifiers) or set(order) != set(identifiers):
        raise ValueError("Game order must be an exact scenario permutation")
    callback = getattr(policy, "choose_many", None) or getattr(policy, "choose", None) or policy
    if not callable(callback):
        raise ValueError("A batched decision callback is required")
    if journal:
        journal.intent(prefix + "/collection-intent.json", "orderbook_selfplay_v5_collection_intent",
                       {"specs_sha256": digest(specs), "binding": binding, "training": training,
                        "panel": panel, "completed_training_updates": completed_training_updates,
                        "stopping_receipt": stopping_receipt,
                        "max_batch_size": max_batch_size, "game_order": order})
    states = {}
    for i, spec in enumerate(specs):
        env = environment(spec)
        states[spec["episode_id"]] = {"env": env, "spec": spec, "initial": env.snapshot(), "events": [], "index": i}
        if journal:
            journal.write(prefix + f"/games/{i:03d}/initial.json", {"spec": spec, "state": env.snapshot()})
    batches = []
    while any(not state["env"].done for state in states.values()):
        if journal:
            journal.admit()
        pending = {identifier: [_request(states[identifier]["env"], states[identifier]["spec"], p) for p in SEATS]
                   for identifier in order if not states[identifier]["env"].done}
        # All four simultaneous views are captured before any action is applied.
        ready = ([pending[identifier][p] for p in SEATS for identifier in order if identifier in pending]
                 if training else [pending[identifier][states[identifier]["spec"]["learner_seats"][0]]
                                   for identifier in order if identifier in pending])
        selected = {}
        for offset in range(0, len(ready), max_batch_size):
            chunk = ready[offset:offset+max_batch_size]
            batch_prefix = prefix + f"/batches/{len(batches):05d}"
            intent = None
            if journal:
                journal.admit()
                intent = journal.intent(batch_prefix + "-intent.json", "orderbook_selfplay_v5_native_draw_intent",
                                        {"requests": chunk, "checkpoint_binding": binding})
            raw = callback(deepcopy(chunk), deepcopy(binding))
            # Save unaltered return before inspecting it. Failure is terminal.
            if journal:
                journal.write(batch_prefix + "-raw.json", {"intent_sha256": intent, "rows": raw})
            selected.update(_native_batch(raw, chunk, binding, allow_test_doubles))
            batches.append(_batch_record(chunk, binding))
        for identifier in order:
            if identifier not in pending:
                continue
            state, requests = states[identifier], pending[identifier]
            if training:
                draws = [selected[_decision_key(request)] for request in requests]
                actions = {p: deepcopy(draws[p]["action"]) for p in SEATS}
                event = {"requests": requests, "draws": draws}
            else:
                seat = state["spec"]["learner_seats"][0]
                draw = selected[_decision_key(requests[seat])]
                others = {p: _bot(requests[p], state["spec"]["opponent"]) for p in SEATS if p != seat}
                actions = {seat: deepcopy(draw["action"]), **others}
                event = {"requests": requests, "candidate_draw": draw, "bot_actions": deepcopy(others)}
            state["env"].step(actions)
            event["after"] = replay_snapshot(state["env"])
            if journal:
                journal.write(prefix + f"/games/{state['index']:03d}/turn-{len(state['events']):02d}.json", event)
            state["events"].append(event)
    episodes = [_record(spec, binding, states[spec["episode_id"]]["env"], states[spec["episode_id"]]["initial"],
                        states[spec["episode_id"]]["events"], training) for spec in specs]
    result = {"kind": "orderbook_selfplay_v5_" + ("training_cohort" if training else "evaluation_panel"),
              "replay_schema": REPLAY_SCHEMA,
              "source_sha256": source_identity(),
              "split": specs[0]["split"], "panel": panel, "completed_training_updates": completed_training_updates,
              "stopping_receipt": deepcopy(stopping_receipt),
              "specs": specs, "behavior_binding": binding, "opponent_binding": deepcopy(binding) if training else None,
              "episodes": episodes, "schedule": {"game_order": order, "max_batch_size": max_batch_size},
              "collection_batches": batches, "collection_counters": _counters(batches, episodes, training),
              "evidence": "scripted_test_double" if allow_test_doubles else "saved_native_policy",
              "native_cuda_reexecuted_by_replay": False}
    result["seal"] = _seal(result)
    if journal:
        journal.write(prefix + "/collection.json", result)
    verification = _verify(result, training)
    if journal:
        journal.write(prefix + "/replay-verification.json", verification)
    return result


def collect_training_cohort(specs, policy, binding, *, max_batch_size=8, game_order=None,
                            journal=None, prefix="training", allow_test_doubles=False):
    return _collect(specs, policy, binding, training=True, panel=None, completed_training_updates=binding["version"],
                    stopping_receipt=None,
                    max_batch_size=max_batch_size, game_order=game_order, journal=journal, prefix=prefix,
                    allow_test_doubles=allow_test_doubles)


def collect_evaluation_panel(specs, policy, binding, *, panel="development", completed_training_updates=0,
                             stopping_receipt=None, max_batch_size=8, game_order=None, journal=None,
                             prefix="evaluation", allow_test_doubles=False):
    return _collect(specs, policy, binding, training=False, panel=panel, completed_training_updates=completed_training_updates,
                    stopping_receipt=stopping_receipt,
                    max_batch_size=max_batch_size, game_order=game_order, journal=journal, prefix=prefix,
                    allow_test_doubles=allow_test_doubles)


def _verify(result, training, expected_seal_sha256=None):
    if result.get("kind") != "orderbook_selfplay_v5_" + ("training_cohort" if training else "evaluation_panel"):
        raise ValueError("Wrong collection schema")
    if result.get("replay_schema") != REPLAY_SCHEMA:
        raise ValueError("Wrong causal replay frame schema")
    _same(result.get("source_sha256"), source_identity(), "Causal simulator/collector/public-interface source changed")
    _same(result["seal"], _seal(result), "Collection differs from its seal")
    if expected_seal_sha256 is not None and digest(result["seal"]) != expected_seal_sha256:
        raise ValueError("Collection differs from externally committed seal")
    binding, specs = result["behavior_binding"], result["specs"]
    _validate_binding(binding)
    if training:
        stage = validate_training_specs(specs)
        if binding["version"] != (stage["index"]-1 if stage["split"] == "train" else 0):
            raise ValueError("Training version differs from fixed schedule")
        _same(result["opponent_binding"], binding, "All four seats must use the same current policy")
        if result["completed_training_updates"] != binding["version"] or result["panel"] is not None:
            raise ValueError("Training completion/version metadata differs")
    else:
        validate_evaluation_specs(specs, result["panel"])
        _access(result["panel"], binding["version"], result["completed_training_updates"], result.get("stopping_receipt"))
        if result["opponent_binding"] is not None:
            raise ValueError("Evaluation opponent must be the fixed bot")
    if result["split"] != specs[0]["split"] or len(result["episodes"]) != len(specs):
        raise ValueError("Incomplete or mismatched collection")
    test_double = result.get("evidence") == "scripted_test_double"
    if not test_double and result.get("evidence") != "saved_native_policy":
        raise ValueError("Unknown evidence provenance")
    expected_rows, requests_by_key = {}, {}
    for spec, record in zip(specs, result["episodes"], strict=True):
        env = environment(spec)
        initial = env.snapshot()
        _same(record["initial_state"], initial, "Initial state differs")
        for event in record["events"]:
            if env.done:
                raise ValueError("Extra events after terminal state")
            requests = [_request(env, spec, player) for player in SEATS]
            _same(event["requests"], requests, "Four simultaneous private views differ from replay")
            if training:
                draws = event["draws"]
                if not isinstance(draws, list) or len(draws) != len(SEATS):
                    raise ValueError("All four current-policy actions are required")
                chosen = list(zip(requests, draws, strict=True))
                actions = {p: deepcopy(draws[p]["action"]) for p in SEATS}
            else:
                seat = spec["learner_seats"][0]
                draw = event["candidate_draw"]
                others = {p: _bot(requests[p], spec["opponent"]) for p in SEATS if p != seat}
                _same(event["bot_actions"], others, "Fixed three-bot actions differ")
                chosen = [(requests[seat], draw)]
                actions = {seat: deepcopy(draw["action"]), **others}
            for request, draw in chosen:
                _check_draw(draw, request, binding)
                key = _decision_key(request)
                requests_by_key[key] = request
                expected_rows[key] = draw
            env.step(actions)
            _same(event["after"], replay_snapshot(env), "Game replay differs")
        if not env.done:
            raise ValueError("Incomplete game trajectory")
        _same(record, _record(spec, binding, env, initial, record["events"], training), "Terminal metrics/rows differ")
    order, limit = result["schedule"]["game_order"], result["schedule"]["max_batch_size"]
    identifiers = [spec["episode_id"] for spec in specs]
    if (not isinstance(order, list) or len(order) != len(identifiers) or set(order) != set(identifiers)
            or type(limit) is not int or not 1 <= limit <= 64):
        raise ValueError("Invalid recorded callback schedule")
    seats = {spec["episode_id"]: spec["learner_seats"][0] for spec in specs}
    batches = []
    for turn in range(specs[0]["configuration"]["max_rounds"]):
        keys = ([(identifier, turn, p) for p in SEATS for identifier in order] if training else
                [(identifier, turn, seats[identifier]) for identifier in order])
        for offset in range(0, len(keys), limit):
            chunk = keys[offset:offset+limit]
            requests = [requests_by_key[key] for key in chunk]
            _native_batch([expected_rows[key] for key in chunk], requests, binding, test_double)
            batches.append(_batch_record(requests, binding))
    _same(result["collection_batches"], batches, "Callback scheduling differs")
    _same(result["collection_counters"], _counters(batches, result["episodes"], training), "Counters differ")
    return {"kind": "orderbook_selfplay_v5_replay_verification", "passed": True,
            "episodes": len(specs), "decisions": len(expected_rows), "collection_sha256": digest(result),
            "evidence": result["evidence"], "cuda_likelihood_validation_performed": False,
            "native_categorical_sampling_reexecuted": False}


def verify_training_cohort(cohort, expected_seal_sha256=None):
    return _verify(cohort, True, expected_seal_sha256)


def verify_evaluation_panel(panel, expected_seal_sha256=None):
    return _verify(panel, False, expected_seal_sha256)


def paired_cluster_estimate(differences):
    """Fixed percentile bootstrap over scenario means, not individual games."""
    if not isinstance(differences, list) or not differences or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in differences):
        raise ValueError("Finite paired scenario-cluster differences required")
    rng = random.Random(BOOTSTRAP_SEED)
    n = len(differences)
    values = sorted(sum(differences[rng.randrange(n)] for _ in range(n))/n
                    for _ in range(BOOTSTRAP_REPLICATES))
    def quantile(p):
        index = (len(values)-1)*p
        lo = int(index)
        return values[lo] + (values[min(lo+1, len(values)-1)] - values[lo])*(index-lo)
    return {"mean_difference": sum(differences)/n, "interval_95": [quantile(.025), quantile(.975)],
            "scenario_clusters": n, "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED, "resampling_unit": "scenario_family",
            "interval_method": "percentile, linearly interpolated quantiles"}


def compare_panels(base, final, *, allow_test_doubles=False):
    """Compare predeclared checkpoints; development intervals are descriptive."""
    verify_evaluation_panel(base); verify_evaluation_panel(final)
    if (base["panel"] != final["panel"] or base["panel"] not in ("development", "final")
            or base["behavior_binding"]["version"] != 0
            or final["behavior_binding"]["version"] not in
               ((final["completed_training_updates"],) if base["panel"] == "final" else DEVELOPMENT_VERSIONS[1:])
            or base["behavior_binding"]["base_identity"] != final["behavior_binding"]["base_identity"]
            or (not allow_test_doubles and any(p["evidence"] != "saved_native_policy" for p in (base, final)))):
        raise ValueError("Only predeclared paired checkpoints and panels are allowed")
    if base["panel"] == "final":
        _same(base["stopping_receipt"], final["stopping_receipt"], "Paired final stopping receipts differ")
        if base["completed_training_updates"] != final["completed_training_updates"]:
            raise ValueError("Paired final training endpoints differ")
    _same(base["specs"], final["specs"], "Paired evaluation scenarios differ")
    groups = {}
    for before, after in zip(base["episodes"], final["episodes"], strict=True):
        groups.setdefault(before["scenario_family_id"], []).append(after["candidate_pnl"] - before["candidate_pnl"])
    if any(len(rows) != 8 for rows in groups.values()):
        raise ValueError("Each scenario must include both three-bot lineups and all four candidate seats")
    estimate = paired_cluster_estimate([sum(groups[key])/8 for key in sorted(groups)])
    fixture = any(panel["evidence"] != "saved_native_policy" for panel in (base, final))
    def summary(panel):
        rows = panel["episodes"]
        quantities = {key: sum(e["diagnostics"]["filled_units_by_counterparty"][e["learner_seat"]][key] for e in rows)
                      for key in ("background", "strategic")}
        profits = {key: sum(e["diagnostics"]["pnl_by_counterparty"][e["learner_seat"]][key] for e in rows)/len(rows)
                   for key in ("background", "strategic")}
        return {"checkpoint_version": panel["behavior_binding"]["version"], "games": len(rows),
                "mean_simulated_profit_per_game": sum(e["candidate_pnl"] for e in rows)/len(rows),
                "filled_units_by_counterparty": quantities, "mean_profit_by_counterparty": profits,
                "games_with_fills_by_counterparty": {key: sum(e["diagnostics"]["filled_units_by_counterparty"][e["learner_seat"]][key] > 0 for e in rows) for key in quantities}}
    return {"kind": "orderbook_selfplay_v5_stopped_endpoint_comparison", "panel": base["panel"],
            "test_double_execution": fixture,
            "evidence": "scripted_test_double" if fixture else "saved_native_policy",
            "primary": base["panel"] == "final", "base_collection_sha256": digest(base),
            "target_updates": UPDATES, "reached_updates": final["behavior_binding"]["version"],
            "fixed_256_update_endpoint_complete": final["behavior_binding"]["version"] == UPDATES,
            "checkpoint_selection": False,
            "final_collection_sha256": digest(final), "base": summary(base), "final": summary(final),
            "paired_scenario_cluster_estimate": estimate,
            "improvement_established_on_fixed_panel": not fixture and base["panel"] == "final" and estimate["interval_95"][0] > 0,
            "development_is_descriptive": base["panel"] == "development",
            "limits": ["Single training run; interval excludes training-seed uncertainty.",
                       "Development panel was repeatedly inspected and is descriptive.",
                       "Fixed simulated opponents and scenario distribution only; no external generalization claim.",
                       "Without a matched non-self-play training control, this does not isolate a causal benefit of self-play."]}
