"""Independent orderbook games scheduled into a shared action-policy callback.

This coordinator has no model or provider dependency. A callback receives only
the same per-player decision views as a scalar collector; omniscient snapshots
are retained separately for replay. Batching here proves callback scheduling,
not that a callback's implementation performs a batched neural forward.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import random

from selfplay.arena.orderbook_v2 import OrderBookEnvV2


SEED_RANGES = {"calibration": (280_000_000, 290_000_000),
               "train": (290_000_000, 300_000_000),
               "eval": (300_000_000, 310_000_000)}
ENV_KEYS = ("max_rounds", "background_count", "background_ttl",
            "background_cash", "background_inventory", "fee")
KIND = "orderbook_throughput_v1_cohort"


def canonical(value):
    # Normalize integer account keys as JSON does, including after persistence.
    normalized = json.loads(json.dumps(value, allow_nan=False))
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _same(actual, expected, message):
    if canonical(actual) != canonical(expected):
        raise ValueError(message)


def _seed(kind, episode_id, turn, player):
    return int(digest(["orderbook-throughput-v1", kind, episode_id, turn, player])[:15], 16)


def _environment(spec):
    split, seed = spec["split"], spec["seed"]
    if (split not in SEED_RANGES or type(seed) is not int
            or not SEED_RANGES[split][0] <= seed < SEED_RANGES[split][1]):
        raise ValueError("Scenario seed is outside its declared throughput split")
    config = spec["configuration"]
    env = OrderBookEnvV2(seed, regime="eval" if split == "eval" else "train",
                         **{key: config[key] for key in ENV_KEYS})
    _same(env.configuration(), config, "Environment configuration changed")
    return env


def _scenario_fingerprint(env):
    initial = deepcopy(env.snapshot())
    initial.pop("seed")
    initial["configuration"].pop("regime")
    initial["metrics"].pop("regime")
    return digest({"initial_state": initial, "signal_noise": env.signal_noise,
                   "value_spread": env.value_spread})


def cohort_specs(cohort_index, episodes=4, *, split="train", **env_options):
    """Allocate disjoint seed blocks with full causal scenario fingerprints.

    Within-cohort freshness is validated here. A future prepared study must also
    compare these fingerprints with its prior-scenario registry; different
    numeric seeds alone do not establish cross-study freshness.
    """
    if (split not in SEED_RANGES or type(cohort_index) is not int or cohort_index < 1
            or type(episodes) is not int or not 4 <= episodes <= 4096 or episodes % 2
            or set(env_options) - set(ENV_KEYS)):
        raise ValueError("Invalid throughput cohort schedule")
    first = SEED_RANGES[split][0] + (cohort_index - 1) * 4096
    if first + episodes > SEED_RANGES[split][1]:
        raise ValueError("Cohort exceeds its reserved seed range")
    specs = []
    for index in range(episodes):
        env = OrderBookEnvV2(first + index, regime="eval" if split == "eval" else "train",
                            **env_options)
        fingerprint = _scenario_fingerprint(env)
        specs.append({"episode_id": f"orderbook-throughput-v1-{split}-c{cohort_index}-{index}",
                      "environment": "market", "split": split, "seed": first + index,
                      "configuration": env.configuration(), "learner_seats": [index % 2],
                      "scenario_sha256": fingerprint,
                      "initial_state_sha256": digest(env.snapshot()),
                      "scenario_family_id": "orderbook-v2:" + fingerprint})
    return specs


def _validate_specs(specs):
    if not isinstance(specs, list) or not specs:
        raise ValueError("A nonempty scenario schedule is required")
    identifiers, families, seeds, splits, seats = set(), set(), set(), set(), [0, 0]
    try:
        for spec in specs:
            if (spec["environment"] != "market" or spec["learner_seats"] not in ([0], [1])
                    or type(spec["learner_seats"][0]) is not int):
                raise ValueError("One explicit strategic learner seat is required")
            env = _environment(spec)
            fingerprint = _scenario_fingerprint(env)
            if (spec["scenario_sha256"] != fingerprint
                    or spec["initial_state_sha256"] != digest(env.snapshot())
                    or spec["scenario_family_id"] != "orderbook-v2:" + fingerprint):
                raise ValueError("Scenario identity differs from full initial state")
            identifier = spec["episode_id"]
            if (not isinstance(identifier, str) or not identifier or identifier in identifiers
                    or fingerprint in families or spec["seed"] in seeds):
                raise ValueError("Duplicate episode, causal scenario, or scenario seed")
            identifiers.add(identifier); families.add(fingerprint); seeds.add(spec["seed"])
            splits.add(spec["split"]); seats[spec["learner_seats"][0]] += 1
    except (KeyError, TypeError) as error:
        raise ValueError("Malformed scenario specification") from error
    if len(splits) != 1 or min(seats) < 2:
        raise ValueError("Two independent scenarios per seat in one split are required")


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


def _bindings(current, historical):
    _validate_binding(current); _validate_binding(historical)
    if current["base_identity"] != historical["base_identity"] or historical["version"] > current["version"]:
        raise ValueError("Historical opponent identity/version differs")
    if current["version"] == historical["version"]:
        _same(current, historical, "Same-version opponent checkpoint bytes differ")


def _request(env, spec, player):
    observation = deepcopy(env.observation(player))
    observation["role_count"] = 2
    actions = deepcopy(env.legal_actions(player))
    menu_seed = _seed("menu", spec["episode_id"], env.turn, player)
    random.Random(menu_seed).shuffle(actions)
    return {"episode_id": spec["episode_id"], "environment": "market",
            "scenario_family_id": spec["scenario_family_id"], "turn": env.turn,
            "player": player, "observation": observation, "actions": actions,
            "menu_seed": menu_seed,
            "sample_seed": _seed("action", spec["episode_id"], env.turn, player)}


def _decision_key(row):
    if (not isinstance(row, dict) or not isinstance(row.get("episode_id"), str)
            or type(row.get("turn")) is not int or row["turn"] < 0
            or type(row.get("player")) is not int or row["player"] not in (0, 1)):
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


def _choose_batch(callback, requests, binding):
    rows = callback(deepcopy(requests), deepcopy(binding))
    if not isinstance(rows, list) or len(rows) != len(requests):
        raise ValueError("Exactly one raw result per requested decision is required")
    expected = {_decision_key(request): request for request in requests}
    if len(expected) != len(requests):
        raise ValueError("Duplicate requested decision")
    found = {}
    for row in rows:
        key = _decision_key(row)
        if key not in expected or key in found:
            raise ValueError("Unknown or duplicate policy result")
        _check_draw(row, expected[key], binding)
        found[key] = deepcopy(row)
    if set(found) != set(expected):
        raise ValueError("Missing policy result")
    return found


def _seal(cohort):
    return {"kind": "orderbook_throughput_v1_cohort_seal",
            **{key + "_sha256": digest(cohort[key]) for key in
               ("specs", "episodes", "behavior_binding", "opponent_binding",
                "schedule", "collection_batches", "collection_counters")}}


def _counters(batches, episodes):
    sizes = [len(batch["decisions"]) for batch in batches]
    games = [len({decision[0] for decision in batch["decisions"]}) for batch in batches]
    return {"policy_calls": len(batches), "decisions": sum(sizes),
            "learner_decisions": sum(len(e["transitions"]) for e in episodes),
            "opponent_decisions": sum(len(e["opponent_transitions"]) for e in episodes),
            "environment_steps": sum(len(e["events"]) for e in episodes),
            "batch_sizes": sizes, "games_per_batch": games,
            "max_batch_size_observed": max(sizes, default=0),
            "cross_game_batches": sum(n > 1 for n in games)}


def _ready_batches(pending, order, seats, current, historical, limit):
    groups = {}
    # Prefer different games before the second seat of any game. Even B=2 can
    # therefore combine independent games when their checkpoint bindings match.
    for player in (0, 1):
        for identifier in order:
            if identifier not in pending:
                continue
            binding = current if player == seats[identifier] else historical
            group = groups.setdefault(canonical(binding), {"binding": binding, "requests": []})
            group["requests"].append(pending[identifier][player])
    for group in groups.values():
        for offset in range(0, len(group["requests"]), limit):
            yield group["requests"][offset:offset + limit], group["binding"]


def _batch_record(requests, binding):
    return {"binding_sha256": digest(binding),
            "decisions": [list(_decision_key(request)) for request in requests],
            "requests_sha256": digest(requests)}


def collect_cohort(specs, choose_many, behavior_binding, opponent_binding=None, *,
                   max_batch_size=32, game_order=None):
    """Batch ready decisions by binding, then apply both simultaneous actions.

    ``choose_many(requests, binding)`` (or an object's ``choose_many``/``choose``)
    returns full action records. Returned rows may be reordered but must match
    exactly one requested (episode_id, turn, player). Requests and bindings are
    defensive copies. ``game_order`` is a permutation of episode IDs and affects
    scheduling only; output episodes retain specification order.
    """
    specs, current = deepcopy(specs), deepcopy(behavior_binding)
    historical = deepcopy(current if opponent_binding is None else opponent_binding)
    _bindings(current, historical); _validate_specs(specs)
    if type(max_batch_size) is not int or max_batch_size < 1:
        raise ValueError("max_batch_size must be a positive integer")
    identifiers = [spec["episode_id"] for spec in specs]
    order = identifiers if game_order is None else deepcopy(game_order)
    if (not isinstance(order, list) or len(order) != len(identifiers)
            or any(not isinstance(value, str) for value in order)
            or set(order) != set(identifiers)):
        raise ValueError("game_order must be an exact permutation of episode IDs")
    callback = getattr(choose_many, "choose_many", None) or getattr(choose_many, "choose", None) or choose_many
    if not callable(callback):
        raise ValueError("A callable action policy is required")
    states = {}
    for spec in specs:
        env = _environment(spec)
        states[spec["episode_id"]] = {"env": env, "spec": spec,
                                      "initial": env.snapshot(), "events": [], "rows": [[], []]}
    batches = []
    seats = {spec["episode_id"]: spec["learner_seats"][0] for spec in specs}
    while any(not state["env"].done for state in states.values()):
        pending = {}
        # Capture both views before any game's round is advanced. No selected
        # action, opponent private signal, future flow, or terminal value is fed
        # into another request.
        for identifier in order:
            state = states[identifier]
            if state["env"].done:
                continue
            requests = [_request(state["env"], state["spec"], player) for player in (0, 1)]
            pending[identifier] = requests
        selected = {}
        for chunk, binding in _ready_batches(pending, order, seats, current, historical, max_batch_size):
            selected.update(_choose_batch(callback, chunk, binding))
            batches.append(_batch_record(chunk, binding))
        for identifier in order:
            if identifier not in pending:
                continue
            state, requests = states[identifier], pending[identifier]
            draws = [selected[_decision_key(request)] for request in requests]
            state["env"].step({player: deepcopy(draws[player]["action"]) for player in (0, 1)})
            state["events"].append({"requests": requests, "draws": draws,
                                    "after": state["env"].snapshot()})
            for player in (0, 1):
                state["rows"][player].append(draws[player])
    episodes = []
    for spec in specs:
        state, seat = states[spec["episode_id"]], spec["learner_seats"][0]
        returns = state["env"].returns()
        episodes.append({**{key: deepcopy(spec[key]) for key in
                            ("episode_id", "environment", "scenario_family_id", "learner_seats")},
                         "returns": returns, "behavior_binding": deepcopy(current),
                         "opponent_binding": deepcopy(historical), "initial_state": state["initial"],
                         "final_state": state["env"].snapshot(), "events": state["events"],
                         "transitions": [{**row, "terminal_return": returns[seat]}
                                         for row in state["rows"][seat]],
                         "opponent_transitions": [{**row, "terminal_return": returns[1-seat]}
                                                  for row in state["rows"][1-seat]]})
    cohort = {"kind": KIND, "specs": specs, "behavior_binding": current,
              "opponent_binding": historical, "episodes": episodes,
              "schedule": {"game_order": order, "max_batch_size": max_batch_size},
              "collection_batches": batches, "collection_counters": _counters(batches, episodes)}
    cohort["seal"] = _seal(cohort)
    verify_cohort(cohort)
    return cohort


def verify_cohort(cohort, expected_seal_sha256=None):
    """Replay saved game evidence without calling a policy or rerunning sampling."""
    if cohort["kind"] != KIND:
        raise ValueError("Wrong throughput cohort schema")
    _same(cohort["seal"], _seal(cohort), "Cohort bytes changed after sealing")
    if expected_seal_sha256 is not None and digest(cohort["seal"]) != expected_seal_sha256:
        raise ValueError("Cohort differs from externally committed seal")
    current, historical = cohort["behavior_binding"], cohort["opponent_binding"]
    _bindings(current, historical)
    specs, episodes = cohort["specs"], cohort["episodes"]
    _validate_specs(specs)
    if len(specs) != len(episodes):
        raise ValueError("Incomplete prescribed episodes")
    order, limit = cohort["schedule"]["game_order"], cohort["schedule"]["max_batch_size"]
    identifiers = [spec["episode_id"] for spec in specs]
    if (type(limit) is not int or limit < 1 or not isinstance(order, list)
            or len(order) != len(identifiers) or any(not isinstance(value, str) for value in order)
            or set(order) != set(identifiers)):
        raise ValueError("Invalid saved collection schedule")
    decisions = {}
    for spec, episode in zip(specs, episodes, strict=True):
        for key in ("episode_id", "environment", "scenario_family_id", "learner_seats"):
            _same(episode[key], spec[key], "Episode differs from prescribed scenario")
        _same(episode["behavior_binding"], current, "Mixed learner behavior versions")
        _same(episode["opponent_binding"], historical, "Mixed opponent versions")
        env, seat, raw = _environment(spec), spec["learner_seats"][0], [[], []]
        _same(episode["initial_state"], env.snapshot(), "Initial replay state changed")
        for event in episode["events"]:
            if env.done or len(event["requests"]) != 2 or len(event["draws"]) != 2:
                raise ValueError("Invalid simultaneous action-event coverage")
            for player in (0, 1):
                request = _request(env, spec, player)
                binding = current if player == seat else historical
                _same(event["requests"][player], request, "Policy view or per-game RNG seed changed")
                _check_draw(event["draws"][player], request, binding)
                raw[player].append(event["draws"][player])
                decisions[_decision_key(request)] = (request, binding)
            env.step({player: deepcopy(event["draws"][player]["action"]) for player in (0, 1)})
            _same(event["after"], env.snapshot(), "Step replay state changed")
        if not env.done:
            raise ValueError("Incomplete game cannot become a completed cohort")
        _same(episode["final_state"], env.snapshot(), "Terminal replay state changed")
        _same(episode["returns"], env.returns(), "Own terminal reward changed")
        for player, field in ((seat, "transitions"), (1-seat, "opponent_transitions")):
            _same(episode[field], [{**row, "terminal_return": env.returns()[player]} for row in raw[player]],
                  "Learner/archive rows differ from original actor draws")
    seen = set()
    for batch in cohort["collection_batches"]:
        keys = batch["decisions"]
        if not keys or len(keys) > cohort["schedule"]["max_batch_size"]:
            raise ValueError("Invalid collection batch size")
        requests = []
        for value in keys:
            key = tuple(value)
            if key in seen or key not in decisions:
                raise ValueError("Missing, duplicate, or unknown batched decision")
            seen.add(key)
            request, binding = decisions[key]
            if batch["binding_sha256"] != digest(binding):
                raise ValueError("Batch mixed checkpoint bindings")
            requests.append(request)
        if batch["requests_sha256"] != digest(requests):
            raise ValueError("Batch request order or contents changed")
    if seen != set(decisions):
        raise ValueError("A decision is missing from collection batches")
    expected_batches = []
    seats = {spec["episode_id"]: spec["learner_seats"][0] for spec in specs}
    for turn in range(max(len(episode["events"]) for episode in episodes)):
        pending = {identifier: [decisions[(identifier, turn, player)][0] for player in (0, 1)]
                   for identifier in identifiers if (identifier, turn, 0) in decisions}
        expected_batches.extend(_batch_record(chunk, binding) for chunk, binding in
                                _ready_batches(pending, order, seats, current, historical, limit))
    _same(cohort["collection_batches"], expected_batches,
          "Recorded batches do not follow the simultaneous-game schedule")
    _same(cohort["collection_counters"], _counters(cohort["collection_batches"], episodes),
          "Collection counters differ from saved decisions")
    return {"episodes": len(episodes),
            "learner_actions": cohort["collection_counters"]["learner_decisions"],
            "opponent_actions": cohort["collection_counters"]["opponent_decisions"],
            "seal_sha256": digest(cohort["seal"]), "neural_execution_verified": False}
