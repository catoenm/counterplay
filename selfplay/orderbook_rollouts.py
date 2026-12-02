"""CPU-testable orderbook rollout records for the unchanged scalar action policy.

Callables receive public/private player views only. This module neither loads a
model nor trains it, and an in-memory seal is not a CUDA admission or run journal.
Historical opponent draws are evidence, never learner training transitions.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import random

from .arena.orderbook_v2 import OrderBookEnvV2
from .arena_mixed_scalar.cuda_policy import cohort_rows, validate_binding


SEED_RANGES = {"calibration": (120_000_000, 121_000_000),
               "train": (121_000_000, 122_000_000),
               "eval": (122_000_000, 123_000_000)}
ENV_KEYS = ("max_rounds", "background_count", "background_ttl",
            "background_cash", "background_inventory", "fee")


def canonical(value):
    # Snapshot account dictionaries use integer IDs. Normalize keys before
    # sorting so their order remains identical after JSON persistence.
    normalized = json.loads(json.dumps(value, allow_nan=False))
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _same(a, b, message):
    if canonical(a) != canonical(b):
        raise ValueError(message)


def _seed(kind, episode_id, turn, player):
    return int(digest(["orderbook-v2", kind, episode_id, turn, player])[:15], 16)


def _environment(spec):
    split, seed = spec["split"], spec["seed"]
    if split not in SEED_RANGES or type(seed) is not int or not SEED_RANGES[split][0] <= seed < SEED_RANGES[split][1]:
        raise ValueError("Scenario seed is outside its declared split")
    config = spec["configuration"]
    env = OrderBookEnvV2(seed, regime="eval" if split == "eval" else "train",
                         **{k: config[k] for k in ENV_KEYS})
    _same(env.configuration(), config, "Environment configuration changed")
    return env


def _scenario_fingerprint(env):
    """Hash causal state, not seed or split labels that guarantee uniqueness."""
    initial = deepcopy(env.snapshot())
    initial.pop("seed")
    initial["configuration"].pop("regime")
    initial["metrics"].pop("regime")
    # These affect the disclosed prior/noise model even if realized hidden
    # values happen to coincide between generator regimes.
    return digest({"initial_state": initial, "signal_noise": env.signal_noise,
                   "value_spread": env.value_spread})


def cohort_specs(cohort_index, episodes=4, *, split="train", **env_options):
    """Reserve disjoint seed blocks across cohorts and independent seat scenarios."""
    if (split not in SEED_RANGES or type(cohort_index) is not int or cohort_index < 1
            or type(episodes) is not int or not 4 <= episodes <= 4096 or episodes % 2
            or set(env_options) - set(ENV_KEYS)):
        raise ValueError("Invalid cohort schedule")
    first = SEED_RANGES[split][0] + (cohort_index - 1) * 4096
    if first + episodes > SEED_RANGES[split][1]:
        raise ValueError("Cohort exceeds its reserved seed range")
    specs = []
    for i in range(episodes):
        env = OrderBookEnvV2(first + i, regime="eval" if split == "eval" else "train", **env_options)
        fingerprint = _scenario_fingerprint(env)
        specs.append({"episode_id": f"orderbook-v2-{split}-c{cohort_index}-{i}",
                      "environment": "market", "split": split, "seed": first + i,
                      "configuration": env.configuration(), "learner_seats": [i % 2],
                      "scenario_sha256": fingerprint,
                      "initial_state_sha256": digest(env.snapshot()),
                      "scenario_family_id": "orderbook-v2:" + fingerprint})
    return specs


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


def _check_draw(row, request, binding):
    if not isinstance(row, dict) or "terminal_return" in row:
        raise ValueError("Policy returned a non-record")
    for k, value in request.items():
        _same(row.get(k), value, "Policy changed its requested decision view")
    _same(row.get("checkpoint"), binding, "Action used an incorrect checkpoint")
    if (row.get("policy_version") != binding["version"]
            or row.get("actor_snapshot_sha256") != binding["adapter_sha256"]
            or row.get("thinking") is not False):
        raise ValueError("Action checkpoint provenance differs")
    pick, values = row.get("action_index"), row.get("old_log_probs")
    if (type(pick) is not int or not 0 <= pick < len(request["actions"])
            or not isinstance(values, list) or len(values) != len(request["actions"])
            or any(type(v) not in (int, float) or not math.isfinite(v) or v > 0 for v in values)
            or abs(sum(math.exp(v) for v in values) - 1) > 1e-5
            or row.get("old_log_prob") != values[pick]):
        raise ValueError("Malformed original action probability vector")
    _same(row.get("action"), request["actions"][pick], "Sampled action differs from menu")
    # Token IDs, actual neural likelihoods, and native categorical RNG draws are
    # checked by the unchanged CUDA policy gate, not fabricated by this adapter.


def _choose(policy, request, binding):
    call = policy.choose if hasattr(policy, "choose") else policy
    rows = call([deepcopy(request)], deepcopy(binding))
    if not isinstance(rows, list) or len(rows) != 1:
        raise ValueError("One raw policy row is required per decision")
    _check_draw(rows[0], request, binding)
    return deepcopy(rows[0])


def _seal(cohort):
    return {"kind": "orderbook_v2_cohort_seal", "behavior_binding": cohort["behavior_binding"],
            "opponent_binding": cohort["opponent_binding"],
            "specs_sha256": digest(cohort["specs"]),
            "episodes_sha256": digest(cohort["episodes"])}


def _bindings(current, historical):
    validate_binding(current); validate_binding(historical)
    if current["base_identity"] != historical["base_identity"] or historical["version"] > current["version"]:
        raise ValueError("Historical opponent identity/version differs")
    if current["version"] == historical["version"]:
        _same(current, historical, "Same-version opponent checkpoint bytes differ")


def collect_cohort(specs, learner_policy, behavior_binding, opponent_policy, opponent_binding):
    """Collect one synchronous cohort; both actors stay at their bound snapshots."""
    _bindings(behavior_binding, opponent_binding)
    # Validate every scenario and role before invoking either policy.
    _validate_specs(specs)
    episodes = []
    for spec in specs:
        env = _environment(spec); seat = spec["learner_seats"][0]
        initial = env.snapshot(); events = []; learner_rows = []; opponent_rows = []
        while not env.done:
            requests = [_request(env, spec, p) for p in (0, 1)]
            rows = [_choose(learner_policy if p == seat else opponent_policy, requests[p],
                            behavior_binding if p == seat else opponent_binding) for p in (0, 1)]
            env.step({p: deepcopy(rows[p]["action"]) for p in (0, 1)})
            events.append({"requests": requests, "draws": rows, "after": env.snapshot()})
            learner_rows.append(rows[seat]); opponent_rows.append(rows[1-seat])
        returns = env.returns()
        episodes.append({"episode_id": spec["episode_id"], "environment": "market",
                         "scenario_family_id": spec["scenario_family_id"],
                         "learner_seats": list(spec["learner_seats"]), "returns": returns,
                         "behavior_binding": deepcopy(behavior_binding),
                         "opponent_binding": deepcopy(opponent_binding),
                         "initial_state": initial, "final_state": env.snapshot(), "events": events,
                         "transitions": [{**r, "terminal_return": returns[seat]} for r in learner_rows],
                         "opponent_transitions": [{**r, "terminal_return": returns[1-seat]} for r in opponent_rows]})
    cohort = {"kind": "orderbook_v2_synchronous_cohort", "specs": deepcopy(specs),
              "behavior_binding": deepcopy(behavior_binding), "opponent_binding": deepcopy(opponent_binding),
              "episodes": episodes}
    cohort["seal"] = _seal(cohort)
    verify_cohort(cohort)
    return cohort


def _validate_specs(specs):
    if not isinstance(specs, list) or not specs:
        raise ValueError("A nonempty scenario schedule is required")
    identifiers, families, seats, seeds = set(), set(), [0, 0], set()
    for spec in specs:
        if (spec["environment"] != "market" or spec["learner_seats"] not in ([0], [1])
                or type(spec["learner_seats"][0]) is not int):
            raise ValueError("One explicit strategic learner seat is required")
        env = _environment(spec); fingerprint = _scenario_fingerprint(env)
        if (spec["scenario_sha256"] != fingerprint
                or spec["initial_state_sha256"] != digest(env.snapshot())
                or spec["scenario_family_id"] != "orderbook-v2:" + fingerprint):
            raise ValueError("Scenario identity differs from full initial state")
        if (not isinstance(spec["episode_id"], str) or not spec["episode_id"]
                or spec["episode_id"] in identifiers or fingerprint in families or spec["seed"] in seeds):
            raise ValueError("Duplicate episode, scenario family, or scenario seed")
        identifiers.add(spec["episode_id"]); families.add(fingerprint); seeds.add(spec["seed"])
        seats[spec["learner_seats"][0]] += 1
    if (min(seats) < 2 or len({s["split"] for s in specs}) != 1
            or len({canonical(s["configuration"]) for s in specs}) != 1):
        raise ValueError("Two independent scenarios per seat in one split are required")


def verify_cohort(cohort, expected_seal_sha256=None):
    """Replay all views and actions and bind final learner rows to original draws."""
    if cohort["kind"] != "orderbook_v2_synchronous_cohort":
        raise ValueError("Wrong cohort schema")
    _same(cohort["seal"], _seal(cohort), "Cohort bytes changed after sealing")
    if expected_seal_sha256 is not None and digest(cohort["seal"]) != expected_seal_sha256:
        raise ValueError("Cohort differs from externally committed seal")
    current, historical = cohort["behavior_binding"], cohort["opponent_binding"]
    _bindings(current, historical)
    specs, episodes = cohort["specs"], cohort["episodes"]
    _validate_specs(specs)
    if len(specs) != len(episodes):
        raise ValueError("Incomplete prescribed episodes")
    for spec, episode in zip(specs, episodes, strict=True):
        for key in ("episode_id", "environment", "scenario_family_id", "learner_seats"):
            _same(episode[key], spec[key], "Episode differs from prescribed scenario")
        _same(episode["behavior_binding"], current, "Mixed learner behavior versions")
        _same(episode["opponent_binding"], historical, "Mixed opponent versions")
        env = _environment(spec); seat = spec["learner_seats"][0]; raw = [[], []]
        _same(episode["initial_state"], env.snapshot(), "Initial replay state changed")
        for event in episode["events"]:
            if env.done or len(event["requests"]) != 2 or len(event["draws"]) != 2:
                raise ValueError("Invalid action-event coverage")
            for p in (0, 1):
                request = _request(env, spec, p)
                _same(event["requests"][p], request, "Policy view or deterministic seed changed")
                _check_draw(event["draws"][p], request, current if p == seat else historical)
                raw[p].append(event["draws"][p])
            env.step({p: deepcopy(event["draws"][p]["action"]) for p in (0, 1)})
            _same(event["after"], env.snapshot(), "Step replay state changed")
        if not env.done:
            raise ValueError("Incomplete episode cannot become training data")
        _same(episode["final_state"], env.snapshot(), "Terminal replay state changed")
        _same(episode["returns"], env.returns(), "Own terminal reward changed")
        for p, field in ((seat, "transitions"), (1-seat, "opponent_transitions")):
            expected = [{**r, "terminal_return": env.returns()[p]} for r in raw[p]]
            _same(episode[field], expected, "Training/archive rows differ from original actor draws")
    rows = cohort_rows(episodes, {"market": 1.0})
    return {"episodes": len(episodes), "learner_actions": len(rows),
            "opponent_actions": sum(len(e["opponent_transitions"]) for e in episodes),
            "seal_sha256": digest(cohort["seal"]), "cuda_admission_performed": False}


def learner_episodes(cohort, expected_seal_sha256):
    """Return verified episodes; the policy consumes their learner transitions only."""
    verify_cohort(cohort, expected_seal_sha256)
    if any(s["split"] != "train" for s in cohort["specs"]):
        raise ValueError("Calibration/evaluation episodes cannot become training data")
    return deepcopy(cohort["episodes"])
