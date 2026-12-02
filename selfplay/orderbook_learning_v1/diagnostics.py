"""Fresh CPU-only examples and semantic action diagnostics for learning v1.

Dataset generation executes scripted policies only. Neural scoring and training
are deliberately absent. A teacher target is a visible-information heuristic,
not an optimal action or a realized-profit label. Full simulator state lives in
the separate ``evidence`` list and must never be passed to a policy.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import random

from ..arena.orderbook_v2 import OrderBookEnvV2
from ..orderbook_screen import bot_action, scenario_fingerprint


SEED_RANGES = {
    "sft_train": (160_000_000, 161_000_000),
    "diagnostic": (161_000_000, 162_000_000),
    "validation": (162_000_000, 163_000_000),
    "test": (163_000_000, 164_000_000),
    "calibration": (164_000_000, 165_000_000),
    "economics": (165_000_000, 166_000_000),
}
OBSERVATION_KEYS = {
    "game", "player", "round", "rounds_remaining", "rules", "private_signal",
    "account", "book", "own_orders", "recent_trades", "role_count",
}
BEHAVIOR_PAIRS = (("random", "random"), ("signal", "random"),
                  ("random", "signal"), ("signal", "signal"))
EDGE_CAVEAT = (
    "Quoted edge uses the scripted bot's clipped private-signal estimate. "
    "It is not realized profit or proof that an order loses money; signals "
    "are noisy and execution can improve on the limit price."
)


def canonical(value):
    normalized = json.loads(json.dumps(value, allow_nan=False))
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _seed(*parts):
    return int(digest(["orderbook-learning-v1", *parts])[:15], 16)


def _menu(request):
    if not isinstance(request, dict) or not isinstance(request.get("observation"), dict):
        raise ValueError("A visible observation and action menu are required")
    obs = request["observation"]
    if set(obs) != OBSERVATION_KEYS or obs.get("game") != "orderbook_v2":
        raise ValueError("Unexpected observation fields or environment")
    actions = request.get("actions")
    if (not isinstance(actions, list) or not actions
            or len({canonical(a) for a in actions}) != len(actions)):
        raise ValueError("A nonempty unique legal-action menu is required")
    for action in actions:
        if not isinstance(action, dict) or action.get("type") not in {"hold", "cancel", "limit"}:
            raise ValueError("Unknown semantic action")
        if action["type"] == "limit":
            if (set(action) != {"type", "side", "price", "quantity"}
                    or action["side"] not in {"buy", "sell"}
                    or type(action["price"]) is not int
                    or type(action["quantity"]) is not int or action["quantity"] < 1):
                raise ValueError("Invalid limit action")
        elif set(action) != {"type"}:
            raise ValueError("Unexpected action fields")
    if {"type": "hold"} not in actions:
        raise ValueError("The legal menu must contain hold")
    return actions


def _action_order(action):
    """Restore the environment's semantic tie order after label permutations."""
    if action["type"] == "hold":
        return (0, 0, 0, 0)
    if action["type"] == "cancel":
        return (1, 0, 0, 0)
    return (2, int(action["side"] == "sell"), action["price"], action["quantity"])


def signal_target(request):
    """Choose by visible economics with a label-independent tie convention."""
    actions = _menu(request)
    ordered = sorted(deepcopy(actions), key=_action_order)
    view = {"observation": deepcopy(request["observation"]), "legal_actions": ordered}
    target = bot_action("signal", view, random.Random(0))
    if target not in actions:
        raise ValueError("Scripted teacher chose an unavailable action")
    return deepcopy(target)


def quoted_edge(request, action):
    """Return the visible-signal quote diagnostic, or None for hold/cancel."""
    actions = _menu(request)
    if action not in actions:
        raise ValueError("Action must belong to this observation's legal menu")
    if action["type"] != "limit":
        return None
    obs = request["observation"]
    lower, upper = obs["rules"]["value_prior"]
    estimate = max(lower, min(upper, obs["private_signal"]))
    fee = obs["rules"]["fee_per_unit_per_side"]
    return ((estimate - action["price"] if action["side"] == "buy"
             else action["price"] - estimate) - fee)


def make_request(env, *, split, family_id, episode_id, player):
    """Build an actor-compatible request from one policy-visible view only."""
    if split not in SEED_RANGES or player not in (0, 1) or type(player) is not int or env.done:
        raise ValueError("A declared split and a live strategic player are required")
    observation = deepcopy(env.observation(player))
    observation["role_count"] = 2
    actions = deepcopy(env.legal_actions(player))
    menu_seed = _seed("menu", episode_id, env.turn, player)
    random.Random(menu_seed).shuffle(actions)
    request = {"episode_id": episode_id, "environment": "market",
               "scenario_family_id": family_id, "turn": env.turn, "player": player,
               "observation": observation, "actions": actions, "menu_seed": menu_seed,
               "sample_seed": _seed("action", episode_id, env.turn, player)}
    _menu(request)
    return request


def build_dataset(seeds, *, split, max_rounds=8, behavior="mixed"):
    """Return fresh supervised rows and separately stored simulator evidence.

    Each scenario supplies both seats at every round. Rows and seats from a
    scenario are correlated; independent sample counts are scenario counts.
    ``mixed`` cycles four predeclared scripted policy pairs across sorted seeds.
    No model performance, success filtering, or hidden value selects examples.
    """
    if split not in SEED_RANGES or behavior not in {"mixed", "random", "signal"}:
        raise ValueError("Unknown split or scripted behavior")
    if not isinstance(seeds, (list, tuple)) or not seeds:
        raise ValueError("Explicit nonempty scenario seeds are required")
    low, high = SEED_RANGES[split]
    if (any(type(s) is not int or not low <= s < high for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Duplicate seed or seed outside its split's fresh namespace")
    rows, evidence, seen_families = [], [], set()
    for index, seed in enumerate(sorted(seeds)):
        env = OrderBookEnvV2(seed, regime="train" if split == "sft_train" else "eval",
                            max_rounds=max_rounds)
        initial = env.snapshot()
        family = "orderbook-learning-v1:" + scenario_fingerprint(initial)
        if family in seen_families:
            raise ValueError("Different seeds produced the same causal scenario")
        seen_families.add(family)
        episode = f"orderbook-learning-v1-{split}-{seed}"
        policies = BEHAVIOR_PAIRS[index % len(BEHAVIOR_PAIRS)] if behavior == "mixed" else (behavior, behavior)
        events = []
        while not env.done:
            requests = [make_request(env, split=split, family_id=family,
                                     episode_id=episode, player=p) for p in (0, 1)]
            actions, example_ids = {}, []
            for player, request in enumerate(requests):
                example_id = f"{episode}:turn{env.turn}:seat{player}"
                target = signal_target(request)
                row = {"example_id": example_id, "split": split,
                       "scenario_family_id": family, "request": deepcopy(request),
                       "target_action": target, "target_index": request["actions"].index(target),
                       "target_kind": "visible_signal_heuristic", "request_sha256": digest(request)}
                rows.append(row); example_ids.append(example_id)
                if policies[player] == "signal":
                    actions[player] = deepcopy(target)
                else:
                    actions[player] = bot_action("random", {
                        "observation": deepcopy(request["observation"]),
                        "legal_actions": deepcopy(request["actions"])},
                        random.Random(_seed("scripted-behavior", episode, env.turn, player)))
            env.step(actions)
            events.append({"example_ids": example_ids, "scripted_actions": deepcopy(actions),
                           "after": env.snapshot()})
        evidence.append({"seed": seed, "split": split, "scenario_family_id": family,
                         "episode_id": episode, "behavior_policies": list(policies),
                         "initial_state": initial, "events": events,
                         "final_state": env.snapshot()})
    manifest = {"kind": "orderbook_learning_v1_scripted_dataset", "split": split,
                "seeds": sorted(seeds), "seed_range": list(SEED_RANGES[split]),
                "max_rounds": max_rounds, "behavior": behavior,
                "scenario_count": len(seeds), "decision_count": len(rows),
                "target_kind": "visible_signal_heuristic", "hidden_state_in_policy_requests": False,
                "model_calls": 0, "provider_calls": 0, "optimizer_steps": 0,
                "sampling_unit": "scenario; seats and turns are not independent replicates",
                "edge_caveat": EDGE_CAVEAT, "rows_sha256": digest(rows),
                "evidence_sha256": digest(evidence)}
    result = {"manifest": manifest, "rows": rows, "evidence": evidence}
    validate_dataset(result)
    return result


def validate_dataset(dataset):
    """Check row/target/seal consistency without model or simulator execution."""
    meta, rows, evidence = dataset["manifest"], dataset["rows"], dataset["evidence"]
    split = meta["split"]
    if split not in SEED_RANGES or not rows or not evidence:
        raise ValueError("Missing dataset rows or split")
    if meta["rows_sha256"] != digest(rows) or meta["evidence_sha256"] != digest(evidence):
        raise ValueError("Dataset differs from its in-memory manifest")
    identifiers = set()
    families = {e["scenario_family_id"] for e in evidence}
    seeds = [e["seed"] for e in evidence]
    low, high = SEED_RANGES[split]
    if (len(families) != len(evidence) or len(set(seeds)) != len(seeds)
            or any(type(s) is not int or not low <= s < high for s in seeds)
            or sorted(seeds) != meta["seeds"]):
        raise ValueError("Dataset scenario ownership differs")
    for row in rows:
        request = row["request"]
        actions = _menu(request)
        target = signal_target(request)
        if (row["split"] != split or row["example_id"] in identifiers
                or row["scenario_family_id"] not in families
                or request["scenario_family_id"] != row["scenario_family_id"]
                or row["request_sha256"] != digest(request)
                or row["target_kind"] != "visible_signal_heuristic"
                or row["target_action"] != target
                or type(row["target_index"]) is not int
                or row["target_index"] != actions.index(target)):
            raise ValueError("Example identity, visible teacher target, or menu mapping differs")
        identifiers.add(row["example_id"])
    if (meta["scenario_count"] != len(evidence) or meta["decision_count"] != len(rows)
            or len(rows) != len(evidence) * meta["max_rounds"] * 2):
        raise ValueError("Dataset coverage differs")
    return {"scenario_count": len(evidence), "decision_count": len(rows),
            "rows_sha256": digest(rows), "model_execution_performed": False}


def validate_disjoint(datasets):
    """Reject split collisions in seed identity and actual initial scenario."""
    seen_seeds, seen_families, seen_splits = set(), set(), set()
    for dataset in datasets:
        validate_dataset(dataset)
        split = dataset["manifest"]["split"]
        seeds = set(dataset["manifest"]["seeds"])
        families = {e["scenario_family_id"] for e in dataset["evidence"]}
        if split in seen_splits or seeds & seen_seeds or families & seen_families:
            raise ValueError("Dataset splits overlap or repeat")
        seen_splits.add(split); seen_seeds.update(seeds); seen_families.update(families)
    return {"splits": sorted(seen_splits), "scenario_count": len(seen_families),
            "seed_count": len(seen_seeds)}


def menu_permutation(request, permutation_index, *, variants=4):
    """Counterbalance semantic actions across labels using cyclic rotations.

    Variant zero is the reference menu (already shuffled during generation).
    Four rotations spread each action over four positions when menu width is
    at least four. Smaller menus necessarily have repeated permutations.
    The observation, episode identity and action sample seed remain unchanged.
    """
    actions = _menu(request)
    if (type(variants) is not int or variants < 1 or type(permutation_index) is not int
            or not 0 <= permutation_index < variants):
        raise ValueError("Invalid permutation index/count")
    offset = len(actions) * permutation_index // variants
    mapping = [(i + offset) % len(actions) for i in range(len(actions))]
    permuted = deepcopy(request)
    permuted["actions"] = [deepcopy(actions[i]) for i in mapping]
    if permutation_index:
        permuted["menu_seed"] = _seed("counterbalanced-menu", digest(request), permutation_index, variants)
    return {"request": permuted, "permuted_to_reference": mapping,
            "permutation_index": permutation_index, "variant_count": variants,
            "reference_request_sha256": digest(request)}


def _probabilities(values, width):
    if (not isinstance(values, (list, tuple)) or len(values) != width
            or any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1 for p in values)
            or not math.isclose(sum(values), 1.0, rel_tol=0, abs_tol=1e-6)):
        raise ValueError("Expected a finite normalized full legal-action probability vector")
    return list(values)


def score_vector(example, probabilities):
    """Score one saved/scored vector; never sample or execute any action."""
    request = example["request"]
    actions = _menu(request)
    probabilities = _probabilities(probabilities, len(actions))
    target = signal_target(request)
    if example["target_action"] != target:
        raise ValueError("Example target differs from visible heuristic")
    edges = [quoted_edge(request, a) for a in actions]
    top = max(probabilities)
    teacher_index = actions.index(target)
    return {"teacher_probability": probabilities[teacher_index],
            "teacher_is_probability_maximizer": probabilities[teacher_index] == top,
            "negative_quoted_edge_probability": sum(p for p, e in zip(probabilities, edges) if e is not None and e < 0),
            "positive_quoted_edge_probability": sum(p for p, e in zip(probabilities, edges) if e is not None and e > 0),
            "hold_probability": sum(p for p, a in zip(probabilities, actions) if a["type"] == "hold"),
            "cancel_probability": sum(p for p, a in zip(probabilities, actions) if a["type"] == "cancel"),
            "first_five_label_probability": sum(probabilities[:5]),
            "first_five_uniform_probability": min(5, len(actions)) / len(actions),
            "entropy": -sum(p * math.log(p) for p in probabilities if p),
            "edge_caveat": EDGE_CAVEAT}


def compare_permutation(reference_request, reference_probabilities, variant, variant_probabilities):
    """Compare vectors after aligning semantic actions, not output labels."""
    actions = _menu(reference_request)
    reference = _probabilities(reference_probabilities, len(actions))
    permuted_request = variant["request"]
    _menu(permuted_request)
    mapping = variant["permuted_to_reference"]
    a, b = deepcopy(reference_request), deepcopy(permuted_request)
    for request in (a, b):
        request.pop("actions"); request.pop("menu_seed", None)
    if (canonical(a) != canonical(b) or variant["reference_request_sha256"] != digest(reference_request)
            or not isinstance(mapping, list) or any(type(i) is not int for i in mapping)
            or sorted(mapping) != list(range(len(actions)))
            or permuted_request["actions"] != [actions[i] for i in mapping]):
        raise ValueError("Permutation does not preserve the exact state and bijective action mapping")
    probabilities = _probabilities(variant_probabilities, len(actions))
    aligned = [0.0] * len(actions)
    for probability, index in zip(probabilities, mapping):
        aligned[index] = probability
    target_index = actions.index(signal_target(reference_request))
    return {"total_variation": sum(abs(a - b) for a, b in zip(reference, aligned)) / 2,
            "maximum_semantic_probability_change": max(abs(a - b) for a, b in zip(reference, aligned)),
            "teacher_probability_change": aligned[target_index] - reference[target_index],
            "semantic_probabilities_in_reference_order": aligned,
            "same_sample_seed": permuted_request["sample_seed"] == reference_request["sample_seed"]}
