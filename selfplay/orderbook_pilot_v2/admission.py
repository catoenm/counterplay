"""CPU-only context and full-work resource admission for the orderbook pilot.

Nothing here starts a model, changes an account, or authorizes a retry. The
context envelope is a grammar bound, not a sampled maximum or a valid episode.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import string

from selfplay.arena.orderbook_v2 import OrderBookEnvV2
from selfplay.arena_mixed_scalar.cuda_policy import action_prompt, digest


COST_CONTRACT = {"training_updates": 4, "training_episodes": 64,
    "evaluation_episodes": 256, "learner_training_decisions": 512,
    "neural_sampling_decisions": 3072, "probe_decisions": 32,
    "aggregate_seconds": 25200, "protected_seconds": 1800,
    "admission_usd": 6., "main_usd": 34., "protected_usd": 5.,
    "total_usd": 45., "safety_factor": 1.5,
    "fixed_main_overhead_seconds": 900., "checkpoint_load_allowance": 50}

_PATTERN = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"


def build_context_bound(tokenizer_directory):
    """Bound all default eight-round views, menus and native template tokens.

The pinned pretokenizer isolates maximal ASCII letter runs (optionally with
one preceding punctuation/space), single digits, and nonletter spans. For a
word W, enumerate every possible ASCII prefix and upper-bound that component's
BPE tokens. Counting its prefix separately is conservative. The rest is charged
one token per byte. Therefore byte_count - sum(word_savings) is an upper bound.
Unlike tokenizing one synthetic view, this holds for every numeric value and
menu permutation with the declared grammar/cardinality bounds.
"""
    from tokenizers import Tokenizer
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import AutoTokenizer
    directory = Path(tokenizer_directory)
    raw = json.loads((directory / "tokenizer.json").read_text())
    model = raw.get("model", {})
    expected_byte = {"type": "ByteLevel", "add_prefix_space": False,
                     "trim_offsets": False, "use_regex": False}
    if (raw.get("normalizer") != {"type": "NFC"}
            or raw.get("truncation") is not None or raw.get("padding") is not None
            or any(not t.get("content", "").startswith("<") for t in raw.get("added_tokens", []))
            or raw.get("pre_tokenizer") != {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": _PATTERN}, "behavior": "Isolated", "invert": False}, expected_byte]}
            or raw.get("post_processor") != expected_byte
            or model.get("type") != "BPE" or model.get("dropout") is not None
            or model.get("unk_token") is not None or model.get("byte_fallback") is not False
            or model.get("continuing_subword_prefix", "") or model.get("end_of_word_suffix", "")
            or not set(ByteLevel.alphabet()) <= set(model.get("vocab", {}))):
        raise ValueError("Tokenizer differs from the proved ASCII grammar")
    backend = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    prefixes = [""] + [chr(i) for i in range(128)
                          if not chr(i).isalnum() and chr(i) not in "\r\n"]

    @lru_cache(None)
    def saving(word):
        # Count all pieces of prefix+word, including the prefix even when the
        # regular expression separates it. No prefix cost is subtracted twice.
        maximum = max(sum(len(backend.model.tokenize(piece))
                          for piece, _ in backend.pre_tokenizer.pre_tokenize_str(prefix + word))
                      for prefix in prefixes)
        return max(0, len(word) - maximum)

    def bound(text):
        if not text.isascii():
            raise ValueError("Context proof only covers ASCII renderer output")
        return len(text.encode()) - sum(saving(w) for w in re.findall(r"[A-Za-z]+", text))

    env = OrderBookEnvV2(120_000_000)
    configuration = env.configuration()
    obs = env.observation(0)
    # Before the final decision: <=7 resting own orders. At most 16 live
    # background orders (TTL<=2), plus <=14 strategic orders, hence <=30 depth
    # rows total. All submitted prices stay in90..110. Each order has <=2 units.
    obs.update(player=1, round=7, rounds_remaining=8, private_signal=999, role_count=2)
    obs["account"] = {"cash": 99999, "inventory": 999,
                      "reserved_cash": 99999, "reserved_inventory": 999}
    obs["book"] = {side: [{"price": 999, "quantity": 99} for _ in range(15)]
                   for side in ("bids", "asks")}
    side = max(("buy", "sell"), key=bound)
    obs["own_orders"] = [{"id": 99, "side": side, "price": 999, "quantity": 2} for _ in range(7)]
    obs["recent_trades"] = [{"round": 7, "price": 999, "quantity": 2} for _ in range(4)]
    actions = [{"type": "hold"}, {"type": "cancel"}] + [
        {"type": "limit", "side": side, "price": 999, "quantity": quantity}
        for side in ("buy", "sell") for _ in range(3) for quantity in (1, 2)]
    labels = list(string.ascii_uppercase[:14])
    if any(tokenizer.encode(x, add_special_tokens=False) != [tokenizer.convert_tokens_to_ids(x)]
           or tokenizer.decode(tokenizer.encode(x, add_special_tokens=False)) != x for x in labels):
        raise ValueError("First14 action labels changed")
    prompt = action_prompt(obs, actions, labels)
    sentinel = "ORDERBOOKBOUNDINSERTION"
    shell = tokenizer.apply_chat_template([{"role": "user", "content": sentinel}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if shell.count(sentinel) != 1:
        raise ValueError("Chat template no longer inserts one prompt")
    prefix, suffix = shell.split(sentinel)
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if rendered != prefix + prompt + suffix:
        raise ValueError("Chat template transforms prompt contents")
    byte_word_bound = bound(rendered)
    # A tighter finite grammar proof: the pinned regex isolates EACH digit.
    # Changing an integer's value at a fixed width therefore cannot change its
    # token count; shorter integers only remove isolated one-token pieces.
    if any(backend.pre_tokenizer.pre_tokenize_str(str(i)) != [(str(i), (0, 1))]
           or len(backend.model.tokenize(str(i))) != 1 for i in range(10)):
        raise ValueError("Individual decimal digits are not isolated single tokens")
    # Canonical JSON places these enum words in identical punctuation contexts.
    # Both spellings are one BPE token with or without a preceding quote.
    if any(len(backend.model.tokenize(variant)) != len(backend.model.tokenize(variant.replace("buy", "sell")))
           for variant in ("buy", '"buy')):
        raise ValueError("Side-word alternatives need a new grammar proof")
    # Bound each menu line independently: the regex cannot join a preceding
    # newline to its alphabetic label. Canonical actions end with an alphabetic
    # type word then quote+brace. Charge those final2 bytes and a newline at byte
    # cost, so punctuation merging and final-line/template boundaries cannot
    # reduce this bound's safety. Maximize each entry over ALL14 possible labels.
    menu_bound = 0
    for action in actions:
        lines = [label + ": " + json.dumps(action, sort_keys=True, separators=(",", ":"))
                 for label in labels]
        if any(not line.endswith('"}') or not line[-3].isalpha() for line in lines):
            raise ValueError("Action type no longer anchors the menu line boundary")
        menu_bound += max(len(backend.encode(line[:-2], add_special_tokens=False).ids) for line in lines) + 3
    if not prefix.isascii() or not suffix.isascii():
        raise ValueError("Native template is outside the ASCII grammar")
    # Enumerate every array cardinality, including empty arrays (whose adjacent
    # punctuation can tokenize differently). Prices/quantities/IDs use proved
    # maximum widths; all other text is fixed. This is an exhaustive grammar
    # envelope enumeration, NOT an enumeration of sampled environment seeds.
    maximum, checked, maximizing_obs, maximizing_rendered = 0, 0, None, None
    for bids in range(22):
        for asks in range(22):
            if bids + asks > 30:
                continue
            for own in range(8):
                for trades in range(5):
                    candidate = deepcopy(obs)
                    candidate["book"] = {"bids": [{"price": 999, "quantity": 99}] * bids,
                                         "asks": [{"price": 999, "quantity": 99}] * asks}
                    candidate["own_orders"] = obs["own_orders"][:own]
                    candidate["recent_trades"] = obs["recent_trades"][:trades]
                    header = prefix + action_prompt(candidate, [], labels)
                    if not header.endswith("\n"):
                        raise ValueError("Action header no longer ends at a pretoken boundary")
                    count = len(backend.encode(header, add_special_tokens=False).ids) + menu_bound + len(suffix.encode())
                    text = prefix + action_prompt(candidate, actions, labels) + suffix
                    checked += 1
                    if count > maximum:
                        maximum, maximizing_obs, maximizing_rendered = count, candidate, text
    obs, rendered = maximizing_obs, maximizing_rendered
    actual = len(tokenizer.encode(rendered, add_special_tokens=False))
    if not actual <= maximum <= 4096:
        raise ValueError("Complete context envelope exceeds capacity")
    files = {name: hashlib.sha256((directory/name).read_bytes()).hexdigest()
             for name in ("tokenizer.json", "tokenizer_config.json", "config.json")}
    sources = [Path(__file__), Path(__file__).parents[1]/"arena/orderbook_v2.py",
               Path(__file__).parents[1]/"arena/market.py", Path(__file__).parents[1]/"arena_mixed/cuda_policy.py"]
    result = {"kind": "orderbook_pilot_v2_context_bound_v1", "configuration": configuration,
        "method": "ascii_pretokenizer_grammar_upper_bound", "maximum_input_tokens": maximum,
        "conservative_byte_word_bound": byte_word_bound, "grammar_envelopes_checked": checked,
        "menu_token_bound": menu_bound, "template_suffix_byte_bound": len(suffix.encode()),
        "envelope_actual_tokens_descriptive_only": actual, "envelope_utf8_bytes": len(rendered.encode()),
        "envelope_observation": obs, "envelope_actions": actions,
        "envelope_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
        "domain": {"live_round_max": 7, "own_orders_max": 7, "depth_rows_total_max": 30,
            "recent_trades_max": 4, "legal_actions_max": 14, "cash_total": 20400,
            "inventory_total": 200, "order_id_max": 88, "price_min": 90, "price_max": 110,
            "level_quantity_max": 60, "order_quantity_max": 2, "signal_min": 87, "signal_max": 113,
            "synthetic_envelope_is_an_episode": False},
        "word_savings": {word: saving(word) for word in sorted(set(re.findall(r"[A-Za-z]+", rendered)))},
        "tokenizer_files_sha256": files,
        "source_sha256": {str(p.resolve().relative_to(Path(__file__).resolve().parents[2])):
                          hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "justification": "Finite default configuration only. Total account cash and inventory are conserved; no borrowing. Each strategic player submits at most one two-unit order per round. TTL bounds live background orders by16 and strategic orders by14. Depth aggregates at most30 live orders, each side at most21 prices. The pinned regex isolates each decimal digit as one token, so maximum numeric widths bound all reachable values. Buy/sell enum token costs are equal. All legal cardinalities of book sides, own orders and recent trades are exhaustively enumerated, including empty arrays. Complete14-entry menu and native chat shell are included; menu entries are newline-delimited positive components. This is a finite public-schema proof, not an empirical trajectory maximum."}
    result["proof_sha256"] = digest(result)
    return result


def _positive(value, name, zero=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError("Invalid finite timing/cost: " + name)
    return float(value)


def _instant(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("Timezone-aware immutable clock required")
    return result


def timing_gate(profile, sampling_measurements, context_bound, budget):
    """Price every prescribed operation, with no overlap/zero-signal discount."""
    c = COST_CONTRACT
    if (profile.get("passed") is not True or profile.get("state_restored") is not True
            or not isinstance(profile.get("state_before"), dict) or not profile["state_before"]
            or profile.get("state_before") != profile.get("state_after")
            or profile.get("retained_optimizer_steps") != 0
            or profile.get("temporary_optimizer_steps") != 1 or profile.get("decisions") != c["probe_decisions"]
            or profile.get("temporary_update", {}).get("optimizer_steps") != 1
            or profile.get("temporary_update", {}).get("transitions") != c["probe_decisions"]
            or profile.get("temporary_update", {}).get("parameter_delta_l2", 0) <= 0
            or profile.get("temporary_checkpoint", {}).get("optimizer_step") != 1):
        raise ValueError("A restored genuine full-cohort Adam/checkpoint probe is required")
    _positive(profile["temporary_update"]["parameter_delta_l2"], "temporary parameter change")
    maximum = context_bound.get("maximum_input_tokens")
    if (context_bound.get("kind") != "orderbook_pilot_v2_context_bound_v1"
            or context_bound.get("method") != "ascii_pretokenizer_grammar_upper_bound"
            or type(maximum) is not int or not 1 <= maximum <= 4096):
        raise ValueError("Reviewed complete context bound required")
    def scale(tokens):
        if type(tokens) is not int or not 1 <= tokens <= maximum:
            raise ValueError("Observed tokens outside proved context bound")
        return (maximum / tokens) ** 2
    lengths = profile.get("input_tokens", [])
    if len(lengths) != c["probe_decisions"]:
        raise ValueError("Every calibration learner row needs its actual length")
    for value in lengths: scale(value)
    if not isinstance(sampling_measurements, list) or len(sampling_measurements) != 64:
        raise ValueError("Exactly64 actual calibration draws must be timed")
    sample_unit = max(_positive(x["elapsed_seconds"], "draw") * scale(x["input_tokens"])
                      for x in sampling_measurements)
    profile_elapsed = _positive(profile["elapsed_seconds"], "full probe")
    gate_elapsed = _positive(profile["gate_elapsed_seconds"], "two-mode full likelihood gate")
    checkpoint_elapsed = _positive(profile["checkpoint_seconds"], "checkpoint export")
    if checkpoint_elapsed > profile_elapsed:
        raise ValueError("Checkpoint timing exceeds complete profile")
    learner_unit = (profile_elapsed + gate_elapsed) / c["probe_decisions"] * scale(min(lengths))
    load = _positive(budget["max_checkpoint_load_seconds"], "checkpoint load")
    overhead = c["fixed_main_overhead_seconds"] + c["checkpoint_load_allowance"] * load
    main_seconds = c["safety_factor"] * (c["neural_sampling_decisions"] * sample_unit
        + c["learner_training_decisions"] * learner_unit + overhead)
    hourly = sum(_positive(budget[k], k, zero=k=="storage_hourly_rate")
                 for k in ("gpu_hourly_rate", "guard_hourly_rate", "storage_hourly_rate"))
    spent = _positive(budget["admission_spent_usd"], "admission spent", zero=True)
    start, checked, stop = (_instant(budget[k]) for k in ("aggregate_started_at", "checked_at", "hard_stop"))
    if not start <= checked < stop or (stop-start).total_seconds() > c["aggregate_seconds"]:
        raise ValueError("Immutable seven-hour aggregate clock differs")
    main_usd = main_seconds / 3600 * hourly
    protected_usd = c["protected_seconds"] / 3600 * hourly
    remaining = (stop-checked).total_seconds()
    failures = []
    for name, failed in [("admission_dollar_cap", spent > c["admission_usd"]),
                         ("main_dollar_cap", main_usd > c["main_usd"]),
                         ("protected_dollar_cap", protected_usd > c["protected_usd"]),
                         ("aggregate_dollar_cap", spent+main_usd+protected_usd > c["total_usd"]),
                         ("immutable_aggregate_deadline", main_seconds+c["protected_seconds"] > remaining)]:
        if failed: failures.append(name)
    return {"kind": "orderbook_pilot_v2_timing_gate_v1", "passed": not failures,
        "contract": dict(c), "profile_sha256": digest(profile),
        "sampling_measurements_sha256": digest(sampling_measurements),
        "context_bound_sha256": digest(context_bound), "budget_sha256": digest(budget),
        "sample_decision_seconds": sample_unit, "learner_decision_seconds": learner_unit,
        "fixed_main_overhead_seconds_before_margin": overhead,
        "main_seconds_with_margin": main_seconds, "protected_seconds": c["protected_seconds"],
        "required_remaining_seconds": main_seconds+c["protected_seconds"],
        "remaining_seconds": remaining, "projected_main_usd": main_usd,
        "projected_total_usd": spent+main_usd+protected_usd, "protected_usd": protected_usd,
        "admission_spent_usd": spent, "hard_stop": budget["hard_stop"],
        "failure_reasons": failures,
        "timing_model": "Full observed operation walls scaled quadratically to the complete context bound, fixed overhead, no overlap or signal discount,1.5margin; engineering envelope, not universal runtime guarantee."}
