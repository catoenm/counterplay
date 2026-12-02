"""Score paired thinking-mode action draws and estimate their finite-sampling uncertainty."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import mean
import struct

import numpy as np

from selfplay.gamekit import engine, family, solve
from selfplay.gamekit.run import point_name
from scripts.gamekit_rule_flip import digest
from scripts.gamekit_rule_flip_results import durable

ROOT = Path("runs/gamekit-thinking-transfer-v2")
LEGACY_ROOT = Path("runs/gamekit-thinking-transfer-v1")
PRIOR = Path("runs/gamekit-warm-transfer-120-v1")
LABELS = ("original", "warm", "selfplay-7201", "selfplay-7202", "selfplay-7203")
MODES = ("off", "on")
TARGETS = ("poker", "dice")
REPEATS = 1000
BASE_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"


def load(path):
    return json.loads(path.read_text())


def id_digest(ids):
    return sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


@lru_cache(maxsize=1000)
def prompt_signature(tokenizer, prompt, mode):
    s = tokenizer.apply_chat_template([{"role":"user","content":prompt}], tokenize=False,
                                      add_generation_prompt=True, enable_thinking=mode=="on")
    ids = tokenizer(s, add_special_tokens=False)["input_ids"]
    return id_digest(ids), len(ids)


def classify_reply(table, point, reply, mode):
    why = reply["finish_reason"]
    if why != "stop":
        return None, "truncated" if why == "length" else "unfinished"
    s = reply["text"]
    if "<think>" in s or s.count("</think>") != int(mode == "on"):
        return None, "malformed_thinking"
    final = s.split("</think>")[-1]
    action, marked = table.read(final, point, "brief")
    if not marked:
        return None, "missing_action"
    if action not in engine.legal(table.game, point[3]):
        return None, "illegal_action"
    return action, "valid"


def length_policy(receipts, *, legacy):
    """Use the context actually reported for each checkpoint."""
    contexts = {}
    expected_cap = 2048 if legacy else None
    for label, receipt in receipts.items():
        context = receipt["context"]
        if type(context) is not int or context <= 0 or receipt["max_tokens"] != expected_cap:
            raise ValueError(f"Unexpected generation settings for {label}")
        if legacy and context != 3072:
            raise ValueError(f"Unexpected historical context window for {label}")
        contexts[label] = context
    return contexts, expected_cap


def load_actions(folder, table, ns, mode, game_index, tokenizer, end_id, prompt_ids, context, max_tokens):
    points = engine.infosets(table.game)
    actions = []
    reasons = Counter()
    tokens = []
    by_seat = [Counter(), Counter()]
    with gzip.open(folder / mode / f"{table.name}.jsonl.gz", "rt") as stream:
        for row_index, (line, point) in enumerate(zip(stream, points, strict=True)):
            row = json.loads(line)
            assert row["point"] == point_name(table.game, point)
            assert row["prompt"] == table.show(point, "brief")
            signature = (row["prompt_ids_sha256"], row["prompt_tokens"])
            assert signature == prompt_signature(tokenizer, row["prompt"], mode)
            room = context - signature[1]
            if room <= 0 or (max_tokens is not None and max_tokens > room):
                raise ValueError("Prompt leaves insufficient context for the declared evaluation")
            allowance = room if max_tokens is None else max_tokens
            assert prompt_ids.setdefault((mode, table.name, row_index), signature) == signature
            legal = engine.legal(table.game, point[3])
            samples = []
            assert len(row["replies"]) == ns
            for j, reply in enumerate(row["replies"]):
                seed = 8120000 + game_index * 100000 + row_index * 100 + j
                assert reply["seed"] == seed
                ids = reply["token_ids"]
                assert len(ids) == reply["tokens"] and len(ids) <= allowance
                if max_tokens is None and reply["finish_reason"] == "length" and len(ids) != room:
                    raise ValueError("Generation stopped for length before exhausting the context window")
                assert id_digest(ids) == reply["output_token_ids_sha256"]
                assert reply["finished"] == (reply["finish_reason"] == "stop")
                text_ids = ids[:-1] if ids and ids[-1] == end_id else ids
                decoded = tokenizer.decode(text_ids, skip_special_tokens=False)
                assert decoded == reply["text"]
                action, status = classify_reply(table, point, reply, mode)
                assert (action, status) == (reply["action"], reply["status"])
                samples.append(legal.index(action) if action is not None else -1)
                reasons[status] += 1
                by_seat[point[0]][status] += 1
                tokens.append(len(ids))
            actions.append(samples)
    array = np.array(actions, dtype=np.int16)
    draws = int(array.size)
    return array, {
        "draws": draws, "valid": reasons["valid"] / draws, "truncated": reasons["truncated"] / draws,
        "reasons": dict(reasons), "seat_counts": [dict(c) for c in by_seat],
        "points_without_any_legal_answer": int(np.sum(np.all(array < 0, axis=1))),
        "mean_output_tokens": mean(tokens), "total_output_tokens": sum(tokens),
    }


@lru_cache(maxsize=4)
def reference(game):
    return solve.solve(game, 300)


def point_profiles(game, choices):
    positions = []
    actions = []
    fallback = {}
    samples = choices.shape[1]
    for point, draws in zip(engine.infosets(game), choices, strict=True):
        legal = engine.legal(game, point[3])
        counts = Counter(int(a) for a in draws)
        fallback[point] = {a: (counts[j] + counts[-1] / len(legal)) / samples for j, a in enumerate(legal)}
        actions.extend(legal[a] if a >= 0 else None for a in draws)
        positions.extend([point] * samples)
    return family.strategy_from_answers(game, actions, positions), fallback


def point_estimate(game, choices, exploit=False):
    strategy, fallback = point_profiles(game, choices)
    unit = engine.unit(game)
    result = {"payoff": solve.edge(game, strategy, reference(game)) / unit,
              "fallback": solve.edge(game, fallback, reference(game)) / unit}
    if exploit:
        result["exploitability"] = solve.exploitability(game, strategy) / unit
        result["fallback_exploitability"] = solve.exploitability(game, fallback) / unit
        result["uniform_payoff"] = solve.edge(game, solve.uniform(game), reference(game)) / unit
    return result


@lru_cache(maxsize=4)
def payoff_terms(game):
    """Collapse all exact deals and opponent actions into fixed coefficients for this solver."""
    fixed = reference(game)
    terms = defaultdict(float)
    def visit(deal, history, seat, weight, own_actions):
        if engine.finished(game, history):
            terms[own_actions] += weight * engine.payoff(game, history, deal)
            return
        point = engine.infoset(game, deal, history)
        for action in engine.legal(game, history):
            after = engine.step(game, history, action)
            if point[0] == seat:
                visit(deal, after, seat, weight, (*own_actions, (point, action)))
            elif fixed[point][action] != 0:
                visit(deal, after, seat, weight * fixed[point][action], own_actions)
    for deal, chance in engine.deals(game):
        for seat, sign in ((0, 1), (1, -1)):
            visit(deal, engine.START, seat, sign * chance / (2 * engine.unit(game)), ())
    return terms


def payoff_samples(game, choices, draws):
    """Vectorized enumeration of the full game tree for each within-position resample."""
    prob = {}
    for point, row, resample in zip(engine.infosets(game), choices, draws, strict=True):
        options = engine.legal(game, point[3])
        sampled = row[resample]
        # Row zero retains chronological draws as a verification against the independent solver.
        total = np.sum(sampled >= 0, axis=1) + len(options) / 2
        for j, action in enumerate(options):
            prob[point, action] = (np.sum(sampled == j, axis=1) + .5) / total
    values = np.zeros(draws.shape[1])
    for actions, coeff in payoff_terms(game).items():
        if coeff:
            contribution = coeff
            for key in actions:
                contribution = contribution * prob[key]
            values += contribution
    return values


def difference(values, point):
    return {"estimate": float(point), "draw_interval95": np.quantile(values, [.025, .975]).tolist()}


def signal(diffs):
    """Require the *same* checkpoint directions in the smoothed and invalid-as-uniform scores."""
    def sign(x):
        return int(x > 0) - int(x < 0)
    primary = np.array([diffs[t]["per_checkpoint"] for t in TARGETS])
    sensitivity = np.array([diffs[t]["fallback_per_checkpoint"] for t in TARGETS])
    direction = [sign(m) for m in primary.mean(axis=1)]
    matches = [LABELS[2+i] for i in range(3)
               if all(sign(primary[j,i]) == sign(sensitivity[j,i]) == direction[j] != 0 for j in range(2))]
    agrees = all(sign(sensitivity[j].mean()) == direction[j] != 0 for j in range(2))
    terms = {(1,1): "joint_gain", (1,-1): "poker_up_dice_down", (-1,1): "poker_down_dice_up", (-1,-1): "joint_loss"}
    population = terms.get(tuple(direction), "mixed")
    replicated = population if len(matches) >= 2 and agrees else "mixed"
    intervals_ok = all(all(sign(x) == direction[j] != 0 for x in diffs[t]["draw_interval95"])
                       for j,t in enumerate(TARGETS))
    return {"mean_directions": population, "checkpoints_matching_both_with_fallback": matches,
            "fallback_mean_directions_agree": agrees, "replicated_pattern": replicated,
            "intervals_support_both_directions": intervals_ok}


def outcome_text(mode, result):
    coverage = result["coverage_sufficient"]
    pattern = result["replicated_pattern"].replace("_", " ")
    names = ", ".join(s.removeprefix("selfplay-") for s in result["checkpoints_matching_both_with_fallback"]) or "none"
    return (f"Thinking {mode} showed {pattern}. Matching checkpoint seeds: {names}. "
            f"Coverage of legal answers {'met' if coverage else 'fell below'} the prespecified floor. "
            f"Paired draw intervals {'supported' if result['intervals_support_both_directions'] else 'did not resolve'} "
            "both directions.")


def unequal_context_truncation(contexts, outcomes, labels, mode):
    return len({contexts[label] for label in labels}) > 1 and any(
        outcomes[label][mode][game]["truncated"] > 0 for label in labels for game in TARGETS
    )


def continuation_decision(comparisons):
    primary = [comparisons[mode]["warm"] for mode in MODES]
    if any(result["resolved"] and result["replicated_pattern"] == "joint_gain" for result in primary):
        return "joint_gain_in_a_mode"
    on = comparisons["on"]["warm"]
    if on["resolved"] and on["replicated_pattern"] in ("poker_up_dice_down", "poker_down_dice_up"):
        return "focused_training_indicated"
    if any(result.get("unequal_context_truncation", False) for result in primary):
        return "inconclusive_unequal_context_truncation"
    return "no_resolved_on_split"


def report(root=ROOT):
    from scripts.gamekit_thinking_eval import panel
    from transformers import AutoTokenizer
    root = Path(root)
    prior = load(PRIOR/"results.json")["training"]
    hashes = {"original": prior["warm"]["start"], **{label: prior[label]["end"] for label in LABELS[1:]}}
    root_data = root/"recovered" if (root/"recovered").exists() else root
    receipts = {label:load(root_data/label/"complete.json") for label in LABELS}
    legacy = root.name == LEGACY_ROOT.name or (root.name != ROOT.name and receipts["original"]["max_tokens"] == 2048)
    protocol = "docs/gamekit-thinking-transfer.md" if legacy else "docs/gamekit-thinking-transfer-v2.md"
    if root.name in (ROOT.name, LEGACY_ROOT.name) or (root/"intent.json").exists():
        intent = load(root/"intent.json")
        assert intent["labels"] == list(LABELS)
        assert {Path(k).name:v for k,v in intent["weights"].items()} == hashes
        worker = "scripts/gamekit_thinking_eval.py"
        assert digest(Path(protocol)) == intent["files"][protocol]
        original = root/"worker-as-dispatched.py"
        if legacy and (root/"inference-batch-amendment.json").exists():
            amendment = load(root/"inference-batch-amendment.json")
            assert intent["files"][worker] == amendment["before"] == digest(original)
            original_bytes = original.read_bytes()
            setting = b"per_device_train_batch_size=2,"
            assert original_bytes.count(setting) == 1
            amended = original_bytes.replace(setting, b"per_device_train_batch_size=128,")
            assert sha256(amended).hexdigest() == amendment["after"]
            dispatch = load(root/"amended-dispatch.json")
            assert dispatch["change_receipt"] == digest(root/"inference-batch-amendment.json")
            assert dispatch["archived_incomplete_sha256"] == digest(root/"pre-batch-fix.tgz")
        else:
            assert digest(original if legacy and original.exists() else Path(worker)) == intent["files"][worker]
    tokdir = PRIOR/"recovered/warm/adapter"
    tokenizer = AutoTokenizer.from_pretrained(str(tokdir), local_files_only=True)
    end_id = tokenizer.eos_token_id
    assert end_id is not None
    panels = list(panel())
    assert [(t.name, n) for t,n in panels] == [("ante-two-kuhn",24), ("asymmetric-leduc",8), ("double-rising-dice",8)]
    raw_hashes, outcomes, boot = {}, {}, {}
    prompt_ids = {}
    contexts, max_tokens = length_policy(receipts, legacy=legacy)
    for label, receipt in receipts.items():
        assert receipt["label"] == label and receipt["adapter_sha256"] == hashes[label]
        assert receipt["base_revision"] == BASE_REVISION
        source = receipt["source"]
        assert source["eos_token_id"] == end_id and source["adapter_tensors_checked"] == 372
        assert source["template_sha256"] == digest(tokdir/"chat_template.jinja")
        assert source["adapter_sha256"] == hashes[label] and source["base_revision"] == BASE_REVISION
        expected = {f"{mode}/{table.name}.jsonl.gz" for mode in MODES for table,_ in panels}
        assert expected | {f"{m}/complete.json" for m in MODES} == set(receipt["files"])
        for mode in MODES:
            assert load(root_data/label/mode/"complete.json") == receipt["modes"][mode]
        for rel, checksum in receipt["files"].items():
            path = Path(rel)
            assert not path.is_absolute() and ".." not in path.parts
            assert digest(root_data/label/path) == checksum
        raw_hashes[label] = {"adapter":hashes[label], "complete":digest(root_data/label/"complete.json")}
        outcomes[label] = {mode:{} for mode in MODES}
        boot[label] = {mode:{} for mode in MODES}
    for index, (table,ns) in enumerate(panels):
        points = engine.infosets(table.game)
        rng = np.random.default_rng(941700 + index)
        indices = rng.integers(0,ns,size=(len(points),REPEATS+1,ns),dtype=np.int16)
        indices[:,0,:] = np.arange(ns)
        for label in LABELS:
            for mode in MODES:
                choices, stats = load_actions(root_data/label, table, ns, mode, index, tokenizer, end_id, prompt_ids,
                                             contexts[label], max_tokens)
                obs = receipts[label]["modes"][mode]["games"][table.name]
                assert stats["reasons"] == {k:v for k,v in obs["status_counts"].items() if v}
                assert stats["draws"] == obs["responses"] and stats["total_output_tokens"] == obs["generated_tokens"]
                assert (len(choices),ns) == (obs["point_count"],obs["draws_per_point"])
                stats["generation_seconds"] = obs["seconds"]
                full = point_estimate(table.game, choices, exploit=True)
                full.update(stats, halves=[point_estimate(table.game,c) for c in np.split(choices,2,axis=1)])
                values = payoff_samples(table.game,choices,indices)
                if not np.isclose(full["payoff"], values[0], rtol=1e-9,atol=1e-10):
                    raise ValueError("Vectorized solver disagrees with independent enumeration")
                outcomes[label][mode][table.name] = full
                boot[label][mode][table.name] = values[1:]
        for j in range(len(points)):
            if prompt_ids["on",table.name,j][0] == prompt_ids["off",table.name,j][0]:
                raise ValueError("The two modes produced identical tokenized prompts")
    comparisons, mode_effects = {}, {}
    poker = [table.name for table,_ in panels[:2]]
    dice = panels[2][0].name
    for label in LABELS:
        for mode in MODES:
            stats, samples = outcomes[label][mode], boot[label][mode]
            stats["poker"] = {k: mean(stats[name][k] for name in poker) for k in
                              ("payoff","fallback","valid","truncated","exploitability","fallback_exploitability","uniform_payoff")}
            stats["poker"]["halves"] = [{k:mean(stats[n]["halves"][h][k] for n in poker) for k in ("payoff","fallback")} for h in (0,1)]
            samples["poker"] = (samples[poker[0]] + samples[poker[1]]) / 2
            stats["dice"], samples["dice"] = stats[dice], samples[dice]
        mode_effects[label] = {}
        for target in TARGETS:
            on,off = (outcomes[label][m][target] for m in ("on","off"))
            mode_effects[label][target] = difference(boot[label]["on"][target] - boot[label]["off"][target],
                                                      on["payoff"] - off["payoff"])
    for mode in MODES:
        baseline_comparisons = {}
        for base in ("warm","original"):
            diffs = {}
            for t in TARGETS:
                baseline = outcomes[base][mode][t]
                finals = [outcomes[label][mode][t] for label in LABELS[2:]]
                samples = np.mean([boot[label][mode][t] for label in LABELS[2:]],axis=0)-boot[base][mode][t]
                point = mean(f["payoff"] - baseline["payoff"] for f in finals)
                diffs[t] = dict(difference(samples,point),
                         per_checkpoint=[f["payoff"] - baseline["payoff"] for f in finals],
                         fallback_per_checkpoint=[f["fallback"] - baseline["fallback"] for f in finals],
                         exploitability_change=mean(f["exploitability"]-baseline["exploitability"] for f in finals),
                         half_differences=[mean(f["halves"][h]["payoff"] for f in finals)-baseline["halves"][h]["payoff"] for h in (0,1)])
            pattern = signal(diffs)
            included = (base, *LABELS[2:])
            pattern["coverage_sufficient"] = all(outcomes[label][mode][table.name]["valid"]>=.5
                                                 for label in included for table,_ in panels)
            pattern["resolved"] = (pattern["replicated_pattern"]!="mixed" and pattern["coverage_sufficient"]
                                   and pattern["intervals_support_both_directions"])
            if not legacy:
                pattern["unequal_context_truncation"] = unequal_context_truncation(contexts, outcomes, included, mode)
                if pattern["unequal_context_truncation"]:
                    pattern["resolved"] = False
            baseline_comparisons[base] = dict(differences=diffs, **pattern)
        comparisons[mode] = baseline_comparisons
    decision = continuation_decision(comparisons)
    different_windows = len(set(contexts.values())) > 1
    data = {"base_revision":BASE_REVISION,"hashes":raw_hashes,"outcomes":outcomes,"thinking_on_minus_off":mode_effects,
            "continuation_vs_baselines":comparisons,"decision":decision,
            "protocol_sha256":digest(Path(protocol)),
            "bootstrap":{"draw_replicates":REPEATS,"seed_base":941700,"resampling_unit":"matched draw within decision point; fixed games and training seeds"}}
    if not legacy:
        data["generation"] = {"max_tokens": max_tokens, "context_by_checkpoint": contexts}
    responses_heading = ("## Responses within 2,048 output tokens" if legacy
                         else "## Responses using each checkpoint’s full context window")
    lines = ["# Thinking on held-out poker and liar’s dice", "",
             "Scores are normalized expected payoff against a fixed solver, averaged across both seats. "
             "The poker score weights four-rank poker and Leduc equally; dice uses a three-face escalating-stakes game.", "",
             "| Checkpoint | Poker off | Poker on | Dice off | Dice on |",
             "|---|---:|---:|---:|---:|"]
    for label in LABELS:
        vals = [outcomes[label][m][t]["payoff"] for t in TARGETS for m in MODES]
        lines.append("| " + " | ".join([label,*[f"{v:+.4f}" for v in vals]])+" |")
    lines.extend(["", "## Continuation versus the shared warm-up", "",
                  "| Mode | Game | Mean payoff change | 95% draw interval | Changes by training seed | Change in exploitability |",
                  "|---|---|---:|---:|---|---:|"])
    for mode in MODES:
        for t,d in comparisons[mode]["warm"]["differences"].items():
            a,b = d["draw_interval95"]
            per = ", ".join(f"{x:+.4f}" for x in d["per_checkpoint"])
            lines.append(f"| {mode} | {t} | {d['estimate']:+.4f} | [{a:+.4f}, {b:+.4f}] | {per} | {d['exploitability_change']:+.4f} |")
    lines.extend(["",*(outcome_text(m,comparisons[m]["warm"])+"\n" for m in MODES),
                 "The intervals capture finite action sampling for these five checkpoints. All three training seeds share the same warm-up. "
                 "The intervals leave uncertainty about other training seeds, game variants and opponents unmeasured.","",
                 responses_heading,""])
    if not legacy:
        if different_windows:
            windows = ", ".join(f"{label} {contexts[label]:,}" for label in LABELS)
            lines.extend([f"Prompt and output window in tokens by checkpoint: {windows}.", ""])
        else:
            lines.extend([f"Each checkpoint had {contexts['original']:,} tokens for prompt and output combined.", ""])
        for mode in MODES:
            for base, comparison in comparisons[mode].items():
                if comparison["unequal_context_truncation"]:
                    lines.extend([f"With thinking {mode}, the comparison against {base} included unequal context "
                                  "windows and at least one truncated response. Its payoff estimates are descriptive.", ""])
    lines.extend(["| Checkpoint | Mode | Legal | Truncated | Mean completion tokens | Generation minutes |",
                 "|---|---|---:|---:|---:|---:|"])
    for label in LABELS:
        for mode in MODES:
            rows = [outcomes[label][mode][table.name] for table,_ in panels]
            n = sum(r["draws"] for r in rows)
            valid,trunc = [sum(r["draws"]*r[k] for r in rows)/n for k in ("valid","truncated")]
            tok = sum(r["total_output_tokens"] for r in rows)/n
            mins = sum(r["generation_seconds"] for r in rows)/60
            lines.append(f"| {label} | {mode} | {valid:.1%} | {trunc:.1%} | {tok:.0f} | {mins:.1f} |")
    lines.extend(["", f"Prespecified decision: `{decision}`. An invalid decision uses the uniform legal fallback in the sensitivity check. "
                  "Uniform play can score above a systematically bad policy. A payoff increase alone can therefore accompany many missing actions.","",
                  f"[Predeclared method](../../{protocol}) · [Per-game measurements and comparisons](results.json)"])
    durable(root/"results.json",json.dumps(data,indent=2,allow_nan=False)+"\n")
    durable(root/"results.md","\n".join(lines)+"\n")
    return data


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT)
    result = report(parser.parse_args().run_dir)
    print(result["decision"])
