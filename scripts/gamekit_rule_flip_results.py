"""Rebuild checkpoint-120 paired-hand results from raw replies and training records."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
from statistics import mean

from scripts import gamekit_rule_flip as study
from selfplay.gamekit.config import Config
from selfplay.gamekit.run import score_game
from selfplay.gamekit.spec import CALL, FOLD
from selfplay.poker.text import reasoning_words


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def assess(folder, when, hands, tasks):
    scores = {}
    for mode, samples in (("greedy", 1), ("sampled", 4)):
        output = rows(folder / f"{when}-{mode}.jsonl")
        assert len(output) == len(tasks) == len(hands) * 2
        correct = []
        by_move = defaultdict(list)
        for i, (record, (table, point, prompt, best, _)) in enumerate(zip(output, tasks)):
            assert (record["hand"], record["rule"], record["label"], record["prompt"]) == (
                i // 2, table.game.showdown.rule, best, prompt)
            assert len(record["replies"]) == samples
            actions = []
            for reply in record["replies"]:
                action, answered = table.read(reply["text"], point, "brief")
                actions.append(action if answered and reply["finished"] else None)
            assert actions == record["actions"]
            matches = [a == best for a in actions]
            by_move[best].extend(matches)
            correct.append(matches)

        by_stratum = defaultdict(list)
        for i, h in enumerate(hands):
            by_stratum[h.stratum].extend(a and b for a, b in zip(correct[2 * i], correct[2 * i + 1]))
        paired = [b for bs in by_stratum.values() for b in bs]
        scores[mode] = {
            "paired_accuracy": mean(paired), "correct_calls": mean(by_move[CALL]),
            "correct_folds": mean(by_move[FOLD]), "strata": {s: mean(bs) for s, bs in by_stratum.items()},
        }
    assert scores == study.read(folder / f"{when}.json")
    return scores


def signal(folder, train, seed):
    rng = random.Random(9000 + seed)
    scheduled = []
    step_hands = study.BATCH // 2
    for i in range(0, len(train), step_hands):
        batch = [z for h in train[i:i + step_hands] for z in study.examples(h)]
        rng.shuffle(batch)
        scheduled.extend(batch)
    cfg = Config().train
    logged = rows(folder / "groups.jsonl")
    assert len(logged) == len(scheduled) == study.BATCH * study.STEPS
    counts = Counter()
    for i, (group, (table, point, _, best, _)) in enumerate(zip(logged, scheduled)):
        assert (group["index"], group["step"], group["best"]) == (i, i // study.BATCH + 1, best)
        texts = group["raw"]
        assert len(texts) == cfg.answers
        parsed = [table.read(t, point, "brief") for t in texts]
        actions = [a for a, _ in parsed]
        eligible = [a if answered and reasoning_words(t) >= cfg.min_reason_words else None
                    for (a, answered), t in zip(parsed, texts)]
        assert group["actions"] == actions and group["eligible"] == eligible
        rewards, unfinished, illegal = score_game(
            table, texts, [point] * len(texts), rival=cfg.rival, pull=cfg.pull,
            illegal_cost=cfg.illegal_cost, style=cfg.style, min_reason_words=cfg.min_reason_words)
        assert rewards == group["rewards"] and (unfinished, illegal) == (group["unfinished"], group["illegal"])
        counts["groups"] += 1
        counts["replies"] += len(texts)
        counts["unfinished"] += unfinished
        counts["illegal_or_short"] += illegal
        counts["mixed_raw"] += {FOLD, CALL}.issubset(actions)
        counts["nonconstant_rewards"] += max(rewards) - min(rewards) > 1e-8
        mixed = {FOLD, CALL}.issubset(eligible)
        counts["mixed_eligible"] += mixed
        if mixed:
            right = mean(r for a, r in zip(eligible, rewards) if a == best)
            wrong = mean(r for a, r in zip(eligible, rewards) if a is not None and a != best)
            counts["mixed_favoring_correct"] += right > wrong + 1e-8
        key = "must_fold" if best == FOLD else "must_call"
        counts[key + "_groups"] += 1
        counts[key + "_with_correct_eligible"] += best in eligible
        counts[key + "_correct_replies"] += eligible.count(best)
        counts[key + "_replies"] += len(eligible)
        if group["ended"] is not None:
            assert len(group["ended"]) == len(eligible)
            counts["known_stop_flags"] += len(eligible)
            counts["known_stops"] += sum(group["ended"])
            finished = [a for a, ended in zip(eligible, group["ended"]) if ended]
            counts["mixed_eligible_and_stopped"] += {CALL, FOLD}.issubset(finished)
    return dict(counts)


def greedy_errors(folder, hands, tasks, when):
    """Describe whether a missed decision was a legal move, a parsing failure, or an unfinished reply."""
    strata = defaultdict(Counter)
    output = rows(folder / f"{when}-greedy.jsonl")
    for record, (table, point, _, best, _) in zip(output, tasks, strict=True):
        reply = record["replies"][0]
        action, answered = table.read(reply["text"], point, "brief")
        counts = strata[hands[record["hand"]].stratum]
        if not reply["finished"]:
            counts["unfinished"] += 1
        elif not answered or action is None:
            counts["unparseable"] += 1
        elif action != best:
            counts["wrong_legal_move"] += 1
        else:
            counts["correct"] += 1
    return {key: dict(c) for key, c in strata.items()}


def durable(path, content):
    if path.exists():
        assert path.read_text() == content
    else:
        with path.open("x") as f:
            f.write(content)


def adapter_change(start, end):
    import numpy as np
    from safetensors import safe_open

    squared = 0.0
    changed = 0
    with safe_open(str(start), framework="numpy") as initial, safe_open(str(end), framework="numpy") as final:
        assert initial.keys() == final.keys()
        for key in initial.keys():
            a, b = initial.get_tensor(key), final.get_tensor(key)
            assert a.dtype == b.dtype and a.shape == b.shape
            delta = a.astype(np.float64) - b
            squared += float(np.sum(delta * delta))
            changed += int(np.any(delta))
        assert math.isfinite(squared)
        return {"tensors": len(initial.keys()), "changed_tensors": changed, "l2_change": math.sqrt(squared)}


def report():
    root = study.ROOT
    bank = study.read(root / "hands.json")
    bank_hash = study.digest(root / "hands.json")
    assert bank["start"] == study.START_HASH
    for path, checksum in study.read(root / "protocol.json")["inputs"].items():
        assert study.digest(Path(path)) == checksum
    hands = [study.make_hand(h) for h in bank["eval"]]
    assert len(hands) == 96 and len(set(hands)) == 96
    tasks = [z for h in hands for z in study.examples(h)]
    endpoints = {}
    decisions = {}
    for arm in study.ARMS:
        seeds = []
        for seed in study.SEEDS:
            folder = root / "recovered" / f"{arm}-{seed}"
            receipt = study.read(folder / "complete.json")
            steps = rows(folder / "steps.jsonl")
            assert [r["step"] for r in steps] == list(range(1, study.STEPS + 1))
            assert all(math.isfinite(r["loss"]) for r in steps)
            assert (receipt["start"], receipt["bank"], receipt["steps"], receipt["arm"], receipt["seed"]) == (
                study.START_HASH, bank_hash, study.STEPS, arm, seed)
            final_hash = study.digest(folder / "adapter" / "adapter_model.safetensors")
            assert final_hash == receipt["end"]
            delta = adapter_change(study.OLD / "adapter_model.safetensors",
                                   folder / "adapter" / "adapter_model.safetensors")
            run = {"seed": seed, "end_sha256": final_hash, "adapter_change": delta}
            for when in ("before", "after"):
                run[when] = assess(folder, when, hands, tasks)
                assert run[when] == receipt[when]
                run[f"{when}_greedy_decisions"] = greedy_errors(folder, hands, tasks, when)
            if arm == "selfplay":
                run["signal_counts"] = signal(folder, [study.make_hand(h) for h in bank["train"][str(seed)]], seed)
            seeds.append(run)
        endpoints[arm] = seeds
        before = mean(r["before"]["greedy"]["paired_accuracy"] for r in seeds)
        after = mean(r["after"]["greedy"]["paired_accuracy"] for r in seeds)
        passed_seeds = sum(r["after"]["greedy"]["paired_accuracy"] >= .75 for r in seeds)
        decisions[arm] = {
            "before": before, "after": after, "gain": after - before, "seeds_at_75": passed_seeds,
            "passed": after >= .75 and after - before >= .25 and passed_seeds >= 2,
            "sampled_before": mean(r["before"]["sampled"]["paired_accuracy"] for r in seeds),
            "sampled_after": mean(r["after"]["sampled"]["paired_accuracy"] for r in seeds),
            "final_by_stratum": {s: mean(r["after"]["greedy"]["strata"][s] for r in seeds)
                                 for s in seeds[0]["after"]["greedy"]["strata"]},
        }
    totals = Counter()
    for r in endpoints["selfplay"]:
        totals.update(r["signal_counts"])
    result = {"starting_adapter_sha256": study.START_HASH, "hands_sha256": bank_hash,
              "held_out_pairs": len(hands), "paired_training_seeds": list(study.SEEDS),
              "updates_per_arm": study.STEPS, "results": decisions, "runs": endpoints, "rl_signal_counts": dict(totals)}
    lines = ["# Checkpoint 120 on paired high/low hands", "",
             "Each answer faces a final bet. Changing one rule word reverses the correct move. "
             "A pair earns credit when the model gets both decisions right. All 96 test pairs use fresh values and stakes.", "",
             "| Method | Training seed | Greedy before | Greedy after | Sampled before | Sampled after |",
             "|---|---:|---:|---:|---:|---:|"]
    for arm, seeds in endpoints.items():
        for r in seeds:
            values = [r[when][mode]["paired_accuracy"] for mode in ("greedy", "sampled") for when in ("before", "after")]
            lines.append("| " + " | ".join([arm, str(r["seed"])] + [f"{v:.1%}" for v in values]) + " |")
    lines.extend(["", "## Fixed decision rule", ""])
    for arm, d in decisions.items():
        status = "passed" if d["passed"] else "fell short of"
        lines.append(f"- {arm.capitalize()} {status} the pilot criterion. Mean final accuracy was {d['after']:.1%}, "
                     f"a change of {100*d['gain']:+.1f} percentage points. {d['seeds_at_75']} of 3 seeds reached 75%.")
    lines.extend(["", "## Transfer to new wording and seats", "",
                  "Mean final paired accuracy across the three training seeds. Each cell uses 24 held-out hands per seed.", "",
                  "| Method | Familiar seat and wording | New seat | New wording | New seat and wording |",
                  "|---|---:|---:|---:|---:|"])
    for arm, d in decisions.items():
        strata = d["final_by_stratum"]
        order = ("seat2-original", "seat1-original", "seat2-retold", "seat1-retold")
        lines.append("| " + " | ".join([arm] + [f"{strata[s]:.1%}" for s in order]) + " |")
    lines.extend(["", "## What the reward saw", "",
                  f"Both actions were sampled in {totals['mixed_raw']:,} of {totals['groups']:,} groups. "
                  f"Both met the reasoning-length requirement in {totals['mixed_eligible']:,} groups. "
                  f"The correct move earned the higher reward in {totals['mixed_favoring_correct']:,} of those groups. "
                  f"On hands where folding was optimal, the model produced {totals['must_fold_correct_replies']:,} eligible folds "
                  f"across {totals['must_fold_replies']:,} sampled replies. "
                  f"{totals['nonconstant_rewards']:,} of all groups had any reward variation among their eight replies.",
                  "", "These results apply to a single starting checkpoint on terminal decisions with a known optimal move. "
                  "Poker and liar’s-dice transfer were outside this assessment. Each method saw the same prompts "
                  "and update count. Solver training used one demonstration per prompt, and reward training sampled eight replies."])
    durable(root / "results.json", json.dumps(result, indent=2, allow_nan=False) + "\n")
    durable(root / "results.md", "\n".join(lines) + "\n")
    return result


if __name__ == "__main__":
    report()
