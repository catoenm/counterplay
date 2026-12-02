"""Putting the battery to a model and summarizing what it got right."""
from __future__ import annotations

import random
from typing import Any

from .questions import GROUPS, Question, final_answer, generate, grade

GSM8K_FORMAT = 'Finish with a line of the form "Answer: X", where X is a number.'


def standard_questions(count: int) -> list[Question]:
    """The first ``count`` test problems of GSM8K (grade-school word problems), as a link to a published
    benchmark. Needs the ``datasets`` library and the network; the caller decides what to do without them."""
    import datasets
    rows = datasets.load_dataset("openai/gsm8k", "main", split="test").select(range(count))
    return [Question("gsm8k", f"{row['question']} {GSM8K_FORMAT}", row["answer"].split("####")[-1].strip().replace(",", ""), "number",
                     template="gsm8k") for row in rows]


# BIG-Bench Hard (Suzgun et al., 2022): 27 tasks picked because the models of the day did worse than people on them.
# As held at huggingface.co/datasets/lukaemon/bbh: one "test" split per task, columns "input" and "target".
BBH_TASKS = ("boolean_expressions", "causal_judgement", "date_understanding", "disambiguation_qa", "dyck_languages", "formal_fallacies",
             "geometric_shapes", "hyperbaton", "logical_deduction_five_objects", "logical_deduction_seven_objects",
             "logical_deduction_three_objects", "movie_recommendation", "multistep_arithmetic_two", "navigate", "object_counting",
             "penguins_in_a_table", "reasoning_about_colored_objects", "ruin_names", "salient_translation_error_detection", "snarks",
             "sports_understanding", "temporal_sequences", "tracking_shuffled_objects_five_objects",
             "tracking_shuffled_objects_seven_objects", "tracking_shuffled_objects_three_objects", "web_of_lies", "word_sorting")
_BBH_WORDS = ("yes", "no", "true", "false", "valid", "invalid")


def bbh_question(task: str, text: str, target: str) -> Question:
    """One BIG-Bench Hard row as a question. Its answer is a lettered option, one of a few words, a whole number,
    or (two tasks) a line of text that has to match as written."""
    target = target.strip()
    if len(target) == 3 and target[0] == "(" and target[2] == ")" and target[1].isalpha():
        kind, answer, form = "choice", target[1], 'Finish with a line of the form "Answer: (X)", where X is the letter of the option.'
    elif target.lower() in _BBH_WORDS:
        pair = {"yes": "Yes or No", "no": "Yes or No", "true": "True or False", "false": "True or False"}.get(target.lower(), "valid or invalid")
        kind, answer, form = "choice", target, f'Finish with a line of the form "Answer: X", where X is {pair}.'
    elif target.lstrip("-").isdigit():
        kind, answer, form = "number", target, GSM8K_FORMAT
    else:
        kind, answer, form = "text", target, 'Finish with a line of the form "Answer: X", where X is the answer and nothing else.'
    return Question(f"bbh/{task}", f"{text.strip()}\n{form}", answer, kind)


def bbh_questions(per_task: int, tasks: tuple[str, ...] = BBH_TASKS) -> list[Question]:
    """The first ``per_task`` test rows of each BIG-Bench Hard task (a task has 250, three have fewer): a published
    benchmark with more room at the top than GSM8K. Needs the ``datasets`` library and the network."""
    import datasets
    out: list[Question] = []
    for task in tasks:
        rows = datasets.load_dataset("lukaemon/bbh", task, split="test")
        out += [bbh_question(task, row["input"], row["target"]) for row in rows.select(range(min(per_task, len(rows))))]
    return out


def answer_part(reply: str, thinking: bool) -> str:
    """The reply without its reasoning. A reply that never closes its reasoning has no answer."""
    if "</think>" in reply:
        return reply.split("</think>")[-1]
    return "" if thinking else reply


BRIEF = "Work it out step by step, briefly. "      # asked for when the model's own reasoning channel is off


def ask(questions: list[Question], sample, *, thinking: bool, max_tokens: int, temperature: float = 0.0,
        seed: int | None = 0, lead: str = "", keep: int = 0, whole: bool = False) -> dict[str, Any]:
    """Ask every question once. Returns accuracy overall, by group, by family and by template (a question
    without a template counts under its family), how many replies finished and gave a final answer, the mean
    reply length, and one character per question (1 right, 0 wrong) so that two askings can be compared
    question by question. ``lead`` is put before every question (``BRIEF`` when the reasoning has to be asked
    for). ``keep`` returns that many whole replies, the first of each family; ``whole`` also returns every reply
    with its mark, under "replies", for reading why marks changed."""
    replies = sample([lead + q.prompt for q in questions], thinking=thinking, max_tokens=max_tokens, temperature=temperature, seed=seed)
    right = [grade(q, answer_part(r["text"], thinking)) for q, r in zip(questions, replies)]
    def share(indexes: list[int]) -> float:
        return sum(right[i] for i in indexes) / len(indexes) if indexes else float("nan")
    families = sorted({q.family for q in questions})
    of_template = [q.template or q.family for q in questions]
    groups = sorted({q.group if q.family != "gsm8k" else "standard" for q in questions})
    in_group = {g: [i for i, q in enumerate(questions) if (q.group if q.family != "gsm8k" else "standard") == g] for g in groups}
    every = ([{"index": i, "family": q.family, "truth": q.answer, "right": ok, "text": r["text"], "tokens": r["tokens"],
               "finished": r["finished"]} for i, (q, r, ok) in enumerate(zip(questions, replies, right))] if whole else None)
    return {**({"replies": every} if whole else {}),
            "questions": len(questions), "accuracy": share(list(range(len(questions)))),
            "by_group": {g: share(in_group[g]) for g in groups},
            "by_family": {f: share([i for i, q in enumerate(questions) if q.family == f]) for f in families},
            "by_template": {t: share([i for i, name in enumerate(of_template) if name == t]) for t in sorted(set(of_template))},
            "finished": sum(r["finished"] for r in replies) / len(replies),
            "answered": sum(final_answer(answer_part(r["text"], thinking)) is not None for r in replies) / len(replies),
            "mean_tokens": sum(r["tokens"] for r in replies) / len(replies),
            "right": "".join("1" if ok else "0" for ok in right),
            "samples": [{"family": q.family, "prompt": lead + q.prompt, "truth": q.answer, "right": ok, **r}
                        for q, r, ok in _first_of_each_family(questions, replies, right, keep)]}


def _first_of_each_family(questions, replies, right, keep: int):
    seen: dict[str, int] = {}
    for q, r, ok in zip(questions, replies, right):
        if seen.get(q.family, 0) < keep:
            seen[q.family] = seen.get(q.family, 0) + 1
            yield q, r, ok


def change(before: str, after: str, indexes: list[int] | None = None, resamples: int = 4000, seed: int = 0,
           clusters: list[str] | None = None) -> dict[str, Any]:
    """The change in accuracy between two askings of the same questions, in percentage points, with a 95%
    interval from resampling questions. ``before`` and ``after`` are the "right" strings of ``ask``.

    Questions that share a wording tend to be gained or lost together, and resampling them one by one then
    gives too narrow an interval. With ``clusters`` (one name per question of ``before``, such as the questions'
    templates) whole clusters are resampled instead: each resample draws as many clusters as there are among
    ``indexes``, with replacement, and takes the mean gain over all the questions in them. The result then also
    says how many distinct clusters there were."""
    indexes = list(range(len(before))) if indexes is None else indexes
    if clusters is not None and len(clusters) != len(before):
        raise ValueError(f"{len(clusters)} cluster names for {len(before)} questions")
    gains = [int(after[i]) - int(before[i]) for i in indexes]
    counted = {} if clusters is None else {"clusters": len({clusters[i] for i in indexes})}
    if not gains:
        return {"questions": 0, "change_points": float("nan"), "interval_95": [float("nan")] * 2, **counted}
    rng = random.Random(seed)
    if clusters is None:
        means = sorted(sum(rng.choice(gains) for _ in gains) / len(gains) for _ in range(resamples))
    else:
        members: dict[str, list[int]] = {}
        for i, gain in zip(indexes, gains):
            members.setdefault(clusters[i], []).append(gain)
        totals = [(sum(group), len(group)) for group in members.values()]
        means = []
        for _ in range(resamples):
            drawn = [rng.choice(totals) for _ in totals]
            means.append(sum(gained for gained, _ in drawn) / sum(size for _, size in drawn))
        means.sort()
    return {"questions": len(gains), "change_points": 100 * sum(gains) / len(gains),
            "interval_95": [100 * means[int(0.025 * resamples)], 100 * means[int(0.975 * resamples) - 1]],
            "newly_right": sum(g > 0 for g in gains), "newly_wrong": sum(g < 0 for g in gains), **counted}


def group_indexes(questions: list[Question]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for i, q in enumerate(questions):
        out.setdefault(q.group if q.family != "gsm8k" else "standard", []).append(i)
    return out


__all__ = ["BBH_TASKS", "GROUPS", "ask", "bbh_questions", "change", "generate", "group_indexes", "standard_questions"]
