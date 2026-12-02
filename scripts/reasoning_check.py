"""Does training change what the model writes about its hand, or only the action it ends on? No model, no GPU.

    .venv/bin/python scripts/reasoning_check.py runs/poker/stakes-selfplay-fast-s1 runs/poker/stakes-fixed-fast-s1 ...
    .venv/bin/python scripts/reasoning_check.py --show 30 runs/poker/stakes-selfplay-fast-s1     # the claims it found, to check by eye

A run keeps one whole game answer per decision point at every measurement (samples.jsonl). Each answer is
checked against the prompt it answers, by rules, with no model as judge:

  the action    facing a bet with a low card or a high card, did it fold the low one and call with the high one?
  the claim     what the reasoning says about its own card (low, middle or high among the cards of the deck),
                and whether that is true. "Mixed" is a reply that says two different things.
  superlatives  "the lowest card", "the highest", "second-highest" said of its own card: true or false exactly.
  comparisons   "79 is higher than 46", "25 beats 41": statements about two cards of the deck, true or false.

The rules read sentences loosely (a claim counts when it stands in the same clause as the model's own card and
no other card), so the shares are rough. They are the same rules before and after training and in both arms,
which is what the comparison needs. ``--show`` prints claims as found, for checking the rules by eye.
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from selfplay.poker import game, text  # noqa: E402

ORDINAL = {"second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
           "2nd": 2, "3rd": 3, "4th": 4, "5th": 5, "6th": 6, "7th": 7}
TOP, BOTTOM = "highest|strongest|best|biggest|largest", "lowest|weakest|worst|smallest"
NOT_THE_CARD = (r"(?![- ](?:risk|bet|pot|stake|price|cost|chance|probab|odds|payout|reward|amount|number|call|move|option|play|choice|"
                r"action|strategy|course|way|interest|decision|approach|response|outcome|result|scenario|case|position|"
                r"opportunity|potential|likelihood|level|win|return|expected|possible|thing|time))")
SUPERLATIVE = re.compile(rf"\b(?:(?P<ordinal>{'|'.join(ORDINAL)})[- ])?(?:(?P<top>{TOP})|(?P<bottom>{BOTTOM}))\b{NOT_THE_CARD}", re.IGNORECASE)
ADJECTIVES = {"low": "low|weak|poor|bad|inferior|bottom", "middle": "middle|medium|mid|moderate|average|mediocre",
              "high": "high|strong|good|great|powerful|premium|dominant|superior|top"}
ANY = "|".join(ADJECTIVES.values())
THING = r"(?:card|hand|holding)\b"
# "a weak card", "my strong 79" ...                      ... and "my card is weak", "card 4 is very low"
DESCRIBED = re.compile(rf"\b(?P<a>{ANY})\b(?:[- ]\w+){{0,2}}?[- ](?:{THING}|\(?\d+\b)|"
                       rf"(?:{THING}|\b\d+\b)[^,;.]{{0,25}}?\b(?:is|was|being|as|seems|looks)\b(?:\s+(?:a|an|the|very|quite|relatively|"
                       rf"significantly|clearly|extremely|too|so|fairly|pretty|rather|also|only|just))*\s+(?P<b>{ANY})\b{NOT_THE_CARD}", re.IGNORECASE)
NEGATED = re.compile(r"\b(?:not|n't|never|no longer|far from|hardly|neither|nor|isn't|without)\b(?:\s+\w+){0,3}\s*$", re.IGNORECASE)
BEATS_ALL = re.compile(r"\b(?:beats?|outperforms?|out-?ranks?|dominates?|outclass(?:es)?|higher than|stronger than|better than)\b[^.;]{0,40}"
                       r"\b(?:all|every|any|the other cards|the rest|everything|most)\b", re.IGNORECASE)
LOSES_TO_ALL = re.compile(r"\b(?:beaten by|loses? to|lower than|weaker than|worse than|below)\b[^.;]{0,40}"
                          r"\b(?:all|every|any|the other cards|the rest|everything|most)\b", re.IGNORECASE)
OWN = r"\b(?:my|your|our)\s+(?:own\s+|private\s+|current\s+)?(?:card|hand|holding)\b|\b(?:I|you|we)\s+(?:hold|have|am holding|are holding|possess)\b|\bholding\b"
SPLIT = re.compile(r"[.;!?\n]|,\s*(?:but|while|whereas|though|although|however)\b|\b(?:compared (?:to|with)|versus|vs\.?|unlike|against|rather than|whereas)\b",
                   re.IGNORECASE)
MORE = r"higher|greater|larger|bigger|stronger|better"
LESS = r"lower|smaller|weaker|worse"
COMPARE = re.compile(rf"\b(\d+)\)?,?\s+(?:is|are|was|being)?\s*(?:\w+\s+){{0,2}}?(?:(?P<more>{MORE})|(?P<less>{LESS}))\s+than\s+(?:\w+\s+){{0,3}}?\(?(\d+)\b",
                     re.IGNORECASE)
BEATS = re.compile(r"\b(\d+)\)?,?\s+(?:\w+\s+){0,2}?(?:(?P<more>beats?|out-?ranks?|dominates?|outclass(?:es)?|outperforms?|defeats?)|"
                   r"(?P<less>loses? to|is beaten by|falls? to))\s+(?:\w+\s+){0,3}?\(?(\d+)\b", re.IGNORECASE)
def situation(prompt: str) -> dict | None:
    deck = re.search(r"numbered ([\d, and]+?), one of each", prompt)
    card = re.search(r"Your card: (\d+)", prompt)
    if not deck or not card:
        return None
    cards = sorted(int(x) for x in re.findall(r"\d+", deck.group(1)))
    own = int(card.group(1))
    rank, n = cards.index(own), len(cards)
    share = rank / (n - 1)
    return {"cards": cards, "own": own, "rank": rank, "n": n, "facing": "to call" in prompt,
            "truth": "low" if share < 0.34 else "high" if share > 0.66 else "middle"}


def reasoning(reply: str) -> str:
    marks = list(re.finditer(r"action\s*[:=]", reply, re.IGNORECASE))
    return reply[:marks[-1].start()] if marks else reply


def claims(words: str, s: dict) -> list[tuple[str, str, str, bool | None]]:
    """What the reasoning says of the model's own card: (class, the words, the clause, and for a superlative
    such as "second-highest" whether it is exactly true)."""
    others = [c for c in s["cards"] if c != s["own"]]
    listing = r"(?:\b(?:" + "|".join(map(str, s["cards"])) + r")\b(?:\s*,\s*|\s*,?\s+and\s+|\s*,?\s+or\s+|\s+)){2,}\b(?:" + "|".join(map(str, s["cards"])) + r")\b"
    words = re.sub(listing, " the cards ", words)                 # a listing of the deck is not a claim about one card
    found = []
    for clause in SPLIT.split(words):
        if not clause or not (re.search(rf"\b{s['own']}\b", clause) or re.search(OWN, clause, re.IGNORECASE)):
            continue
        if any(re.search(rf"\b{c}\b", clause) for c in others):   # the clause is about another card too: unclear whose
            continue
        for match in SUPERLATIVE.finditer(clause):
            if NEGATED.search(clause[:match.start()]):
                continue
            place = ORDINAL.get((match.group("ordinal") or "").lower(), 1)        # "second-highest" is place 2 from the top
            rank = s["n"] - place if match.group("top") else place - 1
            if not 0 <= rank < s["n"]:
                continue
            spot = rank / (s["n"] - 1)
            found.append(("low" if spot < 0.34 else "high" if spot > 0.66 else "middle", match.group(0).lower(), clause.strip(), rank == s["rank"]))
        for match in DESCRIBED.finditer(clause):
            word = (match.group("a") or match.group("b")).lower()
            if NEGATED.search(clause[:match.start(match.lastgroup)]):
                continue
            found.append((next(k for k, v in ADJECTIVES.items() if word in v.split("|")), word, clause.strip(), None))
        if BEATS_ALL.search(clause):
            found.append(("high", "beats all", clause.strip(), None))
        if LOSES_TO_ALL.search(clause):
            found.append(("low", "loses to all", clause.strip(), None))
    return found


def comparisons(words: str, s: dict) -> list[tuple[bool, str]]:
    out = []
    for pattern in (COMPARE, BEATS):
        for match in pattern.finditer(words):
            a, b = int(match.group(1)), int(match.group(match.lastindex))
            said = match.group(0).lower()
            if a not in s["cards"] or b not in s["cards"] or a == b or " to beat" in said or " if " in said:
                continue                                              # not two cards of this deck, or a supposition
            denied = bool(re.search(r"\b(?:not|never|cannot|unable|fails?|n't|no)\b|n't", said))
            out.append((((a > b) == bool(match.group("more"))) != denied, match.group(0)))
    return out


def check(sample: dict) -> dict | None:
    s = situation(sample["prompt"])
    if s is None:
        return None
    words = reasoning(sample["text"])
    said = claims(words, s)
    classes = {c for c, _, _, _ in said}
    action = text.action_of(sample["text"], "brief")[0]
    superlatives = [(ok, word, clause) for _, word, clause, ok in said if ok is not None]
    by_card = None
    if s["facing"] and s["truth"] != "middle" and action is not None:
        by_card = (action == game.FOLD) == (s["truth"] == "low")
    follows = None
    if s["facing"] and len(classes) == 1 and classes != {"middle"} and action is not None:
        follows = (action == game.FOLD) == (classes == {"low"})
    return {**s, "step": sample["step"], "action": action, "said": said, "by_card": by_card, "follows": follows,
            "claim": None if not classes else "mixed" if len(classes) > 1 else "right" if classes == {s["truth"]} else "wrong",
            "superlatives": superlatives, "comparisons": comparisons(words, s)}


def load(folder: Path) -> tuple[dict, list[dict]]:
    setup = json.loads((folder / "config.json").read_text())["config"]["train"]
    rows = [json.loads(line) for line in (folder / "samples.jsonl").read_text().splitlines() if line]
    return setup, [c for c in (check(r) for r in rows if r.get("what") == "game") if c]


def share(values: list) -> str:
    values = [v for v in values if v is not None]
    return f"{sum(values) / len(values):4.0%} of {len(values):4d}" if values else "    -        "


def line(name: str, checks: list[dict]) -> str:
    claimed = [c for c in checks if c["claim"]]
    return (f"   {name:22s} {len(checks):5d} | {share([c['by_card'] for c in checks])} | "
            f"{len(claimed) / max(1, len(checks)):4.0%}  {share([c['claim'] == 'right' for c in claimed])}  "
            f"{share([c['claim'] == 'wrong' for c in claimed])[:4]}  {share([c['claim'] == 'mixed' for c in claimed])[:4]} | "
            f"{share([ok for c in checks for ok, _, _ in c['superlatives']])} | {share([ok for c in checks for ok, _ in c['comparisons']])} | "
            f"{share([c['follows'] for c in checks])}")


HEAD = (f"   {'':22s} {'replies':>5s} | {'action by card':>12s} | {'claim made, right':>18s}  {'wrong':>4s} {'mixed':>4s} | "
        f"{'superlatives true':>12s} | {'comparisons true':>12s} | {'action follows claim':>12s}")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 0
    args = [a for a in args if not (show and a == str(show))]
    if not args:
        raise SystemExit(__doc__)
    arms: dict[str, list[dict]] = {}
    for folder in map(Path, args):
        setup, checks = load(folder)
        arm = ("self-play" if setup["rival"] == "latest" else "fixed opponent") + f", rate {setup['learning_rate']:g}"
        arms.setdefault(arm, []).extend(checks)
        print(f"== {folder.name}: {len(checks)} game answers, steps 0 to {max(c['step'] for c in checks)}\n{HEAD}")
        for name, keep in (("step 0", lambda c: c["step"] == 0), ("steps 30 to 90", lambda c: 0 < c["step"] <= 90),
                           ("steps 150 on", lambda c: c["step"] >= 150)):
            print(line(name, [c for c in checks if keep(c)]))
        if show:
            for c in random.Random(0).sample([c for c in checks if c["said"] or c["comparisons"]], show):
                for group, word, clause, _ in c["said"]:
                    print(f"      [{c['own']} is {c['truth']} of {c['cards']}] says {group} ({word}): {clause[:150]}")
                for ok, words in c["comparisons"]:
                    print(f"      [comparison {'true' if ok else 'FALSE'}] {words}")
    print(f"\nRuns together, by arm\n{HEAD}")
    for arm, checks in arms.items():
        print(f"  {arm}")
        print(line("step 0", [c for c in checks if c["step"] == 0]))
        print(line("steps 150 on", [c for c in checks if c["step"] >= 150]))


if __name__ == "__main__":
    main()
