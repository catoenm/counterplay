"""Ask an offline, frozen language model to design games from practice-only mistakes."""
import json
from pathlib import Path
import sys

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

ROOT = Path("runs/gamekit-teacher-120-v1/teacher")
DIAG = Path("runs/gamekit-practice-durable-v1/recovered/runs/gamekit/practice-targeted-s5301/practice-diagnostics.jsonl")
MODEL = "mlx-community/Qwen3-8B-4bit"


def main():
    folder = next((Path.home() / ".cache/huggingface/hub/models--mlx-community--Qwen3-8B-4bit/snapshots").iterdir())
    model, tokenizer = load(str(folder))
    diagnostic = json.loads(DIAG.open().readline())
    assert diagnostic["step"] == 0
    for lesson in ("bet", "claims"):
        wanted = "bet/low" if lesson == "bet" else "claims/total"
        evidence = []
        for g in diagnostic["games"]:
            if g["kind"] == wanted:
                cases = [(point, counts) for point, counts in g["action_counts"].items()
                         if "second" in point and point.endswith("after " + ("r" if lesson == "bet" else "c1"))]
                evidence.append([g["game"], cases, g["share_of_random"]])
        spec = (
            'Invent two betting games using one shared deck (3 or 4 distinct positive numbers, one copy each, one card per player), '
            'a positive ante and a positive single bet of a DIFFERENT size. Choose two different rules from high, low, near, wild. '
            'For near, target is a number. For wild, target must be one of your card values and wins against any non-wild. '
            'Make the best move for a player facing a bet holding exactly the same card change from fold to call across your pair. '
            'Return keys values (ascending list), ante, bet, rules (two strings), targets (two integers, zero where unused).'
            if lesson == "bet" else
            'Invent two claims games with one shared three- or four-faced numbered die, one independent roll per seat. '
            'Each game has three increasing claims that the sum of the two private numbers reaches a threshold. '
            'A player challenges or raises to a later claim; the highest claim is automatically challenged. '
            'Design DIFFERENT ladders for the same dice, so holding the same value after the same numbered claim, '
            'challenging switches from better than raising to worse. All thresholds should be achievable. '
            'Return keys values (ascending list), ladders (two lists of three increasing integers), stake (positive integer), '
            'increment (nonnegative integer charged for each later claim).')
        start = 12 if "--structured" in sys.argv else 0
        for attempt in range(start, start + 12):
            prompt = ('You design training games for a learner. Here are its practice-only sampled actions. '
                      'One row lists a private observation and counts of decisions. ' + json.dumps(evidence)
                      + '\n' + spec + '\nUse small integers under 30, positive values, and no names for the cards or dice. '
                      f'Invent design number {attempt+1}. Return one JSON object only.')
            if start:
                faces = ([2,5,9], [1,4,8], [3,7,10,13], [2,6,11,14])[attempt % 4]
                keys = ('"ante": INT, "bet": INT, "rules": ["RULE","RULE"], "targets": [INT,INT]'
                        if lesson == "bet" else '"ladders": [[A,B,C],[D,E,F]], "stake": INT, "increment": INT')
                prompt += (f'\nUse these actual face numbers: {faces}. Start the answer with {{"values": {faces}, '
                           f'and complete the remaining fields {keys}. Do not invent extra keys. '
                           f'All claim thresholds must exceed {2*min(faces)} and be at most {2*max(faces)}.')
            seed = 80301 + attempt + 100 * (lesson == "claims")
            mx.random.seed(seed)
            rendered = tokenizer.apply_chat_template([{"role":"user","content":prompt}], tokenize=False,
                                                      add_generation_prompt=True, enable_thinking=False)
            raw = generate(model, tokenizer, prompt=rendered, max_tokens=360,
                           sampler=make_sampler(temp=0.85, top_p=0.9), verbose=False)
            with (ROOT / f"{lesson}-{attempt:02d}.json").open("x") as stream:
                json.dump(dict(model=MODEL, revision=folder.name, seed=seed, prompt=prompt,response=raw), stream)
            print(lesson,attempt,flush=True)


if __name__ == "__main__":
    main()
