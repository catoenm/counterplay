# Checkpoint 120 on paired high/low hands

Each answer faces a final bet. Changing one rule word reverses the correct move. A pair earns credit when the model gets both decisions right. All 96 test pairs use fresh values and stakes.

| Method | Training seed | Greedy before | Greedy after | Sampled before | Sampled after |
|---|---:|---:|---:|---:|---:|
| solver | 6101 | 6.2% | 67.7% | 1.6% | 74.0% |
| solver | 6102 | 6.2% | 61.5% | 1.6% | 66.9% |
| solver | 6103 | 6.2% | 93.8% | 1.6% | 92.2% |
| selfplay | 6101 | 6.2% | 0.0% | 1.6% | 1.0% |
| selfplay | 6102 | 6.2% | 0.0% | 1.6% | 0.0% |
| selfplay | 6103 | 6.2% | 0.0% | 1.6% | 2.6% |

## Fixed decision rule

- Solver fell short of the pilot criterion. Mean final accuracy was 74.3%, a change of +68.1 percentage points. 1 of 3 seeds reached 75%.
- Selfplay fell short of the pilot criterion. Mean final accuracy was 0.0%, a change of -6.2 percentage points. 0 of 3 seeds reached 75%.

## Transfer to new wording and seats

Mean final paired accuracy across the three training seeds. Each cell uses 24 held-out hands per seed.

| Method | Familiar seat and wording | New seat | New wording | New seat and wording |
|---|---:|---:|---:|---:|
| solver | 98.6% | 100.0% | 59.7% | 38.9% |
| selfplay | 0.0% | 0.0% | 0.0% | 0.0% |

## What the reward saw

Both actions were sampled in 44 of 1,536 groups. Both met the reasoning-length requirement in 44 groups. The correct move earned the higher reward in 44 of those groups. On hands where folding was optimal, the model produced 20 eligible folds across 6,144 sampled replies. 65 of all groups had any reward variation among their eight replies.

These results apply to a single starting checkpoint on terminal decisions with a known optimal move. Poker and liar’s-dice transfer were outside this assessment. Each method saw the same prompts and update count. Solver training used one demonstration per prompt, and reward training sampled eight replies.
