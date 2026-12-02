# Game-kit practice results

All 18 RunPod practice runs reached 96 updates. Nine paired comparisons cover three starting checkpoints and three training seeds per checkpoint. Both practice methods improved the base and 40-update models on the 12 held-out kit games in every repeat. At the 120-update checkpoint, random practice was flat on average and targeted practice scored lower than random in all three pairs.

The clearest transfer was from the base model to small liar’s dice. Targeted practice improved payoff against the fixed solver in all three runs and beat random practice in each pair. At step 40 both methods improved dice payoff by about 0.15. At step 120 both declined by about 0.095. On Kuhn poker, average gains were modest for both methods. Leduc poker showed small mean changes, with gains concentrated at step 40.

Replacing invalid replies with uniformly random legal moves preserved the base-model dice advantage. The trained base models nevertheless became more exploitable on dice on average, including under targeted practice. Performance against the fixed solver and vulnerability to an opponent that adapts are distinct outcomes.

The base and step-40 checkpoints differed on independent calibration games. The separate test of step 40 versus step 120 was inconclusive. These results describe one Qwen3.5-2B lineage and three seeds per comparison. All named games were withheld from this experiment’s training.

Starting checkpoints had 0, 40, and 120 prior updates.

Mean change in expected payoff against the solver, in normalized units. Higher is better.

| Starting step | Game | Random gain | Targeted gain | Targeted minus random | Three paired differences |
|---:|---|---:|---:|---:|---|
| 0 | kit | +0.1033 | +0.1049 | +0.0016 | +0.0536, -0.0661, +0.0174 |
| 0 | kuhn | +0.0192 | +0.0144 | -0.0048 | +0.0117, -0.0293, +0.0033 |
| 0 | leduc | -0.0017 | +0.0017 | +0.0035 | +0.0041, -0.0057, +0.0119 |
| 0 | liars-dice | +0.0004 | +0.1570 | +0.1566 | +0.2692, +0.0602, +0.1403 |
| 40 | kit | +0.0485 | +0.0662 | +0.0177 | +0.0280, +0.0397, -0.0147 |
| 40 | kuhn | +0.0054 | +0.0142 | +0.0088 | +0.0004, +0.0156, +0.0104 |
| 40 | leduc | +0.0055 | +0.0091 | +0.0036 | +0.0066, +0.0072, -0.0030 |
| 40 | liars-dice | +0.1504 | +0.1482 | -0.0022 | -0.0307, +0.1123, -0.0883 |
| 120 | kit | +0.0001 | -0.0149 | -0.0150 | -0.0151, -0.0180, -0.0119 |
| 120 | kuhn | +0.0086 | +0.0109 | +0.0023 | +0.0021, +0.0215, -0.0168 |
| 120 | leduc | -0.0010 | -0.0007 | +0.0003 | -0.0054, +0.0068, -0.0006 |
| 120 | liars-dice | -0.0940 | -0.0962 | -0.0022 | +0.1792, +0.0864, -0.2723 |

Each arm received 96 updates for each of three seeds. The paired data file includes starting and ending scores, legal reply rates, exploitability, and a sensitivity check that plays a random legal move when a reply is invalid. The skill ranking uses separate calibration games.

[Per-seed scores, legal-answer rates, exploitability and fallback results](recovered/runs/gamekit-practice-study-v1/paired-results.json) · [Comparison protocol](../../docs/gamekit-practice-comparison.md) · [RunPod receipts and posted costs](cost-reconciliation.json)
