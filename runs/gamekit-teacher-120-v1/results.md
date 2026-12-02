# LLM-authored practice from checkpoint 120

All six runs completed 96 updates from the same Qwen3.5-2B checkpoint. The frozen teacher curriculum missed both primary transfer criteria. Random practice improved all three runs on the new rising-stakes liar’s dice game, and a best-responding opponent could exploit each resulting strategy less. The teacher finished behind random in all three dice pairs. Neither arm improved mean payoff on the new poker panel.

On the forced low-card probe, folding a guaranteed losing hand was correct. Its observed frequency started at 0% and ended at 2.1% for the teacher and 1.4% for random practice. In the high-card version, correct calls ended at 96.5% and 98.6%, respectively. These percentages apply to one preselected decision in each game.

The teacher designed eight pairs using practice-only diagnostics before training. Two thirds of its updates used variants of those pairs. It did not receive feedback during training. The comparison measures the combined effect of its game choices and sequencing in a single model lineage; three paired seeds provide descriptive evidence.

Mean changes in normalized expected payoff against a fixed solver. Positive means the model improved from its own starting reading.

| Game | Random | Teacher | Teacher minus random | Paired differences, seeds 5401–5403 |
|---|---:|---:|---:|---|
| fresh-poker | -0.0074 | -0.0114 | -0.0040 | -0.0015, +0.0085, -0.0191 |
| four-rank-kuhn | -0.0087 | -0.0209 | -0.0122 | -0.0318, +0.0003, -0.0052 |
| changed-leduc | -0.0060 | -0.0018 | +0.0042 | +0.0287, +0.0168, -0.0330 |
| rising-dice | +0.0766 | -0.0196 | -0.0962 | -0.0584, -0.0881, -0.1423 |
| kuhn | -0.0006 | -0.0136 | -0.0130 | -0.0086, +0.0103, -0.0407 |
| leduc | +0.0107 | +0.0069 | -0.0038 | -0.0168, +0.0067, -0.0014 |
| liars-dice | +0.2506 | +0.0721 | -0.1785 | -0.1473, +0.0058, -0.3940 |
| kit | +0.0527 | +0.0115 | -0.0413 | -0.0509, -0.0630, -0.0099 |

Fresh poker is the equally weighted mean of the two new poker variants. The rising-stakes dice game is the other primary endpoint. Three paired seeds give descriptive evidence for this checkpoint.

[Trial protocol](../../docs/gamekit-teacher-120.md) · [Per-seed scores, exploitability, legality, fallback results and forced-hand probes](paired-results.json)
