# Thinking on held-out poker and liar’s dice

Scores are normalized expected payoff against a fixed solver, averaged across both seats. The poker score weights four-rank poker and Leduc equally; dice uses a three-face escalating-stakes game.

| Checkpoint | Poker off | Poker on | Dice off | Dice on |
|---|---:|---:|---:|---:|
| original | -0.1383 | -0.1777 | -0.3277 | -0.2533 |
| warm | -0.1652 | -0.1428 | -0.2289 | -0.2753 |
| selfplay-7201 | -0.0994 | -0.1257 | -0.2757 | -0.2469 |
| selfplay-7202 | -0.2576 | -0.2101 | -0.3492 | -0.2792 |
| selfplay-7203 | -0.1636 | -0.1503 | -0.3252 | -0.2566 |

## Continuation versus the shared warm-up

| Mode | Game | Mean payoff change | 95% draw interval | Changes by training seed | Change in exploitability |
|---|---|---:|---:|---|---:|
| off | poker | -0.0083 | [-0.0236, +0.0100] | +0.0658, -0.0924, +0.0017 | +0.2071 |
| off | dice | -0.0878 | [-0.1170, -0.0575] | -0.0468, -0.1204, -0.0964 | -0.1734 |
| on | poker | -0.0193 | [-0.0455, +0.0147] | +0.0171, -0.0673, -0.0076 | +0.1145 |
| on | dice | +0.0144 | [-0.0249, +0.0512] | +0.0283, -0.0039, +0.0186 | -0.0843 |

Thinking off showed mixed. Matching checkpoint seeds: 7202. Coverage of legal answers met the prespecified floor. Paired draw intervals did not resolve both directions.

Thinking on showed mixed. Matching checkpoint seeds: 7203. Coverage of legal answers fell below the prespecified floor. Paired draw intervals did not resolve both directions.

The intervals capture finite action sampling for these five checkpoints. All three training seeds share the same warm-up. The intervals leave uncertainty about other training seeds, game variants and opponents unmeasured.

## Responses within 2,048 output tokens

| Checkpoint | Mode | Legal | Truncated | Mean completion tokens | Generation minutes |
|---|---|---:|---:|---:|---:|
| original | off | 98.1% | 1.8% | 231 | 4.4 |
| original | on | 0.4% | 99.6% | 2044 | 14.7 |
| warm | off | 99.3% | 0.0% | 49 | 0.7 |
| warm | on | 16.6% | 82.8% | 1806 | 13.7 |
| selfplay-7201 | off | 99.5% | 0.0% | 63 | 1.1 |
| selfplay-7201 | on | 16.6% | 82.9% | 1841 | 13.9 |
| selfplay-7202 | off | 99.9% | 0.0% | 54 | 0.8 |
| selfplay-7202 | on | 7.1% | 92.7% | 1949 | 14.3 |
| selfplay-7203 | off | 99.7% | 0.0% | 45 | 0.7 |
| selfplay-7203 | on | 12.1% | 87.5% | 1885 | 14.0 |

Prespecified decision: `no_resolved_on_split`. An invalid decision uses the uniform legal fallback in the sensitivity check. Uniform play can score above a systematically bad policy. A payoff increase alone can therefore accompany many missing actions.

[Predeclared method](../../docs/gamekit-thinking-transfer.md) · [Per-game measurements and comparisons](results.json)
