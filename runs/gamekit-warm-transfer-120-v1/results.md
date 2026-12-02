# Equal-time self-play and demonstrations after a shared warm-up

All branches began at the same warmed Qwen3.5-2B adapter. The test required both decisions in a fresh rule-flip pair to be correct. Full-game scores are normalized expected payoff against a fixed solver, averaged over seats. Higher is better.

| Held-out test | Checkpoint 120 | After warm-up | Self-play | Demonstrations |
|---|---:|---:|---:|---:|
| fresh | 0.0% | 34.4% | 3.5% | 27.1% |
| poker | -0.1736 | -0.1913 | -0.1591 | -0.2413 |
| kuhn | -0.1514 | -0.1647 | -0.1375 | -0.2044 |
| leduc-1-raise | -0.1957 | -0.2178 | -0.1807 | -0.2782 |
| liars-dice | -1.1892 | -0.7079 | -0.9691 | -0.9910 |

## Training time and paired differences

| Seed | Self-play seconds / updates | Demo seconds / updates | Fresh accuracy difference | Poker payoff difference | Dice payoff difference |
|---|---:|---:|---:|---:|---:|
| 7201 | 454.8 / 24 | 454.9 / 224 | -31.2% | +0.0809 | -0.2911 |
| 7202 | 446.1 / 24 | 446.3 / 236 | -16.7% | +0.0304 | +0.0675 |
| 7203 | 430.3 / 24 | 431.0 / 219 | -22.9% | +0.1353 | +0.2892 |

Differences above are self-play minus demonstrations. Higher values favor self-play. The poker score weights Kuhn and one-raise Leduc equally. The three training seeds share one warm-up, one model lineage and one fixed evaluation panel.

Method meeting the broad transfer criterion: neither.

[Protocol](../../docs/gamekit-warm-transfer-120.md) · [Raw-reply reconstruction, per-seed metrics and timing](results.json)
