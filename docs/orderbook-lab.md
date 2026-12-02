# Order-book lab: rerunnable self-play experiments

`selfplay/orderbook_lab` is one small trainer for the four-seat order-book game
(`selfplay/arena/orderbook_v3.py`). An experiment is a TOML file plus a seed.
Running it twice gives the same scenarios, the same sampling seeds and the same
evaluation panel, so results can be compared across seeds and across configs.

It replaces the per-version packages (`orderbook_selfplay_v3` … `v5`) for new
work. Those are left untouched as history.

## Setup

Training needs PyTorch, which the project's `.venv` does not have. A separate
environment keeps the two apart:

```sh
python3 -m venv .venv-lab
.venv-lab/bin/pip install torch transformers==5.20.2 safetensors==0.8.0 tokenizers==0.23.3 numpy
```

## Commands

```sh
# How the scripted bots score on the evaluation panels (no model, CPU only)
.venv-lab/bin/python -m selfplay.orderbook_lab bots configs/lab/rl-selfplay.toml

# Train and evaluate. Output goes to runs/lab/<config name>-s<seed>/
.venv-lab/bin/python -m selfplay.orderbook_lab run configs/lab/rl-selfplay.toml --seed 1

# Change any setting without editing the file
.venv-lab/bin/python -m selfplay.orderbook_lab run configs/lab/rl-selfplay.toml --seed 2 \
    --set train.updates=32 --set model.name=Qwen/Qwen3-0.6B

# Continue an interrupted run from its last checkpoint
.venv-lab/bin/python -m selfplay.orderbook_lab run configs/lab/rl-selfplay.toml --seed 1 --resume

# Compare finished runs (several seeds give the spread across runs)
.venv-lab/bin/python -m selfplay.orderbook_lab report runs/lab/rl-selfplay-s*

# Tests (the model tests are skipped where torch is missing)
.venv-lab/bin/python -m unittest tests.test_orderbook_lab
```

## Running on a rented GPU

`selfplay/orderbook_lab/cloud.py` rents one RunPod GPU, runs experiments on it,
copies the results back to `runs/lab/` and deletes the pod. It needs
`RUNPOD_API_KEY` in `.env` and uses the SSH key in `.secrets/cardinal-gpu/`.
It runs from the plain `.venv`; nothing heavy happens on the local machine.

```sh
# Read-only: prices, and what is running in the account
.venv/bin/python -m selfplay.orderbook_lab.cloud prices
.venv/bin/python -m selfplay.orderbook_lab.cloud status

# Dry run: prints the plan and the most it can cost, rents nothing
.venv/bin/python -m selfplay.orderbook_lab.cloud go configs/lab/sft-signal.toml --seeds 1 --hours 1.5 --max-usd 3

# The same with --yes rents the GPU, runs, copies results back and deletes the pod
.venv/bin/python -m selfplay.orderbook_lab.cloud go configs/lab/sft-signal.toml --seeds 1 --hours 1.5 --max-usd 3 --yes

# Delete every orderbook-lab pod and confirm it is gone.
# A reachable pod is first asked to delete itself, which tests its deadline.
.venv/bin/python -m selfplay.orderbook_lab.cloud down

# A config under configs/exchange/ runs in the exchange lab (docs/exchange.md); results go to runs/exchange/.
.venv/bin/python -m selfplay.orderbook_lab.cloud go configs/exchange/sft-both.toml --seeds 1 --hours 1.6 --max-usd 1.45

# A second launch at the same time: give it a slot name, before the command.
# Each launch deletes only its own pod; the last one out sweeps up any left over.
.venv/bin/python -m selfplay.orderbook_lab.cloud --slot b go configs/lab/rl-fixed-soft.toml --seeds 1 --hours 2 --max-usd 2 --yes
```

`up`, `run`, `logs`, `pull` and `down` do the same steps one at a time, for
keeping a pod across several experiments.

Cost controls:

- `--hours` and `--max-usd` are required. The worst case (hourly price times
  hours, plus disk) must fit under `--max-usd` or nothing is rented.
- Before renting, `go` checks the config and any `--set` overrides, that a
  starting checkpoint exists, and that the results would not overwrite a run
  already in `runs/lab/`.
- The pod is set to end itself at the deadline with the pod-scoped key RunPod
  puts in every pod: it tries to delete itself, then to stop itself. **This is
  not reliable.** Over fourteen pods between 2026-11-20 and 2026-11-22 the web API
  delete worked on ten (HTTP 204) and was refused on three (HTTP 403; the pod's
  old `runpodctl` got 401), and one more pod failed before the web API call was
  added. Pod age does not explain it. All four failures were on hosts in the
  77.93.143.x range and all ten successes were elsewhere, so it probably depends
  on where the pod lands; that is a pattern, not a documented rule. So only this
  launcher ends a pod (`go` finishing, or `down`): do not leave a launch
  unattended, and check `status` afterwards.
- **The computer running the launcher has to stay awake until the pod is
  deleted.** `caffeinate` and the app's keep-awake only prevent idle sleep; a
  laptop with its lid closed sleeps anyway, and the pod keeps billing. On
  2026-11-21 a launch stalled in the upload this way and cost $1.19 with no
  result. The step timeouts did not catch it, because they did not count time
  spent asleep. Once a job has started it runs on the pod by itself, but its
  results are only copied back, and the pod deleted, while this computer is
  awake. Since then: renting is refused while the lid is closed (unless
  `--closed-lid-ok` is given), every step's timeout counts real elapsed time, so
  a stalled step is ended the next time the computer is awake, and the log says
  when the computer was asleep during a run. One closed-lid case is known to
  work: on 2026-11-22 a MacBook on mains power stayed awake with its lid closed
  for at least 100 minutes while `caffeinate -s` was running, and two launches
  completed that way. Check it holds (for example with a timestamp written every
  few seconds) before relying on it. A MacBook with its lid closed and an
  external display attached is a normal desktop setup and also needs
  `--closed-lid-ok`: one launch completed that way on 2026-11-22, on mains power
  with `caffeinate -s` running and no sleep entries in `pmset -g log`.
- `go` copies back whatever results exist and deletes the pod when the job
  ends, fails or is interrupted.
- Only pods named `orderbook-lab-…` are ever deleted.
- The default GPU is an RTX 4090 (24 GB), which fits the 1.7B model. Pass
  `--gpu` for anything larger; `prices` lists the options.

This launcher does not read or write `budget.json`; the cap is whatever
`--max-usd` says on each command.

## Shipped experiments

| Config | What it tests |
|---|---|
| `sft-signal.toml` | Supervised positive control: can the model learn the profitable signal strategy through this prompt at all? |
| `sft-signal-long.toml` | The same control with four times the labelled decisions, adapters on every block, and top-choice evaluation. |
| `sft-signal-steps.toml` | `sft-signal-long` with 16 optimizer steps per update instead of one. Matches the signal bot (+30.90 per game). |
| `rl-fixed-opponents.toml` | Learning from profit against scripted opponents only. The control arm. |
| `rl-selfplay.toml` | Learning from profit with all four seats played by the current model. |
| `rl-league.toml` | Self-play against frozen earlier snapshots of the model. |
| `rl-fixed-warm.toml` | Learning from profit against scripted opponents, starting from the `sft-signal-steps` checkpoint (+30.90 per game). It made the policy worse (+20.45). |
| `rl-selfplay-warm.toml` | Self-play from the same checkpoint, at the same budget. It made the policy much worse (+1.19). |
| `rl-fixed-soft.toml` | `rl-fixed-warm` started from an earlier supervised checkpoint (update 48) that is about as profitable on its top choice but less certain. Tests whether the collapse comes from the near-deterministic start; it does not (+28.46 to +18.72). |
| `rl-fixed-small.toml` | The step-size test: `rl-fixed-warm` with a learning rate five times smaller (2e-5) and twice the updates (128). Neither seed lost profit: +30.90 to +33.79 (seed 1) and to +29.97 (seed 2). |
| `rl-fixed-small-cont.toml` | 128 more updates from where `rl-fixed-small` seed 1 ended; run with `--seeds 2` so its training games are new. It held the level (+33.79 to +34.77). |
| `rl-selfplay-small.toml` | Self-play at the smaller step: the self-play arm for `rl-fixed-small`. It held for 80 updates, then collapsed (+30.90 to +1.09). |
| `smoke-toy.toml` | Tiny random model, no download. Only checks that the loop runs. |

The three `rl-*` configs use the same number of learner decisions per update
(512), so they can be compared at a matched budget, and so do the two `-warm`
configs. Training games are drawn from the seed and the update number, so a run
that continues from another run's checkpoint needs a different seed to train on
new games; the evaluation panels do not depend on the seed. To start reinforcement learning from a supervised checkpoint, set
`train.init_from` to the `final_checkpoint` path in that run's `summary.json`
and give `[model]` the same adapter settings as that run; the launcher copies
the checkpoint to the pod. `train.steps_per_update` splits an update's examples
across several optimizer steps (the default is one).

## Results so far

**`sft-signal`, seed 1, Qwen3-1.7B, one RTX 4090, 2026-11-20** (`runs/lab/sft-signal-s1/`).
48 updates, 12,288 labelled decisions.

| Measure | Untrained | After training | Reference |
|---|---|---|---|
| Profit per game, final panel | −6.87 | −0.99 | signal bot +29.84, hold 0, random −6.23 |
| Change in profit | | +5.88, 95% interval 0.44 to 10.98 | |
| Agreement with the signal bot when sampling | 0.10 | 0.13 | |
| Top choice matches the bot, training batches | 0.03 | about 0.40 | 0.35 always answering "hold"; 0.46 knowing only how many actions are legal |
| Loss | 6.66 | about 1.7 | 2.17 from label frequencies alone; 1.50 knowing only the menu size |

The model did not learn the signal strategy. It reached what can be had from the
bot's action frequencies without reading the game state, and loss was flat from
update 16 on. The profit gain comes with holding more (1% to 24% of decisions)
and cancelling less (24% to 6%). The signal bot's choice is a deterministic
function of information in the prompt, so the labels themselves leave nothing
unpredictable. This run evaluated by sampling from the model.

**`sft-signal-long`, seed 1, same model and GPU, 2026-11-20** (`runs/lab/sft-signal-long-s1/`).
192 updates, 49,152 labelled decisions, adapters on every block. Evaluated on the
model's top choice, so its numbers are not directly comparable with the row above.

| Measure | Untrained | After training | Reference |
|---|---|---|---|
| Profit per game, final panel | −6.38 | **+15.94** | signal bot +29.84 |
| Change in profit | | +22.31, 95% interval 13.77 to 30.85 | |
| against three random bots | −4.98 | +20.52 | |
| against three signal bots | −7.77 | +11.36 | |
| Top choice matches the bot, final panel | 0.10 | 0.50 | |
| Share of decisions that hold | 0% | 79% | the bot holds 67% on this panel |
| Games with positive profit | 33% | 80% | |

The model learned a profitable strategy by imitation through this prompt and
single-letter answer, but slowly and late. Development-panel profit was −15.2,
−11.0, −14.7, −8.7 and +11.5 at updates 0, 48, 96, 144 and 192. Up to update 48
it matched the first run (adapters on every block made no visible difference),
it passed the no-state baselines only after about update 100, and loss was still
falling at the end (1.27, top-choice match 0.55 on training batches). It had not
converged.

(The bot's hold share depends on where it is measured: 35% over the states in
the training games, which include seats played by random bots, and 67% when the
bot itself plays the evaluation panel.)

**`sft-signal-steps`, seed 1, same model and GPU, 2026-11-20** (`runs/lab/sft-signal-steps-s1/`).
The same 192 updates and 49,152 labelled decisions as `sft-signal-long`, with
each update's 256 examples split across 16 optimizer steps (3,072 steps instead
of 192). Top-choice evaluation.

| Measure | Untrained | After training | Signal bot |
|---|---|---|---|
| Profit per game, final panel | −6.38 | **+30.90** | +29.84 |
| Change in profit | | +37.27, 95% interval 30.45 to 44.11 | |
| against three random bots | −4.98 | +41.04 | +38.92 |
| against three signal bots | −7.77 | +20.76 | +20.76 |
| Top choice matches the bot, final panel | 0.09 | 0.98 | |
| Share of decisions that hold | 0% | 66% | 67% |
| Games with positive profit | 33% | 94% | |
| Profit per game, development panel | −15.19 | +21.34 | +21.05 |

The supervised control passes in full: the model reproduces the signal bot's
choice on 98% of decisions and earns the bot's profit. The +1.06 gap over the
bot on the final panel has not been tested and should be read as a tie. Too few
optimizer steps was the reason the earlier runs were slow: here loss fell from
1.63 (updates 1–24) to 0.51 (49–72) and 0.12 (169–192), top-choice match on
training batches rose from 0.45 to 0.97, and development-panel profit was
already +21.8 at update 48. The policy's entropy ends near 0.05, so it is almost
deterministic. Cost: 1.14 hours, about $1.02.

**`rl-fixed-warm`, seed 1, same model and GPU, 2026-11-20** (`runs/lab/rl-fixed-warm-s1/`).
The first reinforcement-learning run on a real model. It starts from the
`sft-signal-steps` checkpoint and learns from profit only: 64 updates of 16
games (512 learner decisions), four optimizer steps per update, one learner seat
against scripted opponents.

| Measure | Start | After RL | Signal bot |
|---|---|---|---|
| Profit per game, final panel | +30.90 | **+20.45** | +29.84 |
| Change in profit | | −10.45, 95% interval −14.52 to −6.49 | |
| against three random bots | +41.04 | +28.11 | +38.92 |
| against three signal bots | +20.76 | +12.79 | +20.76 |
| Top choice matches the bot | 0.98 | 0.39 | |
| Share of decisions that hold | 66% | 25% | 67% |
| Units filled per game | 11.4 | 29.9 | |

Development panel during the run (64 games; changes are paired by scenario family):

| Update | Profit per game | Hold share | Matches the bot | Units filled |
|---|---|---|---|---|
| 0 | +21.34 | 65% | 0.99 | 9.7 |
| 16 | +19.80 | 62% | 0.83 | 10.9 |
| 32 | −8.33 | 0% | 0.32 | 25.6 |
| 48 | +15.53 | 0% | 0.45 | 18.7 |
| 64 | +13.02 | 39% | 0.57 | 22.5 |

Learning from profit made a bot-level policy worse, in three phases:

1. Updates 1–16: almost nothing moved. The starting policy is nearly
   deterministic (entropy about 0.02), so it rarely samples anything but its
   top choice.
2. Updates 17–32: it stopped holding altogether and traded on every decision.
   Development-panel profit fell by 28.1 per game between updates 16 and 32
   (interval −36.7 to −20.0, worse in all 8 families).
3. Updates 33–64: from that losing policy it learned its way back to a
   profitable one, +23.9 per game between updates 32 and 48 (interval 16.3 to
   30.9, better in all 8 families), with no help from the bot's labels. The
   recovered policy is a different, more active strategy (it agrees with the
   bot on about half of decisions and fills two to three times as many units)
   and earns less than the bot.

So the update rule can learn a profitable strategy from profit alone, and the
same rule did not hold a bot-level policy. Why the collapse happens is not
established; the two runs below rule out two explanations. Cost: 0.87 hours,
about $0.78.

**`rl-selfplay-warm`, seed 1, same model and GPU, 2026-11-22** (`runs/lab/rl-selfplay-warm-s1/`).
The same start, update rule and budget as `rl-fixed-warm`, with all four
strategic seats played by the current model (4 games of 4 learner seats, 512
decisions per update). Evaluation is the same as for every run: one model seat
against three scripted bots.

| Measure | Start | After RL | Signal bot |
|---|---|---|---|
| Profit per game, final panel | +30.90 | **+1.19** | +29.84 |
| Change in profit | | −29.71, 95% interval −38.77 to −21.34 | |
| against three random bots | +41.04 | +5.31 | +38.92 |
| against three signal bots | +20.76 | −2.94 | +20.76 |
| Top choice matches the bot | 0.98 | 0.29 | |
| Share of decisions that hold | 66% | 24% | 67% |
| Units filled per game | 11.4 | 19.0 | |

| Update | Profit per game, development panel | Hold share | Matches the bot | Units filled |
|---|---|---|---|---|
| 0 | +21.34 | 65% | 0.99 | 9.7 |
| 16 | +22.75 | 59% | 0.84 | 12.2 |
| 32 | +10.62 | 44% | 0.46 | 19.0 |
| 48 | −8.61 | 39% | 0.51 | 22.0 |
| 64 | +1.33 | 39% | 0.47 | 11.9 |

Self-play collapsed as well. It started later than against scripted opponents
(the fall is between updates 16 and 48) and had not clearly recovered by the end:
the last 16 updates gained 9.9 per game with an interval of −0.4 to 22.1. Cost:
0.82 hours, about $0.73. Two earlier launches of this config failed before
training started (a sleeping laptop on 2026-11-21, $1.19; a launcher bug on
2026-11-22, $0.24).

**`rl-fixed-soft`, seed 1, same model and GPU, 2026-11-22** (`runs/lab/rl-fixed-soft-s1/`).
`rl-fixed-warm` again, changed only in where it starts: update 48 of
`sft-signal-steps`, which earns about the bot's profit on its top choice but is
less certain (entropy 0.45 in the first update's games, against 0.02).

| Measure | Start | After RL | Signal bot |
|---|---|---|---|
| Profit per game, final panel | +28.46 | **+18.72** | +29.84 |
| Change in profit | | −9.74, 95% interval −13.76 to −5.98 | |
| against three random bots | +38.32 | +24.83 | +38.92 |
| against three signal bots | +18.60 | +12.62 | +20.76 |
| Top choice matches the bot | 0.73 | 0.33 | |
| Share of decisions that hold | 55% | 78% | 67% |
| Units filled per game | 15.1 | 11.4 | |

| Update | Profit per game, development panel | Hold share | Matches the bot | Units filled |
|---|---|---|---|---|
| 0 | +21.81 | 59% | 0.81 | 11.6 |
| 16 | +20.23 | 58% | 0.74 | 14.2 |
| 32 | +5.06 | 45% | 0.56 | 20.2 |
| 48 | +6.42 | 95% | 0.02 | 2.6 |
| 64 | +17.12 | 75% | 0.18 | 12.0 |

A less certain start did not prevent the collapse. Profit fell by 15.2 per game
between updates 16 and 32 (interval −28.0 to −6.1). By update 48 the policy had
swung the other way and almost never traded, and in the last 16 updates it
gained 10.7 per game (interval 3.3 to 18.2). The policy's entropy fell from 0.45
to about 0.15 within the first 16 updates, so the softer start did not last.
Cost: 0.86 hours, about $0.77, plus $0.28 for a launch that failed on the same
launcher bug.

**`rl-fixed-small`, seed 1, same model and GPU, 2026-11-22** (`runs/lab/rl-fixed-small-s1/`).
The step-size test: `rl-fixed-warm` again with a learning rate five times
smaller (2e-5) and twice the updates (128). Nothing else differs.

| Measure | Start | After RL | Signal bot |
|---|---|---|---|
| Profit per game, final panel | +30.90 | **+33.79** | +29.84 |
| Change in profit | | +2.89, 95% interval −0.26 to +6.27 | |
| against three random bots | +41.04 | +43.84 | +38.92 |
| against three signal bots | +20.76 | +23.73 | +20.76 |
| Top choice matches the bot | 0.98 | 0.84 | |
| Share of decisions that hold | 66% | 70% | 67% |
| Units filled per game | 11.4 | 10.3 | |
| Games with a profit | 94% | 94% | |

| Update | Profit per game, development panel | Hold share | Matches the bot | Units filled |
|---|---|---|---|---|
| 0 | +21.34 | 65% | 0.99 | 9.7 |
| 16 | +19.56 | 56% | 0.94 | 9.7 |
| 32 | +13.67 | 37% | 0.74 | 8.5 |
| 48 | +15.48 | 35% | 0.70 | 8.9 |
| 64 | +16.27 | 42% | 0.77 | 9.8 |
| 80 | +20.77 | 60% | 0.75 | 10.6 |
| 96 | +22.11 | 69% | 0.79 | 8.4 |
| 112 | +22.61 | 69% | 0.80 | 8.3 |
| 128 | +22.97 | 69% | 0.81 | 8.5 |

This is the first reinforcement-learning run that did not lose profit. It still
dipped: on the development panel profit fell by 7.7 per game by update 32
(interval −13.8 to −2.4), with the same drift away from holding that the larger
step showed. Then it climbed back by 9.3 per game from update 32 to 128
(interval 3.2 to 15.6), rising at every evaluation, and ended where it started
(+1.6, interval −2.1 to +5.7). At no point did it swing to never holding or
always holding. The final policy differs from the bot on 16% of decisions and
earns 3.95 per game more than the bot on the final panel (interval 0.46 to
7.61); the supervised start was 1.06 above the bot (interval −0.14 to 2.45).
That comparison with the bot was chosen after seeing the result, and all of it
is one seed. Cost: 1.50 hours, about $1.34.

**`rl-fixed-small-cont`, seed 2, same model and GPU, 2026-11-22** (`runs/lab/rl-fixed-small-cont-s2/`).
128 more updates at the same settings, starting from the final checkpoint of
`rl-fixed-small`. Seed 2 only changes which training games are drawn (seed 1
would replay the first leg's games); the evaluation panels are the same. A
checkpoint start restores the adapter weights but not the optimizer's running
averages, so those restarted.

| Measure | Start of this leg | After 128 more updates | Signal bot |
|---|---|---|---|
| Profit per game, final panel | +33.79 | **+34.77** | +29.84 |
| Change in profit | | +0.98, 95% interval −1.24 to +3.11 | |
| against three random bots | +43.84 | +44.99 | +38.92 |
| against three signal bots | +23.73 | +24.55 | +20.76 |
| Top choice matches the bot | 0.84 | 0.88 | |
| Share of decisions that hold | 70% | 68% | 67% |
| Units filled per game | 10.3 | 10.7 | |
| Games with a profit | 94% | 95% | |

| Update | Profit per game, development panel | Hold share | Matches the bot | Units filled |
|---|---|---|---|---|
| 0 | +22.97 | 69% | 0.81 | 8.5 |
| 16 | +21.53 | 70% | 0.80 | 8.4 |
| 32 | +23.09 | 69% | 0.82 | 8.5 |
| 48 | +24.00 | 68% | 0.84 | 8.6 |
| 64 | +24.42 | 67% | 0.89 | 9.1 |
| 80 | +23.62 | 69% | 0.83 | 8.6 |
| 96 | +23.08 | 65% | 0.93 | 9.3 |
| 112 | +24.80 | 68% | 0.86 | 8.7 |
| 128 | +22.42 | 66% | 0.91 | 9.0 |

The policy held its level for all 128 updates: the development panel stayed
between +21.5 and +24.8 and ended where the leg began (−0.55, interval −3.55 to
+3.16), with no dip. It did not keep climbing either: the gain on the final
panel is +0.98 with an interval that includes zero. Agreement with the bot
drifted back up from 0.81 to about 0.9 while profit stayed put. Cost: 1.60
hours, about $1.43.

Across both legs (256 updates at learning rate 2e-5), final-panel profit went
from +30.90 to +34.77: +3.87 per game, 95% interval 1.34 to 6.68, with 20 of the
32 scenario families better, 8 worse and 4 unchanged. The end policy earns 4.93
more than the signal bot (interval 2.18 to 7.96). The development panel shows a
smaller gain that it cannot distinguish from zero (+1.08, interval −1.50 to
+3.27). This is one training trajectory, the second leg was run because the
first ended well, and the two-leg comparisons were computed afterwards, so it is
a lead to confirm with more seeds, not an established improvement.

**`rl-fixed-small`, seed 2, same model and GPU, 2026-11-22** (`runs/lab/rl-fixed-small-s2/`).
The same config with different training games.

| Measure | Start | After RL | Signal bot |
|---|---|---|---|
| Profit per game, final panel | +30.90 | **+29.97** | +29.84 |
| Change in profit | | −0.93, 95% interval −3.01 to +1.02 | |
| against three random bots | +41.04 | +39.91 | +38.92 |
| against three signal bots | +20.76 | +20.04 | +20.76 |
| Top choice matches the bot | 0.98 | 0.96 | |
| Share of decisions that hold | 66% | 68% | 67% |
| Units filled per game | 11.4 | 10.8 | |

This seed kept its profit and did not gain. It also hardly moved: its top choice
matched the bot's on 96% to 99% of decisions at every evaluation, and the
development panel stayed between +20.6 and +23.3 (start +21.34; end +22.22,
+0.88 with interval −0.53 to +2.48). Seed 1 moved much further from the bot
(agreement as low as 0.70) and ended +2.89. The two seeds average +0.98, so
the gain of seed 1 is not reproduced. Cost: 1.47 hours, about $1.32.

**`rl-selfplay-small`, seed 1, same model and GPU, 2026-11-22** (`runs/lab/rl-selfplay-small-s1/`).
`rl-fixed-small` with all four seats played by the current model: same start,
learning rate, updates and decisions per update.

| Measure | Start | After RL | Signal bot |
|---|---|---|---|
| Profit per game, final panel | +30.90 | **+1.09** | +29.84 |
| Change in profit | | −29.81, 95% interval −41.45 to −19.05 | |
| against three random bots | +41.04 | +3.21 | +38.92 |
| against three signal bots | +20.76 | −1.04 | +20.76 |
| Top choice matches the bot | 0.98 | 0.37 | |
| Share of decisions that hold | 66% | 38% | 67% |
| Units filled per game | 11.4 | 11.9 | |
| Games with a profit | 94% | 49% | |

| Update | Profit per game, development panel | Hold share | Matches the bot | Units filled |
|---|---|---|---|---|
| 0 | +21.34 | 65% | 0.99 | 9.7 |
| 16 | +22.58 | 59% | 0.95 | 10.0 |
| 32 | +23.73 | 62% | 0.97 | 10.1 |
| 48 | +21.59 | 62% | 0.96 | 9.8 |
| 64 | +21.73 | 62% | 0.96 | 10.0 |
| 80 | +23.30 | 63% | 0.81 | 8.8 |
| 96 | +19.33 | 57% | 0.71 | 8.2 |
| 112 | +12.64 | 63% | 0.59 | 7.9 |
| 128 | +7.00 | 37% | 0.53 | 14.4 |

Self-play held the starting level for 80 updates, slightly above it at first
(+2.39 by update 32, interval 0.61 to 4.67), then lost profit at every
evaluation and was still falling when the run ended (−16.7 from update 32 to
128, interval −27.3 to −6.6). The smaller step delayed the collapse that
`rl-selfplay-warm` showed; it did not prevent it, and the end point is almost
the same (+1.09 against +1.19). The policy did not trade this profit for an
edge over copies of itself: in its own training games the average seat earned
about +20 per game for the first 96 updates and −2.4 over the last 32, so the
four copies together ended up losing money to the background traders. Cost:
1.50 hours, about $1.34.

**What the RL runs show.** All start from a policy at about the signal bot's
level. The first three use learning rate 1e-4 for 64 updates; the others use
2e-5 for 128 updates each. Everything else in the update rule is the same (four
optimizer steps of 128 decisions per update).

| Run | Training opponents | Learning rate | Start | Final panel, start to end | Change (95% interval) |
|---|---|---|---|---|---|
| `rl-fixed-warm` | scripted bots | 1e-4 | final supervised checkpoint | +30.90 to +20.45 | −10.45 (−14.52 to −6.49) |
| `rl-selfplay-warm` | itself | 1e-4 | final supervised checkpoint | +30.90 to +1.19 | −29.71 (−38.77 to −21.34) |
| `rl-fixed-soft` | scripted bots | 1e-4 | update-48 checkpoint | +28.46 to +18.72 | −9.74 (−13.76 to −5.98) |
| `rl-fixed-small`, seed 1 | scripted bots | 2e-5 | final supervised checkpoint | +30.90 to +33.79 | +2.89 (−0.26 to +6.27) |
| `rl-fixed-small-cont` | scripted bots | 2e-5 | end of `rl-fixed-small` seed 1 | +33.79 to +34.77 | +0.98 (−1.24 to +3.11) |
| `rl-fixed-small`, seed 2 | scripted bots | 2e-5 | final supervised checkpoint | +30.90 to +29.97 | −0.93 (−3.01 to +1.02) |
| `rl-selfplay-small` | itself | 2e-5 | final supervised checkpoint | +30.90 to +1.09 | −29.81 (−41.45 to −19.05) |

- At learning rate 1e-4 every run lost profit, and each interval excludes zero.
  The pattern was the same each time: little change for 16 updates, then the
  policy swung between very different behaviours from one evaluation to the
  next (never holding, or holding 95% of the time). It did not depend on the
  opponents, and a softer starting policy did not prevent it.
- At 2e-5 against scripted bots, neither seed lost profit, so the smaller step
  is stable there. Seed 1 dipped early (−7.7 per game on the development panel
  by update 32), recovered on profit alone and held for a further 128 updates;
  seed 2 hardly moved.
- No run shows a gain that repeats. Seed 1 ended +3.87 above its start over two
  legs; seed 2 ended −0.93.
- Self-play collapsed at both step sizes, later at the smaller one. With one
  self-play run per step size this does not separate "self-play is worse" from
  "this run wandered off": the training signal is weak enough for the second
  (see "Why the RL runs do not gain"), and self-play batches hold only 4
  distinct games against 16.
- The larger step also showed climbs from profit alone: +23.9 per game in
  `rl-fixed-warm` (updates 32 to 48) and +10.7 in `rl-fixed-soft` (updates 48
  to 64). The update can improve a bad policy; it has not improved a good one.

Speed on the RTX 4090: about 39 labelled decisions per second in training with
adapters on the last 8 blocks and about 25 with adapters on every block; about
36 decisions per second in evaluation (environment time included).

## How much profit the game holds

A CPU-only check with scripted traders that know more than a real one
(`scripts/orderbook_lab_ceiling.py`, written up in
[orderbook-lab-ceiling.md](orderbook-lab-ceiling.md)). On the final panel the
signal bot earns +29.84 per game and the best trained policy +34.77. A planner that
knows the hidden value and how every trader behaves, but not how chance will fall,
earns +52.29; one that also knows how chance will fall earns +92.84. The bot's own
rule with the true value earns only +30.81, so the room above the trained policy is
in how orders are placed, not in knowing the value.

## Why the RL runs do not gain

The game holds far more than any trained policy earns (previous section), so the
missing gain is a training problem. Two CPU-only checks of the training signal
(`scripts/orderbook_lab_signal.py`, 2026-11-22) show what the update has to work
with.

**The policy hardly tries anything.** REINFORCE only learns about actions it
samples. The supervised start is close to deterministic, so nearly every sampled
action is the policy's top choice (`orderbook_lab_signal.py logs`):

| Run | Decisions per update where the sampled action was not the top choice (of 512) |
|---|---|
| `rl-fixed-small`, seed 1 | 9, 8, 11, 2 (by quarter of the run) |
| `rl-fixed-small-cont` | 2, 2, 2, 3 |
| `rl-fixed-small`, seed 2 | 8, 2, 3, 2 |
| `rl-selfplay-small` | 12, 11, 13, 20 |

The entropy bonus of 0.01 does not change this: entropy stayed between 0.01 and
0.07 in all four runs until the self-play run started to fall.

**The credit for what it tries is mostly luck of the scenario.** A simulation of
the `rl-fixed-small` batches with a stand-in learner (the signal bot, taking a
random other action 2% of the time), 48 updates, 497 off-script actions
(`orderbook_lab_signal.py simulate`). For each off-script action the same game
was replayed with and without it, following the bot afterwards:

- An off-script action changed final profit by −1.26 on average, with a
  standard deviation of 10.2. It was better than the bot's action 26% of the
  time, the same 33% and worse 41%.
- The credit the trainer assigns to those actions (profit from that round on,
  minus the same-round mean of the other games) has a standard deviation of
  13.7 and a correlation of +0.23 with what the action changed: about 5% of its
  variance. It has the right sign for 67% of the actions that changed anything.
- The average effect of an action shows up in the round it is taken, and
  everything after that is mostly noise:

| Rounds counted after the action | Mean effect | Standard deviation | Mean / sd |
|---|---|---|---|
| 1 | −1.43 | 3.2 | 0.45 |
| 2 | −0.96 | 3.8 | 0.25 |
| 4 | −0.76 | 4.7 | 0.16 |
| 8 | −0.87 | 5.7 | 0.15 |
| 16 | −0.77 | 6.9 | 0.11 |
| 32 (the whole game) | −1.26 | 10.2 | 0.12 |

**What follows from the two together.** Each update moves the weights on roughly
2 to 12 informative samples, each about 95% noise. Over a run the policy wanders
instead of climbing: fast and far at learning rate 1e-4, slowly at 2e-5. That
fits what the runs did. Seed 1 wandered away from the bot and back, seed 2
stayed put, self-play wandered off after update 80, and no gain repeated. The
update itself is not wrong: its credit is unbiased and positively correlated
with the truth. It has far too little information per update.

The planners in the ceiling check gain +22 or more by doing what this trainer
cannot: they score every legal action at every decision by replaying the same
game, so they compare about 13 actions in each of 32 states per game instead of
a handful of sampled ones, and the luck of the scenario cancels.

Not tested yet, in the order they address the above: scoring every action at
every visited decision by replay and training the policy toward the better ones
(the planner's method used as the training signal); a floor on exploration
during training games; crediting an action over one or two rounds, or with its
own order's profit, instead of the rest of the game; larger batches.

Limits of this check: the stand-in's off-script actions are uniform over the
menu, which a trained policy's are not; one replay is a single draw of an
action's effect, so the correlations understate how well any credit tracks the
average effect; the simulation covers scripted opponents, not self-play.

## What a run does

1. Scores the scripted bots (hold, random, signal) on the evaluation panels.
   Hold always earns 0; the signal bot is the known profitable reference.
2. Evaluates the untrained model on the final panel and the development panel.
3. Repeats `train.updates` times: play `games_per_update` fresh games, build
   training examples, take one optimizer step.
4. Evaluates on the development panel every `eval.every` updates.
5. Evaluates the final checkpoint on the final panel and reports final minus
   base with a bootstrap interval over scenario families.

Evaluation places the model in one seat against three copies of each opponent
in `eval.opponents`, on fixed scenario seeds that are the same for every run.
Sampling seeds depend only on the scenario, so two checkpoints are compared
game by game.

## Output folder

| File | Contents |
|---|---|
| `config.json` | Resolved settings and seed |
| `reference.json` | Scripted-bot scores on both panels |
| `metrics.jsonl` | One row per update: loss, entropy, gradient norm, learner profit, hold share, timings |
| `eval.jsonl` | Every evaluation: profit overall, by opponent and by counterparty, action mix, agreement with the signal bot |
| `summary.json` | Base versus final on the final panel, with the paired interval |
| `checkpoints/update-NNNNN/state.pt` | Trainable weights and optimizer state |

## Choices that differ from V3–V5

- **Short prompt.** The compact prompt is about 460 tokens instead of about
  2,700. `prompt.detail = "full"` adds the per-trader tables (about 1,600
  tokens); switching between the two is the history-withheld comparison.
- **Per-decision credit.** Profit decomposes exactly into the edge of each fill
  marked at the settlement value. With `credit = "reward_to_go"` a decision is
  credited only with fills from its own round onward, instead of the whole
  game's profit. The V3–V5 objective is `credit = "terminal"`,
  `reward = "bounded"`, `baseline = "none"`, `normalize_advantage = false`
  and `entropy_coef = 0`.
- **Baseline.** `baseline = "time"` subtracts the same-round mean return of the
  other games in the batch.
- **Fixed action order by default.** `prompt.menu = "shuffled"` restores the
  per-decision shuffle used before.
- **Shorter games by default.** 32 rounds, where the signal bot already earns
  about +30 per game on the panel; `env.max_rounds` goes up to 256.
- **No receipts.** A run writes plain logs and checkpoints and can be resumed or
  rerun freely.

## Limits

- The interval in `summary.json` covers scenario variation for one run. Run
  several seeds and use `report` for run-to-run variation.
- The development panel is looked at during training; only the final panel is a
  clean comparison.
- GPU arithmetic is not bit-reproducible, so a rerun can diverge after a rare
  sampled action flips. Scenarios and seeds stay identical.
- Ten experiments have completed on a GPU: three supervised and seven
  reinforcement-learning runs, two of them self-play (see "Results so far").
  Only `rl-fixed-small` has been repeated with a second seed, and its two seeds
  disagree about a gain (+2.89 and −0.93); `rl-fixed-small-cont` uses seed 2 to
  continue the seed-1 run and is not an independent repeat. No
  reinforcement-learning run shows a gain that repeats. Fifteen rentals between
  2026-11-20 and 2026-11-22 cost about $11.93 in total, of which about $1.91
  went to four launches that failed (one hung start command, one sleeping
  laptop, and two from an upload bug in the launcher that has since been fixed
  and tested).
- The pod's own deadline cannot be relied on, and the launcher only works while
  this computer is awake (see cost controls).
- Results on a pod are copied back only at the end. A run that is cut off cannot
  be resumed on a new pod, because checkpoints are not copied up.
- Real models belong on a GPU. On an Apple Silicon laptop a 0.6B model scored
  only 6–8 decisions per second and PyTorch's memory use grew past 20 GB.
  Locally, use the tests and `smoke-toy.toml`.
