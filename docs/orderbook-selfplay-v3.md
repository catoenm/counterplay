# Batched language-model self-play V3

The human requested a longer, meaningful run on November 13, 2026 after choosing
to retain a language model and improve throughput. This is a fresh experiment,
with its own source closure, model initialization, scenarios, accounting and
deadline. All earlier experiments remain closed historical evidence.

## Question and fixed experiment

Can the pinned Qwen3-8B policy improve its simulated trading performance by
learning from fresh games against its own current policy? The policy reads only
its public observation and private noisy signal and selects one legal action
label. It does not generate or train reasoning text.

- 256 genuine Adam updates, each using 16 fresh eight-round games: 4,096 games,
  65,536 learner decisions. Both seats use the same current checkpoint; neither
  seat has access to future flow, settlement, the other player's private signal,
  or hidden simulator state.
- The objective is the mean, across games, seats and decisions, of negative
  sampled-action log probability times that seat's bounded terminal profit
  `p/(128+abs(p))`. Baseline is fixed zero; entropy and KL coefficients are zero.
  Learning rate is 0.0003, gradient clipping 1.0, one pass and one step per cohort.
  Fresh on-policy data are collected after each checkpoint publication.
- True physical batches of eight at a fixed width of 1,170 tokens reuse the new
  throughput path. Two distinct resident model instances handle actor and learner
  work in one externally supervised process. No old checkpoint is resumed.
- Development evaluations at updates 0, 16, 64, 128 and 256 each use 128 games:
  32 fixed scenario families, random/signal bots and both seats. These are
  descriptive progress measurements, never an adaptive stopping criterion.
- After all 256 updates, evaluate saved base and final checkpoints on an untouched
  64-family panel (256 games each). Primary metric is paired change in mean own
  simulated profit. The interval resamples scenario families, with a fixed seed
  and 20,000 replicates. It excludes training-seed uncertainty.
- Two development scenarios are nominated in advance for early/middle/final
  replay at versions 0/64/256. Preserve failures and show aggregate performance
  alongside any video. Replay images cannot establish missing improvement.

This is one training run. A positive result would support learning in this
specific simulated task. It would not establish real-market performance or
prove that evolving opponents help more than a matched frozen-opponent control.
The report retains fills and profits by background versus strategic counterparty.

## Budget and admission

The new human instruction authorizes proceeding with a new run. The agent chose
an **$80 maximum and 14-hour maximum**, within the existing $350 cumulative
ceiling; these exact limits were not quoted from the human. Prior commitments
of $261.576147678 remain retained, making the maximum combined commitment
$341.576147678. No earlier reservation is reused or released to fund this run.

The proposed stage allocations are $10 admission, $65 main work and $5 protected
cleanup/export, all included in the $80 total. The scientific cutoff precedes
the immutable lease deadline by 30 minutes. Both clocks begin at new deployment
preparation after implementation validation, not at this document's creation.

New GPU admission includes all legal-action vector checks at the unchanged
0.002 tolerance; one predefined directional derivative check (epsilon 0.01,
relative tolerance 0.002 with scale floor 0.001, fixed +1 probe advantages on
the nominated sampled actions, no optimizer step); and three prescribed full
calibration cycles on distinct fresh scenarios. Each cycle executes one genuine
temporary Adam step, publishes its temporary checkpoint, and restores learner
weights, optimizer, RNG, binding and training counters exactly. Consumed probe
IDs remain sticky. These are three scheduled measurements, never retries.
The derivative check tests the numerical surrogate and uses fixed probe rewards
so a zero-profit first game cannot erase its test gradient. Actual training
continues to use each player's real bounded terminal profit without this probe.

Timing uses the slowest complete calibration cycle, the slowest complete
evaluation time per game, fixed checkpoint overhead, analysis/export allowance
and a 1.5 margin. Actual startup and calibration time remain in incurred costs.
There is no smaller endpoint, model, batch, precision, sample repair or relaxed
tolerance fallback after a failed admission. A failed or ambiguous operation
closes the attempt with its evidence retained.

Local CPU tests use synthetic tensors and real simulator games. They do not
establish CUDA correctness, memory fit, Qwen throughput or actual improvement.
New independent implementation and scoped accounting reviews precede allocation.

## Lifecycle and monitoring

The new controller creates guard and GPU at most once each. Stage, bootstrap,
launch and optimizer attempts have immutable intents. A supervisor pulls
committed evidence every 60 seconds, then confirms exact GPU deletion before
guard deletion. An independent guard and watcher enforce the fixed deadline.
Unknown resource creation remains unresolved and protected, never retried.

The scheduled chat task is only an hourly health/completion follow-up, with old
billing checked at most daily. It contains no historical study narrative or
authority to invent another experiment. The supervisor and guard provide prompt
operational protection independently of scheduled chat checks.

Expected fresh paths are `runs/orderbook-selfplay-v3-gpu`,
`runs/cardinal-orderbook-selfplay-v3-deployment`, and
`runs/orderbook-selfplay-v3-progress.json`. Their actual durable receipts, not
this document, determine whether preparation, allocation or execution occurred.
