# Language-model order-book self-play V4

This is a fresh run following the human's November 15, 2026 instruction to
proceed with throughput improvements and meaningful language-model self-play.
All prior studies stay frozen. No earlier checkpoint, budget reservation or
failed attempt is resumed, repaired or retried.

## Experiment and scientific claims

The target is 256 genuine Adam updates from 4,096 fresh eight-round games,
65,536 learner decisions. Both seats act through the same current pinned
Qwen3-8B policy; each seat learns from its own bounded terminal profit
`p/(128+abs(p))`. Each full 16-game cohort produces exactly one update before
fresh collection. Public observations, private noisy signals, legal action
menus and market dynamics retain the existing order-book semantics. Policies
never receive hidden settlement, future flow or the other seat's private signal.

The objective is mean negative sampled-action log probability times own return,
normalized equally across games, seats and decisions. Baseline, entropy and KL
coefficients remain zero; learning rate 0.0003 and gradient clipping 1.0 remain
fixed. The language model selects legal action labels without generating or
training reasoning text. Numerical admission tolerances remain 0.002.
The v4 derivative perturbation is predeclared at 0.001 before launch. A finite
zero-return cohort is consumed once and may produce an Adam step without moving
weights; it is never replaced with a more rewarding cohort. Reports separate
optimizer steps, weight-changing updates, zero gradients and zero movement.

The pinned frozen transformer prefix uses BF16 with SDPA; the final eight
transformer blocks and final normalization use FP32 so the actual path tested by
the unchanged finite-difference correctness check has adequate precision. Two
resident model instances serve actor and learner roles. Physical batches remain
eight decisions at width 1,170. Immutable base provenance is hashed at load;
repeated full-model hashing is removed from the per-batch path. Published
trainable checkpoints and raw action provenance remain committed and verified.

The maximum update endpoint is fixed at 256. The other predeclared stopping rule
is operational: stop before the next complete update would consume time reserved
for final evaluation and cleanup. The next-update allowance is 1.25 times the
maximum of the complete smoke cycle and observed retained cycle times. No reward,
development score, confidence interval or favorable checkpoint enters this rule.
The final trained endpoint is always the latest complete published checkpoint.
Partial runs explicitly report their reached steps, games and decisions and do
not claim completion of the fixed 256-update endpoint. Training cannot resume
after final-panel access.

A compact development panel uses four fresh scenario families, both random and
signal bots and both seats, totaling 16 games per checkpoint. Versions 0, 16,
64, 128 and 256 are eligible; a development panel may be skipped only to preserve
the next training cycle and protected final work. These descriptive measurements
never choose checkpoints or alter learning.

An independent final panel contains 32 untouched scenario families crossed with
both bots and both seats: 128 games for the saved base and 128 for the latest
stopped checkpoint. It opens only after a durable stopping receipt. Primary
comparison is paired change in mean simulated profit; a fixed 20,000-replicate
percentile bootstrap resamples scenario-family means, averaging bots and seats
before resampling. The receipt, endpoint versions and partial-completion flag
accompany the comparison. The interval excludes training-seed uncertainty.

Two final-panel episode IDs are nominated before launch for base/latest replay.
All nominated outcomes are retained. Saved initial/final states, native draws,
full legal-action likelihood vectors, optimizer results, checkpoints, simulator
replay verification and fills/profits by counterparty support honest analysis
and later visualization. A video cannot substitute for missing paired evidence.

Any positive result applies to this simulator, fixed bots and scenario
distribution. It does not establish real-market performance or isolate a causal
advantage of evolving opponents without a matched non-self-play control.

## One smoke and a protected ending

There is one prescribed correctness/profile cycle, on a separate fresh split:
16 self-play games, native likelihood checks, one directional derivative check,
one genuine temporary Adam step, checkpoint publication, actor loads and exact
restoration of learner weights, optimizer, RNG, binding and training counters.
There is one 16-game evaluation timing profile on distinct calibration families.
Consumed operation identifiers remain sticky. Numerical failure is terminal;
there is no retry, tolerance relaxation, changed model or repaired sample.

The full 256-update timing forecast is advisory. If one retained update plus the
entire final pair fits after successful correctness checks, learning proceeds
even when the forecast says all 256 updates will not fit. All startup and smoke
time stays charged. If even that minimum cannot fit, status is
`smoke_budget_exhausted`, with zero retained learning claims.

The immutable hard deadline and the remaining $49 main-stage allocation define
the main-work deadline. Reserve 1.25 times the measured cost of 256 final games
and two checkpoint loads, plus 600 seconds for analysis and 1,800 seconds for
cleanup/export. The resulting training cutoff is fixed after the smoke and can
never extend the lease. A training cutoff reached during collection before an
optimizer intent preserves incomplete raw evidence and evaluates the latest
published checkpoint. Ambiguous optimizer outcomes or actual correctness
failures close the attempt and retain evidence without retries. Timing estimates
cannot guarantee final completion if performance degrades unexpectedly; missing
final results must be reported as missing, never reconstructed or claimed.

## Authorization, accounting and verification

The human authorized proceeding; the agent selected a new **$60 maximum and
10-hour maximum**. Stage allocations are $6 smoke/startup, $49 main work and $5
protected cleanup, all within the total. Prior commitment of $289.576147678
remains retained, making maximum cumulative commitment $349.576147678. These
limits are an agent-selected implementation envelope, not a quotation from the
human. No historical reservation is reused or erased.

Fresh causal scenarios use separate seed ranges from 400,000,000 to 440,000,000.
Preparation compares both causal fingerprint encodings against saved immutable
inputs from prior studies, including V3, and excludes reserved throughput ranges.
This reads historical evidence; it executes no historical model calls, rollout
regeneration or old audit reruns.

New CPU tests exercise schedules, genuine simulator replay, resource stopping,
partial endpoint access, numerical synthetic policy fixtures and lifecycle
controls. They establish neither CUDA correctness nor Qwen throughput or actual
learning. New independent review binds the exact source closure before allocation.
Lifecycle protection is described in [the V4 lifecycle document](orderbook-selfplay-v4-lifecycle.md).
