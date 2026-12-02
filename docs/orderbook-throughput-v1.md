# Language-model orderbook throughput, version 1

Status: local implementation and CPU validation for a new execution path.
The human selected **keep a language model and improve training throughput**
on November 13, 2026. This authorizes this preparation, not a new paid GPU run.
No cloud allocation, worker, reservation, training deadline, or improvement
claim is created by these modules. All previous studies remain closed.

## Target

Produce a credible video of a language-model policy improving through game
experience, supported by checkpoint comparisons on unseen scenarios. Preserve
the current pinned Qwen3-8B starting model, visible observations, legal action
semantics, and eight-round orderbook environment for the first throughput
comparison. The policy still chooses a legal action label without generated
reasoning. A compact game-specific neural network is outside this direction.

The engineering objective is enough **fresh games and learner decisions per
hour** to support hundreds of actual optimizer updates, with a 1,000-update
schedule as a workload to price. No particular update count guarantees learning.
Repeated epochs over a tiny set of games must be reported separately from new
experience. No old checkpoint will be resumed.

## Changes in the separate implementation

Code lives in `selfplay/orderbook_throughput_v1`; the scalar implementations and
all their run artifacts are unchanged.

- Collect simultaneous-turn decisions across independent games. Requests for
  different checkpoint bindings are kept separate; both players commit actions
  from the same pre-turn state. Per-game action/menu seeds do not depend on
  batch scheduling.
- Execute physical tensor batches through the language model. Stable physical
  dimensions and explicit inactive rows make the intended execution geometry
  reproducible between actor scoring and learner replay. Inactive rows have no
  training loss or sampled action.
- Score every legal label from the final prompt hidden state. Keep the initial
  NF4/FP32/eager-attention configuration so batching can be evaluated without
  simultaneously changing precision or model identity.
- Accumulate mean teacher cross-entropy with the correct global example weight
  across full and partial batches. Check every legal log-probability vector
  against its exact actor reference at the unchanged **0.002** tolerance before
  an optimizer step. Bind batch layout, requests, and checkpoints to receipts.
- Account for startup, complete rollout/update cycles, evaluation, checkpoint
  publication and shutdown separately. Time the complete operations that the
  future workload will actually perform, including incomplete and long-context
  batches. Do not extrapolate a median kernel time into a full-run cost.

Fixed-width padding can itself be expensive. These changes establish real
batch execution; a GPU measurement must establish whether the chosen geometry
is faster and fits memory. There is no automatic fallback to a smaller batch,
different precision, different model, relaxed tolerance, or altered workload.

## What the old measurements tell us

The saved Phase A profile RPC took 60.553 seconds for a temporary 32-example
supervised step plus its checks, checkpoint and restoration. Its retained update
count was zero. The conservative admission forecast was 12.71 hours of main
work and about $73.41 total, exceeding the authorized envelope. It is a forecast,
not observed training duration or settled cost.

The saved score RPC median was approximately 0.271 seconds; the largest was
4.408 seconds, while that call's policy scoring timer was approximately 0.244
seconds. The remaining time was outside that timer and its cause was not
isolated. The old admission multiplied a worst scaled 15.448-second row bound
across the work schedule. External score rows contributed about 64.85% of that
forecast. These observations motivate better instrumentation in a new protocol;
they do not reverse the old gate or authorize rerunning it.

The existing workers already keep models alive, and the existing menu scorer
already projects only final prompt hidden states through the vocabulary head.
Neither is a new optimization here.

## Boundary before a new paid run

CPU tests use tiny synthetic tensors and scripted policies. They can check
batch construction, mean-loss arithmetic, checkpoint binding, rejection paths,
game scheduling, replay, and accounting arithmetic. They cannot certify Qwen
CUDA likelihoods/gradients, memory fit, throughput, learning, or cloud readiness.

Before any paid execution, a new controller must bind the exact source/input
hashes and explicit spending authorization, pass independently scoped proposal
and application reviews, and preserve every original liability. The new GPU
admission must cover actor/learner full vectors, derivative correctness, genuine
temporary Adam movement and exact restoration, and complete-work timing with
headroom. Each expensive or ambiguous attempt is identified once, never retried
under the same authorization. A failed check closes that attempt.

This package is not an end-to-end RL experiment or a cloud launcher. The current
new optimizer primitive is a supervised positive control. A new reward-learning
objective/runner, checkpoint publication cadence, locked evaluation protocol and
deployment lifecycle remain separate integration work before a training launch.
The budget stays unchanged while this preparation is unfunded.

The current forecast contract is deliberately limited to the implemented
teacher-cross-entropy primitive: one pass and one optimizer step per fresh
cycle, with all actor reference scores, learner evaluation forwards, gradient
forwards, and per-step publication included. Unsupported RL/reuse contracts are
rejected. Evaluation explicitly declares whether one or both players require
neural inference. Measured benchmark repetitions count toward elapsed time and
a conservative incurred-cost floor; zero posted billing cannot erase them.

The collector reports callback batches; the policy reports physical tensor
forwards. These counts can differ when a callback contains more rows than the
physical batch size. Historical opponents require an explicit router to the
actor holding that exact checkpoint. A direct single-actor callback is valid
only when both players use the same binding.

## Local validation

Only the four new `test_orderbook_throughput_*.py` modules are run. They exercise
synthetic model tensors, real fresh simulator games, and synthetic timing data;
they do not import historical test fixtures or run old scientific audits.

```sh
PYTHONDONTWRITEBYTECODE=1 /tmp/selfplay-orderbook-learning-checks312/bin/python \
  -m unittest discover -s tests -p 'test_orderbook_throughput_*.py' -v
```

The CPU integration includes 64 simulated game decisions processed in 16
physical tensor batches of four, verifies outcomes under different callback
chunking/order, and passes real player observations through the new supervised
primitive. This is evidence of batching and integration, not a fourfold speedup
or evidence of language-model learning. The synthetic tokenizer has no claim to
match real Qwen prompt lengths.

## Learning evidence and the video

First establish that a complete supervised control can learn the known signal
strategy on heldout states. Label that result as imitation. Then test learning
from game reward using fresh rollout cohorts and a fixed training endpoint.
Evaluate against frozen initial, random and signal policies on separate scenario
families with seats paired. Repeated development evaluations guide engineering;
the final comparison uses an untouched panel and cannot select a winning
checkpoint after looking at it.

For a claim that evolving opponents contribute additional improvement, compare
against an otherwise matched frozen-opponent training arm. Keep architecture,
starting weights, optimizer, fresh-game budget and evaluation fixed. Distinguish
variation across market scenarios from variation across independent training
seeds. Profit from background flow alone does not establish a competitive
self-play curriculum; retain fills/profit by counterparty.

The eventual replay viewer should show early/middle/final checkpoints on
matched scenarios, with orders, fills, inventory and profit alongside aggregate
fixed-opponent performance. Choose example scenarios before viewing their
outcomes, retain failures, and display actual games, decisions, optimizer steps
and elapsed time. Rendering a replay does not supply missing learning evidence.
