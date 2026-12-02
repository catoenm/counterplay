# Four-trader order-book self-play V5

V5 is a separate local implementation first requested while V4 was running. V4's
environment, sources, checkpoints, evaluation panels and resource limits remain
unchanged. This build does not fund, provision or launch a new GPU experiment.

## Market and information

The new `OrderBookEnvV3` has four strategic seats and twelve finite-budget
background traders, with two instances of each strategy:

| Strategy | Persistent objective |
| --- | --- |
| DCA buyer | Spend cash installments at recurring intervals. |
| Patient buyer | Retain cash until price is attractive relative to its private estimate. |
| Urgent seller | Work toward an inventory-sale target before its deadline. |
| Momentum trader | Respond to public price trends. |
| Value trader | Trade around its own noisy estimate of settlement value. |
| Inventory-aware maker | Quote both sides and adjust quotes toward an inventory target. |

Parameters and pseudonym assignments vary deterministically with the scenario
seed. Background strategies are scripts, not additional language models. Their
choices use their own resources, imperfect information and the public state at
the beginning of a round. All four strategic choices and background intentions
are chosen before that round executes in seeded random priority. No account is
replenished, borrowing and shorting are disabled, and fills conserve cash and
inventory after fees. The maker manages inventory; this single-asset exchange
does not provide a separate hedge and does not claim delta neutrality.

Each strategic trader sees its own balances, resting orders and private noisy
signal. It also sees the public book, standing orders with stable pseudonyms,
identified recent trades, public activity over the last four completed
rounds, and a compact per-trader memory covering the entire game. Strategy labels,
private objectives, other accounts, other private
signals, future intentions and hidden settlement are excluded from policy
requests. Full snapshots keep those fields separately for deterministic replay
and after-the-fact explanation. Pseudonyms are randomized between scenarios so
an identity cannot be memorized as a strategy label.

The default and predeclared training horizon is **128 rounds**. The environment
and generic public schema support up to 256 rounds for a future separately
specified study, but this V5 schedule and native policy require exactly 128;
they reject a different horizon rather than silently changing workload.
Each LLM can use the full
episode's public evidence when choosing its next action. The memory summarizes
submitted buy/sell quantities, cancellations, filled buy/sell quantities and
notionals, submission cadence, and how recently each pseudonym submitted or
traded. Cadence records the count and first two sums of inter-submission gaps,
so repeated participation can be distinguished from bursts. These are observed
facts, not labels or inferred private strategies. Only completed rounds enter
memory; the four decisions for the current round cannot see one another.

The memory persists inside an episode and resets between fresh scenarios.
It is an explicitly bounded input, not an accumulating chat transcript or
additional learned recurrent state. The compact prompt preserves every supplied
public row. A request exceeding the configured token width is rejected, never
silently truncated. The maximum supported width is 4,096 tokens; that is a hard
ceiling, not a claim of measured GPU throughput or a proof that all possible
states fit. The recent tape keeps detail that cumulative statistics cannot,
such as whether a trader's behavior has recently changed. Providing this memory
enables behavioral inference; it does not establish that the LLM learns to use it.

DCA allocations accrue over the full horizon. An installment too small to buy
one unit remains available for later installments instead of disappearing.
All expenditure still comes from that trader's original cash and fixed private
budget. There is no replenishment. Settlement and private signals stay fixed
within a game, so this version tests longer execution and interaction in a
stationary-value market, not changing fundamentals.

## Learning and measurement

All four strategic seats use the same current Qwen3-1.7B checkpoint with separate
private views and independently seeded action draws. They are four competing
participants, not four independently trained models. The model selects shuffled
legal-action labels; it does not generate trading code or a reasoning transcript.

Each update uses two fresh 128-round games: **1,024 decisions** across four
seats. Each seat learns from its own bounded terminal excess wealth
`p / (128 + abs(p))`, relative to holding its initial endowment. The REINFORCE
objective weights games, seats and decisions equally. A zero gradient is
recorded honestly; an optimizer step and an actual weight change are counted
separately. The proposed fixed maximum is 256 updates and 512 fresh games.
This is an implementation schedule, not a spending authorization. A complete
256-update run would contain 262,144 training decisions. The longer horizon also
increases the difficulty of assigning a terminal reward to individual actions;
additional rounds do not guarantee a stronger learning signal.
Each training batch contains eight terminal seat trajectories, with correlated
rewards within each of two games. Reducing the cohort from eight games to two
reduces model work per optimizer step by four, but also reduces independent
game outcomes per step. It does not improve statistical efficiency by itself.
The workload still has four times V4's 256 decisions per update, and richer
context adds further work.
The 256-update maximum is not a claim that it fits a particular GPU budget or
wall-clock window. Collection timing includes CPU replay and evidence writing
as well as model work; both must fit a future measured resource plan.

New seed ranges separate training, calibration, development and final scenarios
from V4. Fixed development checkpoints are 0, 16, 64, 128 and 256. Evaluation
places one candidate seat against three fixed strategic bots, rotating the
candidate across all four seats; the heterogeneous background population remains
present. Development has 32 games per checkpoint. The final panel has sixteen
fresh families crossed with two opponent types and four seats, giving 128 games
per checkpoint. Its base/latest comparison opens only after a recorded target or
resource stopping decision. No favorable checkpoint selection or training after
final-panel access is supported.

The final bootstrap groups all seats and opponent types within a scenario family.
It does not estimate uncertainty across training runs. Profit against these bots
does not by itself establish opponent understanding, a causal benefit of
self-play, or real-market performance. Evaluation on new strategy mixtures and
a history-withheld control would test stronger adaptation claims in a separately
specified experiment.

## Local use and execution boundary

Run a deterministic CPU example of the environment with the project's Python
environment (Python 3.10 or newer):

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m selfplay.orderbook_selfplay_v5.demo \
  --output /tmp/orderbook-v5-example.json
```

The four strategic slots in this example use random/signal scripts. Output
explicitly says `language_model_executed: false` and zero retained training
updates. It includes the actual public decision views, submitted actions,
compact per-round replay states, full initial/final states, and settlement diagnostics.
The collector reconstructs every round to verify public memory and outcomes;
growing historical snapshots are not repeated in every saved frame. Existing output is not
overwritten. Demonstration seeds use a separate range from learning panels.

`policy.py` supplies the four-seat native actor/learner path. `run.py` supplies
provider-free orchestration with explicit original start time, hard deadline,
cost envelope, measured smoke and protected final evaluation. It accepts already
initialized actor and learner objects and does not acquire resources. A future
GPU attempt still needs a fresh scoped resource authorization/accounting review,
frozen transitive sources and inputs, context validation, measured CUDA admission,
and independently supervised cleanup. Resource planning requires a fresh
128-round workload measurement, including all 1,024 learner decisions; old
16- or 64-round timing cannot admit the longer configuration. No V5 spending cap has been authorized and no deployment deadline has
started.

New CPU tests cover strategy behavior, simultaneous decisions, public/private
separation, accounting conservation, four-seat collection/replay, own-reward
normalization, batched synthetic gradients, immutable evidence, resource stopping
and final-panel access. Tiny CPU models and scripted fixtures are test evidence;
they are not a Qwen training run or a measured learning result.

## Horizon choice and preparation evidence

The next build uses 128 rounds based on a local horizon comparison in
`runs/orderbook-selfplay-v5-horizon-assessment-v1`. It exercised 24 scripted games
at each of 64, 128 and 256 rounds using eight strategy lineups and three paired
scenario seeds. These were CPU simulator controls, not trained LLM games. The
probe changed only the horizon bounds in isolated memory; financial rules,
endowments and background-strategy logic were unchanged.

| Horizon | Mean total trades | Mean fraction of rounds without trades | Mean strategic trades with four signal bots | Maximum sampled prompt tokens |
| --- | ---: | ---: | ---: | ---: |
| 64 | 175.3 | 11.5% | 41.3 | 2,603 |
| 128 | 271.0 | 21.1% | 62.0 | 2,626 |
| 256 | 417.4 | 35.7% | 63.3 | 2,680 |

Every probe game still had trades in its final quarter, and cash and inventory
were conserved exactly. However, each DCA participant made about fifteen fills
at every horizon: its fixed budget was spread across more rounds. Patient buyers
and urgent sellers generally completed their finite objectives early, while
random strategies and makers contributed much of the additional long-game
volume. The 1,888 token samples stayed within 4,096, without establishing a
universal bound.

128 rounds is a practical first longer interaction window, not a claim that it
is optimal. Doubling again to 256 would double model decisions and final-panel
work without a comparable increase in the signal controls' strategic trades.
The present market has no new fundamental-value shocks or refreshed private
objectives. A later experiment can add meaningful economic timescales instead
of assuming that a larger round count by itself creates them. Whole-game memory
also remains a summary of public events rather than an exact unbounded history.

The earlier 8B 128-round implementation and its validation are recorded separately in
`runs/orderbook-selfplay-v5-128round-preflight-v1`. Its context check covers all
8,192 seat/turn observations from sixteen scripted games, with a maximum of
2,827 tokens. A complete eight-game/4,096-decision cohort passes through the
tiny CPU actor, replay, rescoring and Adam step; a separate sixteen-game
evaluation fixture verifies persisted replay. These fixtures do not execute
the pretrained Qwen model or establish CUDA throughput. The full 128-round
base/final workflow has not been executed as a GPU study.

`runtime.py` and the separate V5 controller, dispatcher, bootstrap, wrapper and
supervisor now provide the native execution path. They require a new explicit
authorization and reviewed financial limits before real preparation starts the
clock. Frozen review inputs bind the source closure, geometry, schedule and
empirical context coverage. The planned GPU disk is 512 GB to accommodate the
larger evidence volume; this is a configuration, not an allocation.

The current revision uses **Qwen/Qwen3-1.7B**, following the user's choice to
keep a pretrained language model and prioritize iteration speed. Its exact
repository revision, architecture and file digests are pinned separately from
the earlier 8B model. The smaller model has tied input/output embeddings; V5
validates that architecture and records its own checkpoint identity rather than
passing it through the old 8B validator.

The physical geometry remains eight sequences by 4,096 tokens. Two games times
four seats fill one actor batch per round. The trainable adapter remains LoRA on
the final eight layers, with a frozen BF16 prefix and FP32 suffix computation.
Whole-game public memory and the numerical tolerances are preserved. Choosing a
smaller model and cohort reduces work, but actual end-to-end speed must be
measured on the new model and geometry; parameter-count ratios are not a GPU
benchmark or a guarantee of 256 updates.

The smaller-model preparation is recorded separately in
`runs/orderbook-selfplay-v5-small-llm-preflight-v1`. Public metadata and tokenizer
files may be downloaded during preparation. No pretrained weights are downloaded
or executed during local tests. Earlier 8B context and CPU receipts above remain
historical evidence and do not validate the new model revision.

Final reporting repeats causal replay and hashes large saved panels. Admission
therefore measures that CPU work using the already collected calibration panel,
without additional model draws or optimizer steps. Its analysis reserve scales
to the maximum planned final/development comparison workload, with 1.25
headroom and a 600-second base allowance. This replaces the earlier fixed
600-second-only analysis allowance before any real V5 run. The full-target
forecast remains advisory; measured work determines when training stops.

This preparation does not authorize spending. A proposed resource envelope,
when recorded, is distinct from a human authorization, reservation, deployment
plan, launch or running deadline. Existing liabilities stay retained.

The unfunded proposal is one H200 attempt capped at **$120 and 20 hours**,
with $12 for admission, $103 for training/comparisons and $5 for cleanup/export.
At the capped GPU, guard and disk rates, the 20-hour pair envelope is $110.15;
the $120 figure is the maximum reservation, not a claimed actual bill. The
currently reviewed commitment is $349.576147678, including pending liabilities.
This proposal would raise it to $469.576147678 under a proposed $470 ceiling.
Neither the new spend nor ceiling increase has been authorized or applied.
There is no V5 resource or started deadline. The source is
`runs/orderbook-selfplay-v5-small-llm-preflight-v1/resource-proposal-v2.json`.


Prior preparation records remain immutable:

The earlier 64-round revision is recorded in
`runs/orderbook-selfplay-v5-64round-preflight-v1`. The 16-round build in
`runs/orderbook-selfplay-v5-preflight` remains an immutable historical record;
its timing assumptions and source hashes do not describe this revision.

Offline tokenization of 4,096 observations from sixteen 64-round scripted games
used at most 2,763 of the 4,096 available tokens. All supplied public fields
were retained. This is sampled context coverage, not a universal bound or a GPU
speed measurement. Across 32 separate scripted activity checks, every game
still had trades during rounds 49–64 (7–68 trade events), with exact cash and
inventory conservation and DCA budget compliance. Individual traders can still
exhaust their resources. These checks establish that the longer simulator can
remain active; actual LLM learning and use of memory remain to be measured.
