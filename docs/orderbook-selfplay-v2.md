# Blind-flow order-book self-play, version 2

Status: the fresh neural pilot authorized on November 11 is closed at
`admission_timing_failed`. It produced no retained updates or improvement
comparison. The four-round schedule below was frozen but was not admitted.
The CPU screen remains a scripted simulator check.

## Pilot outcome

Qwen3-8B completed four real calibration games (64 player decisions). Actor and
learner numerical checks, cross-process agreement, and the full-cohort 0.002
likelihood check passed. A genuine temporary Adam step on 32 learner decisions
took 28.28 seconds; the complete profiling/checkpoint operation took 35.71
seconds. The model and optimizer were exactly restored afterward.

The frozen conservative forecast for all four training rounds and all evaluation
panels required **6.18 hours including cleanup**, with **4.78 hours remaining**.
Projected main-stage cost was **$30.98 against its $24 allocation**. The total
projection, $34.93, was below the $35 overall cap, but both the main-stage and
deadline gates had to pass. These figures are forecasts, not measured full-run
duration or actual charges. The run stopped with zero retained updates and zero
evaluation games, so player improvement remains untested.

All 435 committed artifacts were retrieved. The GPU and independent guard were
deleted and both local monitors exited. Only this pilot's reservation changed
from $35 to **$6 pending billing**, releasing $29 unused. The $6 is a conservative
allowance, not settled spend. All prior holds remain unchanged. The immutable
run is `runs/orderbook-neural-pilot-gpu-v1`; its terminal state and failed gate
must not be reinterpreted, resumed or overwritten.

## Question

Can two model-controlled traders improve their own economic outcomes over
successive rounds of fresh experience in the same synthetic exchange?

The previous mixed run already refreshed rollouts from updated checkpoints.
It used only two market games per update and rewarded relative profit. Its saved
diagnosis found both players lost money in 22 of 40 training games. Version 2
concentrates on this environment and measures each player's own profit.

## Environment

- Two strategic players, equal initial cash 600 and inventory 4.
- Eight separately capitalized blind background traders by default. Buyers and
  sellers supply a pre-sampled stream of small limit orders around public price
  100. They observe neither strategic player's signal, the hidden settlement
  value, nor the players' actions. Their accounts are finite and never refilled.
- Eight simultaneous decision rounds. Both model actions are chosen from the
  same pre-round book; a pre-sampled priority merges them with background orders.
- Cash/inventory reservations, persistent limit orders, partial fills,
  price-time priority, cancellation, and self-trade prevention use the existing
  matching engine. Background quotes expire on a declared short lifetime.
- Each strategic player observes public aggregate depth and recent trades,
  its own cash/inventory/orders, and its own noisy private value signal.
  Future order flow and the other player's information remain hidden.
- Inventory settles at an exogenous common terminal value. The last trade
  cannot change settlement. No borrowing or short selling.

The population is deliberately simple: it supplies opportunities to learn
information use and execution, not a realistic financial market. Success here
would establish a narrow synthetic-environment result.

## Reward and reporting

For player i, integer profit is

`p_i = cash_i,T - cash_i,0 + (inventory_i,T - inventory_i,0) * terminal_value`.

Fees are already deducted from cash. The bounded learner reward is the exact
rational `p_i / (128 + abs(p_i))`, rounded once to a float. This mapping optimizes
expected bounded utility, not exactly expected raw profit; report both.

Primary evaluation is mean raw profit against a fixed opponent panel, with
swapped roles and fresh market seeds. Also report each player's bounded reward,
relative profit, probability of positive profit, inventory held at round
boundaries, fees, fills, and profit attributable to background versus strategic
counterparties. Both players may profit, so this is a general-sum game.

Do not use aggregate relative self-play reward as a learning curve, select only
winning trajectories, or count swapped roles as independent market scenarios.

## CPU preparation

The new scripted screen compares hold, random, and private-signal policies on
128 scenario families, with both candidate roles. Identical scenario seeds
preserve settlement, signals, background flow, and event priority across
counterfactual policies. Policies see only their declared view. Full states are
replay evidence. Scripted success is a simulator positive control, not evidence
that an LLM has learned.

The screen checks account/trade accounting and saves small replay examples.
Its observed largest serialized view is an empirical measurement, not a proved
maximum tokenizer context length. A neural admission needs the complete
observation/menu/chat-template bound and tokenizer identity.

The completed CPU screen used 128 scenario families across five policy pairs
and both candidate seats (1,280 game executions; symmetric seat duplicates are
not independent samples). Mean profit in simulation units was:

| Candidate / opponent | Candidate profit | Opponent profit |
| --- | ---: | ---: |
| Hold / hold | 0.00 | 0.00 |
| Random / random | 1.12 | 1.12 |
| Private-signal bot / random | 27.68 | 1.36 |
| Private-signal bot / hold | 28.42 | 0.00 |
| Private-signal bot / private-signal bot | 24.76 | 24.76 |

This establishes a profitable scripted policy in the tested simulator and
shows both strategic players can profit from background flow. It does not yet
establish neural learnability or an advantage from evolving opponents. The
final immutable receipt is
`runs/orderbook-selfplay-v2-preparation/cpu-screen-v2.json`, SHA-256
`2d72538a511843ba11ea2b6f082ddd510b846ba954c9dc744c2594a734fa3b46`.
It retains the first screen's receipt hash as its predecessor.

## First neural pilot

Start fresh from the same base model identity with a separately versioned
market-only configuration; do not relabel old mixed-study checkpoints.
The model is Qwen3-8B at revision
`b968826d9c46dd6066d109eabc6255188de91218`. One shared policy learns in both seats,
with a separate historical-opponent actor. Four rounds mean four actual Adam
steps; a successful RPC without an optimizer step does not count as training.

1. Freeze sources, scenario generator, numerical checks, schedule, and a new
   immutable deadline. First validate full action likelihood vectors across
   actor and learner processes at the existing 0.002 tolerance, using new
   order-book fixtures. No old final audit or failed timing gate is rerun.
2. Admit training only after a new timing measurement and conservative full-work
   forecast cover rollouts, training, all evaluations, checkpoint transfers,
   export, cleanup, and margin within the new cap and deadline. An admission
   failure closes this pilot; do not shrink its schedule after seeing the gate.
3. Use four training rounds, each with 16 independently seeded market games:
   eight learner-role-0 and eight learner-role-1 games. Use distinct scenario
   families inside a training batch. Preserve the same learner and optimizer
   between rounds. Every batch is collected synchronously from the newly
   published checkpoint, with policy lag zero. Each round makes one full-cohort
   optimizer step, four retained steps in total; a flat result in this small
   screen would not reject the environment's learnability.
4. Freeze one opponent checkpoint for each batch. For learner versions
   0, 1, 2, 3, the predeclared opponent versions are 0, 1, 0, 2. Keep historical
   opponents' raw draws separate; only current-learner action rows enter the
   learner objective. This is a small historical-opponent self-play screen.
5. At versions 0, 1, 2, and 4, evaluate on 16 disjoint validation scenario
   families against random and signal bots, with both roles: 64 evaluation games
   per checkpoint. Validation seeds never enter training. These curves are
   exploratory; do not choose a lucky checkpoint or declare a confirmatory
   held-out result from repeatedly inspected validation data.

This totals 64 training games and 256 evaluation games. At eight rounds, the
upper count is 512 learner training decisions, 512 opponent decisions during
training, and 2,048 learner evaluation decisions, before numerical admission
work. These counts are not a wall-time forecast. CPU bots require no model
inference. Archive every sampled action, including losing games.

The pilot cap was **$35**, including admission and cleanup: $6 for staging and
numerical/timing admission, $24 for the prescribed training and evaluations, and
$5 for protection. The fresh provider catalog quote is $5.29/hour for one secure
H200, plus the independent guard and disk. The immutable lease lasts five hours,
including a 30-minute export/cleanup reserve. A fresh timing gate must fit the
whole schedule with a 1.5 margin before any retained update. With the previous
$243.576147678 commitments unchanged, the initial reservation brought commitments
to $278.576147678, below the $350 ceiling. After the reviewed terminal reduction,
commitments are $249.576147678. Reservation and allocation states are
established by deployment receipts, not this document. No existing billing or
unknown-guard hold is released to make room.

## What follows a promising pilot

Predetermine a practically meaningful profit gain and size a separate locked
test set using pilot variability. Compare fresh-rollout training against fixed
opponents with the historical-opponent condition, using matched starting
checkpoints, learner update budgets, and reported total costs. Confirm across
independent training seeds. The final test set is evaluated at a preselected
endpoint, not used for model selection.

Improvement over the base checkpoint on unseen scenarios supports environment
learnability. Further improvement after round one supports repeated-cycle
learning. Beating the fixed-opponent training control supports the additional
value of evolving opponents. None alone establishes transfer to real markets
or general reasoning.

## Neural execution evidence

The new versioned dispatcher uses separate learner, current-actor and
historical-opponent processes, with immutable request/result receipts and raw
native draws. It retains the existing 0.002 numerical tolerance and exact model
configuration. New orderbook fixtures check full likelihood vectors, train/eval
behavior and cross-process agreement. A temporary full-cohort Adam/checkpoint
probe must restore model, optimizer and random state before training admission.
The context bound includes every allowed observation cardinality, action menu
and the native chat shell. Independent source/context reviews precede source
freezing. Lifecycle checks bind the new run, lease, resources, deadline and
retrieved artifacts; ambiguous create, launch or optimizer outcomes are never
retried. CPU tests of this sequence use explicitly labelled model doubles and
do not establish neural improvement.
