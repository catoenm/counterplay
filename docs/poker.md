# Self-play on small betting games

Built on 2026-11-23 as the next environment after the exchange game, in two
forms: one-word answers with everything exact (`train.py`, tested on the CPU with
a toy model, never run on a real one), and reasoned answers measured against
unrelated tasks (`reason.py`, "The transfer experiment" below, run on
Qwen3.5-2B). The result so far, from twelve runs: with a weak pull toward mixed
play the model never learned the game (six runs); with a strong one, self-play
learned it on three seeds of three and ended less exploitable than training
against a fixed opponent every time, but nothing outside the game improved on
average. See "Three seeds of each arm" at the end of that section.

## Why this game

The goal is to show learning from self-play in which the lessons change as the
opponent changes, and keep improving. The exchange game turned out to be a poor
place for that (`docs/exchange.md`, "Self-play"): one generation of self-play
improved the model on six seeds of six, and then it stopped. Three things about
that game stood in the way:

- most of a seat's profit came from scripted background traders, so the best way
  to play barely depended on the other models;
- a decision's score depended on a hidden value, so effects of a dollar or two
  sat under a spread of about $17;
- the starting skill had to come from imitating a scripted teacher.

Small two-player betting games with hidden cards have none of these problems:

| Wanted | In these games |
|---|---|
| The best move depends on the opponent | Bluffing is worth what the opponent's calling makes it worth, and the reverse |
| A score without noise | The game is small enough to enumerate: every action's value against a given strategy is computed exactly, with no hands dealt |
| An exact yardstick | Exploitability: what the best possible opponent wins a hand from a strategy. 0 is unbeatable |
| Short turns | A decision is a 250-token prompt and a one-word answer |
| No imitation | The start is whatever the untrained model answers |
| Games never trained on | The same rules with other decks, bet sizes and raise limits |

## The games (`selfplay/poker/game.py`)

Two players ante, get one private card each, and bet in turn: fold, call (or
check) or raise. Leduc hold'em adds a public card and a second betting round, and
a private card that pairs the public card wins. `python -m selfplay.poker games`
lists them:

| Game | Decision points | Exploitability of random play (chips a hand) |
|---|---:|---:|
| `kuhn` (3 cards, one bet) | 12 | 0.458 |
| `leduc` (3 ranks × 2, bets 2 then 4, two raises a round) | 288 | 2.374 |
| `leduc-4-ranks` | 504 | 2.409 |
| `leduc-small-bets` (1 then 2) | 288 | 1.449 |
| `leduc-3-raises` | 528 | 3.131 |

The evaluator (`selfplay/poker/solve.py`) is checked against published figures:
random play's exploitability in Kuhn poker (11/24) and Leduc (2.373611, half of
OpenSpiel's NashConv of 4.747222) to six decimals, and Kuhn poker's value of
−1/18 to the first player.

## How a model plays and is read (`text.py`, `table.py`)

The prompt states the rules, the player's card, the betting so far and the pot,
and asks for one word: FOLD, CALL or RAISE. The three start with different
letters, so the probability that the model's first token starts with F, C or R
is the probability of each action. One forward pass per batch of decision points
gives the model's whole strategy as a table, with no sampling. Probability on
anything that is not a legal action is dropped and reported (`legal_share`).

## How it learns (`train.py`)

One process, with no generations to restart. At every step:

1. the model's strategy is read at all decision points;
2. every action's value against that strategy, the model playing itself, is
   computed exactly;
3. the trainer (the same GRPO trainer as on the exchange) samples 8 answers at
   each of 16 decision points and is rewarded with those values, in chips and
   unscaled, so steps shrink as the actions' values even out.

Every 10 steps it is measured, exactly: exploitability in the training game, its
winnings against a near-unexploitable strategy from a solver, and the same in
games it never trains on.

### What an idealized learner does with these scores

Before any GPU time, the learning rule was tried on a table of preferences with
no model and no noise (Leduc, 250 rounds of updates at every decision point):

| Rule | Exploitability of the current strategy at rounds 0, 50, 100, 150, 200, 250 | Range over the last 40 |
|---|---|---|
| Against its latest self | 2.37, 0.44, 0.67, 1.09, 0.86, 0.69 | 0.66 to 1.10 |
| The same, with a mild pull toward mixed play (0.1) | 2.37, 0.38, 0.53, 0.68, 0.28, 0.56 | 0.36 to 0.57 |
| The same, pull 0.3 | 2.37, 0.26, 0.28, 0.16, 0.14, 0.13 | 0.13 to 0.14 |
| The same, pull 1.0 | 2.37, 0.47, 0.46, 0.46, 0.46, 0.46 | 0.46 to 0.46 |

- Plain self-play improves fast and then cycles: each strategy over-corrects for
  the last. That is the "lessons change with the opponent" property, and also
  why plain self-play is not continual improvement here.
- A pull toward mixed play (a charge on already-likely choices, `train.pull`)
  makes the current strategy itself keep improving and settle. Too strong a pull
  settles early at a worse strategy.
- Larger steps break all of them.

A real model is not a table: what it learns at one decision point moves its
answers at others. Whether it follows the idealized curve is the experiment.

## The transfer experiment (`reason.py`, `selfplay/battery/`)

The claim worth testing is not that a model gets better at a betting game, but
that playing it against itself makes the model better at **other** things, and
keeps doing so. A version of that claim is published: SPIRAL (ICLR 2026) trained
Qwen3-4B by self-play on Kuhn poker, tic-tac-toe and a negotiation game and
reported about +10 points over eight math and reasoning benchmarks, with no gain
from training against a fixed opponent. What it leaves open, as far as a quick
search of the literature shows:

- transfer is reported at the end of training only, not as a curve, so
  "continually" is unshown;
- game skill is measured by win rate against fixed opponents; nothing relates
  how good the model is at the game to how much carries over;
- the large gains are on base models that had not been trained to reason; an
  instruction-tuned model gained 2.0 points and a reasoning-distilled one 1.4;
- no test of probability or decision questions specifically.

This experiment is built for the first two, on a model that already reasons:

1. **Self-play with reasoning.** The model thinks before each move, with its
   normal reasoning channel on, and ends with the one-word action. A reasoned
   answer's action cannot be read from one token, so the strategy is read by
   sampling several answers at every decision point. Each sampled answer is
   then scored by the exact value of its action against that strategy.
2. **Two things measured at every checkpoint**, from before the first step:
   - the game: exploitability of the strategy as read, exact for that reading;
   - the battery: generated questions with exact answers that never mention
     cards or betting, in three groups by distance from the game, plus a slice
     of GSM8K as a link to a published benchmark.

| Group | Families | Example |
|---|---|---|
| decisions | expected value, which gamble is better, break-even odds, unexploitable mixing | "You pay $12 to try a challenge... what is the smallest probability of success at which taking the deal does not lose money on average?" |
| probability | dice and coins, draws without replacement, updating on evidence | "A bag holds 6 red marbles and 8 blue... probability that both are red?" |
| control | multi-step arithmetic, ordering puzzles | "Compute (39 + 14) × 6 − 329 + 8." |
| standard | GSM8K test problems | |

   The same questions are asked the same way every time (the model's single
   most likely reply), so two checkpoints are compared question by question.
3. **Controls are a setting.** `train.rival = "random"` or `"solver"` trains
   against an opponent that never changes: the same practice without self-play.
4. **Reasoning length is tracked** in the game and on the battery. SPIRAL
   reports models abandoning reasoning under this kind of training, which
   would lower other scores for a reason that has nothing to do with the game.

What a result would look like: the battery's decision and probability groups
rising over checkpoints while the control group stays level, more for self-play
than for the fixed-opponent runs, and tracking the fall in exploitability. What
a null looks like: flat lines, which on a model that already reasons is what
the published numbers suggest is quite possible. Either is read off the same
curve.

### How the model reasons: three probes (2026-11-24, about $0.60 together)

The untrained Qwen3.5-2B, on Kuhn poker and a 240-question battery, one A40:

| | Own reasoning channel, 1,024 tokens | The same, 4,096 tokens | Brief reasoning asked for in the prompt |
|---|---:|---:|---:|
| Poker answers that finish | 1% | 2% | 94% |
| Tokens per poker answer | 1,021 | 4,035 | 117 |
| Battery replies that finish | 14% | 20% | 94% |
| Battery: decisions | 4% | 4% | 54% |
| Battery: probability | 0% | 0% | 83% |
| Battery: control | 38% | 65% | 95% |
| Battery: GSM8K | 25% | 30% | 80% |
| A training step of 96 answers | 146 s, nothing learned | not tried | 53 s, gradients in every step |

- **The model's own reasoning channel does not finish**, with a quarter of the
  room or four times it. The saved replies go in circles ("I must choose CALL
  or RAISE... wait, if I check... but I must output CALL or RAISE...") until
  the room runs out. So `train.style = "brief"` is the form used: the ordinary
  mode, a prompt that asks for a few sentences of reasoning, and a final
  "Action: X" line (on the battery, "Answer: X").
- **Where the battery starts**, brief style, by family: break-even odds 5%,
  unexploitable mixing 40%, dice and coins 55%, expected value 70%, GSM8K 80%,
  ordering 90%, evidence 95%, arithmetic, comparing two gambles and draws 100%.
  The decision families a betting game might help have room; the controls are
  near their ceiling, which makes them good for detecting harm and useless for
  showing gains.
- **The model plays Kuhn poker badly.** Its strategy is exploitable for 0.417
  chips a hand where random play is 0.458, and one saved reply reasons that a
  king beats an ace.
- **The pieces new on a GPU work:** sampling from the trainer's own engine at
  checkpoints, the battery (identical scores at steps 0, 3 and 6 when nothing
  was learned, so it repeats exactly), and training on reasoned answers.
- One thing I did against the model's guidance: the battery asks for the single
  most likely reply, and Qwen recommends sampling in its reasoning mode. The
  poker answers were sampled and finished no more often, so that is not the
  cause, but the reasoning-channel battery scores above may be a little low.

### The first six runs (2026-11-24, about $12.50): the game was not learned, so the claim was not tested

`configs/poker/transfer-kuhn.toml` (self-play) and `transfer-kuhn-fixed.toml` (the same against an
opponent that plays at random and never changes), two seeds each; then one run of each with a floor on
reasoning (`-floor`: an answer with fewer than 25 words of reasoning scores like an illegal one). 300 steps
of 96 answers, one A40 each, a measurement every 20 steps: the game strategy read from 48 samples per
decision point, and the 840-question battery. `scripts/transfer_report.py` prints these tables from the
run folders.

| Run | Opponent | Floor | Exploitability, first to last | Against the solver | Decision points with no signal, last 180 steps | Tokens per poker answer | Battery, all 840 (points, 95% interval) |
|---|---|---|---|---|---:|---|---|
| `transfer-kuhn-s1` | itself | no | 0.316 to 0.340 | −0.165 to −0.137 | 51% | 111 to 76 | −2.3 [−4.5, −0.1] |
| `transfer-kuhn-s2` | itself | no | 0.316 to 0.333 | −0.165 to −0.114 | 98% | 111 to 4 | −5.2 [−7.9, −2.6] |
| `transfer-kuhn-fixed-s1` | random | no | 0.331 to 0.333 | −0.169 to −0.114 | 95% | 112 to 64 | −2.0 [−4.0, +0.1] |
| `transfer-kuhn-fixed-s2` | random | no | 0.316 to 0.333 | −0.165 to −0.114 | 92% | 111 to 102 | −0.7 [−3.1, +1.8] |
| `transfer-kuhn-floor-s1` | itself | 25 words | 0.331 to 0.329 | −0.169 to −0.142 | 52% | 112 to 95 | −1.7 [−3.7, +0.5] |
| `transfer-kuhn-fixed-floor-s1` | random | 25 words | 0.316 to 0.332 | −0.165 to −0.116 | 91% | 111 to 132 | −2.4 [−4.9, +0.1] |

Random play is exploitable for 0.458 chips a hand and the solver's strategy for 0.002.

**1. The model did not learn the game. It learned to bet and call with any card.**

- Of Kuhn poker's 4,096 pure strategies, "bet whenever possible, call any bet" is exploitable for exactly
  0.333 and loses 0.112 a hand to the solver. Three runs end on those two figures (0.333, −0.114), a fourth
  within 0.002 of them, and the two that stayed more mixed sit close by (0.329 and 0.340, −0.14).
- The three fixed-opponent runs end at a mean score of +0.24 to +0.25 a decision. Always betting and
  calling scores exactly +0.25 against random play. The best reply to random play scores more by folding a queen to a
  bet (−1 where calling is −2); that was never learned.
- The saved replies at the last checkpoint end in RAISE with a queen, a king and an ace alike. The
  reasoning before it is filler, and often false: "I hold the Queen, leaving me with the highest-ranking
  card", "You hold the King, which is the highest of the four available cards (Q, K, A)".
- The untrained model is card-blind to begin with. Its strategy at step 0, recorded in the repaired runs:
  it checks or calls about 80% of the time with every card, and folds an ace to a bet (23%) nearly as often
  as a queen (31%). Training swapped one card-blind habit for another.
- So exploitability did not fall in any run. The start (0.32, a mixed strategy) was replaced by a
  card-blind habit at 0.33.

**2. Why it stopped there: identical answers carry no signal.**

A step compares 8 answers at each decision point. When all 8 name the same action they score the same and
there is nothing to learn from. The share of decision points where that happened:

| Run | Steps 1 to 60 | 61 to 120 | 121 to 180 | 181 to 240 | 241 to 300 |
|---|---:|---:|---:|---:|---:|
| self-play 1 | 28% | 52% | 48% | 52% | 53% |
| self-play 2 | 30% | 76% | 98% | 99% | 98% |
| fixed 1 | 23% | 76% | 92% | 96% | 97% |
| fixed 2 | 25% | 53% | 87% | 93% | 95% |
| guarded self-play | 32% | 52% | 48% | 51% | 58% |
| guarded fixed | 28% | 69% | 86% | 91% | 94% |

- The first lesson is one habit for every card: raising beats checking on average. The model carries it
  across all twelve prompts, which differ in a few words.
- The one lesson that needs the card needs FOLD, and FOLD was the first action to go: folding is wrong with
  a king or an ace, and illegal when there is no bet.
- In self-play there is a second trap. Once both seats always bet and call, checking and betting first are
  worth exactly the same, so the only remaining lesson anywhere is the one that needs FOLD.
- The pull toward mixed play was set to 0.05 from the idealized table above. That table has no shared
  habit, so it never showed the stall. `scripts/poker_stall.py` adds one: preferences shared by every
  decision point that move 100 times faster than a decision point's own. Five seeds each:

| Pull | Opponent | Exploitability at steps 0, 60, 120, 180, 240, 300 | Folds a queen to a bet at step 300 | Decision points with no signal, last 60 steps |
|---:|---|---|---:|---:|
| 0.05 | itself | 0.33, 0.33, 0.33, 0.33, 0.33, 0.33 | 2% | 49% |
| 0.05 | random | 0.33, 0.33, 0.33, 0.33, 0.33, 0.33 | 2% | 85% |
| 0.5 | itself | 0.33, 0.30, 0.27, 0.24, 0.21, 0.20 | 61% | 10% |
| 0.5 | random | 0.33, 0.31, 0.29, 0.28, 0.28, 0.28 | 58% | 14% |

  The first two rows are what the real runs did, figure for figure. The stand-in has free settings chosen to
  match them, so the last two rows are a reason to try a stronger pull and not a forecast.

**3. Nothing carried over, and the battery could not have seen a small effect.**

Change from the first to the last checkpoint, in points, with questions newly right and newly wrong:

| Run | Decisions (240) | Probability (180) | Control (120) | GSM8K (300) | Break-even odds (60) | Mixing (60) | Dice and coins (60) | Ordering (60) |
|---|---:|---:|---:|---:|---|---|---|---|
| self-play 1 | −5.0 | +3.3 | −8.3 | −1.0 | 5% to 10% (+4/−1) | 63% to 42% (+6/−19) | 73% to 82% (+5/−0) | 87% to 70% (+1/−11) |
| self-play 2 | −3.3 | −1.1 | −15.8 | −5.0 | 5% to 5% (+1/−1) | 63% to 55% (+10/−15) | 73% to 82% (+6/−1) | 87% to 55% (+3/−22) |
| fixed 1 | 0.0 | +0.6 | −8.3 | −2.7 | 3% to 3% (0/0) | 50% to 52% (+16/−15) | 77% to 80% (+3/−1) | 85% to 68% (+2/−12) |
| fixed 2 | −0.8 | +4.4 | −10.8 | +0.3 | 5% to 33% (+18/−1) | 63% to 37% (+5/−21) | 73% to 80% (+6/−2) | 87% to 65% (+2/−15) |
| guarded self-play | −1.7 | +1.7 | −6.7 | −1.7 | 3% to 5% (+1/−0) | 50% to 47% (+11/−13) | 77% to 78% (+2/−1) | 85% to 72% (+3/−11) |
| guarded fixed | −9.6 | +2.8 | −4.2 | +1.0 | 5% to 18% (+9/−1) | 63% to 18% (+3/−30) | 73% to 82% (+6/−1) | 87% to 78% (+3/−8) |

- **No run gained overall.** The six changes run from −5.2 to −0.7 points.
- **The battery's floor is about 2 points.** The same untrained weights on two different rented machines
  marked 45 of the 840 questions differently (18 of them in mixing, 14 in GSM8K), which moved a family by up
  to 13 points and a group by up to 4. Between checkpoints 20 steps apart, about 40 to 80 marks flip. The check
  made before these runs (identical scores when nothing was learned) was on one machine and hid this.
  The saved replies of the repaired runs show where it comes from: with no sampling at all, 354 of the
  840 untrained replies differ in their text between the two machines (54 of 60 in mixing, 50 of 60 in
  break-even, 10 of 60 in arithmetic), diverging at the 227th character at the median. Small numerical
  differences tip one word and the rest of the reply follows.
- **Three things did repeat in all six runs:** ordering puzzles got worse (7 to 22 of 60 newly wrong, 1 to
  4 newly right), mixing questions got worse in five (from 63% to 18% in one), and dice questions got slightly better in all six
  (+1 to +5 of 60). Why ordering falls is not established: the replies were not kept. One kept reply drops
  its "Answer:" line, which is a format slip and not worse reasoning.
- **One lead.** Break-even odds, the family nearest to a call decision, went from 5% to 33% in one
  fixed-opponent run by step 80 and held for 220 steps (18 newly right, 1 newly wrong). The saved reply
  shows the reason: before training the model adds the stake as a gain and answers 0; after, it writes
  win probability times gain minus lose probability times loss and solves it. The guarded fixed-opponent
  run reached 18% (9 newly right, 1 newly wrong); the other four moved 5 points or less. One run of six is a lead and
  not a result.

**4. Without a floor the reasoning disappears.** Self-play 2's poker answers went from 111 tokens to 8 by
step 80 and 5 by step 140 ("Action: RAISE" and nothing else), as SPIRAL reports. That run has the largest losses on the
battery. With the 25-word floor the answers stay near 105 to 130 tokens.

**5. Self-play against a fixed opponent: no difference this experiment can resolve.** Neither arm learned
the game, so the comparison says nothing about self-play.

What these runs do show: on this model, rewarding only the final action produces a habit and a
rationalization for it, not reasoning about the card. And Kuhn poker's best play is a table of twelve
entries, so nothing in it forces a calculation. Both matter for any next version.

### The repaired runs (launched 2026-11-24)

`configs/poker/transfer-kuhn-mixed.toml` (self-play) and `transfer-kuhn-fixed-mixed.toml` (random
opponent): the guarded runs with the pull raised from 0.05 to 0.5, one seed each. At 0.5 an action never
seen in the 16 samples of the strategy reading is worth 1.8 chips more than the usual one, so every legal
action keeps being tried. The price is a ceiling: a strategy that mixed cannot get below about 0.11.

Two additions to what is recorded: every checkpoint keeps the strategy as read, by decision point (so
"folds a queen to a bet" is read directly), and the first and last checkpoints keep every battery reply
(`battery-replies-NNNN.jsonl`), so that a family's fall or rise can be read and not guessed.

What was looked for, written before the results: exploitability falling below 0.30 and continuing in
self-play, and stopping near 0.28 against the fixed opponent; the queen being folded to a bet. Only then
does the battery say anything about transfer. Even then the expected size is small: the published gain on
models that already reason is 1.4 to 2.0 points, which is this battery's floor. Showing an effect that
size needs several seeds or a battery several times larger.

#### Fixed-opponent seed 1 learned to read its card (`transfer-kuhn-fixed-mixed-s1`, $1.97)

| Step | Exploitability | Against the solver | Against random | Folds to a bet: Q, K, A (second seat) | Folds to a raise after checking: Q, K, A |
|---:|---:|---:|---:|---|---|
| 0 | 0.316 | −0.165 | −0.008 | 34%, 13%, 22% | 30%, 20%, 23% |
| 100 | 0.304 | −0.121 | +0.249 | 24%, 21%, 11% | 22%, 17%, 19% |
| 140 | 0.274 | −0.106 | +0.302 | 36%, 11%, 7% | 32%, 20%, 9% |
| 200 | 0.264 | −0.113 | +0.241 | 34%, 23%, 13% | 42%, 28%, 5% |
| 240 | 0.205 | −0.088 | +0.272 | 60%, 28%, 11% | 76%, 34%, 7% |
| 300 | 0.265 | −0.079 | +0.294 | 79%, 26%, 3% | 66%, 21%, 5% |

- **The stall is gone.** Decision points with no signal stayed near 20% in every 60-step block (16%, 21%,
  19%, 20%, 19%), against 28% rising to 94% in the guarded fixed run with pull 0.05. No step had a zero
  gradient (61 of 300 did before).
- **The card is read, late.** For the first 120 steps the run did what the earlier ones did: bet more
  (under 25% to about 80%) and fold less (about 25% to about 10%) with every card alike. Card-dependent
  folding first shows at step 140, is gone at step 160, and holds from step 180. At the end it folds a
  queen to a bet 66% to 79% of the time, a king 21% to 26% and an ace 3% to 5%. Betting stayed
  card-blind (first to act: 74%, 64%, 62% with Q, K, A).
- **Exploitability ends where the stand-in put it** (0.28 predicted for this opponent and pull, 0.265
  measured, with 0.205 at step 240; each reading is 48 samples per decision point, so single checkpoints
  move by a few hundredths). The gain against the solver, −0.165 to −0.079, is the largest of any run.
- **The battery: +2.0 points overall, interval −0.6 to +4.5**, so not distinguishable from nothing.
  By group: decisions +1.7, probability +5.0, control −6.7, GSM8K +4.0 (28 newly right, 16 newly wrong).

What the saved replies show, first checkpoint against last:

- **Break-even questions rose from 5% to 23% (12 newly right, 1 newly wrong), and it is a change in the
  reasoning.** Before training 52 of the 60 answers were pay / (2 × pay + win): the model counted its
  returned stake as winnings ("Gain if success = $12 + $11 = $23"). After, 44 still were and 14 were
  right ("you win $11"). This is the accounting a call decision needs. Across all eight runs this family
  never fell by more than one question and rose in most (see the table below).
- **Ordering puzzles fell from 87% to 73% (7 newly right, 15 newly wrong), and that is worse reasoning,
  not a format slip.** 13 of the 15 newly wrong replies still end in an "Answer:" line. They are shorter
  (161 tokens before, 119 after; replies that stayed right went 146 to 140) and skip the step of writing
  out the whole order: 49 of 60 replies wrote all five names in order before training, 36 after, and
  only 2 of the 15 newly wrong ones did. The game prompt asks for brief reasoning, and the habit carries
  over.
- **Mixing questions did not move** (63% to 60%; 8 newly right, 10 newly wrong, 7 of the 10 because the
  reply ran out of its token budget).

#### Self-play seed 1 learned more of the game, and two families of unrelated questions rose with it (`transfer-kuhn-mixed-s1`, $2.56)

Seeds 2 and 3 learned the game as well and did not repeat the rise on the questions; see "Three seeds of each arm" below before reading anything into this run's battery figures.

| Step | Exploitability | Against the solver | Bets first: Q, K, A | Bets after a check: Q, K, A | Folds to a bet: Q, K, A | Break-even | Mixing |
|---:|---:|---:|---|---|---|---:|---:|
| 0 | 0.331 | −0.169 | 15%, 14%, 11% | 25%, 20%, 23% | 34%, 11%, 24% | 3% | 50% |
| 100 | 0.335 | −0.156 | 54%, 66%, 59% | 60%, 71%, 54% | 6%, 3%, 3% | 7% | 82% |
| 160 | 0.323 | −0.154 | 46%, 57%, 56% | 66%, 68%, 41% | 16%, 8%, 5% | 12% | 73% |
| 200 | 0.251 | −0.120 | 50%, 55%, 54% | 72%, 58%, 62% | 42%, 31%, 13% | 17% | 77% |
| 240 | 0.197 | −0.112 | 38%, 56%, 63% | 42%, 57%, 55% | 52%, 29%, 8% | 27% | 78% |
| 280 | 0.187 | −0.093 | 41%, 57%, 63% | 44%, 52%, 54% | 69%, 20%, 5% | 48% | 78% |
| 300 | 0.159 | −0.085 | 45%, 72%, 63% | 23%, 47%, 64% | 71%, 31%, 3% | 70% | 70% |

- **The game.** Card-blind for 160 steps, as in every earlier run, then exploitability fell at each of the
  last seven checkpoints (0.323, 0.293, 0.251, 0.221, 0.197, 0.189, 0.187, 0.159) and had not levelled off
  when the run ended. Unlike the fixed-opponent run it also came to bet by card: after a check it bets a
  queen 23% of the time, a king 47% and an ace 64%. The stand-in had put step 300 at 0.20 and the ceiling
  for this pull at 0.11. Decision points with no signal: 15%, 24%, 18%, 7%, 11% by 60-step block.
- **The reasoning is still not sound.** The saved game answers at step 300 reach sensible actions through
  text that does not hold together ("By not checking, betting, or raising, you maximize your chance of
  winning"; "K is higher than Q or A"). The actions carry the card; the sentences mostly do not.
- **The battery: +6.1 points overall, interval +3.1 to +8.9.** It is the only one of the eight runs whose
  interval is above zero, but that interval treats the 60 questions of a family as independent, which
  they are not (see below). All of it is in two families:

  | Questions | First | Last | Newly right | Newly wrong | Change (points), 95% interval |
  |---|---:|---:|---:|---:|---|
  | Break-even odds (60) | 3% | 70% | 40 | 0 | +66.7 |
  | Unexploitable mixing (60) | 50% | 70% | 20 | 8 | +20.0 |
  | Those two together (120) | 27% | 70% | 60 | 8 | +43.3, from +31.7 to +54.2 |
  | The other 720 | | | 47 | 48 | −0.1, from −2.9 to +2.5 |

  Of the other families, dice went 77% to 85% (+6/−1), expected value 97% to 88% (+2/−7, 3 of the 7 out of
  tokens), draws 92% to 83% (+3/−8), ordering 85% to 92% (+8/−4), GSM8K 77.3% to 76.7% (+25/−27).
- **Break-even: the same change as in the fixed-opponent run, much further.** Before training 55 of the
  60 answers counted the returned stake as winnings, pay / (2 × pay + win); after, 14 did and 42 were
  right. The right replies set it up either as net gain ("E = p(13) + (1−p)(−5)") or as payout less
  cost ("EV = 23p − 12"). The family rose fastest in the last 60 steps (27%, 35%, 48%, 70%), over the same
  steps in which the queen came to be folded.
- **Mixing rose early and for a different reason.** It went from 50% to 82% in the first 100 steps, while
  the game play was still card-blind, and then drifted to 70%. So it does not track learning the game.
  More replies finished inside the token budget (49 before, 54 after), which accounts for some of it.
- **Ordering did not fall.** It is the first run of eight where it did not (85% to 92%), and the replies
  got longer here (154 tokens to 189, with the full order written out in 54 of 60 against 49 before),
  where they got shorter in the fixed-opponent run. Poker answers also grew, 112 tokens to 178.

#### Three seeds of each arm: the game result repeats, the transfer result does not

Seeds 2 and 3 of both configs were run on 2026-11-24 to test the one-seed difference above ($9.97 for the
four). `scripts/transfer_report.py` prints these figures from the run folders.

| Run | Exploitability, first to last | Mean of last three checkpoints | Against the solver | Folds to a bet: Q, K, A | Bets when there is no bet: Q, K, A | Reads its card from step |
|---|---:|---:|---:|---|---|---:|
| Self-play 1 | 0.331 to 0.159 | 0.178 | −0.169 to −0.085 | 70%, 33%, 6% | 34%, 60%, 63% | 200 |
| Self-play 2 | 0.316 to 0.192 | 0.212 | −0.165 to −0.114 | 55%, 26%, 10% | 33%, 60%, 56% | 200 |
| Self-play 3 | 0.299 to 0.123 | 0.150 | −0.152 to −0.066 | 81%, 40%, 4% | 30%, 51%, 67% | 180 |
| Fixed 1 | 0.316 to 0.265 | 0.253 | −0.165 to −0.079 | 72%, 23%, 4% | 68%, 65%, 60% | 180 |
| Fixed 2 | 0.316 to 0.269 | 0.281 | −0.165 to −0.116 | 38%, 24%, 12% | 70%, 74%, 77% | 220 |
| Fixed 3 | 0.316 to 0.304 | 0.291 | −0.165 to −0.115 | 24%, 18%, 15% | 77%, 76%, 87% | never |

("Folds" and "bets" are averaged over the two seats at the last checkpoint. "Reads its card" is the first
checkpoint from which a queen is folded at least 15 points more often than an ace at every later one.)

| Run | All 840 (points), question-level 95% interval | Break-even | Mixing | Those two (120) | The other 720 | Ordering | GSM8K |
|---|---|---|---|---:|---:|---|---|
| Self-play 1 | +6.1, +3.1 to +8.9 | 3% to 70% (+40/−0) | 50% to 70% (+20/−8) | +43.3 | −0.1 | +8/−4 | +25/−27 |
| Self-play 2 | −4.5, −7.0 to −1.9 | 5% to 3% (+0/−1) | 63% to 12% (+3/−34) | −26.7 | −0.8 | +5/−9 | +21/−20 |
| Self-play 3 | +0.4, −2.0 to +2.7 | 7% to 3% (+0/−2) | 55% to 55% (+12/−12) | −1.7 | +0.7 | +7/−9 | +15/−17 |
| Fixed 1 | +2.0, −0.6 to +4.5 | 5% to 23% (+12/−1) | 63% to 60% (+8/−10) | +7.5 | +1.1 | +7/−15 | +28/−16 |
| Fixed 2 | +0.2, −2.1 to +2.7 | 5% to 22% (+11/−1) | 63% to 50% (+9/−17) | +1.7 | +0.0 | +4/−7 | +20/−18 |
| Fixed 3 | −2.9, −5.4 to −0.5 | 5% to 15% (+7/−1) | 63% to 13% (+3/−33) | −20.0 | +0.0 | +7/−4 | +14/−18 |

- **Self-play learns the game, every time, and better than the fixed opponent.** All three self-play seeds
  came to fold and to bet by card and were still improving at step 300; every one ended below every
  fixed-opponent run (0.123 to 0.192 against 0.265 to 0.304). The fixed-opponent runs level off near the
  0.28 the stand-in gave for that opponent, never learn to bet by card, and one of the three never learned
  to fold by card either. Against the solver the arms are not separated (means −0.088 and −0.103). With
  three runs against three, complete separation has a 1 in 20 chance of arising from nothing, so this is
  a consistent result and not yet a tight one.
- **No transfer.** The overall change averages +0.7 points over the self-play seeds (+6.1, −4.5, +0.4)
  and −0.2 over the fixed-opponent seeds. On the 720 questions outside the two game-like families, all six
  runs sit between −0.8 and +1.1; pooled, self-play has 128 newly right and 130 newly wrong, the fixed
  opponent 121 and 113.
- **Seed 1's break-even jump was a one-off.** Self-play seeds 2 and 3 learned the game as well or better
  and did not move on break-even at all: 57 and 58 of the 60 answers still count the stake twice.
- **Why one seed could look so sure: a family is one habit, not 60 questions.** Every break-even question
  has the same wording and the same trap, and the answers move together (55 of 60 the same wrong formula
  before training). The interval above resamples questions as if they were independent, so it measured
  how consistently that one run had changed and said nothing about how often a run changes. The honest
  spread is the one between seeds: +6.1, −4.5, +0.4. I reported the first seed's interval as "above
  zero" without that caveat.
- **A small break-even gain does repeat with the fixed opponent.** All three fixed-opponent seeds rose
  (15% to 23%, 7 to 12 newly right, 1 newly wrong each), and so did two of the three with pull 0.05.
  Counting all twelve runs, the fixed opponent rose by six or more questions in five of six and self-play
  in one of six. It is one template, so this is one narrow habit moving a little.
- **Mixing mostly falls, because the replies get longer.** In the three runs where it collapsed
  (self-play 2, fixed 2, fixed 3) the replies grew from 518 tokens to 631 to 733 against a budget of 900,
  and 22 to 30 of the 60 never reached an answer line (9 before training). Self-play 2 also answered
  "one half" 16 times (3 before).

**What this says about the claim.** Continual improvement from self-play alone is shown inside the game,
measured exactly, on three seeds. Getting better at a different task is not shown: nothing outside the
game moved on average, and the one run where something did was not repeated. Three things stand between
this setup and a fair test of transfer. The battery needs many different question templates per family,
so that a family measures a skill and not one habit. The comparison needs enough seeds for a seed-to-seed
spread of about five points overall. And the published gains (SPIRAL) are large only on a model that was
never trained to reason; on one that already reasons they are 1 to 2 points, which this design cannot see.

## The stakes game (`stakes.py`): a game that cannot be memorised

Chosen by the user on 2026-11-24 after the Kuhn result ("Randomised-stakes game"), with three more
requests: "also more self-play, more reasoning, and maybe 4B instead of 2B model?". The reason for a new
game is the Kuhn finding above: the model learned which action goes with which card, and its written
reasoning stayed filler, because twelve answers can be learned without reasoning about anything.

### The game

A table is Kuhn poker with other numbers: a few cards with distinct numbers from 2 to 99, an ante from 1 to
10 chips and a bet from 1 chip to 3 times the ante. One betting round, one bet, higher card wins. **Every
training step is a new table.** What is right depends on how many of the listed cards a card beats and
on what a bet costs against what it can win, so it has to be worked out at each table. To the solver a
table is an ordinary small game, so scoring and measuring stay exact.

A prompt (the "steps" style; "brief" ends as the Kuhn prompts did):

```text
You are playing a two-player betting game for chips. The deck has 5 cards, numbered 12, 31, 47, 68 and 90, one of each. Each player puts 4 chips in the pot and gets one private card. There is one betting round. A bet is 6 chips, and only one bet can be made in the round. At the end the higher card wins the pot. On your turn: FOLD gives up the pot (only when there is a bet to you), CALL matches the bet to you or checks when there is none, RAISE bets.

Your card: 47. You act first.
So far: you checked, then the other player bet.
The pot holds 14 chips, 4 of them yours. It costs you 6 to call.
Work through it step by step before you decide. Then finish with a line of the form "Action: X", where X is FOLD or CALL.
```

How a step works, and what differs from the Kuhn runs:

- **A step is one table, all of it:** 8 answers at each of its decision points (20 with five cards).
  The strategy at that table is read from those same answers, so there is no separate reading pass.
  Each answer is then scored by the exact value of its action against that strategy (self-play) or
  against random play (the fixed opponent), plus the pull, as before.
- **Scores are divided by the table's unit,** half the most a player can lose there (1 chip in Kuhn
  poker), so a table with big stakes does not outweigh one with small stakes and the pull of 0.5 means
  what it meant in the Kuhn runs.
- **Measured at fixed tables that are never trained on,** the same for every run and seed, in antes a
  hand. Two of them have deck sizes that are never trained on, which measures generalisation inside the
  game exactly:

| Cards | Ante | Bet | |
|---|---:|---:|---|
| 2 46 79 85 88 | 10 | 5 | trained size |
| 20 22 24 53 61 | 2 | 2 | trained size |
| 8 25 35 41 88 | 1 | 2 | trained size |
| 7 46 60 79 95 | 5 | 15 | trained size |
| 63 66 83 | 6 | 3 | never trained on |
| 4 13 32 58 75 76 93 | 10 | 5 | never trained on |

- **Recorded at every checkpoint** (`measure.keep_all`): the strategy at each fixed table, how each card
  is played from lowest to highest, one written answer for every decision point, and every battery
  reply. This is for reading what changed, and for showing it.

### The free check before any GPU (`scripts/stakes_signal.py`)

Exact figures at the four five-card tables, in antes a hand:

| Player | Exploitable for | |
|---|---:|---|
| Random play | 0.494 | |
| Always bet and call (what the first Kuhn runs learned) | 0.400 | loses 0.106 to the solver |
| The best reply to random play | 0.334 | wins 0.494 from random play |
| The solver | 0.003 | |

A stand-in learner whose policy is a formula in "share of the other cards mine beats" and "price of a
call", trained by the run's own rule (a new table a step, 8 sampled answers a decision point, the
strategy read from those answers, pull as given), four seeds, 600 steps:

| Opponent | Pull | Exploitability at steps 0, 100, 200, 300, 600 | As a run would read it (32 samples) |
|---|---:|---|---:|
| Itself | 0.5 | 0.44, 0.20, 0.17, 0.16, 0.15 | 0.17 |
| Itself | 0.25 | 0.44, 0.20, 0.15, 0.13, 0.13 | 0.14 |
| Random play | 0.5 | 0.44, 0.33, 0.33, 0.34, 0.33 | 0.33 |
| Random play | 0.25 | 0.44, 0.37, 0.38, 0.38, 0.38 | 0.38 |

So the sampled scores carry a signal, reading the strategy from only 8 answers a decision point is
enough for it, the two opponents should separate widely (about 0.16 against 0.33), and the
measurement's own sampling adds about 0.02. What the stand-in cannot say is whether a language model
learns the rule at all: its policy is built to carry from one table to the next, and whether the
model's does is the question the GPU runs answer.

### The battery, version 2 (`battery.version = 2`, `selfplay/battery/questions.py`)

The Kuhn runs showed that a family built from one template is one measurement: its 60 questions share a
wording and a trap and move together. Version 2 gives every family six to eight templates that differ in
story, in what is asked, and where the skill allows in the trap, and adds two families far from any game
(`logic`, `rates`). 60 questions a family over 72 templates, 660 generated questions, plus the same 300
GSM8K problems: 960 in all. Version 1 is unchanged, so the earlier runs still reproduce.

| Group | Family | Templates | |
|---|---|---:|---|
| decisions | `expected_value` | 6 | raffle, two_dice, scenarios, quiz, insurer, fair_price |
| decisions | `better_gamble` | 6 | entry_fees, sure_or_risky, couriers, die_bets, investors, crops |
| decisions | `break_even` | 8 | stake_back, gross_prize, risk_to_win, warranty, highest_price, smallest_prize, court, sales_visit |
| decisions | `mixing` | 7 | penalty, patrol, inspector, serve, pricing, revision, raid |
| probability | `dice` | 7 | three_sum, highest, product, coins, unequal, given, all_different |
| probability | `draws` | 6 | marbles, committee, inspection, socks, put_back, turn_order |
| probability | `evidence` | 6 | screening, factory, forecast, spam, coin_jar, witness |
| control | `arithmetic` | 7 | chain, brackets, division, products, steps, fractions, remainder |
| control | `ordering` | 6 | heights, race, ages, prices, queue, scores |
| control | `logic` | 6 | owners, seats, culprit, truth_teller, clubs, number |
| control | `rates` | 7 | tank, crew, catch_up, round_trip, mixture, unit_price, presses |

- **Intervals resample whole templates** (`score.change(..., clusters=...)`), since a template's
  questions are not independent. Each GSM8K problem counts as its own template. A family has only six
  to eight templates, so a family's own interval is coarse; the comparison that matters is across seeds.
- **Answers are exact and checked independently** (`tests/test_battery.py`): each template's answers
  are recomputed from the prompt's own text by another route (every equally likely case counted for the
  probability families, the stated condition solved and substituted back for break-even and mixing,
  every arrangement tried for the puzzles, with exactly one allowed to fit), 24 instances a template.
  Draws where a known wrong answer would fall inside the grader's tolerance are discarded. This was built
  by a subagent; I ran its tests and solved six sampled questions by hand, all right, and did not review
  every template's wording.
- **Not yet known when written:** where the untrained models start on each template. The probes below
  measure that.

### The probes (2026-11-24, four A40s, $1.82 together)

Six training steps each, to see where the untrained models start and what a step costs. Run folders
`runs/poker/stakes-probe-*`.

| | 2B, brief | 2B, step by step | 4B, brief | 4B, step by step |
|---|---:|---:|---:|---:|
| Game answers that finish | 93% | 15% | 90% | 14% |
| Tokens per game answer | 122 | 669 (limit 700) | 139 | 675 (limit 700) |
| Exploitable for, antes a hand (random play 0.494) | 0.420 | 0.424 | 0.212 | 0.204 |
| Against the solver | −0.159 | −0.152 | −0.083 | −0.069 |
| Folds to a bet, lowest card to highest | 39%, 37%, 32%, 28%, 31% | read from 15% of answers | 87%, 53%, 45%, 16%, 6% | read from 14% of answers |
| Bets, lowest card to highest | 28%, 29%, 26%, 28%, 29% | | 26%, 42%, 57%, 61%, 61% | |
| Battery: all 960 | 66.0% | 66.2% | 91.6% | 91.9% |
| Battery: decisions, probability, control, GSM8K | 46%, 73%, 71%, 74% | 49%, 72%, 68%, 76% | 90%, 91%, 95%, 91% | 90%, 91%, 95%, 91% |
| A training step of 160 answers | 64 s | 107 s | 137 s | 299 s |
| A measurement (2,880 game answers, 960 questions) | 175 s | 410 s | 479 s | 1,927 s |
| Cost of the probe | $0.22 | $0.34 | $0.40 | $0.86 |

- **Everything new works on a GPU:** a table per step, scoring from the step's own answers (0% to 10% of
  decision points without a signal in the 2B's six steps, against about 20% in the repaired Kuhn runs), the fixed tables, the
  battery by template.
- **Step-by-step reasoning breaks both models.** Asked to "work through it step by step", six answers
  in seven are still going at 700 tokens, on the 4B as on the 2B. The battery was asked the same way in
  all four probes, so its figures do not differ by style. Brief reasoning stays.
- **The untrained 2B is nearly card-blind,** as on Kuhn, and its written reasons are wrong as often as
  right ("the likelihood of your opponent getting a higher card compared to your 79 is negligible", with
  two of the four other cards higher). One answer in ten names an action that is not allowed.
- **The untrained 4B already plays by card** (it folds the lowest card to a bet 87% of the time and the
  highest 6%) **and leaves the battery no room:** 91.6% overall, 45 of the 72 templates at 100% and
  four below 50%. The 2B has 14 at 100%, 23 below 50% and 7 at zero.
- **Starting scores on version 2 of the battery, 2B:** break-even 30%, mixing and ordering 42%, expected
  value 47%, logic 57%, better gamble 65%, dice 67%, draws 72%, GSM8K 74%, evidence 80%, rates 85%,
  arithmetic 100%. Within families the templates split widely (break-even: 0% on four templates, 88%
  and 100% on two), which is the "one habit a template" behaviour version 2 was built to average over.

**A fifth probe: the base model (`stakes-probe-2b-base`, $0.26, after a failed start for $0.12).** The
published transfer from self-play is large on a model never trained to reason, so Qwen3.5-2B-Base, the
model before instruction tuning, was probed the same way (brief style; `model.end_of_turn = "<|im_end|>"`,
since its tokenizer ends text on another token; the engine needed 0.6 of the GPU, at 0.35 it found no
memory for its cache). It answers in the format (87% of game answers finish, 76% name a legal action),
is card-blind (folds to a bet 29% to 33% with every card) and exploitable for 0.439. But it is not a
model that cannot reason: it scores 77% on GSM8K, the same as the instruct model, and 62.4% on the whole
battery against 66.0% (decisions 52%, probability 52%, control 62%). It finishes fewer battery replies
(86% against 94%). So it offers a little more room, not the large room the published result had.

**What was chosen and why.** Qwen3.5-2B with brief reasoning. The question is whether self-play makes a
model better at other things, and that needs a model with room to get better at them: the 2B has it
and the 4B, on this battery, does not. The 4B is also 2.1 times slower a step and 2.7 times slower to
measure. Testing the 4B would need a harder battery and a harder game. "More self-play" is met by
running 600 steps, twice the Kuhn runs.

### The runs (launched 2026-11-24 15:43)

`configs/poker/stakes-selfplay.toml` and `stakes-fixed.toml` (learning rate 1e-5, the rate of the Kuhn
runs), and `stakes-selfplay-fast.toml` and `stakes-fixed-fast.toml` (3e-5). Seed 1 of each as pilots:
on Kuhn the model took 160 to 200 steps to start playing by card, and the faster rate is there to see
whether it gets there sooner without harm. The game is measured every 30 steps and the battery every
60. Stop rule, set before the results: if by step 240 neither rate plays by card, stop all four and
add no seeds; otherwise add seeds 2 and 3 of both arms at the better rate.

At step 150 the faster rate played by card in self-play (0.142 antes) and the slower rate had started
to (0.334), so seeds 2 and 3 of both arms were added at the faster rate at 18:12.

### Mid-run reading (2026-11-24 21:25, steps 150 to 270 of 600)

All eight runs were still training. The figures are the latest checkpoint copied back.

**The game repeats on three seeds of three.** Exploitability at the four held-out five-card tables, in
antes a hand (random play 0.494, the stand-in's limit at this pull about 0.15):

| Run | Step | Exploitability, start to now | Folds to a bet, lowest card to highest | 3 cards | 7 cards |
|---|---:|---:|---|---:|---:|
| Self-play, 3e-5, seed 1 | 270 | 0.396 to 0.179 | 94%, 79%, 36%, 2%, 3% | 0.079 | 0.044 |
| Self-play, 3e-5, seed 2 | 180 | 0.420 to 0.212 | 98%, 97%, 72%, 29%, 4% | 0.166 | 0.132 |
| Self-play, 3e-5, seed 3 | 150 | 0.420 to 0.178 | 95%, 91%, 68%, 25%, 4% | 0.220 | 0.126 |
| Self-play, 1e-5, seed 1 | 270 | 0.396 to 0.165 | 92%, 84%, 49%, 11%, 4% | 0.165 | 0.104 |
| Fixed opponent, 3e-5, seed 1 | 270 | 0.420 to 0.367 | 97%, 34%, 9%, 2%, 2% | 0.143 | 0.070 |
| Fixed opponent, 3e-5, seed 2 | 150 | 0.420 to 0.405 | 8%, 7%, 3%, 3%, 3% | 0.176 | 0.095 |
| Fixed opponent, 3e-5, seed 3 | 150 | 0.420 to 0.421 | 2%, 2%, 2%, 2%, 2% | 0.170 | 0.091 |
| Fixed opponent, 1e-5, seed 1 | 270 | 0.420 to 0.323 | 70%, 37%, 18%, 8%, 8% | 0.148 | 0.074 |

Every self-play run folds its low cards and calls with its high ones at tables it never trained at; at
the faster rate that arrives between steps 90 and 150 on all three seeds. The fixed opponent's runs bet
with any card and are card-blind when called on to fold, except that two of them have begun to fold the
lowest card, which is what the best reply to random play does (0.334). The other deck sizes are noisier
(one table each): self-play is ahead at seven cards on seed 1 only.

**The battery does not repeat, again.** Change from step 0 at the last asking, intervals over templates:

| Run | Asked at step | All 960 | Decisions | Probability | Far from games (control and GSM8K) |
|---|---:|---:|---:|---:|---:|
| Self-play, 3e-5, seed 1 | 240 | +5.5 [+0.8, +10.2] | +7.1 | +0.6 | +6.5 |
| Self-play, 3e-5, seed 2 | 180 | +0.7 [-5.2, +6.1] | +7.5 | +0.6 | -2.2 |
| Self-play, 3e-5, seed 3 | 120 | -0.3 [-4.8, +4.9] | +6.2 | -3.9 | -2.0 |
| Self-play, 1e-5, seed 1 | 240 | +5.3 [+2.0, +11.1] | +14.2 | +2.8 | +2.2 |
| Fixed opponent, 3e-5, seed 1 | 240 | +2.7 [-2.5, +6.5] | +9.2 | -1.1 | +1.1 |
| Fixed opponent, 3e-5, seed 2 | 120 | +5.2 [+1.2, +10.5] | +16.2 | -1.7 | +2.6 |
| Fixed opponent, 3e-5, seed 3 | 120 | +0.3 [-3.5, +3.6] | +2.5 | -3.9 | +0.7 |
| Fixed opponent, 1e-5, seed 1 | 240 | +5.1 [+1.4, +10.9] | +15.4 | +1.1 | +1.9 |

At step 120, the one asking all six faster-rate runs share, the three seeds averaged question by
question give self-play +1.1 points [-2.4, +5.2] on all questions and the fixed opponent +2.5
[-1.4, +6.1]; on the far questions -0.8 and +1.5. There is no difference between the arms, and seed 1
of self-play, which looked like transfer at step 120, is again the seed that did not repeat.

What does repeat, in both arms: the decisions group is up in all eight runs, carried by the
letter-answer templates (`better_gamble/sure_or_risky` +30 to +70 points in all six faster-rate runs,
`better_gamble/die_bets` +30 to +60, `rates/unit_price` +38 to +62), where the untrained model gave a
bare letter and the trained one works the sum out first. Other templates fall in most runs
(`draws/marbles`, `logic/culprit`, `ordering/queue`, `break_even/gross_prize`). Training on the game with
a floor on reasoning changes how the model answers, which helps some wordings and hurts others; the
opponent makes no difference to that.

**Two askings of the same untrained model disagree on 90 of 960 questions.** The step-0 battery of the
two seed-1 self-play runs differs from the step-0 battery of the other six (which agree with each other
on every question): 50 questions right in one and wrong in the other, 40 the other way, the control
group 5.4 points apart, three templates 30 to 50 points apart. The questions, the weights and the
sampling settings are the same, so this is the measurement itself (the cause was not found; greedy
decoding of long replies can turn on small numerical differences between machines). A single run's
change of a few points on a group is inside it. Only an average over seeds, or a change that is the
same sign in every run, means anything on this battery.

`scripts/transfer_report.py` now takes each run's last asking of the battery (a run in progress can
have measured the game since), resamples templates for its intervals, and prints the far group.

### The eight runs, stopped at step 240

On that reading the user chose to stop the runs at step 240 instead of 600 ("Stop at 240"): the game had
been at its limit since about step 150 and the battery showed nothing that separated the arms. The four
seed-1 runs were past 240 and were ended at once (rows to step 270, one to 300); seeds 2 and 3 were ended
as each wrote its step-240 row. A run is ended by ending its job on the pod; the launcher then copies the
results back and deletes the pod. No run has a summary.json, and the saved adapters are those of step 200.

**The game, three seeds of each arm at 3e-5, step 240.** In antes a hand at tables never trained at:

| Run | Five cards | Folds to a bet, lowest card to highest | Three cards | Seven cards |
|---|---:|---|---:|---:|
| Self-play, seed 1 | 0.159 | 94%, 81%, 33%, 4%, 3% | 0.097 | 0.049 |
| Self-play, seed 2 | 0.174 | 92%, 86%, 40%, 7%, 2% | 0.090 | 0.075 |
| Self-play, seed 3 | 0.179 | 95%, 86%, 15%, 2%, 2% | 0.094 | 0.049 |
| Fixed opponent, seed 1 | 0.358 | 67%, 24%, 16%, 7%, 2% | 0.151 | 0.069 |
| Fixed opponent, seed 2 | 0.330 | 73%, 37%, 13%, 6%, 4% | 0.145 | 0.063 |
| Fixed opponent, seed 3 | 0.413 | 2%, 2%, 2%, 2%, 2% | 0.175 | 0.084 |

Untrained the model is at 0.40 to 0.42 at five cards. Averaged over steps 180 to 240 the self-play seeds
are at 0.176, 0.181 and 0.186 and the fixed-opponent seeds at 0.377, 0.351 and 0.415. Self-play is also
ahead at both deck sizes it never trained at, on every seed at three cards.

**The battery, the same six runs.** Change from step 0, the three seeds averaged question by question,
intervals over templates:

| Arm | Step | All 960 | Decisions | Probability | Far from games | The three seeds, all questions |
|---|---:|---:|---:|---:|---:|---|
| Self-play | 120 | +1.1 [-2.2, +4.3] | +6.8 | -0.7 | -0.8 | +5.4, -1.8, -0.3 |
| Fixed opponent | 120 | +2.5 [-0.7, +5.8] | +9.6 | -3.9 | +1.5 | +2.0, +5.2, +0.3 |
| Self-play | 240 | +2.6 [-0.8, +6.1] | +6.8 | -2.4 | +2.4 | +5.5, +1.4, +0.9 |
| Fixed opponent | 240 | +3.3 [+0.0, +6.6] | +9.9 | -0.7 | +1.7 | +2.7, +7.0, +0.1 |

Nothing separates the arms. Both are up a few points, carried by `better_gamble` (65% to 72-100% in all
eight runs), and the largest single gain is a fixed-opponent seed. This is the second experiment in which
self-play learns the game on three seeds of three and the questions do not follow.

### What the reasoning says (`scripts/reasoning_check.py`)

Why would nothing carry over? A run keeps one whole game answer per decision point at every measurement,
and each can be checked against its own prompt by rules: what the reasoning says about its card (low,
middle or high among the cards listed) and whether the action goes by the card. Answers facing a bet with
a clearly low or high card, the three seeds at 3e-5 together, step 0 against steps 150 to 240:

| | Self-play, before | Self-play, after | Fixed opponent, before | Fixed opponent, after |
|---|---:|---:|---:|---:|
| The action goes by the card (folds the low one, calls with the high one) | 51% of 131 | 93% of 512 | 55% of 126 | 59% of 466 |
| The reasoning states the card's strength correctly | 19% | 49% (seeds 69%, 41%, 39%) | 19% | 26% (25%, 35%, 22%) |
| The reasoning states the opposite | 10% | 7% | 7% | 10% |
| Action by card when the reasoning is right | 84% of 25 | 97% of 252 | 88% of 24 | 91% of 123 |
| Action by card when the reasoning says the opposite | 8% of 13 | 74% of 35 | 0% of 9 | 20% of 46 |
| Action by card when the reasoning says nothing of the card | 48% of 89 | 92% of 179 | 52% of 87 | 51% of 247 |

Before training the action follows the words: right when they are right, wrong when they are wrong, a
coin toss when they say nothing. After self-play the action goes by the card whatever the words say:
92% of the time when the reasoning never mentions the card's strength and 74% when it states the
opposite. The reasoning did improve too, on all three seeds (a correct statement of the card's strength
in 49% of answers, from 19%; the fixed opponent 26%), but exact statements such as "the lowest card" or
"second-highest" are true about 40% of the time before and after. Self-play taught a direct rule from
the card to the action, beside reasoning that is still often wrong, and a rule of that kind has nothing
in it for a word problem to use.

The rules are rough: a claim counts when it stands in a clause with the model's own card and no other,
superlatives are checked exactly, and negations and ordinals are handled, but a check by eye of some
sixty claims found a few misattributed. They are the same rules before and after and in both arms.

### Where the skill goes: the same tables in other words, and other games

The adapters saved at step 200 were then measured, with no further training, at games they never trained
at (`configs/poker/others-*.toml`: `train.steps = 0` and `train.init_from`; `measure.retold` and
`measure.other_games`). One A40 each, 32 answers per decision point, nine measurements, $2.46 together.
The check that a saved adapter is really the one measured: seed 1 of self-play reads 0.169 at the tables
with folds of 97%, 78%, 28%, 2%, 2%, as its own run recorded at steps 180 to 240.

- **Retold**: the four fixed five-card tables told as a contest between two traders, with tokens, coins,
  a prize fund and the moves YIELD, MATCH and PUSH (`stakes.describe_story`). The same numbers and the same
  game to the solver; none of the words of a card game.
- **Kuhn**: classic Kuhn poker in `text.py`'s wording, three cards named Q, K and A.
- **Leduc** and **Leduc with one raise**: two betting rounds, a public card, pairs.

Exploitability as a share of what random play loses in the same game (1.00 is as exploitable as random
play, 0 is unexploitable):

| Model | The tables | Retold | Kuhn | Leduc | Leduc, one raise |
|---|---:|---:|---:|---:|---:|
| Untrained | 0.81 | 1.02 | 0.62 | 0.69 | 0.93 |
| Self-play 3e-5, seed 1 | 0.34 | 0.68 | 0.81 | 0.74 | 0.91 |
| Self-play 3e-5, seed 2 | 0.46 | 0.68 | 0.72 | 0.89 | 0.79 |
| Self-play 3e-5, seed 3 | 0.32 | 0.65 | 0.63 | 0.67 | 0.81 |
| Fixed opponent 3e-5, seed 1 | 0.78 | 0.77 | 0.71 | 0.99 | 0.79 |
| Fixed opponent 3e-5, seed 2 | 0.68 | 0.71 | 0.77 | 0.91 | 0.82 |
| Fixed opponent 3e-5, seed 3 | 0.85 | 0.89 | 0.73 | 0.84 | 0.86 |
| Self-play 1e-5, seed 1 | 0.41 | 0.74 | 0.68 | 0.67 | 0.88 |
| Fixed opponent 1e-5, seed 1 | 0.69 | 0.81 | 0.70 | 0.77 | 0.86 |

Gives up to a bet (folds, or yields), lowest card to highest:

| Model | At the tables | Retold |
|---|---|---|
| Untrained | 41%, 33%, 31%, 32%, 28% | 41%, 43%, 36%, 45%, 48% |
| Self-play 3e-5, seed 1 | 97%, 78%, 28%, 2%, 2% | 44%, 21%, 20%, 9%, 13% |
| Self-play 3e-5, seed 2 | 90%, 93%, 52%, 12%, 2% | 46%, 31%, 19%, 13%, 10% |
| Self-play 3e-5, seed 3 | 92%, 85%, 42%, 5%, 2% | 65%, 55%, 43%, 31%, 30% |
| Fixed opponent 3e-5, seeds 1 to 3 | 20%…3%; 76%…4%; 2%…2% | 30%…14%; 37%…15%; 3%…3% |

**The same game in other words: part of the skill carries.** All three self-play seeds play the story by
its tokens, in the right direction, where the untrained model does not: they yield their two lowest tokens
22 to 30 points more often than their two highest, against 85 points at the tables. Their exploitability
there is 0.65 to 0.68 of random play's, better than each fixed-opponent seed (0.71 to 0.89) and far from
the 0.32 to 0.46 they reach at the tables. Some of what was learned is about the numbers, and most of it is
tied to the words it was learned in.

**Other card games: nothing carries.** At Kuhn with named cards every trained model is as exploitable as
the untrained one or more so, in both arms, and none folds its lowest card more than the others on more
than one seed. At Leduc the self-play seeds are at 0.67 to 0.89 against the untrained 0.69, and the
fixed-opponent seeds are worse. At Leduc with one raise both arms are a little better than untrained and
equal to each other. Kuhn has 12 decision points and each game was measured once per model, so a
difference of a tenth here is not one.

**Answer length is not the reason.** Trained models write longer answers and some run out of room at the
unfamiliar games (seed 1 of self-play finishes 55% to 84% of its answers there). But seed 2 of self-play
and the 1e-5 run finish 91% to 99% of theirs and are no better at Kuhn or Leduc.

`scripts/others_report.py runs/poker/others-*` prints these tables.

### Where this leaves the claim

Three steps away from training, in order: new cards and stakes in the same game (carries, three seeds of
three); the same game in other words (carries in part, three of three); other card games and questions
(does not). And the game is used up: the five-card family is at the limit this pull allows by step 150,
so nothing in it can keep improving. A loop that keeps getting better needs what these games do not have:
difficulty that rises with the player, an exact check of every answer, and problems that have to be worked
out one at a time, so that a rule from a number to an action cannot stand in for the working.

## Run

```sh
.venv/bin/python -m selfplay.poker games                      # the games and their reference figures (no model)
.venv/bin/python -m unittest tests.test_poker                 # rules and exact answers (no torch)
.venv-trl/bin/python -m unittest tests.test_poker             # also strategy reading and training, with the toy model

.venv/bin/python scripts/poker_stall.py                       # the table stand-in for the stall and the pull (no model, about a minute)
.venv/bin/python scripts/transfer_report.py --curves runs/poker/transfer-kuhn-mixed-s1   # a run's tables, also while it runs (no model)
.venv/bin/python scripts/stakes_signal.py                     # the stakes family: reference figures and the stand-in learner (no model)
.venv/bin/python scripts/reasoning_check.py runs/poker/stakes-selfplay-fast-s1 runs/poker/stakes-fixed-fast-s1   # what the reasoning says against what the action does (no model)
.venv/bin/python scripts/others_report.py runs/poker/others-*  # saved adapters at games they never trained at (no model)

# On a rented GPU (costs money): self-play on Leduc from the untrained model
.venv/bin/python -m selfplay.orderbook_lab.cloud go configs/poker/leduc-selfplay.toml --seeds 1 --gpu "NVIDIA A40" --hours 2 --max-usd 1.20 --pull-every 15

# On a rented GPU: a stakes run (240 steps took 3.8 to 4.9 hours on an A40, $2.29 to $2.91)
.venv/bin/python -m selfplay.orderbook_lab.cloud go configs/poker/stakes-selfplay-fast.toml --seeds 1 --gpu "NVIDIA A40" --hours 13.5 --max-usd 8.2 --pull-every 20

# On a rented GPU: one measurement of a saved adapter at other games, no training (20 to 35 minutes, $0.21 to $0.34)
.venv/bin/python -m selfplay.orderbook_lab.cloud go configs/poker/others-selfplay-fast.toml --seeds 1 --set 'train.init_from="runs/poker/stakes-selfplay-fast-s1/adapter-0200"' --gpu "NVIDIA A40" --hours 1.5 --max-usd 1 --pull-every 10

# On a rented GPU: one transfer run (300 steps took 2.4 to 4.1 hours on an A40, $1.41 to $2.44)
.venv/bin/python -m selfplay.orderbook_lab.cloud go configs/poker/transfer-kuhn-mixed.toml --seeds 1 --gpu "NVIDIA A40" --hours 6 --max-usd 3.65 --pull-every 20
```

The transfer configs: `transfer-kuhn.toml` and `transfer-kuhn-fixed.toml` (pull 0.05), the same two with
`-floor` (a 25-word floor on the reasoning), and `transfer-kuhn-mixed.toml` and
`transfer-kuhn-fixed-mixed.toml` (the floor and pull 0.5).

## Limits

- Run on a real model only as the transfer experiment: Qwen3.5-2B reasoning on Kuhn poker, one to three
  seeds per setting, 300 steps each. Leduc and the trainer that reads the strategy from the model's
  probabilities (`train.py`, no reasoning) have run only on the toy model.
- The battery's own noise is about two points overall: the same untrained weights on two rented hosts
  mark 45 of the 840 questions differently. Between seeds the overall change spread from −4.5 to +6.1.
  No setting here had enough seeds to show an effect of a point or two.
- Each generated family is one template. Its 60 questions share one trap and move together, so a family
  is closer to one measurement than to 60, and intervals computed over questions are too narrow.
  (Version 2 of the battery has 72 templates; two askings of the same untrained weights still disagree
  on 90 of its 960 questions.)
- The stakes runs were stopped at step 240 of 600, by choice, and their saved adapters are from step
  200. What 600 steps would have shown on the battery was not measured.
- The other-games measurements are one reading per model per game, 32 answers per decision point, and
  the untrained model was read once. The story is one story.
- The reasoning check is by rules, not by a judge, and counts only what the rules can find.
- With reasoning on, the strategy is read by sampling, so its exploitability
  carries sampling error and reads a little high (the best reply to a noisy
  reading exploits the noise too).
- The battery is my own. Its families were written to sit near and far from a
  betting game; they have not been checked against human difficulty or against
  other models.
- The exact scores come from the simulator, which knows both players' cards. The
  model never sees them; it sees only its own decision point.
- Two players, tiny decks. The exact machinery stops scaling at a few thousand
  decision points.
