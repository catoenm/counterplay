# The exchange game

A new order-book environment, built on 2026-11-22 to be much closer to a real
exchange than `orderbook_v3`: any order size, several orders and cancels per
turn, fees that reward resting orders, far more money per trader, and no draw
deciding who trades first. It lives in `selfplay/exchange/` and does not touch
`orderbook_v3` or the lab's results.

A language model plays it by writing orders as text ("A model in a seat" below).
One real model has been trained on it so far, by imitation of a scripted
strategy ("First result with a real model"). Everything in "Is it worth
playing?" was measured with scripted strategies.

- `selfplay/exchange/book.py`: the matching engine.
- `selfplay/exchange/market.py`: the game around it (value, signals, turns,
  scripted traders).
- `selfplay/exchange/traders.py`: scripted strategies that can sit in an agent's
  seat.
- `selfplay/exchange/text.py`: the prompt for a turn, and orders as text.
- `selfplay/exchange_lab/`: experiments with a model in a seat.
- `scripts/exchange_interest.py`: the measurements in "Is it worth playing?".

## Playing it

```python
from selfplay.exchange.market import Market

market = Market(seed=1)
while not market.done:
    agent = market.to_act()                    # whose turn it is
    seen = market.observation(agent)           # what that agent may know
    market.act(agent, choose(seen))            # a list of instructions, carried out at once and in order
dollars = market.metrics()["profit_dollars"]   # per agent
```

### Instructions

A turn is a list of up to 16 instructions. A refused instruction changes nothing
and does not stop the rest.

| Instruction | Form |
|---|---|
| Limit order | `{"type": "limit", "side": "buy" or "sell", "price": ticks, "quantity": shares, "tif": ...}` |
| Cancel one order | `{"type": "cancel", "id": order_id}` |
| Cancel everything | `{"type": "cancel_all"}` |

`tif` says what happens to the part of an order that cannot trade at once:

| `tif` | Behaviour |
|---|---|
| `gtc` (default) | It rests in the book until it trades or is cancelled. |
| `ioc` | It is dropped. The order never rests, so it cannot be left behind at a stale price. |
| `fok` | The order trades in full at once or not at all. |
| `post_only` | The order is refused if any of it would trade at once, so it always earns the rebate. |

Prices are whole ticks of $0.01 and quantities are whole shares, any amount from
1 up.

### What an agent sees

`observation(agent)` returns: the round and rounds left; its place in this
round's turn order; the fee, rebate and position limit; its private signal and
its last 8 signals; its cash, position, open-order totals, fees paid and rebates
earned; the book (8 price levels a side, with quantity and number of orders);
its own resting orders with the quantity ahead of each in the queue; fills of
its resting orders since its last turn; the result of each instruction it sent
last turn; the last 12 trades (anonymous); closing quotes and volume of the last
8 rounds. `snapshot()` returns everything, hidden state included, and is for
analysis only.

## Rules

**The exchange.** Continuous matching by price, then time. A trade happens at
the resting order's price. The trader whose order was resting is the maker and
the one whose order arrived is the taker. The taker pays $0.0030 a share and the
maker receives $0.0020 a share; the exchange keeps the difference. Those are the
classic US stock-exchange rates, and both are settings. An order never trades
with its owner's own resting order: the arriving order's unfilled part is
cancelled instead.

**The stock.** It starts near $25.00. Its value moves one tick in about half the
rounds and jumps 3 to 9 ticks on news in about 1 round in 25. Nobody sees the
value. A game is 64 rounds, and at the end every position is settled at the
final value.

**Agents.** Four seats. Each starts with $1,000,000 and no shares, may be long
or short up to 5,000 shares (open orders count toward the limit), and each round
gets a fresh private signal: the value plus or minus up to 3 ticks.

**Turns.** Agents act one at a time and each sees the book as the previous
traders left it, so an order never meets a market that moved after the agent
looked. The agent that goes first rotates by one seat every round, and each
agent is told its place. No draw decides anything between agents. Scripted
traders act in between at moments fixed by the game's seed.

**Scripted traders.**

| Trader | What it does | Why it is there |
|---|---|---|
| 3 market makers | Quote 3 ticks either side of their own estimate of the value, three levels of 200 shares. Their estimates trail the value by 1 to 3 rounds, and their quotes shift as they are traded against. | Baseline liquidity. Wide enough for an agent to quote inside; stale after news. |
| Noise traders | About 4 arrive per round, each buying or selling about 150 shares for reasons unrelated to value. | They pay the spread. This is what resting orders earn from. |
| 1 informed trader | Knows the value to within a tick and picks off orders mispriced by 2 ticks or more, 200 shares at a time. | Competition for stale orders, and a risk for anyone quoting carelessly. |
| An institution, in half the games | Works a buy or sell order of about 6,000 shares through part of the session. | Pushes the price away from the value for a while. |

Everything random is drawn up front from the seed and indexed by round and
trader. Replaying a game with one decision changed alters only what that
decision causes, and `Market.clone()` gives an independent copy for such
replays. One game takes under 10 ms on one core.

## Is it worth playing?

`scripts/exchange_interest.py`, 200 games per cell, the same game seeds in every
cell, seats rotated between games. Profit is in dollars per game for one seat.
The strategies are simple on purpose:

- **taker**: trades at once against any order priced a tick or more better than
  its estimate of the value.
- **sniper**: a taker that waits for 3 ticks.
- **maker**: keeps buy and sell orders resting 2 ticks either side of its
  estimate.
- **tight**: a maker at 1 tick.
- **both**: takes like the taker, then quotes like the maker.

**There is money to make, in more than one way.** One seat playing while the
other three do nothing (± is a 95% interval):

| Style | Profit | From resting orders | From taking | Fees and rebates | Shares traded |
|---|---|---|---|---|---|
| taker | $114 ± 36 | 0 | +$138 | −$22 | 7,400 |
| sniper | $140 ± 29 | 0 | +$148 | −$12 | 4,000 |
| maker | $201 ± 27 | +$191 | 0 | +$17 | 8,700 |
| tight | $186 ± 26 | +$166 | 0 | +$25 | 12,700 |
| both | $247 ± 33 | +$113 | +$139 | $0 | 18,100 |

**Profit shrinks when others chase the same thing.** Profit per seat as more
seats play the same style:

| Style | 1 seat | 2 seats | 3 seats | 4 seats |
|---|---|---|---|---|
| taker | $114 | $69 | $48 | $34 |
| maker | $201 | $131 | $94 | $73 |
| both | $247 | $171 | $124 | $92 |

**What pays depends on the other agents.** Profit of one seat (row) when the
other three all play the column style:

| | idle | taker | sniper | maker | tight | both |
|---|---|---|---|---|---|---|
| taker | 114 | 15 | 35 | 121 | 127 | 27 |
| sniper | 140 | 29 | 42 | 146 | 164 | 52 |
| maker | 201 | 212 | 176 | 65 | 40 | 65 |
| tight | 186 | 202 | 155 | 79 | 47 | 84 |
| both | 247 | 232 | 174 | 165 | 148 | 79 |

Among three takers, a maker earns $212 where a fourth taker earns $15. Among
three makers, a taker earns $121 where a fourth maker earns $65. No pure style
is best everywhere.

**Fees change the balance.** A taker, a maker, a sniper and one that does both,
in the same games:

| Taker pays, maker receives (per share) | taker | maker | both | sniper |
|---|---|---|---|---|
| nothing | $52 | $120 | $166 | $61 |
| $0.0030, nothing | $31 | $120 | $147 | $56 |
| $0.0030, $0.0020 (default) | $31 | $141 | $168 | $56 |
| $0.0100, $0.0060 | −$19 | $183 | $165 | $44 |
| $0.0300, $0.0200 | −$161 | $329 | $185 | $10 |

At the default rates the rebate is about 15% of a maker's profit and the fee
takes about 40% of a taker's.

**Skill shows through the luck.** In a mixed field, a maker's profit can be told
from doing nothing in about 6 games, a sniper's in about 23 and one that does
both in about 12. Most of the game-to-game spread is what the value did to
shares held after the trade, which is luck. `Market.breakdown()` separates that
from the price advantage captured when trading, and the trading part has a
spread two to three times smaller (for "both": $84 against $170).

**Choices inside a style matter.** Over 300 games, the "both" strategy against
three default copies of itself earns $81. Changing one of its settings moves that from $34
(taking at half a tick) to $112 (waiting for 2 ticks). A slower inventory lean
is worth +$22 ± 11, four quote levels +$13 ± 8, and quoting 1,200 shares instead
of 300 costs $28 ± 18. So a learner has real choices to get right, with best
values in the middle of the range, not at an end.

### How the settings were chosen

The first version used tighter and slower scripted market makers and larger
news. Picking off their stale quotes then paid about seven times what resting
orders did (taker $585, maker $86 alone), and taking was the best reply to
every field. The defaults above widen the makers to 3 ticks, make their quotes
respond to being traded against, shorten their lag, add noise traders and make
news smaller and rarer.

## A model in a seat

The model reads a prompt for its turn (`text.render`) and writes its orders, one
per line, ending its turn when it stops:

```
CANCEL ALL
BUY 300 @ 2497 IOC
SELL 150 @ 2503 POST
BUY 200 @ 2495
```

`BUY` or `SELL`, shares, `@`, the price in cents, then nothing (the order
rests), `IOC` (trade at once, drop the rest), `FOK` (all at once or nothing) or
`POST` (rest only). `CANCEL <id>` and `CANCEL ALL` remove resting orders and
`HOLD` does nothing. A line that is not one of these is refused by the game like
any other bad order, so a malformed answer never stops a game. With the Qwen
tokenizer a prompt is about 920 tokens and a typical five-line answer about 60.

The prompt shows what `observation` returns, plus what the agent wrote last turn
next to what the exchange did with each line. Example lines:

```
Round 21 of 64. You act 1st of 4 this round, and you see the book as it is now.
Your signals, oldest first: 2492 2491 2494 2490 2485 2488 2484 2482
Position: -1012 shares. Open buy orders: 300 shares. Open sell orders: 600 shares. ...
Asks (price x shares, best first): 2485 x 391, 2486 x 200, 2487 x 200, ...
Your resting orders: id 522 sell 300 @ 2489 (0 ahead); id 523 buy 300 @ 2483 (0 ahead); ...
Your last turn: CANCEL ALL -> cancelled 600; BUY 300 @ 2484 POST -> 300 resting as order 521; ...
```

`selfplay/exchange_lab/` runs experiments in the same shape as the order-book
lab: one config, one seed, one output folder under `runs/exchange/`.

```sh
# How the scripted strategies score on the evaluation panels (no model, CPU only)
.venv/bin/python -m selfplay.exchange_lab strategies configs/exchange/sft-both.toml

# Train and evaluate (a real model belongs on a GPU; smoke-toy.toml runs anywhere)
.venv-lab/bin/python -m selfplay.exchange_lab run configs/exchange/smoke-toy.toml --seed 1

# On a rented GPU: the order-book lab's launcher runs configs under configs/exchange/ in this lab
.venv/bin/python -m selfplay.orderbook_lab.cloud go configs/exchange/sft-both.toml --seeds 1 --hours 1.6 --max-usd 1.45
```

- **Playing.** Model turns that are due at the same moment in different games
  are written in one batch. Sampling draws from each seat's own random stream,
  so an answer does not depend on what else is in the batch.
- **Learning.** The model is trained on the likelihood of an answer given the
  prompt. The only mode built so far is supervised: the turns come from games
  between scripted strategies (`train.lineup`) and the target at each turn is
  what the teacher strategy (`train.teacher`) would write there.
- **Scoring.** On fixed panels of games, the candidate sits in one seat against
  three copies of each opponent in `eval.opponents`. Reported: profit, profit
  from trading (profit without the luck of later value moves, which is far less
  noisy), how often the answer equals the teacher's, lines written per turn, and
  the share of lines refused or unreadable. Games are 32 rounds in the lab.
- **`sft-both.toml`** is the supervised control: can the model learn to write
  the "both" strategy's orders and earn what it earns? On its final panel (96
  games) the scripted strategies earn: idle $0, taker $76, maker $93, both $145
  ($107 from trading).

## First result with a real model

**`sft-both`, seed 1, Qwen3-1.7B, one RTX 4090, 2026-11-22** (`runs/exchange/sft-both-s1/`,
final score in `runs/exchange/score-sft-both-s1/`). The supervised control: 128
updates of 256 turns from scripted games, each labelled with what the "both"
strategy would write, 16 optimizer steps per update. Final panel, 96 games:

| | Profit per game | From trading | From resting orders | From taking | Same answer as the teacher | Lines refused |
|---|---|---|---|---|---|---|
| Untrained model | −$153.20 | −$132.33 | −$20.44 | −$102.44 | 0% | 23% |
| After training | **+$108.79** | **+$79.89** | +$50.56 | +$26.35 | 61% | 2% |
| The teacher ("both") | +$145.48 | +$106.96 | +$47.57 | +$59.92 | | 3% |
| Scripted taker | +$75.84 | +$49.56 | 0 | +$61.28 | | |
| Scripted maker | +$93.10 | +$72.73 | +$63.48 | 0 | | |

- Training turned a model that lost money in 71% of games into one that makes
  money in 81% of them: +$262 per game (95% interval 143 to 403).
- It is still behind its teacher: −$36.69 per game (−60.07 to −13.44), and
  −$27.07 on trading profit (−45.01 to −10.41).
- The shortfall is in taking. The model earns as much from resting orders as the
  teacher, but under half of what the teacher earns from taking mispriced
  orders. Taking depends on comparing a price with an estimate worked out from
  the last eight signals, which this model has to do in one pass without
  writing anything down.
- On trading profit it is ahead of the scripted taker (+$30.33, 7.00 to 53.55)
  and level with the scripted maker (+$7.17, −7.89 to 22.29).
- The untrained model already wrote orders in the right form (1% of lines
  unreadable). What it lacked was judgment: it lost $102 a game on takes.

On the 24-game development panel, trading profit went −$114, +$75, +$77, +$82,
+$82 at updates 0, 32, 64, 96 and 128, against +$96 for the teacher: most of the
learning happened in the first quarter of the run.

One seed. The run reached its 1.6-hour deadline during its last evaluation
(training took 25 seconds an update and the first evaluation 17 minutes, both
slower than I had estimated), so the final score came from a second, 14-minute
rental that loaded the saved model. Cost: about $1.38 and $0.20. Generation
through this trainer's own loop managed about 5 decisions a second, which is one
reason the next section moves to a proper inference engine.

## Learning one decision at a time

`selfplay/exchange_grpo/` is the route to learning from profit on this game. It
replaces the hand-rolled update and text generation of the order-book lab with
established pieces: Hugging Face TRL's GRPO trainer and the vLLM inference
engine. The game, the prompt, the order format, the panels and the scripted
strategies are unchanged.

The unit of learning is a single decision (`selfplay/exchange_lab/decisions.py`):

1. A **situation** is the exact point of a game where one seat is about to act,
   stored as the game's seed, settings and every instruction sent so far.
2. The model writes several answers to it, reasoning first if thinking is on.
3. Each answer is **scored by replay**: the game is rebuilt at that point, the
   seat sends the answer, and scripted strategies play every seat for a few
   more rounds, over a handful of alternative futures. The score is what the
   seat gained by trading in that stretch.
4. The trainer pushes the model toward the answers that scored above the others
   for the same situation, with a cap on how far one step may move it.

Every answer to a situation faces the same book, the same news and the same
other traders, so the scenario's luck cancels. `scripts/exchange_signal.py`
checks the signal with answers of known quality: over 800 situations an order
that overpays by five ticks scores $8.70 below doing nothing (± $0.70), the
scripted teacher's answer $1.77 above it (± $0.98), and a one-tick worse version
of the teacher's answer is not yet told from the original (+$0.28 ± $0.31). So
the signal separates bad from sensible clearly and fine distinctions slowly.

```sh
# A situation's prompt and how sample answers score (no model)
.venv/bin/python -m selfplay.exchange_grpo situations configs/grpo/smoke-qwen35-2b.toml

# The whole run, on a rented GPU: score the starting model, train, score the trained one
.venv/bin/python -m selfplay.orderbook_lab.cloud go configs/grpo/smoke-qwen35-2b.toml --seeds 1 --gpu "NVIDIA A40" --hours 1 --max-usd 0.60
```

A run has three stages, each with the GPU to itself: the starting model is
scored on the development panel through a vLLM server (with and without
reasoning), the trainer runs in its own process, and the trained model is served
and scored the same way. Results go to `runs/grpo/<config>-s<seed>/`.

What this is not yet: the situations come from games between scripted
strategies and the replays continue every seat with a scripted strategy, so it
is learning against scripted traders, one step ahead of a scripted continuation.
Self-play enters when the situations come from the model's own games.

Software: the trainer needs `trl[vllm]` 1.18, which brings a PyTorch built for
CUDA 13, so the launcher asks for a host with a recent enough driver and builds
a separate environment on the pod. Locally, `.venv-trl` holds the trainer
library for CPU tests with the toy model.

**Status, 2026-11-23: the stack runs end to end on a GPU. From the untrained model, learning from profit taught it only to stop trading; from an imitation start, three generations of self-play raised its profit, not yet conclusively ("Self-play" below).**
The smoke test (`configs/grpo/smoke-qwen35-2b.toml`, one 48 GB A40) passed on its
third attempt in 29 minutes for about $0.29. Every stage ran: both scorings of
the untrained model, six training steps, the export of the trained model, and
serving and scoring it.

What it measured on the development panel (2 game seeds, 384 turns):

| Untrained Qwen3.5-2B | Profit a game | What it wrote |
|---|---:|---|
| Reasoning off, 192 tokens | −$51.39 (trading −$41.43) | 16.7 lines a turn, filling all its room; 66% refused |
| Reasoning on, 768 tokens | $0.00 | no orders: 384 of 384 answers were still reasoning when the room ran out |
| Scripted "both" strategy | +$52.83 (trading +$111.36) | |

**Reasoning on does not work at this size of answer.** All 192 answers sampled in
training ran out of room too. They open with "Thinking Process:" and restate the
prompt; only 7 of the 192 had reached a heading about strategy, and none had
written an order. An answer cut off while reasoning is left out of training, so
the six steps had nothing to learn from (every gradient was zero) and the trained
model scored exactly like the untrained one. The reasoning would need several
times more room, which multiplies the cost of every training step and every
evaluation; how much room is not measured. The first learning run (below)
therefore has reasoning off.

Speeds seen on the A40: the server wrote about 1,180 tokens a second across 64
simultaneous requests with reasoning on and 920 without; the adapters cover 186
linear layers (16.8 million trainable weights).

Two earlier attempts (about $0.08 and $0.09) each stopped on a setup problem:

1. The inference server stopped while starting: vLLM's default sampler builds a
   component with a build tool the pod does not have. `VLLM_USE_FLASHINFER_SAMPLER=0`
   selects its built-in sampler instead; the run sets it.
2. The server then started and answered 108 requests, and refused the 109th with
   "400 Bad Request", which my code treated as fatal. The likely reason is a
   prompt past the server's size limit: the untrained model had piled up resting
   orders and every one was listed. A prompt is now bounded (at most 12 resting
   orders, 8 fills and 16 lines of the last turn are listed, with a count of the
   rest; about 1,480 tokens at worst against 930 normally), and a request the
   server refuses plays as a hold and is counted, without ending the evaluation.
   The third attempt had no refused request.

Also found while checking the model's files: Qwen3.5 mixes ordinary attention
(6 of its 24 blocks) with linear attention, so adapters are put on every linear
layer of the language model instead of on the usual attention names, which would
have covered a quarter of it.

### First learning run: reasoning off, from the untrained model

`configs/grpo/grpo-qwen35-2b-plain.toml`, seed 1, one A40, 88 minutes, about
$0.87. Training ran 178 steps of 4 situations × 8 answers at 24 seconds a step
and stopped itself on its 70-minute limit. Development panel, 8 game seeds,
1,536 turns:

| Qwen3.5-2B, reasoning off | Profit a game | From trading | What it wrote |
|---|---:|---:|---|
| Before training | −$28.73 | −$26.70 | 14.7 lines a turn, 60% refused |
| After training | $0.00 | $0.00 | one fragment a turn ("2", "SELL", "POST"), none of it an order |
| Scripted "both" strategy | +$69.33 | +$101.81 | |

Trading profit rose by $26.70 a game (95% interval $17.70 to $35.46 over the 8
seeds; one training run). **The whole gain is the model learning to stop
trading.** It is not trading skill: the trained model never places an order.

What happened, step by step (`runs/grpo/grpo-qwen35-2b-plain-s1/trainer/completions/`):

| Steps | Answers with an order the exchange accepted | Better / same / worse than doing nothing | Average against doing nothing | The teacher's answer, same situations |
|---|---:|---:|---:|---:|
| 1–5 | 81% | 13% / 43% / 44% | −$4.96 | +$2.00 |
| 6–15 | 55% | 11% / 74% / 15% | −$0.51 | +$0.69 |
| 16–30 | 51% | 10% / 78% / 12% | −$0.15 | +$1.93 |
| 31–60 | 52% | 8% / 86% / 6% | −$0.24 | +$1.82 |
| 61–100 | 17% | 2% / 97% / 1% | −$0.02 | +$2.55 |
| 101–178 | 2% | 1% / 98% / 0% | $0.00 | +$1.30 |

1. The untrained model's orders lose money: at the start an answer scored $4.96
   below doing nothing on average, and three times as many answers were worse
   than doing nothing as were better.
2. Training did what the scores said. Within 20 steps answers shrank from 8
   lines to 1, and for a while about half were a single sell order.
3. Those single orders were still slightly worse than doing nothing on average,
   so they went too. A fragment the exchange cannot read costs nothing, and
   from step 80 on more than nine answers in ten were one. Every answer to a
   situation then scored the same: the gradient was above 0.001 in only 5 of
   the last 78 steps.

So the method works as an optimizer and the software works on a GPU: scores
moved the model within a few steps, and the answers the engine sampled followed
the trainer's weights. What it could not do is find profitable orders starting
from a model whose orders lose on average. Good orders existed (the teacher's
answer beat doing nothing by $0.69 to $2.55 in the same situations) but the
model never sampled its way to them.

Two things made doing nothing the easy answer, both checked on the CPU
(`scripts/exchange_signal.py`, 800 situations):

- **Under this reward a good answer barely beats doing nothing.** After the
  model's answer the seat is played by the scripted "both" strategy, which
  starts every turn by cancelling the seat's orders. A resting order therefore
  lives one round. The teacher's answer beats doing nothing by $1.80 (± $0.93)
  while a reckless order loses $8.71. Leaving the seat alone for six rounds
  after the answer (`--continuation idle --horizon 6`) raises the teacher's
  edge to $4.37 (± $1.07) with the reckless order unchanged at −$8.68.
- **A malformed answer is free.** It scores exactly like doing nothing, so
  nothing holds the model to the order format once it stops trading.

### Next: learning from profit with an imitation start (stage one run, stage two not run)

The plan that follows from that run has two stages, each its own launch:

1. **Imitation** (`configs/grpo/imitate-qwen35-2b.toml`): plain supervised
   training of the same adapters on 8,000 turns from scripted games, each paired
   with what the "both" strategy writes there (`selfplay/exchange_grpo/imitation.py`).
   An example is tokenized exactly as the model meets it in play. The run ends
   with the imitation model scored on both panels and its adapter saved.
2. **Profit** (`configs/grpo/grpo-from-imitation.toml`): the same GRPO training
   as before, starting from that adapter (`train.init_from`; the launcher sends
   it up). The start is scored on the same panels as the end, so the change is
   paired game by game, and both are set against the teacher.

Three things differ from the first profit run: the start already trades, so
answers to a situation are variations of sensible orders; a line that is not an
order costs a dollar (`reward.unreadable_cost`); and the steps are four times
smaller (5e-6). The replays still continue with the teacher. That scores an
answer as one step away from the teacher's play, which is the right question
once the model plays like the teacher; leaving the seat idle instead raises the
gap between a good answer and doing nothing but did not sharpen the difference
between a good answer and a slightly worse one (+$0.39 ± 0.23 against
+$0.31 ± 0.32 over 800 situations).

**Is there anything to gain above the teacher?** `scripts/exchange_ceiling.py`,
final panel, 96 games, profit from trading in dollars a game:

| Candidate | From trading | Above the teacher |
|---|---:|---:|
| Teacher ("both") | 106.96 | |
| Best retuned teacher (takes only at 2 ticks of edge) | 120.20 | +13.23 ± 5.81 |
| Retuned teacher (leans half as hard against its position) | 120.09 | +13.12 ± 3.82 |
| Planner: each turn, the best of 16 candidate answers by replay score | 189.05 | +82.09 ± 12.76 |
| The same planner, also seeing how the round will go | 241.87 | +134.91 ± 12.39 |

So there is room. The retuned strategies are a floor: at least $13 a game is
there for a trader with no more information than the teacher has. The planner is
a ceiling and not a target: its replay score uses the stock's hidden value,
which no trader in the game sees. What a model can reach lies between.

What to expect, honestly. The earlier imitation run left Qwen3-1.7B at three
quarters of its teacher, so the first thing profit training can do is close that
gap. The score for one decision is noisy for a reason more replays do not fix:
whether an order was good depends mostly on where the hidden value really was,
and averaging over 48 redrawn futures instead of 4 narrowed the spread of
"teacher's answer against doing nothing" only from $13.4 to $12.6. A two-hour
run sees about a thousand situations, enough to learn consistent mistakes (the
first run unlearned its bad orders in 20 steps) and probably not enough to find
fine improvements on the teacher. Going beyond the teacher is a question for
longer runs, after this one shows whether the start holds and improves at all.

**Stage one, run 2026-11-23** (`runs/grpo/imitate-qwen35-2b-s1`, seed 1, one A40, 42
minutes, about $0.42, after a first attempt that ran out of memory and cost
$0.08). The stage reached 168 of its 500 steps (2,688 examples, 10 seconds a
step) before its 28-minute limit; the loss had levelled off near 0.06 per answer
token by step 120. Profit in dollars a game, reasoning off:

| | Development panel (48 games) | Final panel (96 games) |
|---|---:|---:|
| Imitation model, from trading | +61.46 | +55.45 |
| Teacher, from trading | +101.81 | +106.96 |
| Imitation minus teacher (95% interval) | −40.36 (−81.25 to −5.03) | −51.51 (−84.76 to −20.76) |
| Imitation model, profit | +23.69 | +79.30 |
| Untrained model, profit | −28.73 | not scored |

The model now trades: 5.0 lines a turn (the teacher writes 5.1), 2% to 3%
refused, none unreadable. It writes exactly the teacher's answer on only 11% of
turns, and the split of its profit shows what it copied and what it did not:

| Final panel, dollars a game | From resting orders | From taking | Fees and rebates |
|---|---:|---:|---:|
| Teacher | +47.57 | +59.92 | −0.53 |
| Imitation model | +44.87 | +0.69 | +9.89 |

It quotes like the teacher and takes almost nothing. The teacher's takes need a
value estimate compared with every price in the book; 2,688 examples taught the
quoting pattern and not that arithmetic. So the gap to the teacher is one
specific skill, which is the kind of consistent mistake profit training should
be able to see: a take at a price better than the value pays at once, whatever
happens later.

The memory failure: the first attempt put 16 examples of about 1,200 tokens
through the model at once with every activation kept, which did not fit in 44
GB. The profit stage's trainer recomputes activations on the way back by
default; the imitation stage now does too (`imitation.checkpointing`), and takes
8 examples at a time.

Stage two has not been run. It would be learning from profit against scripted
traders, which is not self-play.

### Self-play

> **Correction, 2026-11-24.** Every number below described as one seat of a generation "among three of the
> generation before" is wrong as described. On the rented pods port 8001 is a proxy to port 8000. The
> server for the older generation was told to listen on 8001, could not, and stopped, while requests sent
> to 8001 were answered by the newer generation's server. So those games were the newer generation against
> three copies of itself, and the reported difference is how much more a seat earned among copies of the
> new model than among copies of the old one. The promotion rule (`selfplay.promote`) promoted on that
> quantity, and the "nothing changed" check and the fresh-games check were comparing a model with itself.
> The columns that use one model are unaffected: against scripted traders, on the changed market, and four
> copies of itself. Found when a fresh-games check came back at +$0.05 with an interval of 50 cents.
> Fixed in `selfplay/exchange_grpo/server.py`: a server will not start on a port that already answers,
> must say it loaded the expected model, and the default ports are 18000 to 18002. **No true
> generation-against-generation result exists yet for this game.**


The claim this project is after is continual improvement and generalization
from self-play alone. Every run above learns from or against scripted traders,
so none of them tests it. `selfplay/exchange_grpo/selfplay.py` does, in
generations (`configs/grpo/selfplay-qwen35-2b.toml`):

1. **Play.** The current model plays all four seats of 20 new games, sampling
   as it does in training. Turns from those games are the situations to train
   on (`decisions.collect_selfplay`). A situation stores what the model sent,
   so it rebuilds without the model.
2. **Train.** GRPO from the current model on those situations. An answer is
   scored by replaying the game with the frozen current model writing every
   seat's later turns, its single best answer each time
   (`decisions.score_with_players`): the rest of the round and one round more.
   The result is the next generation.
3. **Measure**, the same way every generation:
   - one seat of the new generation among three seats of the one before, on the
     games in which the one before played all four seats. The difference, game
     by game, is what the new model gains by taking the old one's place: this
     is the "does each generation beat the last" number;
   - against scripted strategies, on the development panel;
   - on a market with changed settings (news twice as often, half as much again
     of the uninformed trading);
   - four copies of itself, for what they earn together.

No scripted strategy takes part in playing or training, so the scripted panel
and the changed market are both things the model never trained on. They are the
generalization measures. The scripted background traders (market makers, noise
traders, the informed trader) are the game itself and stay.

**It is not self-play from nothing.** Generation 0 is the imitation model, whose
skill came from a scripted teacher. From the untrained model, profit training
retreated to doing nothing; a model that trades sensibly untrained (a larger
one, most likely) would be needed to drop the imitation start.

**Does the self-play score point anywhere?** A check on the CPU, with the
scripted quote-only strategy standing in for generation 0 in every seat and in
the replays (400 situations from its own games, one round ahead):

| Answer | Against what it does now (± 95%) |
|---|---:|
| Adds the teacher's takes | +$2.34 ± 1.66 |
| Takes only | +$1.02 ± 1.13 |
| Quotes one tick tighter | +$0.43 ± 0.26 |
| Quotes twice the size | +$0.43 ± 0.19 |
| Does nothing | −$0.45 ± 0.41 |
| Quotes one tick wider | −$0.66 ± 0.26 |
| Reckless order | −$7.39 ± 1.16 |

Better trading scores higher and doing nothing scores lower than the start, so
there is no pull toward silence this time. The effects are a dollar or two a
decision against a spread of about $17, and a generation trains on 120
situations, so one generation's gain may be inside the noise of its
measurement. Three generations are a first look at the direction, not a proof.

**First run: three generations, one seed** (`runs/grpo/selfplay-qwen35-2b-s1`,
2026-11-23, one A40, 2.4 hours, about $1.44, after a 26-minute trial of the
moving parts for $0.26). Each generation trained 30 steps on 120 turns from 20
games of the model against itself. Profit from trading in dollars a game;
`scripts/selfplay_report.py` prints this table from a run's folder:

| Generation | Against scripted traders | of which resting orders | of which takes | On the changed market | Four copies, a seat | In one seat among three of the generation before (95% interval) |
|---:|---:|---:|---:|---:|---:|---|
| 0 (imitation) | 64.07 | 53.16 | 1.41 | 81.31 | 42.13 | |
| 1 | 71.66 | 61.31 | 0.96 | 89.18 | 45.15 | +5.48 (−3.49 to +17.43) |
| 2 | 78.02 | 66.52 | 2.15 | 94.70 | 48.92 | +2.62 (−4.37 to +9.26) |
| 3 | 76.98 | 67.26 | 0.29 | 100.47 | 46.60 | −4.78 (−11.07 to +1.13) |
| Scripted teacher | 101.81 | 50.83 | 52.48 | 128.56 | | |

Generation 3 against generation 0 directly: +5.08 (−5.10 to +17.80). First to
last generation: +12.91 against scripted traders (−4.98 to +32.64) and +19.17
on the changed market (−0.35 to +39.90).

What this shows and what it does not:

- **The direction is right for two generations, on every measure.** Generations
  1 and 2 each earned more than the one before in its own seat, more against
  scripted traders they never trained against, and more on a market they never
  trained on.
- **Generation 3 did not continue it.** It lost to generation 2 in its own
  games, was level against scripted traders, and gained on the changed market.
- **Nothing here is settled statistically.** Every interval includes zero or
  nearly does, there is one seed, and the same weights scored $61.46 and $64.07
  against scripted traders in two different runs, so a few dollars is noise.
  The case is the agreement between measures over two generations, which is a
  reason to run it longer and more than once, not a result.
- **What it learned is quoting, not taking.** Profit from resting orders rose
  from $53 to $67 a game, above the teacher's own $51. Profit from takes stayed
  near zero. So self-play improved the half of the game the imitation model
  already played, beyond its teacher, and has not found the half it never
  learned. The check above said takes were worth more than tighter quotes, but
  an answer has to contain a sensible take before training can prefer it, and
  the imitation model almost never writes one.
- **The form of the answers held:** 5.0 lines a turn and 3% to 4% refused in
  every generation, none unreadable. Nothing like the slide to silence of the
  first profit run.

A generation took 41 minutes on the A40, 21 of them training. The trial run
first confirmed the parts that were new on a GPU: two models served at once, a
served model sharing the card with the trainer and its own engine, games in
which the model plays every seat, and replays written by a served model.

**Eight seeds, up to ten generations** (2026-11-23/24; seeds 2 to 8 cost about
$53 together). Profit from trading against scripted traders, which no line
trained against, by generation; the scripted teacher earns 101.81:

| Line | By generation | Start to last, or to best where a best model was kept (95% interval) |
|---|---|---|
| Seed 1 (first run above) | 64, 72, 78, 77 | +12.9 (−5.0 to +32.6) |
| Seed 2 | 63, 84, 74, 86, 84, 88, 81, 86, 76, 82, 83 | +20.1 (−1.2 to +41.4) |
| Seed 3 | 62, 77, 75, 65, 91, 76, 90, 86, 88, 61 | −0.9 (−11.9 to +13.5) |
| Seed 4 | 63, 79, 78, 87, 87, 79, 86, 76, 83, 90 | +26.5 (+3.2 to +50.8) |
| Seed 5, a best model kept | 61, 81, 78, 81, 89, 75, 81, 69, 79 | +20.0 (+4.3 to +36.2) |
| Seed 6, a best model kept | 63, 77, 81, 77, 25, 82, 60, 73, 70 | +14.1 (−10.0 to +39.0) |
| Seed 7, a best model kept, four times the situations a step | 62, 87, 87, 82, 70, 83, 90 | +21.3 (+2.9 to +41.9) |
| Seed 8, the same with full-distribution sampling | 62, 82, 70, 70, 77, 77, 80 | +20.2 (−0.6 to +42.5) |

- **One generation of self-play improves the model, every time.** The gain from
  generation 0 to generation 1 was positive on all eight seeds: +7.6, +21.8,
  +15.3, +15.4, +20.0, +14.3, +25.1, +20.2, a mean of +$17.5 a game (standard
  deviation 5.4 across seeds), against opponents it never trained on. The score
  on the changed market rose on all eight as well, by $8 to $30.
- **Nothing more arrives after that.** Over the 51 later generations, the score
  relative to generation 1 averages −$2.0 with a spread of $10.4: level, with
  swings. Seed 3 ended where it began; one generation of seed 6 fell to $25.
- **More data per step did not change it** (seeds 7 and 8), and neither did
  fuller sampling.
- **Why it stalls** (from seed 2's training samples): the model tries only 3 to
  4 distinct answers of the 8 sampled per situation, falling to under 3; and
  within a situation its own takes score no better than not taking, so the
  share of answers with a take drifts at random between 4% and 77% from one
  generation to the next. The first generation fixes what the imitation model
  did sloppily (profit from resting orders rises above the teacher's); the
  skill it lacks, taking, is one its own attempts are too crude to learn from.
- **A best model was not really kept by a contest between generations** (the
  correction above): seeds 5 to 8 kept the generation whose seat earned most
  among copies of itself. The start-to-best figures are still sound, because
  they are scored against scripted traders, which had no part in the choice.

The verdict for this game: self-play gives one repeatable step that carries
over to opponents and a market it never saw, and then stops. The other seats
matter too little and the score is too noisy for the lessons to keep changing.
The project moved to a game where they do (`docs/poker.md`).

Also added along the way: alternative futures can redraw the scripted traders'
turns left in the current round (`Market.resample_future(salt, rest_of_round=True)`,
`reward.redraw_round`); a training stage can carry a time limit; and the run
summary reports each stage's change and its distance from the teacher.

## Limits

- **Self-play gives one step here, not a climb.** Eight seeds gain about $17 a
  game in their first generation and none keeps improving. No true contest
  between generations has been measured (see the correction under
  "Self-play"). Imitation is one model and one seed. Learning from profit from
  the untrained model taught it only to stop trading.
- **Measured with my own scripted strategies.** They show the game is not
  one-sided between these styles. A learner may still find a way to milk the
  scripted traders that none of them tries. The ceiling measured above is for
  one family of candidate answers and a planner that knows the hidden value; no
  ceiling has been measured for a trader with only the game's own information.
- **Realism left out:** fees as a percentage of the trade (crypto venues) and
  volume tiers; opening and closing auctions; hidden and pegged orders; delay
  between seeing and acting; borrowing costs for short positions; a cost for
  closing a position at the end.
- **One stock, one session length, one set of background traders.** Nothing has
  been varied to test whether a strategy that works here works elsewhere.

## Rerun

```sh
.venv/bin/python scripts/exchange_interest.py                 # every table, about 3 minutes
.venv/bin/python scripts/exchange_interest.py alone fees      # chosen tables
.venv/bin/python scripts/exchange_interest.py tuning --games 300
.venv/bin/python scripts/exchange_interest.py --set taker_fee=100 --set maker_rebate=60
.venv/bin/python scripts/exchange_signal.py --situations 800 --horizon 2 --futures 4   # does the replay score tell answers apart
.venv/bin/python scripts/exchange_ceiling.py                  # what is above the teacher, about 2 minutes
.venv/bin/python -m unittest discover -s tests -p "test_exchange*.py"       # the model tests are skipped without torch
.venv-lab/bin/python -m unittest discover -s tests -p "test_exchange*.py"
.venv-trl/bin/python -m unittest tests.test_exchange_grpo                   # the trainers, with the toy model

# The two-stage run on a rented GPU (each costs money; the second needs the first one's adapter here)
.venv/bin/python -m selfplay.orderbook_lab.cloud go configs/grpo/imitate-qwen35-2b.toml --seeds 1 --gpu "NVIDIA A40" --hours 1.25 --max-usd 0.75
.venv/bin/python -m selfplay.orderbook_lab.cloud go configs/grpo/grpo-from-imitation.toml --seeds 1 --gpu "NVIDIA A40" --hours 2 --max-usd 1.20

# Self-play in generations from the imitation adapter: a short trial of the moving parts, then the run
.venv/bin/python -m selfplay.orderbook_lab.cloud go configs/grpo/selfplay-smoke.toml --seeds 1 --gpu "NVIDIA A40" --hours 1 --max-usd 0.61 --disk-gb 60
.venv/bin/python -m selfplay.orderbook_lab.cloud go configs/grpo/selfplay-qwen35-2b.toml --seeds 1 --gpu "NVIDIA A40" --hours 3 --max-usd 1.81 --disk-gb 60
```
