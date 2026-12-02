# The duel: a challenger and a solver, one model, on tiny programs

`selfplay/duel` is the third self-play environment in this repository, built on 2026-11-24 after two
experiments on betting games (`docs/poker.md`) said the same thing: self-play taught the game, the skill
stayed in the game, and the game was used up in about 150 steps. The user's goal, in their words: "I want
to find something where I can run some kind of self-play forever and it just keeps getting better on
certain tasks."

What the betting games lacked, and this is built to have:

- **Difficulty that rises with the player.** The problems are written by the model itself, and it is paid
  for problems at the edge of what it can solve.
- **An exact check of every answer.** A problem is a program; an interpreter knows what it prints.
- **Problems that have to be worked out one at a time.** A new program has a new answer. There is no rule
  from a surface feature to the answer, which is what the model learned at the poker tables.

The idea is not new. Asymmetric self-play goes back to 2017, and "Absolute Zero" (2025) trained a model on
programming tasks it proposed to itself, checked by running them. What this adds is small and specific: a
control that takes the self-play away and keeps the practice, an exact ladder as the measure, and the
habit from `docs/poker.md` of several seeds and no claims from one.

## The language (`lang.py`)

A program is a few lines in a small subset of Python that end by printing one whole number:

```python
x = 7
total = 0
for i in range(1, 5):
    if (x + i) % 2 == 0:
        total += i * x
    else:
        total -= 1
print(total)
```

Whole numbers and truth values only. Assignment, `+= -= *= //= %=`, `for` over `range`, `while`,
`if`/`elif`/`else`; `+ - * // %`, comparisons, `and`/`or`/`not`, `x if c else y`, `abs`, `min`, `max`.
Exactly one `print`, the last line.

The text is parsed by Python's parser and then run by the interpreter in `lang.py`, statement by
statement. It is never handed to Python to execute, so nothing a model writes runs as code. A text is
refused when it uses anything else, has more than 16 statements, runs more than 400 steps, computes a
number above ten million, writes a number above 99, or divides by zero. The cap on written numbers is
there so that difficulty has to come from the flow of the program and not from long multiplication. What
a program prints here is what Python prints for the same text (tested on every ladder program).

## The two roles (`text.py`)

One model, two prompts.

- **Challenger**: "Write a short program for someone else to work out by hand", the rules of the subset,
  two earlier programs to be different from, and "aim for a program whose output a careful reader gets
  right only about half the time". It answers with one fenced block.
- **Solver**: a program and "What does this program print?". It works through it in the reply and ends on
  `Answer: N`.

## A step (`run.py`)

Each step the trainer (TRL's GRPO, as in the poker runs) samples 8 answers to each of 6 challenger prompts
and 14 solver prompts.

- A solver answer scores 1 when its number is what the program prints, otherwise 0.
- A challenger answer that is a new valid program is put to the solver a few more times (4 in the full
  runs), and scores 4p(1−p), where p is the share of those answers that are right: nothing for a program
  always or never solved, 1 for one solved half the time. No valid program, or a repeat of a known one,
  scores 0 as well. (It scored −1 at first, and that broke the first run: see Results.)

A new program that was solved some of the time, neither always nor never, joins the practice pool. The
solver's prompts are drawn from the 300 newest programs in that pool, weighted toward those it still gets
right only some of the time, and each time a program is practised its figure moves halfway to the share
just seen. The challenger's two example programs are drawn the same way. So the solver practises on what
the challenger has learned to write, and the challenger is paid to keep that at the edge of what the
solver can do.

The prompts of a step are written when the trainer asks for them (the dataset is a generator), which is
what lets practice follow the pool. The trainer looks one step ahead, so a program written at one step
can be practised from the step after next.

## The control (`train.challenger = "frozen"`)

Both settings begin the same way: before the first step the untrained model writes 200 programs and is
scored on each. Under `frozen` that pool is all there ever is: no challenger prompts, and the same 14
solver prompts a step are drawn from it. The solver gets the same amount of practice; what is taken away
is the opponent that moves. If the ladder climbs the same in both, the self-play added nothing.

## The measure: a ladder (`ladder.py`)

400 fixed programs at ten levels, written by a generator and never by a model, the same for every run:

| Level | What it is | Steps it runs |
|---:|---|---:|
| 1 | one line of arithmetic | 1 |
| 2 | three assignments | 3 |
| 3 | one branch | 5 |
| 4 | a loop that adds up | 9 to 11 |
| 5 | a loop with a branch inside | 15 to 21 |
| 6 | a loop with two variables that feed each other | 24 to 32 |
| 7 | a while loop | 26 to 57 |
| 8 | a loop inside a loop | 33 to 59 |
| 9 | a loop inside a loop with a branch and two variables | 60 |
| 10 | a long loop with three variables and three branches | 40 to 55 |

Five more levels, the upper ladder, were added on 2026-11-25 when the first ten turned out to be used
up after 100 steps (Results). They are the same kinds of program run two to four times as long, so what
they ask for is keeping several values right over a hundred steps and more. They come after the first
ten, which are the same programs with or without them (`measure.levels = 15`; the runs of 2026-11-25
trained with the first ten only, and are asked the upper ladder afterwards from their saved adapters).

| Level | What it is | Steps it runs |
|---:|---|---:|
| 11 | level 9 with twice the passes | 89 to 124 |
| 12 | level 10 with twice the passes | 81 to 125 |
| 13 | a while loop around a loop, two variables that feed each other | 120 to 186 |
| 14 | three loops inside each other with a branch | 142 to 236 |
| 15 | two long loops, the second starting from what the first left | 192 to 273 |

A program on the ladder is never practised on: one that a model happens to write is turned away from the
pool. The eight hand-written programs that the challenger is first shown are deliberately other shapes.
Each ladder program is asked once at every measurement, the model's most likely answer.

Also measured each time: what the challenger writes from the same example programs (how often it is a
valid program, how many steps the programs run, how often the solver gets them right), the pool, and
optionally the battery of unrelated questions from `selfplay/battery`: 660 generated ones in eleven
families, GSM8K (`battery.standard`, up to its 1,319 test problems) and BIG-Bench Hard (`battery.bbh`, up
to 250 rows of each of its 27 tasks).

## Run

```sh
.venv/bin/python -m selfplay.duel ladder                      # the levels, with an example of each (no model)
.venv/bin/python -m selfplay.duel check FILE                  # what a program prints, or why it is refused (no model)
.venv/bin/python -m unittest tests.test_duel                  # the language, the ladder, the readers (no torch)
.venv-trl/bin/python -m unittest tests.test_duel              # also the whole loop, with the toy model
.venv/bin/python scripts/duel_report.py runs/duel/selfplay-s1 runs/duel/frozen-s1   # runs side by side, also while they run (no model)
.venv/bin/python scripts/duel_report.py --by-step 20 runs/duel/selfplay-s1           # also what the challenger wrote in training, by step
.venv/bin/python scripts/duel_compare.py --tasks runs/duel/bbh-untrained-s1 runs/duel/bbh-frozen-100-s1   # two measurements, question by question

# On a rented GPU (costs money)
.venv/bin/python -m selfplay.orderbook_lab.cloud go configs/duel/probe.toml --seeds 1 --gpu "NVIDIA A40" --hours 1.5 --max-usd 1 --pull-every 10
```

`configs/duel/probe.toml` (four steps on the untrained model), `selfplay.toml` and `frozen.toml` (300
steps each). `train.init_from` starts a run from an adapter an earlier run saved, and with
`train.steps = 0` the run is one measurement of it: `room-*.toml` ask the ladder and the battery with
twice the room for an answer, `upper-*.toml` all fifteen ladder levels and the whole of GSM8K,
`bbh-*.toml` the whole of BIG-Bench Hard, and `think-*.toml` the battery with the model's reasoning
channel on (`measure.battery_thinking`). Each exists for the untrained model and for one saved adapter;
copy one and change `init_from` for another. `careful-*.toml` and `plain-*.toml` ask the battery with
other words before each question (`measure.battery_lead`) in place of "Work it out step by step,
briefly." `window-*.toml` ask a model, in place of the ladder, about programs the self-play challengers
wrote (`measure.programs_from`, a file written by `scripts/duel_programs.py OUT.json RUN_FOLDER...`), and
`late-*.toml` about those two of them wrote after step 200 (the same script with `--after 200`).
`mixed.toml` is the control with another pool: `train.pool_from` starts the pool from a file of programs
(the same script with `--any --without HELD_OUT.json` draws one that holds none of the programs kept for
asking), and `train.floor` sets how often a program the solver always or never gets right is drawn.

## Results

**Where it stands (02:25 on 2026-11-26; all nine training runs finished).** The sections below are in the order the measurements were made,
and the early ones quote gains against the untrained model asked "step by step, briefly". That baseline
was too low on GSM8K: without the word "briefly" the untrained model scores 77.3%, not 72.6% ("Is it the
wording of the question?", near the end). Against the better-worded untrained model (GSM8K 77.3%,
BIG-Bench Hard 62.9%):

| Gain over the better-worded untrained model | Step 100 | Step 200 | End of the run |
|---|---:|---:|---:|
| GSM8K, control, three seeds (mean) | +7.7, +4.3, +3.9 (+5.3) | +8.0, +5.8, +6.6 (+6.8) | step 300: +10.3, +5.5, +7.0 (+7.6) |
| GSM8K, self-play, three seeds (mean) | +4.4, +2.4, +4.5 (+3.8) | +6.1, +7.2, +4.5 (+5.9) | steps 269, 300, 288: +4.9, +5.8, +2.2 (+4.3) |
| BIG-Bench Hard, control, three seeds (mean) | +5.1, +4.1, +5.7 (+5.0) | +9.1, +5.5, +9.8 (+8.1) | step 300: +10.8, +6.1, +8.6 (+8.5) |
| BIG-Bench Hard, self-play, three seeds (mean) | +4.0, +4.4, +4.9 (+4.4) | +5.9, +6.5, +7.0 (+6.5) | steps 269, 300, 288: +5.0, +7.3, +5.3 (+5.9) |
| GSM8K, mixed pool, three seeds (mean) | +3.9, +3.6, +4.4 (+4.0) | +5.2, +5.5, +6.7 (+5.8) | step 300: +6.5, +7.6, +8.6 (+7.6) |
| BIG-Bench Hard, mixed pool, three seeds (mean) | +5.2, +5.0, +5.1 (+5.1) | +7.1, +6.4, +7.1 (+6.9) | step 300: +7.8, +6.7, +8.8 (+7.8) |

Every one of these has a 95% interval clear of zero but one (self-play's seed 3 on GSM8K at the end,
+2.2 [−0.2, +4.6]). Practising programs the model wrote itself carries over to both public benchmarks on
every run. Both arms gain most of it by step 100 and more by step 200. After step 200 the control is about
level on three seeds, and self-play slips: all three seeds are lower on GSM8K at the end than at step 200
(−1.1, −1.4, −2.4; the last has an interval clear of zero) and two of three on BIG-Bench Hard (−1.0, +0.8,
−1.7). Self-play has not been ahead of the control at any step measured, and at the end of the runs it is
behind on the means by 3.3 points on GSM8K and 2.6 on BIG-Bench Hard (three seeds each; the ranges
overlap by one seed on each benchmark).

What self-play adds is skill at its own challenger's programs, and only there ("Whose programs can each
solver read?" and "Self-play's three seeds at the end of their runs"). On all three seeds the solver goes
on improving to the end of the run on the newest programs its own challenger writes, none of which it
practised: 26%, 80%, 92% (seed 1, steps 100, 200, 269), 46%, 69%, 97% (seed 2, to step 300) and 47%, 67%,
91% (seed 3, to step 288), where the control's final models have 31% to 63%. Over the same steps every
self-play solver gets worse at the other two challengers' programs (56% to 48%, 44% to 40%, 72% to 52%
from step 200 to the end) and ends 15 to 22 points below the control on them. The pair specialises, and
the longer it runs the further it goes; the game does not ask for more. Practice is also drawn only from
the 300 newest programs worth practising (`train.pool`), so nothing brings an old kind of program back.

Both causes can be removed, and removing them works ("One solver, three challengers' programs", the last
section). One solver practising a fixed pool of all three challengers' programs, old and new, for the
same 300 steps ends at 84%, 81% and 89% on the 895 held-out programs, where the control has 77%, 75% and
73% and self-play's own solvers 73%, 65% and 68%. It is 17 to 19 points above the control on each
challenger's programs written after step 120, level with two of the three specialists there, and keeps
the early programs. On the newest programs (after step 200) it is still short of the specialists and was
still improving when the runs ended. On GSM8K and BIG-Bench Hard it gains what the control gains (+7.6
and +7.8 against +7.6 and +8.5): the benchmarks are moved by the practice, not by whose programs they
are. No run here shows an adapting challenger adding to the benchmarks over a fixed pool.

### The probe (2026-11-25, one A40, $0.20)

`configs/duel/probe.toml`: the untrained Qwen3.5-2B, a start pool of 150, four steps, 512 tokens an
answer, 30 ladder programs a level. One seed, four steps: it shows that the pieces work on the real
model and where the settings should be, and nothing more.

- **It can write programs, with waste.** 150 new valid programs took 503 tries. Most refusals were the
  print rule (106: more than one print, or not the last line), things outside the subset (85) and numbers
  above 99 or not whole (48).
- **Its own programs sit at the edge of what it can do.** As solver it got them right 47% of the time,
  and 75% of them were solved some of the time and not always. They run 35 steps on average.
- **The ladder is graded for this model.** Right at levels 1 to 10: 100%, 100%, 100%, 80%, 47%, 33%, 23%,
  47%, 0%, 0%; 53.0% overall.
- **Room for the answer is the ceiling at the top.** A quarter of ladder answers ran out of their 512
  tokens: 28 of 30 at level 9 and all 30 at level 10. The full runs get 768.
- **Four steps moved it.** The ladder went from 53.0% to 63.7% (44 programs newly right, 12 newly wrong;
  levels 5 to 7 from 47%, 33%, 23% to 77%, 77%, 53%), and the challenger's valid programs from 33% to 66%
  of tries. Of the 44 newly right, 38 had been a wrong number, not an unfinished answer. Read side by
  side, the untrained solver summarises a loop ("z % 3 is 1, 2, 0, 1, 2, 1") and gets it wrong; four steps
  later it writes one line per pass with the value after it. This is one run with no control beside it.
- **Time.** 119 seconds a step with 8 extra answers per new program; the full runs use 4.

### The first pair (launched 2026-11-25 00:31): the challenger collapsed, and why

`configs/duel/selfplay.toml` and `frozen.toml`, seed 1 of each, 300 steps, 768 tokens an answer, the
ladder every 20 steps and the battery (version 2) every 100.

At step 20 the control was ahead on the ladder, 60.8% to 74.5% against self-play's 62.0% to 69.8%, and
the reason was plain in what the self-play challenger had been writing (`runs/duel/selfplay-v1-s1`):

| Programs written at steps | New programs | Steps they run | Solved when written | Solved some of the time |
|---|---:|---:|---:|---:|
| start pool (untrained) | 200 | 28.7 | 55% | 57% |
| 1 to 4 | 75 | 30.4 | 56% | 57% |
| 5 to 8 | 99 | 26.2 | 69% | 46% |
| 9 to 12 | 134 | 24.2 | 79% | 31% |
| 13 to 16 | 157 | 10.2 | 91% | 24% |
| 17 to 20 | 172 | 11.2 | 92% | 12% |

It had learned to write valid programs (27% of tries to 91%) by writing trivial ones: four lines of
arithmetic, solved every time. The scoring made that the safe answer. A text that was no valid program
scored −1, a trivial program 0, and a program at the edge up to 1; with two tries in three refused at the
start, anything valid was a gain, and the shortest programs are the surest to be valid. The pull toward
"valid" was stronger than the pull toward "hard". And since every new program joined the practice pool,
the pool filled with programs that teach nothing (845 programs, solved 92% of the time).

The self-play run was stopped at step 26 ($0.68). Three changes, all on the challenger's side, so that
the control already running stays a fair control:

- **No valid program is worth nothing, not less than nothing** (`train.refused_cost = 0`). A trivial
  program, an impossible one and no program at all now score the same; only a program at the edge earns.
- **Only programs solved some of the time are practised on.** A new program the solver got right every
  time, or never, stays on record so that it is not written again, and stays out of the practice pool.
- **The challenger is shown programs from the edge.** Its two examples are drawn as practice is, mostly
  from programs the solver now gets right only some of the time, where before they were any recent ones.

Self-play was relaunched with these at 01:42 (seed 1, `runs/duel/selfplay-s1`).

Also seen in both of the first runs: the solver's answers grew from 328 to 445-492 tokens as it took to writing a
line per pass of a loop, and levels 9 and 10 of the ladder fell from 25% and 18% to 0-10% because those
answers no longer fit in 768 tokens. An answer that runs out of room scores 0 but is left out of the
training loss (`mask_truncated_completions`), so nothing teaches brevity directly. Left as it is for
now, the same in both settings.

### Mid-run reading (03:50 on 2026-11-25; one seed of each, neither finished)

Self-play is at step 40 and the control at step 120. Nothing here is a result yet: one seed.

**The corrected challenger has not collapsed.** What it wrote in training, by step:

| Programs written at steps | New programs | Steps they run | Solved when written | Solved some of the time | Never solved |
|---|---:|---:|---:|---:|---:|
| 1 to 8 | 158 | 34.6 | 65% | 49% | 15% |
| 9 to 16 | 211 | 34.3 | 73% | 39% | 11% |
| 17 to 24 | 247 | 27.6 | 76% | 34% | 9% |
| 25 to 32 | 275 | 31.5 | 74% | 35% | 11% |
| 33 to 40 | 318 | 36.5 | 75% | 31% | 11% |

Programs stay about 35 steps long (the first run's had fallen to 11), and a third of the new ones are
solved only some of the time (the first run's: 12%). 647 of the 1,209 programs it has written were
admitted to practice. The solver is improving a little faster than the challenger raises the difficulty.

**On the ladder the two settings are level so far, and the ladder is running out of room.**

| Step | Self-play | Control |
|---:|---:|---:|
| 0 | 62.0% | 60.8% |
| 20 | 74.5% | 74.5% |
| 40 | 75.2% | 78.8% |
| 100 | | 81.5% |
| 120 | | 83.2% |

By step 120 the control has levels 1 to 8 at 92% to 100%. What is left is levels 9 and 10 (20% and
22%), where most answers run out of their 768 tokens. So the ladder can no longer separate the settings
except at its top two levels, and there it measures room as much as skill. The control's answers did get
shorter again (445 tokens at step 20, 400 at step 120) and levels 9 and 10 came back from 0% and 10%.

**The control's pool is being used up**, as it should be: its 208 programs were solved 53% of the time
before training and 84% at step 120.

**The battery moved far more than it ever did in the betting games.** The control at step 100, on the 960
questions unrelated to programs (`selfplay/battery`, version 2), against the same model before training:

| Questions | Before | Step 100 | Change, 95% interval | Newly right, newly wrong |
|---|---:|---:|---:|---:|
| all 960 | 66.8% | 81.4% | +14.6 [+9.8, +19.3] | 203, 63 |
| 660 generated | 62.1% | 81.4% | +19.2 [+13.1, +25.4] | 167, 40 |
| 300 of GSM8K | 77.0% | 81.3% | +4.3 [−0.7, +9.3] | 36, 23 |

For scale: two askings of the untrained model disagree on 99 of the 960 questions and come out within a
point of each other (66.8% and 66.0%), and the stakes game moved this battery by +2.6 and +3.3 points
(`docs/poker.md`). The families that moved most: break-even prices +50 points, putting people in order
+42, choosing between gambles +27, logic puzzles +25. Arithmetic (98%) and reading evidence did not
move. Of the 203 newly right, 171 had been a finished wrong answer, not one that ran out of room; fewer
answers finish now (95% to 90%), so the gain is not from finishing more. Read side by side, the answers
at step 100 set out each quantity on its own line and check the result against the question, which is
what the solver learned to do with a loop.

What this is and is not:

- It is one seed, and it is the **control**: the gain came from practising on 208 programs the untrained
  model wrote itself, marked by the interpreter. No challenger was learning. Whether self-play adds to
  it is the open question; its battery is asked at step 100.
- The intervals resample whole templates of the generated questions (72 templates; a template tends to
  move as a block) and single GSM8K problems. They say how sure the change is for this one run on these
  questions, and nothing about another seed.
- The public benchmark in the battery, GSM8K, moved +4.3 on its first 300 problems and that interval
  includes zero. (On all 1,319 with more room it is +12.4: next section.)
- The model answers with its reasoning channel off. Whether the untrained model gets the same from
  being given more room or that channel is taken up in the next section.

Seeds 2 and 3 of the control were launched at 03:53 with the battery at every measurement
(`--set battery.every=20`), to see whether this repeats and how early it appears.

Time: the control runs at 80 seconds a step (300 steps in about 7 hours), self-play at 145 (it will
stop at its 700-minute limit near step 290).

### What the control's step-100 model can do: ten measurements, no training (04:00 to 05:00, $1.81)

Each is one asking of the untrained model or of the control's seed-1 adapter as saved at step 100
(`train.init_from`, `train.steps = 0`). One adapter from one seed of the control: what follows says what
that model can do, not yet what the method does.

**Is it only room for the answer? No.** Every answer given twice the room (`room-*.toml`: 1,536 tokens on
the ladder, 1,800 on the battery), so that 96% to 100% of answers finish:

| With twice the room | Untrained | Control, step 100 | Change, 95% interval |
|---|---:|---:|---:|
| Ladder, 400 programs | 66.0% | 94.8% | +28.8 [+24.0, +33.5] |
| Battery, all 960 | 69.4% | 85.7% | +16.4 [+11.6, +21.1] |
| Battery, 660 generated | 66.1% | 86.2% | +20.2 [+14.1, +26.6] |
| Battery, 300 of GSM8K | 76.7% | 84.7% | +8.0 [+2.7, +13.3] |

The gap is a little wider with room than without.

**The first ladder is used up.** With room, the control at step 100 has levels 1 to 8 at 100% and level
10 at 98%; only level 9 (50%) is left. It cannot show anything getting better from here. Levels 11 to 15
were added for that (`ladder.py`, `measure.levels = 15`), asked with 3,000 tokens an answer
(`upper-*.toml`):

| Level | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Untrained | 42% | 50% | 30% | 38% | 0% | 0% | 0% |
| Control, step 100 | 60% | 100% | 42% | 28% | 12% | 12% | 0% |

There is room at the top again. A tenth of the answers still run out of their 3,000 tokens, so the top
levels measure room as well as skill.

**The public benchmarks.** All of GSM8K's test set (`upper-*.toml`) and all of BIG-Bench Hard
(`bbh-*.toml`: 27 tasks, 6,511 questions; `selfplay/battery/score.py`), 1,800 tokens an answer:

| | Questions | Untrained | Control, step 100 | Change, 95% interval | Newly right, newly wrong |
|---|---:|---:|---:|---:|---:|
| GSM8K | 1,319 | 72.6% | 85.0% | +12.4 [+9.9, +14.9] | 231, 67 |
| BIG-Bench Hard | 6,511 | 61.9% | 68.0% | +6.1 [+4.8, +7.3] | 1,075, 678 |

BIG-Bench Hard by task: 20 up and 7 down, and the split has a shape.

- **Up most**, tasks of following a procedure or keeping track of a state: sorting words +27.6, boolean
  expressions +24.4, formal fallacies +19.6, tracking swapped objects +18.8 (seven objects) and +15.6
  (five), logical deduction with seven objects +10.8, navigating +10.4, counting objects +10.4, ordering
  events in time +10.4, coloured objects +8.4, a web of liars +8.4.
- **Down**, tasks of quick judgement about language or a picture: geometric shapes −11.6 [−19.2, −4.0],
  adjective order −7.6, sarcasm −6.7, edited names −6.0, causal judgement −3.7, pronouns −2.8, sports
  −1.6. Only the first interval excludes zero.
- **A cost of the training shows here.** The trained model's answers are longer everywhere (351 tokens to
  628 on average) and on the judgement tasks much longer (adjective order 286 to 952, edited names 404 to
  1,019), and 14% of them now run out of their 1,800 tokens where 6% did. 298 of the 678 newly wrong
  answers are answers that never finished. Counting only the 5,373 questions both models finished, it is
  69.4% to 79.3%, but that leaves out the hard ones, so +6.1 is the figure.

**Is it only what the reasoning channel would give? Not as far as this could be tested.** Asked with its
own reasoning channel on, no "step by step" lead and 3,500 tokens (`think-*.toml`, and `think-warm-*.toml`
with answers sampled at temperature 0.6), the untrained model does far worse, because its reasoning does
not conclude:

| Battery, 960 questions | Right | Answers that finish |
|---|---:|---:|
| Untrained, reasoning off | 69.4% | 98% |
| Untrained, reasoning on, most likely answer | 14.9% | 15% |
| Untrained, reasoning on, sampled at 0.6 | 15.2% | 16% |
| Control at step 100, reasoning off | 85.7% | 96% |
| Control at step 100, reasoning on, sampled at 0.6 | 17.9% | 18% |

It second-guesses itself ("Wait, is it possible...", "Let's re-read", ten times in a typical unfinished
reply). When it does finish it is right (146 of 150), on the easy questions. Two settings were tried, not
the sampling options the model's makers recommend for this mode (a top-k cut and a repetition penalty),
so a better-served reasoning channel might do better than this. As served here, reasoning off with the
"step by step" lead is the stronger untrained baseline, and it is the one all the comparisons use.

`scripts/duel_compare.py BEFORE AFTER` prints any of these comparisons, question by question.

### Second mid-run reading (06:11 on 2026-11-25; no run finished)

Six runs are going: three seeds of each arm. This reading has the first battery asking of a self-play
run, the control's seed 1 at step 200, and the first 80 steps of the control's seeds 2 and 3. The battery
here is the in-run one (660 generated questions and the first 300 of GSM8K, 900 tokens), not the public
benchmarks in full.

**The control's gain repeats on all three seeds, and seed 1 is still rising at step 200** (on this in-run
battery; the next section shows that on the full benchmarks the rise after step 100 is mostly answers that
now finish). Battery, right,
with the change from the same run's first asking (seed 1 asks every 100 steps, seeds 2 and 3 every 20):

| Step | Seed 1 | Seed 2 | Seed 3 |
|---:|---|---|---|
| 0 | 66.8% | 67.9% | 67.0% |
| 20 | | 69.0%, +1.0 [−3.0, +4.9] | 70.8%, +3.9 [−0.6, +8.1] |
| 40 | | 71.9%, +4.0 [+0.1, +7.9] | 73.9%, +6.9 [+2.6, +11.0] |
| 60 | | 75.9%, +8.0 [+3.9, +12.1] | 75.9%, +9.0 [+4.9, +13.0] |
| 80 | | 74.5%, +6.6 [+1.8, +11.3] | 77.2%, +10.2 [+5.8, +14.4] |
| 100 | 81.4%, +14.6 [+9.8, +19.3] | | |
| 200 | 86.7%, +19.9 [+15.1, +24.5] | | |

At step 200 seed 1 has 229 questions newly right and 38 newly wrong, GSM8K-300 at 86.3% (77.0% before)
and the generated questions at 86.8% (62.1%). Its ladder moves between 81% and 88% from one measurement
to the next and its pool is 89% solved. Seed 3 gains on the battery (+10.2) while its ladder has barely
moved (59.8% to 68.0%, level 8 down from 60% to 28%): the two measures do not move together.

**Self-play, seed 1, at step 100: +11.8 on the battery, not distinguishable from the control.**

| Seed 1 at step 100 | Control | Self-play | Self-play less control, same questions |
|---|---:|---:|---:|
| Battery, 960 questions | 81.4% | 77.8% | −3.5 [−7.4, +0.2] |
| Generated, 660 | 81.4% | 74.8% | −6.5 [−11.7, −1.8] |
| GSM8K, first 300 | 81.3% | 84.3% | +3.0 [−1.7, +7.7] |
| Ladder, 400 programs | 81.5% | 78.5% | |
| Change in the battery from its own first asking | +14.6 [+9.8, +19.3] | +11.8 [+7.4, +16.1] | |

Self-play is behind on the generated questions (most of it one family, break-even prices, 83% against
48%) and level on GSM8K. One seed of each: neither arm is ahead. Self-play's answers are longer (436
tokens against 366).

**The challenger keeps writing harder programs, through what it is shown.** What it wrote in training:

| Steps | New programs | Mean steps to run | Solved when written | Solved some of the time | Never |
|---|---:|---:|---:|---:|---:|
| 1 to 20 | 483 | 32.8 | 70% | 41% | 12% |
| 21 to 40 | 726 | 33.0 | 75% | 33% | 10% |
| 41 to 60 | 789 | 37.4 | 73% | 42% | 10% |
| 61 to 80 | 847 | 38.9 | 72% | 49% | 8% |
| 81 to 100 | 860 | 57.5 | 61% | 50% | 16% |

In training the challenger is shown two recent pool programs the solver gets right only some of the time,
and its programs get longer as those do. Asked at a measurement from the fixed examples, it writes short
ones the solver always gets right (12 steps, 99% solved, 6% at the edge at step 100; 37 steps and 53%
before training). So the rising difficulty is carried by the pool it is shown, not by a challenger that
has learned to write hard programs from any prompt. The pool has 3,913 programs at step 100.

### The newest saved models on the public benchmarks (06:13 to 06:39, four measurements, $0.80)

The same measurements as the section before last, on two more saved models: self-play's seed 1 at step
100 (`upper-selfplay-100.toml`, `bbh-selfplay-100.toml`) and the control's seed 1 at step 200
(`upper-frozen-200.toml`, `bbh-frozen-200.toml`). All against the one untrained measurement.

| Seed 1 | Untrained | Control, step 100 | Control, step 200 | Self-play, step 100 |
|---|---:|---:|---:|---:|
| GSM8K, all 1,319 | 72.6% | 85.0% | 85.2% | 81.7% |
| change from untrained | | +12.4 [+9.9, +14.9] | +12.7 [+10.3, +15.1] | +9.1 [+6.7, +11.5] |
| BIG-Bench Hard, all 6,511 | 61.9% | 68.0% | 72.0% | 66.9% |
| change from untrained | | +6.1 [+4.8, +7.3] | +10.1 [+8.9, +11.3] | +5.0 [+3.8, +6.3] |
| its 27 tasks: up, down | | 20, 7 | 23, 3 | 21, 5 |
| its answers that finish; mean tokens | 94%; 351 | 86%; 628 | 93%; 513 | 90%; 534 |
| Generated questions, 660 | 65.5% | 85.9% | 88.2% | 81.1% |
| Ladder, levels 1 to 15 | 48.5% | 70.0% | 72.8% | 66.8% |
| levels 9 to 12 | 42, 50, 30, 38 | 60, 100, 42, 28 | 90, 98, 50, 48 | 50, 88, 18, 42 |
| levels 13 to 15 | 0, 0, 0 | 12, 12, 0 | 10, 10, 0 | 10, 2, 2 |

- **The control does not gain on GSM8K between steps 100 and 200** (it is up again at step 300, see the
  section on the finished run). Step 200 against step 100, question by question:
  +0.2 [−1.6, +2.0] on GSM8K (75 newly right, 72 newly wrong), +2.8 [+0.2, +5.5] on the fifteen-level
  ladder (levels 9, 11 and 12 up). The in-run battery showed GSM8K's first 300 going from 81.3% to 86.3%
  between those steps; on the whole test set with room to answer that rise is not there.
- **On BIG-Bench Hard the control goes on from +6.1 to +10.1, and nearly all of that is answers that now
  finish.** Step 200 against step 100: +4.0 [+3.0, +5.1]. Its answers got shorter again (628 tokens to
  513) and 93% finish where 86% did; 354 of the 746 newly right answers had not finished at step 100. On
  the 5,406 questions both models finished it is 79.6% to 80.1%. So between steps 100 and 200 the model
  learned to conclude, not to reason better. The step-100 losses went with it: geometric shapes is −1.2
  (was −11.6) and adjective order +14.4 (was −7.6); 23 tasks are up and 3 down, none of the 3 clearly.
- **Against the untrained model at step 200, counting only questions both finished (5,798): 67.1% to
  77.6%.** The gain is not an effect of answer length.
- **Self-play's step-100 model gains on GSM8K too, less than the control's.** +9.1 against the untrained
  model. Against the control at the same step it is −3.3 [−5.4, −1.3] on GSM8K and −3.2 [−6.0, −0.3] on
  the ladder. That is one seed of each, and the control's own seeds differ by more than that on the in-run
  battery (+14.6 for seed 1 at step 100, +6.6 and +10.2 for seeds 2 and 3 at step 80), so it does not yet
  say which arm is better. On BIG-Bench Hard self-play's step-100 model is +5.0 against the untrained
  model and −1.1 [−2.2, +0.0] against the control's; it gains most on the same kinds of task (web of lies
  +17.6, boolean expressions +18.4, formal fallacies +17.2, navigating +10.8).
- 6.7% of the control's step-200 answers write a stray `</think>` after their answer and then the answer
  again. The grader reads the last answer line, so it does not change the scores, but it is a habit the
  practice produced and the untrained model does not have.

### The control's three seeds at step 100 on the public benchmarks (06:42 to 07:07, four measurements, $0.73)

The step-100 models of the control's seeds 2 and 3 (`upper-frozen-s2-100.toml` and the like), measured
as seed 1's was, against the one untrained measurement. This is the repeat the earlier sections lacked.

| At step 100, against untrained | Control, seed 1 | Control, seed 2 | Control, seed 3 | Self-play, seed 1 |
|---|---:|---:|---:|---:|
| GSM8K, all 1,319 (72.6% untrained) | 85.0% | 81.6% | 81.2% | 81.7% |
| change | +12.4 [+9.9, +14.9] | +9.0 [+6.7, +11.4] | +8.6 [+6.4, +11.0] | +9.1 [+6.7, +11.5] |
| BIG-Bench Hard, all 6,511 (61.9%) | 68.0% | 67.0% | 68.6% | 66.9% |
| change | +6.1 [+4.8, +7.3] | +5.1 [+3.9, +6.4] | +6.7 [+5.4, +7.8] | +5.0 [+3.8, +6.3] |
| its 27 tasks: up, down | 20, 7 | 22, 4 | 22, 4 | 21, 5 |
| on questions both finished | 69.4% to 79.3% | 68.2% to 75.8% | 66.7% to 73.0% | 67.7% to 74.5% |
| Ladder, levels 1 to 15 (48.5%) | 70.0% | 67.8% | 64.2% | 66.8% |

- **The gain on both public benchmarks repeats on all three seeds of the control**: about +10 on GSM8K
  (+12.4, +9.0, +8.6) and about +6 on BIG-Bench Hard (+6.1, +5.1, +6.7), every interval clear of zero.
- **The same tasks gain each time.** 19 of BIG-Bench Hard's 27 tasks are up on all three seeds: formal
  fallacies (+19.6, +14.8, +16.8), tracking swapped objects with seven objects (+18.8, +16.0, +14.4) and
  five (+15.6, +10.0, +14.0), word sorting (+27.6, +12.8, +15.2), web of lies (+8.4, +18.8, +18.0),
  boolean expressions (+24.4, +16.0, +6.4), navigating (+10.4, +10.0, +7.2), counting objects. Two are
  down on all three, by little: edited names (−6.0, −2.0, −1.2) and sarcasm (−6.7, −3.4, −1.1). Seed 1's
  loss on geometric shapes (−11.6) does not repeat (+3.2, +8.4).
- **Self-play's one measured seed sits inside the control's range** on both benchmarks. There is no sign
  yet that a learning challenger adds anything by step 100; seeds 2 and 3 of self-play reach step 100
  about 08:35.

### The control's seed 1 over all 300 steps (finished 07:28, $4.15; final model measured by 07:55, $0.40)

The first run to finish. In the run: ladder 60.8% to 85.5% (+24.8 [+19.5, +29.8]), in-run battery 66.8%,
81.4%, 86.7%, 86.2% at steps 0, 100, 200, 300, pool 89% solved, 81 seconds a step. Its saved models on
the public benchmarks (`upper-frozen-300.toml`, `bbh-frozen-300.toml` for the last), each against the one
untrained measurement:

| Control, seed 1 | Untrained | Step 100 | Step 200 | Step 300 |
|---|---:|---:|---:|---:|
| GSM8K, all 1,319 | 72.6% | 85.0% | 85.2% | 87.6% |
| change from untrained | | +12.4 [+9.9, +14.9] | +12.7 [+10.3, +15.1] | +15.0 [+12.7, +17.4] |
| BIG-Bench Hard, all 6,511 | 61.9% | 68.0% | 72.0% | 73.7% |
| change from untrained | | +6.1 [+4.8, +7.3] | +10.1 [+8.9, +11.3] | +11.8 [+10.6, +13.0] |
| its 27 tasks: up, down | | 20, 7 | 23, 3 | 24, 3 |
| on the 5,019 questions all four finished | 70.6% | 80.5% | 81.1% | 83.7% |
| its answers that finish; mean tokens | 94%; 351 | 86%; 628 | 93%; 513 | 90%; 600 |
| Generated questions, 660 | 65.5% | 85.9% | 88.2% | 91.2% |
| Ladder, levels 1 to 15 | 48.5% | 70.0% | 72.8% | 63.7% |

- **Most of the gain is there by step 100; after that it creeps, it does not stop.** Step 300 against step
  100: +2.6 [+0.5, +4.7] on GSM8K and +5.7 [+4.7, +6.8] on BIG-Bench Hard (+3.2 on the questions every
  model finished, 80.5% to 83.7%). Step 300 against step 200: +2.4 [+0.5, +4.3] and +1.7 [+0.7,
  +2.7]. These later steps are close to the point of machine-to-machine difference (Limits), so "still
  creeping up" is the most they support. This corrects the reading at step 200, which said the control had
  levelled off.
- **This is on 208 programs.** The pool never changes in the control, and the model already solves 89% of
  it. A fixed, small set of self-written programs practised for 300 steps gives +15 on GSM8K and +12 on
  BIG-Bench Hard.
- **The ladder does not follow.** On fifteen levels the final model is below the step-200 one (63.7%
  against 72.8%; levels 9 and 11 fall from 90% and 50% to 38% and 5%), while both benchmarks rise. In the
  run the ten-level ladder swung between 81% and 89% from one measurement to the next. The long programs
  are where a single slip costs the answer, and the ladder is the noisier measure.
- **A habit the practice produced:** by step 300, 81% of answers end with the answer, a stray `</think>`,
  and the answer again (0% at step 100, 7% at step 200). The grader reads the last answer line so the
  scores stand, but it costs tokens, and it is part of why answers are longer again at step 300.
- The control never practises writing programs, and by step 280 it no longer can: none of the 64 it was
  asked for at the last two measurements was valid (all ran out of room). Nothing in the control uses
  them.

### Both arms at step 100, three seeds each, on the public benchmarks (09:03 to 09:28, four measurements, $0.71)

The step-100 models of self-play's seeds 2 and 3 (`upper-selfplay-s2-100.toml` and the like) complete the
set: three seeds of each arm, each measured once against the one untrained measurement.

| At step 100 | GSM8K, 1,319 | change | BIG-Bench Hard, 6,511 | change | tasks up, down | Ladder 1 to 15 | Generated, 660 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Untrained | 72.6% | | 61.9% | | | 48.5% | 65.5% |
| Control, seed 1 | 85.0% | +12.4 [+9.9, +14.9] | 68.0% | +6.1 [+4.8, +7.3] | 20, 7 | 70.0% | 85.9% |
| Control, seed 2 | 81.6% | +9.0 [+6.7, +11.4] | 67.0% | +5.1 [+3.9, +6.4] | 22, 4 | 67.8% | 77.9% |
| Control, seed 3 | 81.2% | +8.6 [+6.4, +11.0] | 68.6% | +6.7 [+5.4, +7.8] | 22, 4 | 64.2% | 81.5% |
| **Control, mean** | **82.6%** | **+10.0** | **67.9%** | **+6.0** | | 67.3% | 81.8% |
| Self-play, seed 1 | 81.7% | +9.1 [+6.7, +11.5] | 66.9% | +5.0 [+3.8, +6.3] | 21, 5 | 66.8% | 81.1% |
| Self-play, seed 2 | 79.7% | +7.1 [+4.7, +9.6] | 67.3% | +5.4 [+4.2, +6.6] | 21, 4 | 65.3% | 77.9% |
| Self-play, seed 3 | 81.8% | +9.2 [+7.1, +11.6] | 67.8% | +5.9 [+4.7, +7.1] | 20, 7 | 62.7% | 74.7% |
| **Self-play, mean** | **81.1%** | **+8.5** | **67.3%** | **+5.4** | | 64.9% | 77.9% |

On the 4,661 BIG-Bench Hard questions all seven models finished: untrained 71.6%; control 81.2%, 79.1%,
78.1%; self-play 78.4%, 77.3%, 78.7%.

- **Practising the model's own programs carries over to both public benchmarks on six runs of six.**
  GSM8K +7.1 to +12.4, BIG-Bench Hard +5.0 to +6.7, every interval clear of zero. 17 of BIG-Bench Hard's
  27 tasks are up on all six models (boolean expressions, formal fallacies, the three tracking tasks, web
  of lies, word sorting, navigating, counting objects, logical deduction with three and seven objects
  among them). Sarcasm is down on all six and ordering events in time on five (all but the control's
  seed 1), each by a few points.
- **Self-play is not ahead of the control at step 100.** Its mean is lower on every measure: by 1.5 points
  on GSM8K, 0.6 on BIG-Bench Hard, 2.4 on the ladder, 3.9 on the generated questions. The seeds of the
  two arms overlap on BIG-Bench Hard (67.0% to 68.6% against 66.9% to 67.8%) and nearly on GSM8K (81.2%
  to 85.0% against 79.7% to 81.8%; the control's seed 1 is the one apart), and each measurement carries
  about a point of machine-to-machine difference (Limits), so three seeds an arm do not establish that
  self-play is behind. They do establish that a challenger that learns adds nothing by step 100, at 1.8
  times the cost of a step (145 seconds against 81).
- **The challenger is doing what it was built to do, on all three seeds.** What it writes in training gets
  longer and nearer the edge:

  | Programs written in training | Seed 1: steps run, solved some of the time | Seed 2 | Seed 3 |
  |---|---:|---:|---:|
  | Steps 1 to 20 | 33, 41% | 43, 42% | 53, 43% |
  | Steps 41 to 60 | 37, 42% | 69, 53% | 69, 36% |
  | Steps 81 to 100 | 58, 50% | 69, 67% | 72, 55% |
  | Steps 141 to 160 | 155, 62% | | |

  So the practice material is moving in self-play and standing still in the control (208 programs, 89%
  solved by step 300). Whether that shows in the benchmarks later, at steps 200 and 300, is the open
  question; by step 100 it does not.
- In the runs themselves, on the 960-question battery at step 100: control +14.6, +6.4, +14.5; self-play
  +11.8, +10.8, +8.3.

### Step 200: the control's three seeds and self-play's seed 1 (10:39 to 11:06, six measurements, $1.12)

The step-200 models of the control's seeds 2 and 3 and of self-play's seed 1 (`upper-frozen-s2-200.toml`,
`upper-selfplay-200.toml` and the like), beside the control's seed 1 from before. "From step 100" compares
a run with its own step-100 model, question by question.

| At step 200 | GSM8K, 1,319 | from untrained | from step 100 | BIG-Bench Hard, 6,511 | from untrained | from step 100 | tasks up, down |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control, seed 1 | 85.2% | +12.7 [+10.3, +15.1] | +0.2 [−1.6, +2.0] | 72.0% | +10.1 [+8.9, +11.3] | +4.0 [+3.0, +5.1] | 23, 3 |
| Control, seed 2 | 83.1% | +10.5 [+8.2, +12.9] | +1.5 [−0.5, +3.5] | 68.4% | +6.5 [+5.3, +7.7] | +1.4 [+0.3, +2.4] | 22, 5 |
| Control, seed 3 | 83.9% | +11.3 [+8.9, +13.7] | +2.7 [+0.6, +4.6] | 72.7% | +10.8 [+9.5, +12.0] | +4.1 [+3.0, +5.2] | 25, 2 |
| **Control, mean** | **84.1%** | **+11.5** | +1.5 | **71.0%** | **+9.1** | +3.2 | |
| Self-play, seed 1 | 83.3% | +10.8 [+8.3, +13.3] | +1.7 [−0.2, +3.5] | 68.9% | +6.9 [+5.7, +8.2] | +1.9 [+0.9, +2.9] | 24, 3 |

On the 5,088 BIG-Bench Hard questions all five models finished: untrained 69.9%; control 79.8%, 77.8%,
80.9%; self-play 79.1%. Ladder, levels 1 to 15: control 72.8%, 66.8%, 64.3%; self-play 65.0%. Generated
questions: control 88.2%, 82.1%, 88.9%; self-play 82.3%.

- **Every run is still rising between steps 100 and 200, slowly.** All eight changes from step 100 are
  positive; on BIG-Bench Hard all four intervals are clear of zero, on GSM8K one of four is. The control's
  creep is not a matter of seed 1: it repeats on seeds 2 and 3, on the same 208 programs.
- **Self-play's seed 1 is inside the control's range at step 200 on both benchmarks, at its lower end**
  (GSM8K 83.3% in 83.1% to 85.2%; BIG-Bench Hard 68.9% in 68.4% to 72.7%), and it rises from step 100 by
  about what the control does (+1.7 and +1.9 against the control's mean +1.5 and +3.2). One seed of
  self-play at this step.
- **The in-run battery overstated the gap.** In the runs, on 960 questions with 900 tokens an answer,
  self-play's seed 1 looked flat from step 100 to 200 (77.8% to 78.4%) and 8.2 points behind the control's
  seed 1 (86.7%). On the whole benchmarks with twice the room it is behind that one seed by 1.9 [−0.1,
  +3.9] on GSM8K and 3.2 [+2.1, +4.2] on BIG-Bench Hard, and level with the control's seed 2.
- **So through step 200 the two arms move at the same pace.** The fixed pool has not run dry and the
  moving pool has not pulled ahead.

### The control's three seeds at the end of 300 steps (seeds 2 and 3 finished 11:01 and 11:06, $4.25 and $4.32; measured by 11:31, $0.72)

The final models of the control's seeds 2 and 3 (`upper-frozen-s2-300.toml` and the like) beside seed 1's,
with the usual wording, each against the one untrained measurement (GSM8K 72.6%, BIG-Bench Hard 61.9%).

| Control | Step 100 | Step 200 | Step 300 | Step 200 to 300, 95% interval | Step 300 over untrained |
|---|---:|---:|---:|---:|---:|
| GSM8K, seed 1 | 85.0% | 85.2% | 87.6% | +2.4 [+0.5, +4.3] | +15.0 [+12.7, +17.4] |
| GSM8K, seed 2 | 81.6% | 83.1% | 82.7% | −0.4 [−2.4, +1.4] | +10.2 [+7.7, +12.6] |
| GSM8K, seed 3 | 81.2% | 83.9% | 84.2% | +0.4 [−1.5, +2.2] | +11.7 [+9.2, +14.3] |
| **GSM8K, mean** | **82.6%** | **84.1%** | **84.8%** | +0.8 | **+12.3** |
| BIG-Bench Hard, seed 1 | 68.0% | 72.0% | 73.7% | +1.7 [+0.7, +2.7] | +11.8 [+10.6, +13.0] |
| BIG-Bench Hard, seed 2 | 67.0% | 68.4% | 69.0% | +0.6 [−0.4, +1.6] | +7.1 [+6.0, +8.3] |
| BIG-Bench Hard, seed 3 | 68.6% | 72.7% | 71.5% | −1.2 [−2.2, −0.1] | +9.6 [+8.4, +10.8] |
| **BIG-Bench Hard, mean** | **67.9%** | **71.0%** | **71.4%** | +0.4 | **+9.5** |

At step 300, BIG-Bench Hard's tasks up and down: 24 and 3, 24 and 3, 26 and 1. On the questions both the
untrained and the trained model finished: 67.9% to 81.7%, 67.7% to 76.0%, 66.9% to 76.4%. Ladder, levels 1
to 15: 63.7%, 69.5%, 63.2%. Generated questions: 91.2%, 83.9%, 84.7%. In the runs: pool solved 91%, 94%,
86%; ten-level ladder 85.5%, 88.2%, 75.2%.

- **The gain at the end repeats on three seeds**, on the same pool of 208 programs each time.
- **The control is about level after step 200.** From step 200 to 300 the mean moves +0.8 on GSM8K and
  +0.4 on BIG-Bench Hard, and only seed 1 rises on both. "It creeps, it does not stop" was written from
  seed 1 alone and is too strong: on three seeds most of the gain is there by step 100, more by step 200,
  and little after. That is what a pool the model solves nine times in ten should give.
- **The stray `</think>` is seed 1's habit only**: 81% of its final answers, none of seed 2's or seed 3's.
  Their challengers also still write valid programs at step 300 (67% and 66% of those asked for), where
  seed 1's wrote none.

### Is it the wording of the question? Partly, on GSM8K (11:12 to 11:55, six measurements, $1.24)

Every battery question has been asked with "Work it out step by step, briefly." before it. Training makes
answers longer, so the word "briefly" might be holding the untrained model back. `measure.battery_lead`
sets other words: **plain**, "Work it out step by step."; and **careful**, "Work it out step by step,
carefully, writing down each intermediate result and keeping track of everything that changes."
(`plain-*.toml`, `careful-*.toml`). The trained model here is the control's seed 1 at step 300.

| | Usual ("briefly") | Plain | Careful |
|---|---:|---:|---:|
| GSM8K, untrained | 72.6% | 77.3% | 77.3% |
| GSM8K, trained | 87.6% | | 88.0% |
| its answers: mean tokens, untrained | 160 | 404 | 548 |
| BIG-Bench Hard, untrained | 61.9% | 62.9% | 61.0% |
| BIG-Bench Hard, trained | 73.7% | | 72.6% |
| its answers that finish, untrained | 94% | 87% | 80% |

- **On GSM8K the untrained baseline was five points too low.** Dropping "briefly" gives +4.7 [+2.4, +7.1]
  with no training; the careful wording gives the same. The trained model does not care about the wording
  (+0.5 [−1.2, +2.0]). So seed 1's +15.0 is **+10.3 [+8.1, +12.6]** against the better-worded untrained
  model (+10.8 [+8.6, +13.0] with both asked carefully), and the three-seed mean at step 300 is +7.6, not
  +12.3.
- **On BIG-Bench Hard the wording gives nothing overall** (plain +1.0 [−0.3, +2.2], careful −0.9 [−2.2,
  +0.4]), so the gains stand within a point: seed 1 +10.8 [+9.6, +12.0] against the plain-worded untrained
  model, +11.6 [+10.4, +12.7] with both asked carefully; three-seed mean +8.5.
- **But wording moves the same tasks training does.** With no training, the plain and careful wordings
  give boolean expressions +23 and +29, tracking swapped objects +18 and +17 (five objects), +22 and +21
  (seven), and the careful one word sorting +25: the tasks of following a procedure. They lose as much
  elsewhere (ordering events in time −17 and −30, logical deduction with seven objects −13 and −15,
  geometric shapes −11 and −16), partly because 13% and 20% of the longer answers run out of their 1,800
  tokens. Training gets the gains on the first kind without the losses on the second (formal fallacies
  +22 to +29, logical deduction +9 to +23, ordering events +2 to +14 on the three seeds). So part of what
  practice teaches is to write the working out at length, which a few words can also ask for; the rest is
  doing so without losing the thread, which the words do not give.
- On the 4,412 questions every one of these models finished: untrained 71.0%, plain 76.7%, careful 79.1%;
  control at step 300 84.2%, 79.5%, 80.9%. On that easier subset the careful wording is level with two of
  the control's three seeds. The whole benchmark is the figure to quote, and it counts an answer that
  never concludes as wrong for every model alike.
- Not tried: the untrained model with more than 1,800 tokens of room under these wordings, a worked
  example in the prompt, or the trained models of seeds 2 and 3 under them.

Gains against the plain-worded untrained model for every model measured are in the table at the top of
Results (`duel_compare.py runs/duel/plain-upper-untrained-s1 ...`, `plain-bbh-untrained-s1`).

### Self-play at step 200 on three seeds, and seed 1's last model at step 269 (13:28 to 13:58, six measurements, $1.14)

Self-play's seed 1 stopped on its 700-minute limit at step 269 of 300 (11.83 hours, $7.04; 156 seconds a
step). Its last model and the step-200 models of seeds 2 and 3 were measured (`upper-selfplay-269.toml`,
`upper-selfplay-s2-200.toml` and the like). Gains are over the better-worded untrained model; "from step
100" compares a run with its own step-100 model, question by question.

| At step 200 | GSM8K, 1,319 | gain | from step 100 | BIG-Bench Hard, 6,511 | gain | from step 100 |
|---|---:|---:|---:|---:|---:|---:|
| Self-play, seed 1 | 83.3% | +6.1 [+3.9, +8.3] | +1.7 [−0.2, +3.5] | 68.9% | +5.9 [+4.8, +7.1] | +1.9 [+0.9, +2.9] |
| Self-play, seed 2 | 84.5% | +7.2 [+5.1, +9.4] | +4.8 [+2.9, +6.7] | 69.4% | +6.5 [+5.3, +7.7] | +2.1 [+1.0, +3.2] |
| Self-play, seed 3 | 81.8% | +4.5 [+2.4, +6.7] | +0.0 [−2.0, +2.0] | 70.0% | +7.0 [+5.9, +8.2] | +2.1 [+1.1, +3.1] |
| **Self-play, mean** | **83.2%** | **+5.9** | +2.2 | **69.4%** | **+6.5** | +2.0 |
| **Control, mean** (from above) | **84.1%** | **+6.8** | +1.5 | **71.0%** | **+8.1** | +3.2 |

BIG-Bench Hard tasks above the untrained model: 24, 26 and 24 of 27 for self-play; 23, 22 and 25 for the
control. Ladder, levels 1 to 15: self-play 65.0%, 57.8%, 64.3%; control 72.8%, 66.8%, 64.3%.

| Self-play, seed 1 | Step 100 | Step 200 | Step 269 | Step 200 to 269, 95% interval | Step 100 to 269 |
|---|---:|---:|---:|---:|---:|
| GSM8K | 81.7% | 83.3% | 82.2% | −1.1 [−3.0, +0.8] | +0.5 [−1.4, +2.5] |
| BIG-Bench Hard | 66.9% | 68.9% | 67.9% | −1.0 [−2.0, +0.1] | +0.9 [−0.2, +2.0] |
| Ladder, levels 1 to 15 | 66.8% | 65.0% | 65.3% | +0.3 [−2.5, +3.3] | −1.5 [−4.2, +1.2] |
| Generated questions, 660 | 81.1% | 82.3% | 79.7% | −2.6 [−6.2, +0.8] | −1.4 [−5.4, +2.4] |
| Programs it wrote in the 40 steps before: steps they run, loops deep | 57, 2.0 | 103, 2.9 | 233, 3.0 | | |

What the three challengers wrote, by 40 steps of training (`pool.jsonl`): mean steps a program runs, its
statements, how deep its loops nest, and the share the solver got right every time when the program was
new.

| Steps of training | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| 1 to 40 | 33 steps, 7.6 statements, depth 1.5, 53% | 46, 7.3, 1.3, 46% | 51, 8.1, 1.5, 52% |
| 81 to 120 | 57, 8.8, 2.0, 38% | 66, 5.0, 1.1, 19% | 63, 9.9, 2.0, 29% |
| 161 to 200 | 103, 10.9, 2.9, 44% | 75, 5.0, 1.0, 55% | 36, 12.7, 2.1, 21% |
| 241 to 269 | 233, 11.0, 3.0, 54% | | |

- **Self-play is not ahead at step 200 on three seeds.** Its mean is 0.9 below the control's on GSM8K and
  1.6 below on BIG-Bench Hard. All three self-play seeds are inside the control's range on BIG-Bench Hard
  (68.4% to 72.7%) and two of three on GSM8K (83.1% to 85.2%; seed 3 is at 81.8%). That is within what
  seed and machine differences give, so the reading is "level or slightly behind", at 1.8 times the cost
  of a step.
- **Both arms were still rising from step 100 to 200**, by about two points: on BIG-Bench Hard all six
  intervals are clear of zero, on GSM8K two of six.
- **Self-play's seed 1 did not go on rising to step 269.** Both benchmarks are a point lower than at step
  200, with intervals that include zero, and neither is above step 100 by more than a point. The ladder of
  programs it never practised is level too (66.8%, 65.0%, 65.3%). One seed; seeds 2 and 3 finish about
  17:30.
- **Its game did keep moving.** Over those same steps seed 1's challenger wrote programs that run 103 and
  then 233 steps, three loops deep, and the solver kept getting about seven in ten of its answers to them
  right when they were new (64% to 81% by tenth of the run). So
  the loop does what it was built to do, a harder game each stretch that the solver keeps up with, and
  that further skill is not showing up on the benchmarks or even on the ladder.
- **The three challengers went three ways**, which the step-100 reading ("all three write longer
  programs") did not show. Seed 1's write long, deeply nested programs. Seed 2's settled on five
  statements around a single loop, and the solver now gets 55% of them right every time, up from 19%: it
  is catching up with a challenger that has stopped moving. Seed 3's write longer straight-line programs
  that run fewer steps (36) and that the solver still gets right every time only 21% of the time.
- Seed 1's answers got shorter from step 200 to 269 (BIG-Bench Hard 583 to 479 tokens, GSM8K 324 to 246),
  and one task fell hard: word sorting from 33.6% to 22.4%, with working that drops words. Whether
  practising 230-step programs in 768 tokens taught it to cut its working short has not been tested.

### Whose programs can each solver read? Its own challenger's (14:07 to 14:34, nine measurements, $1.08)

If the game keeps moving and the benchmarks do not follow, what is the solver learning? A check that needs
no judgement of difficulty: take programs the three self-play challengers wrote, grouped by the 40 steps
in which they were written, keep only those their own run's solver was never practised on, and put the
same programs to every model (`scripts/duel_programs.py` writes the file, 50 programs from each window, 900
in all; `measure.programs_from` asks them in place of the ladder; `window-*.toml`; 3,000 tokens of room,
96% to 100% of answers finish). Share right on the programs written after step 120:

| Solver | Seed 1's challenger (200) | Seed 2's (150) | Seed 3's (100) |
|---|---:|---:|---:|
| Untrained | 18% | 10% | 16% |
| Self-play seed 1, step 100 | 58% | 72% | 61% |
| Self-play seed 1, step 200 | **86%** | 65% | 42% |
| Self-play seed 1, step 269 | **92%** | 56% | 35% |
| Self-play seed 2, step 200 | 51% | **98%** | 30% |
| Self-play seed 3, step 200 | 72% | 73% | **92%** |
| Control seeds 1, 2, 3, step 300 | 55%, 66%, 63% | 81%, 73%, 72% | 59%, 55%, 65% |

Seed 1's solver on its own challenger's programs, by when they were written: steps 121 to 160, 80%, 88%,
86% at steps 100, 200, 269; steps 161 to 200, 68%, 98%, 94%; steps 201 to 240, 58%, 78%, 94%; steps 241 to
269, 26%, 80%, 92%. On all 900 programs: untrained 30%; self-play 73% (seed 1's last), 70%, 80%; control
77%, 75%, 73%. On the programs of everyone's first 40 steps every trained model has 89% to 95%.

- **On its own game self-play does keep getting better, and the control cannot follow it there.** Each
  self-play solver is 23 to 32 points above the mean of the control's three final models on its own
  challenger's late programs, none of which it practised (92% against 61%, +30.3 [+24.7, +36.0]; 98%
  against 75%, +22.7 [+18.0, +27.3]; 92% against 60%, +32.3 [+24.7, +39.7]). Seed 1's solver goes on
  improving on them to the end: +28.0 [+20.0, +35.5] from step 100 to 200 and +5.5 [+0.0, +11.0] from 200
  to 269, and on the programs written in its last 29 steps 26%, 80%, 92%.
- **It is one challenger's programs it gets better at, and it gets worse at the others'.** On the other
  two challengers' late programs seed 1's solver falls as it trains: 68% at step 100, 56% at step 200, 48%
  at step 269 (−20.0 [−28.4, −12.0] from step 100), ending 21.5 points [−28.1, −15.1] below the control,
  where at step 100 it was level with it (−1.5 [−8.0, +4.5]). Seed 2's solver at step 200 is 16.7 points
  [−23.1, −10.3] below the control on the other two. Seed 3's is the exception, 5.0 [+0.1, +10.1] above.
- **Summed over all 900 programs the two arms are level** (self-play 70% to 80%, control 73% to 77%).
  Self-play does not add skill at tracing programs; it moves the skill to where its challenger went. That
  fits the benchmarks, where the two arms are level too.
- So the pair specialises. Each challenger drifted to one kind of program (seed 1 long nested loops, seed
  2 one short loop, seed 3 long straight-line code), its solver followed, and nothing in the game pays
  either of them for staying good at anything else. Seed 1's late solver also writes the shortest working
  of any model on every set (519, 448 and 506 tokens against the control's 570 to 1,070).
- One draw of 50 programs a window, each model asked once. Seeds 2 and 3 are asked here at step 200 only;
  their final models are in the next section.

### Self-play's three seeds at the end of their runs (17:21 to 18:02; two runs $15.51, seventeen measurements $2.08)

Seed 2 ran all 300 steps (767 minutes, $7.67). Seed 3 stopped on its 780-minute limit at step 288 ($7.84).
With seed 1's step 269 that is three finished self-play runs. Each final model was asked the fifteen
ladder levels and all of GSM8K, all of BIG-Bench Hard, and the 900 held-out programs of the last section
(`upper-`, `bbh-`, `window-selfplay-s2-300.toml` and `-s3-288.toml`). Five of the 900 had been practised
by their own run's solver since the file was drawn and are left out.

**On the benchmarks self-play does not rise after step 200; it slips.**

| Usual wording, raw score | Step 100 | Step 200 | End | Step 200 to the end |
|---|---:|---:|---:|---:|
| GSM8K, self-play seed 1 (269) | 81.7% | 83.3% | 82.2% | −1.1 [−3.0, +0.8] |
| GSM8K, self-play seed 2 (300) | 79.7% | 84.5% | 83.0% | −1.4 [−3.3, +0.5] |
| GSM8K, self-play seed 3 (288) | 81.8% | 81.8% | 79.5% | −2.4 [−4.4, −0.2] |
| BIG-Bench Hard, seed 1 | 66.9% | 68.9% | 67.9% | −1.0 [−2.0, +0.1] |
| BIG-Bench Hard, seed 2 | 67.3% | 69.4% | 70.2% | +0.8 [−0.2, +1.8] |
| BIG-Bench Hard, seed 3 | 67.8% | 70.0% | 68.2% | −1.7 [−2.8, −0.7] |

The control over the same steps, 200 to 300: GSM8K +2.4 [+0.5, +4.3], −0.4, +0.4; BIG-Bench Hard +1.7,
+0.6, −1.2. At the end the means are GSM8K 81.6% for self-play against 84.8% for the control, and
BIG-Bench Hard 68.8% against 71.4%. Against the better-worded untrained model self-play ends at +4.9,
+5.8 [+3.6, +8.0], +2.2 [−0.2, +4.6] on GSM8K and +5.0, +7.3 [+6.1, +8.5], +5.3 [+4.1, +6.5] on
BIG-Bench Hard. Seed 3's GSM8K is no longer clearly above the untrained model. On the fifteen-level ladder
self-play goes 65.0% to 65.3%, 57.8% to 48.2% (−9.7 [−12.7, −6.5]) and 64.3% to 59.2% (−5.2 [−8.2, −2.2])
from step 200 to the end. The control goes 72.8% to 63.7% (−9.2 [−12.2, −6.3]), 66.8% to 69.5%, 64.3% to
63.2%, so the ladder falls on one control seed too; the means are 57.6% and 65.5% at the end.

**On its own challenger's newest programs every solver keeps improving to the end.** The first file held
nothing written after step 220 by seed 2 or step 200 by seed 3, so a second was drawn: 300 programs the
two challengers wrote after step 200, 50 from each 40 steps, never practised by their own solver
(`configs/duel/programs/selfplay-late.json`, `late-*.toml`, eleven models, 3,000 tokens of room).

| Solver | Seed 2's challenger, steps 201 to 300 (150) | Seed 3's, steps 201 to 288 (150) |
|---|---:|---:|
| Untrained | 2% | 6% |
| Self-play seed 2 at steps 100, 200, 300 | **46%, 69%, 97%** | 14%, 11%, 11% |
| Self-play seed 3 at steps 100, 200, 288 | 55%, 52%, 41% | **47%, 67%, 91%** |
| Self-play seed 1 at step 269 | 37% | 21% |
| Control seeds 1, 2, 3 at step 300 | 63%, 51%, 41% | 47%, 31%, 37% |

- From step 200 to the end the solver gains +28.0 [+20.7, +36.0] (seed 2) and +24.7 [+16.0, +33.3] (seed
  3) on its own challenger's newest programs, and ends +45.8 [+40.0, +51.3] and +52.9 [+46.4, +59.1] above
  the mean of the control's three final models. On the programs of the last window alone: seed 2's steps
  281 to 300, 40%, 60%, 98% against the control's 44%, 32%, 20%; seed 3's steps 281 to 288, 34%, 58%, 88%
  against 48%, 18%, 20%. With seed 1 (26%, 80%, 92% on its last window) that is three seeds of three.
- The challengers kept moving too, each along its own line. Seed 2's, which had settled on one short
  loop, lengthened it again: 75 steps to run in steps 161 to 200, then 88, 116 and 140, still one loop of
  about six statements. Seed 3's went on to longer straight-line code that runs in fewer steps (14
  statements, 22 to 38 steps). Seed 1's kept its nested loops and ran them longer (161, then 233 steps).
  The newer the programs, the worse the control reads them: 72% to 81% on seed 2's of steps 121 to 220 and
  41% to 63% on those after step 200; 56% to 66% on seed 3's of steps 121 to 200 and then 31% to 47%.
- **Every solver got worse at the other two challengers' programs** (the first file, written after step
  120): seed 1's 56% to 48% (−8.0 [−16.0, −0.4]), seed 2's 44% to 40% (−3.7 [−10.7, +3.3]), seed 3's 72% to
  52% (−20.0 [−26.6, −13.1]) from step 200 to the end. They end 21.5, 20.3 and 15.0 points below the
  control's mean on them, each interval clear of zero. Seed 3's solver was the exception at step 200, 5
  points above the control on the others'; by step 288 it is not.
- **Two of three also lost ground on their own challenger's older programs**: seed 2's solver 98% to 94%
  (−4.1 [−8.2, −0.7]) and seed 3's 92% to 82% (−10.2 [−18.4, −2.0]; on its steps 121 to 160, 98% to 74%)
  on those written between step 121 and step 200 or 220. Seed 1's rose, 86% to 92%. Practice is drawn only
  from the 300 newest programs worth practising (`train.pool`), so an old kind is not practised again.
- **Over all 900 programs self-play now ends below the control**: 76% to 73%, 70% to 65% and 80% to 68%
  from step 200 to the end, against the control's 77%, 75%, 73%.

So run for longer, self-play here is a treadmill, not a climb. The pair keeps finding and learning new
programs, and what is new to it is hard for an outsider, but the solver pays for each new kind with the
old ones, and the benchmarks and the fixed ladder go down with them. Two things in the design do it and
both can be changed: one solver answers one challenger, and practice forgets everything but the newest 300
programs. One draw of 50 programs a window and each model asked once, as before; the self-play runs end
at steps 269, 300 and 288, the control's all at 300.

### One solver, three challengers' programs: the mixed-pool control (18:38 on 2026-11-25 to 02:25 on 2026-11-26; three runs $12.98, 24 measurements $3.97, the six-step look $0.25)

The last section names two causes of the narrowing: one solver answers one challenger, and practice
forgets all but the newest 300 programs. This run removes both without any self-play in it, as a cheap
first check: the control's training (`frozen.toml`, 14 programs a step, 8 answers each, 768 tokens, 300
steps), drawn from a pool of 1,380 programs that the three self-play challengers wrote, 60 from each 40
steps of each run, old and new (`configs/duel/programs/mixed-pool.json`, `mixed.toml`). None of the 1,200
programs kept for asking is in the pool, nor any ladder program (checked by key). Three seeds.

What it can show:

- **Can one solver hold all three kinds at once?** Its final models are asked the same 1,200 held-out
  programs. Self-play's solvers end at 91% to 97% on their own challenger's newest and 15 to 22 points
  below the control on the others'; the control has 31% to 63% on the newest.
- **Does breadth carry further on the benchmarks?** GSM8K and BIG-Bench Hard at steps 100, 200 and 300
  against the control's +5.3, +6.8, +7.6 and +5.0, +8.1, +8.5 over the better-worded untrained model. My
  expectation, written before any result: no, because the solver that read programs best at step 200
  (self-play's seed 3) was not the best on either benchmark.

If it holds all three kinds, the loop to build is several challengers for one solver with old programs
kept in practice. If the benchmarks also rise above the control's, breadth is what they wanted.

**The six-step look (18:12 to 18:37, $0.25).** `mixed-probe.toml`: the pool loads, 1,380 of 1,380 taken,
scored in 481 seconds; a step takes 80 seconds, the control's speed. The untrained model with 768 tokens
gets the pool right 14% of the time: 349 programs some of the time, 980 never, 51 always. By the 40 steps
in which they were written it starts at 52% to 55% on each challenger's first window and at 0% to 2% on
the last two. The control's drawing rule gives a never-solved program a weight of 0.05 against 1 for one
solved half the time, which here is two draws a step among 980 programs: a program would wait about 500
steps to be tried again, long after the solver had become able to do it. So `mixed.toml` sets
`train.floor = 0.25`, about five or six draws a step for the never-solved at the start. That is the one
setting besides the pool that differs from the control.

**Step 100 (models saved 21:11 to 21:14; six measurements by 21:55, $1.13).** Level with the control on
both benchmarks, as expected; nothing yet on the question the run is for.

| Gain over the better-worded untrained model, step 100 | Seed 1 | Seed 2 | Seed 3 | Mean |
|---|---|---|---|---|
| GSM8K, mixed pool | +3.9 [+1.6, +6.2] | +3.6 [+1.4, +5.8] | +4.4 [+2.1, +6.6] | +4.0 |
| GSM8K, control | +7.7 | +4.3 | +3.9 | +5.3 |
| GSM8K, self-play | +4.4 | +2.4 | +4.5 | +3.8 |
| BIG-Bench Hard, mixed pool | +5.2 [+4.1, +6.3] | +5.0 [+3.9, +6.2] | +5.1 [+4.0, +6.3] | +5.1 |
| BIG-Bench Hard, control | +5.1 | +4.1 | +5.7 | +5.0 |
| BIG-Bench Hard, self-play | +4.0 | +4.4 | +4.9 | +4.4 |

In the pool itself (each program's figure from the last time it was drawn, so a rough reading): about
1,380 draws in 100 steps, 723 to 751 of the 1,380 programs tried at least once. Of those tried, the ones
the challengers wrote in their first 120 steps went from 36% to 39% right when the pool was scored to 50%
to 61%; those from steps 121 to 200 from 9% to 14% up to 17% to 34%; those written after step 200 from 0%
to 5% up to 1% to 10%. The solver is climbing the three challengers' programs in the order they were
written and has not reached the late ones a third of the way in. One thing to hold against the end
result: it has 300 steps for three challengers' programs, where each self-play solver had about 300 for
one.

**Step 200 (models saved 23:31 to 23:34; six measurements by 00:20 on 2026-11-26, $1.10).** Still inside
the spread of the control's seeds on both benchmarks and not above it; each seed rose from step 100 on
both.

| Gain over the better-worded untrained model, step 200 | Seed 1 | Seed 2 | Seed 3 | Mean |
|---|---|---|---|---|
| GSM8K, mixed pool | +5.2 [+3.0, +7.5] | +5.5 [+3.1, +7.9] | +6.7 [+4.4, +8.9] | +5.8 |
| GSM8K, control | +8.0 | +5.8 | +6.6 | +6.8 |
| GSM8K, self-play | +6.1 | +7.2 | +4.5 | +5.9 |
| BIG-Bench Hard, mixed pool | +7.1 [+5.9, +8.2] | +6.4 [+5.2, +7.6] | +7.1 [+5.9, +8.2] | +6.9 |
| BIG-Bench Hard, control | +9.1 | +5.5 | +9.8 | +8.1 |
| BIG-Bench Hard, self-play | +5.9 | +6.5 | +7.0 | +6.5 |

From step 100 to 200 the mixed-pool seeds moved +1.2 [-0.8, +3.2], +2.0 [+0.0, +3.9] and +2.3 [+0.2,
+4.2] on GSM8K and +1.8 [+0.8, +2.9], +1.4 [+0.3, +2.4] and +1.9 [+0.8, +2.9] on BIG-Bench Hard; on the
fifteen-level ladder 64.3% to 70.0%, 64.8% to 63.7% and 66.5% to 72.8%. In the pool, about 2,770 draws
and 980 to 1,015 of the 1,380 programs tried. Of those tried: written in the first 120 steps, 58% to 69%
right at the last asking; steps 121 to 200, 25% to 62%; after step 200, 1% to 18% (seed 3 highest, 10%
to 18% on each challenger's). The late programs are starting to give but are far from solved with 768
tokens of practice; the held-out measurement at the end allows 3,000.

**The end, step 300 (runs closed 01:52 to 01:57, $4.32, $4.35, $4.31; twelve measurements by 02:25,
$1.74).** Both questions have their answer.

*Can one solver hold all three kinds at once? Yes, up to the programs written by about step 200; on the
newest it is between the control and the specialist.* Share right on the held-out programs (895 of the
900, and the 300 late ones), final models, three seeds each where three are given:

| Programs never practised by any of these models | Mixed pool | Control | Self-play, own challenger | Self-play, the other two | Untrained |
|---|---|---|---|---|---|
| All 895 (self-play's three solvers on all of them: 73%, 65%, 68%) | 84%, 81%, 89% | 77%, 75%, 73% | | | 30% |
| Seed 1's challenger, written after step 120 (200) | 74%, 74%, 86% | 55%, 66%, 63% | 92% | 52%, 48% | 18% |
| Seed 2's challenger, written after step 120 (147) | 93%, 93%, 97% | 81%, 73%, 72% | 94% | 56%, 57% | 10% |
| Seed 3's challenger, written after step 120 (98) | 84%, 73%, 82% | 58%, 56%, 66% | 82% | 35%, 17% | 16% |
| Seed 2's challenger, written after step 200 (150) | 79%, 75%, 93% | 63%, 51%, 41% | 97% | 37%, 41% | 2% |
| Seed 3's challenger, written after step 200 (150) | 40%, 40%, 73% | 47%, 31%, 37% | 91% | 21%, 11% | 6% |

- Over all 895 the mixed-pool solvers are +9.3 points [+7.3, +11.3] above the control (mean against
  mean, question by question); each seed is above it (+8.7 [+5.9, +11.4], +5.8 [+2.9, +8.5], +13.4
  [+10.9, +15.9]). Self-play's own three solvers end below the control on the same programs.
- On each challenger's programs written after step 120 it is +17.0 [+12.2, +22.0], +18.8 [+14.5, +23.6]
  and +19.4 [+12.2, +26.2] above the control, every seed's interval clear of zero, and 28 to 54 points
  above the self-play solvers that answered a different challenger. Against the specialist that answered
  that challenger: level on seed 2's (+0.5 [-3.6, +5.2]) and seed 3's (-2.0 [-9.9, +6.1]), behind on
  seed 1's nested loops (-13.3 [-18.0, -8.3]).
- Nothing old was lost: on each challenger's first 120 steps the mixed-pool solvers have 86% to 91%, 86%
  to 92% and 72% to 84%, the control 80% to 93%, 79% to 91% and 81% to 87% (one blemish: mixed seed 2 on
  seed 3's early programs, -11.1 [-17.3, -4.7] against the control).
- The newest programs are where it stops short. On seed 2's after step 200 it is well above the control
  (+30.9 [+25.3, +36.7]) and 15 below the specialist. On seed 3's, two of the three seeds are level with
  the control (+1.6, +1.6) and one is far above (+34.9 [+27.3, +42.7]); all are far below the specialist
  (-40.2 on the mean). In practice (768 tokens) the programs written after step 200 went from 1% to 10%
  right at step 100 to 1% to 18% at step 200 and 10% to 38% at step 300, still rising when the runs
  ended, as were the early ones (67% to 78%) and the middle ones (40% to 75%). It had 300 steps for
  three challengers' programs where each specialist had about 300 for one, so this reads as not enough
  steps, not as a ceiling; the runs cannot tell the two apart.

*Does breadth carry further on the benchmarks? No, as expected.*

| Gain over the better-worded untrained model, end of the run | Seed 1 | Seed 2 | Seed 3 | Mean |
|---|---|---|---|---|
| GSM8K, mixed pool | +6.5 [+4.2, +8.8] | +7.6 [+5.4, +9.9] | +8.6 [+6.4, +11.0] | +7.6 |
| GSM8K, control | +10.3 | +5.5 | +7.0 | +7.6 |
| GSM8K, self-play | +4.9 | +5.8 | +2.2 | +4.3 |
| BIG-Bench Hard, mixed pool | +7.8 [+6.6, +8.9] | +6.7 [+5.4, +7.9] | +8.8 [+7.6, +9.9] | +7.8 |
| BIG-Bench Hard, control | +10.8 | +6.1 | +8.6 | +8.5 |
| BIG-Bench Hard, self-play | +5.0 | +7.3 | +5.3 | +5.9 |

GSM8K 83.8%, 84.8%, 85.9% (the control's mean is 84.8%, the same); BIG-Bench Hard 70.7%, 69.6%, 71.7%
(control 71.4%). From step 200 to 300 the mixed-pool seeds moved +1.4 [-0.5, +3.3], +2.0 [+0.1, +3.9]
and +2.0 [+0.2, +3.9] on GSM8K and +0.7 [-0.4, +1.7], +0.3 [-0.8, +1.4] and +1.7 [+0.7, +2.7] on
BIG-Bench Hard. On GSM8K every seed rose in both hundreds of steps (81.2, 82.4, 83.8; 80.8, 82.8, 84.8;
81.7, 83.9, 85.9), where the control's seeds moved +2.4, -0.4, +0.4 from 200 to 300 and self-play's all
fell. That is a lead on how long the gain lasts, not a result: the arms' intervals overlap, and it would
take runs past step 300 to tell. On the fifteen-level ladder (written by hand, levels 11 to 15 two to
four times longer than anything practised) the mixed-pool models end at 65.8%, 60.8% and 62.8%, down
from 70.0%, 63.7% and 72.8% at step 200, most of the fall in levels 9 to 13; the control ends at 63.7%,
69.5% and 63.2%. Neither pool reaches those levels.

**What it settles.** The narrowing of self-play was the design, not the task. One solver given every
challenger's programs, with old ones kept in practice, reads all three kinds, keeps the old kinds, and
is above the control on programs it never saw by 9 points. The gain on the two public benchmarks is the
same +7 to +8 points whichever pool the practice is drawn from: a hand-written pool, three challengers'
programs, or (less, and slipping) a challenger of its own. So in this environment the benchmarks are
moved by practising written, checked working at all, and nothing measured here shows the adapting
challenger adding to them. What the mixed pool cannot say is what happens when its programs keep
coming: it is a fixed file. The loop that follows from it is several challengers for one solver, old
programs kept in practice, run past the point where a fixed pool stops giving.

### Which BIG-Bench Hard tasks moved (03:40 on 2026-11-26; read from the saved answers, no cost)

Final models against the better-worded untrained model, by task, points, mean of three seeds: control,
mixed pool, self-play.

| Task | Untrained right (answers that finish) | Control | Mixed pool | Self-play |
|---|---|---:|---:|---:|
| logical_deduction_seven_objects | 37% (45%) | +28.8 | +28.7 | +23.1 |
| formal_fallacies | 63% (79%) | +26.7 | +21.7 | +17.7 |
| temporal_sequences | 63% (78%) | +26.1 | +24.7 | +13.7 |
| word_sorting | 22% (95%) | +23.9 | +19.6 | +6.9 |
| logical_deduction_five_objects | 67% (79%) | +12.7 | +11.7 | +8.0 |
| date_understanding | 58% (71%) | +12.4 | +12.9 | +10.4 |
| tracking_shuffled_objects_three_objects | 82% (92%) | +11.9 | +11.2 | +12.5 |
| geometric_shapes | 39% (71%) | +9.7 | +12.0 | +18.1 |
| boolean_expressions | 76% (98%) | +0.8 | +3.5 | -2.7 |
| dyck_languages | 2% (32%) | +0.5 | +2.3 | +2.5 |
| multistep_arithmetic_two | 97% (100%) | +0.7 | -0.3 | +0.8 |
| navigate | 86% (99%) | -1.1 | +0.5 | -0.3 |
| tracking_shuffled_objects_five_objects | 94% (95%) | -2.0 | -3.2 | -5.5 |
| tracking_shuffled_objects_seven_objects | 86% (92%) | -2.0 | -1.9 | -9.9 |

The other thirteen tasks moved +1 to +10 in the control (the largest: hyperbaton +10.4, salient
translation errors +7.9, web of lies +7.1, causal judgement +7.1; the smallest: sports understanding
+1.3, snarks +3.2). The gain is not spread evenly: four tasks about holding an order or a chain of
conditions straight carry +24 to +29 each, and tasks that are already near the top, or that need facts
(sports, films), or a stack (Dyck words), do not move. The two pools agree task by task. Of the 1,185
answers newly right in the control's seed 1, 444 are to questions where the untrained model's answer had
not finished in its 1,800 tokens (387 of 1,011 for the mixed pool's seed 1): about three in eight of the
newly right answers are the model reaching a conclusion at all, the rest are answers that finished
before and were wrong.

## Limits

- The ladder's levels are my guess at difficulty. Nothing says level 9 is harder for a model than level 7
  until a model has been measured on them.
- The ladder shares its language and its prompt with training. It is "programs the model never trained
  on, by another author", not another task.
- 4p(1−p) pays for programs solved half the time by the solver as it is now. A challenger could meet that
  with programs that are hard for a dull reason (awkward arithmetic) instead of a deep one. The cap on
  written numbers is the only guard.
- An answer has 768 tokens in the full runs (512 in the probe). A long trace that runs out of room counts
  as wrong, and by step 100 that, not skill, is what holds the top two ladder levels down.
- Training makes answers longer, and not only where length helps: on questions that want a quick
  judgement the trained model now works at length and sometimes never concludes (BIG-Bench Hard, Results).
  Nothing in the training rewards a short answer.
- The same model asked on two rented machines does not give the same answers, even at its single most
  likely answer with a fixed seed: the control's three runs start from 60.8%, 59.5% and 59.8% on the
  ladder and 66.8%, 67.9% and 67.0% on the battery, all for the one untrained model (the three self-play
  runs happen to agree with each other exactly, 62.0% and 66.0%). So every comparison between two
  measurements carries about a point of machine-to-machine difference that the intervals do not include.
  It does not touch gains of +5 to +12; it does matter for the difference between the arms.
- The generated battery was written by me for the betting games. The public benchmarks (GSM8K, BIG-Bench
  Hard) are the figures to quote. They have been asked of all three seeds of all three arms at steps 100
  and 200 and at the end of each run (the control's and the mixed pool's at step 300, self-play's at
  steps 269, 300 and 288).
- The mixed pool is a fixed file drawn from three finished runs, and its three seeds share that file:
  they differ only in the training's own randomness. Its held-out programs are other programs by the
  same three challengers, so "holds all three kinds" is about unseen programs of kinds it practised, not
  about a fourth challenger. No run has gone past step 300, so nothing here says how long any arm keeps
  gaining.
- The untrained model is asked once per wording, on one rented machine each. The better-worded baseline
  (77.3% on GSM8K) is one measurement per wording, two wordings agreeing.
