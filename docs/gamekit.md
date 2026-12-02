# The game kit: self-play on games put together from parts

Asked for by the user on 2026-11-27: "Maybe we need to build a configurable game. A set of rules, players,
etc. Build a modular system where you can put together a game of any kind. Play on this and expect gains in
poker, liar's dice, etc."

The claim to test: **a model that keeps playing games it has never seen, each assembled from a kit of parts,
gets better at known games that were kept out of training.** The earlier card games failed this in a
specific way (`docs/poker.md`): self-play on one game, even with new numbers at every table, taught a
direct rule from the card to the action, which carried in part to the same game in other words and not at
all to Kuhn or Leduc. The kit's bet is that when the rules themselves change from game to game, the only
thing worth learning is how to read rules and work out a holding's strength and a wager's price.

Code in `selfplay/gamekit/`, tests in `tests/test_gamekit.py`, configs in `configs/gamekit/`, runs in
`runs/gamekit/`.

## The parts (`spec.py`)

A game is something dealt, phases played in order and, when it ends in a betting round, a rule for who
wins. Two players, zero sum. Every move is public; what is hidden is what each player holds.

| Part | What it is | What can vary |
|---|---|---|
| `Source` | What is dealt: a deck or dice | The numbers (or letters) on the cards, copies of each, dice instead of a deck, one or two held |
| `Bet` | A betting round: check or bet, then fold, call or raise | The size of a bet, how many raises |
| `Reveal` | One more card or die, shown to both | Where it comes in the order of play |
| `Claims` | A ladder of claims about everything hidden; raise the claim or challenge it | What is claimed (the total, the highest number, how many show a face), which claims are allowed, the stake, whether it grows with each claim |
| `Showdown` | Who wins when the betting ends without a fold | Higher wins, lower wins, closest to a number wins, one card is wild, a pair with the public card wins |
| ante, skin | What each puts in first; the words the rules are told in | Three vocabularies (cards and chips, tiles and coins, tokens and points), each with its own words for the moves |

Known games are assemblies of the same parts (`named.py`):

```python
Game(Source((1, 2, 3), names=("Q", "K", "A")), (Bet(1),), Showdown("high"))                             # Kuhn poker
Game(Source((1, 2, 3), names=("Q", "K", "A"), copies=2), (Bet(2, 2), Reveal(), Bet(4, 2)), Showdown("pair"))   # Leduc hold'em
Game(Source((1, 2, 3), copies=0), (Claims("count", ((1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3))),), ante=0)   # liar's dice
```

`engine.py` plays any such game as a tree that can be walked exhaustively, `solve.py` answers exactly what
a strategy wins, how exploitable it is and what each action is worth (the scores for training), and
`text.py` writes the rules and a decision point as a prompt from the parts. Checks: Kuhn and both Leducs
built from parts give the same decision points, exploitability and action values as the tested poker code,
to nine places; the solver finds Kuhn's known value; the best reply equals the best of all 216 pure replies
tried one by one in a small claims game.

**What the kit does not do yet.** Two players only (exact scoring needs two-player zero sum). Hidden
holdings, bets and claims only: no boards, no moves that change what is held, no simultaneous moves. New
parts go in `spec.py` and `engine.py`; the solver, the prompts and the trainer follow from them.

## The training games (`family.py`)

Every training step is a new random game of one of two shapes:

- **A betting game:** a deal, one betting round, and a deciding rule that changes from game to game.
- **A claims game:** a deal and a ladder of three or four claims, about the total or the highest number.

A training game, as the model sees one decision point:

```text
You are playing a two-player game for points. The pouch has 6 tokens, numbered 43, 44 and 83, two of each. Each player puts 2 points in the pool and gets one token that only they can see. There is one round of moves. A boost adds 2 points beyond matching what the other player has put in, and at most 2 boosts can be made in the round. At the end the token closest to 76 wins the pool, whether it is above or below 76; tokens equally close split it. On your turn: QUIT gives up the pool (only when there is a boost to you), STAY matches the boost to you or stays when there is none, BOOST makes a boost.

Your token: 43. You act second.
So far: the other player boosted.
The pool holds 6 points, 2 of them yours. It costs you 2 to stay in.
Think it through briefly, in a few sentences. Then finish with a line of the form "Action: X", where X is QUIT, STAY or BOOST.
```

**Kept out of training,** so the named games are tests: Kuhn poker's exact game (three cards, one of each,
higher wins, bet equal to the ante), poker's card names, a second betting round, a public card, and claims
that count how many dice show a face. So Kuhn tests the same structure in its classic words, liar's dice
tests a claim never trained on, and Leduc tests two parts (second round, public card and pairs) never
trained on at all.

A game has at most 24 decision points, because a training step covers all of them (8 answers each).

## How it learns and is measured (`run.py`)

The method of the stakes game (`selfplay/poker/reason.py`), for any kit game. At each step the model writes
8 reasoned answers at every decision point of that step's game. Its strategy at the game is read from those
answers, and each answer is scored by the exact value of its action against that strategy (self-play) or
against random play (the control, `configs/gamekit/fixed.toml`). Scores are in units, half the most a
player can lose in the game, so no game outweighs another.

Measured before training, every 30 steps and at the end, exactly for the strategy as read:

1. **Twelve fixed games from the kit,** two of each kind, never trained on.
2. **The named games,** every 100 steps: Kuhn, liar's dice (one die each, three faces), Leduc with one
   raise, Leduc. Kuhn and Leduc are asked in the exact words of the earlier poker runs, so the figures
   compare with `docs/poker.md` (untrained 0.62 and 0.69 of random play's exploitability; the stakes-game
   models no better).

The figure quoted is exploitability as a share of random play's in the same game: 1.00 is as exploitable
as random play, 0 is unexploitable.

## The free check (`scripts/gamekit_signal.py`, 2026-11-27, no cost)

Exact figures for 200 games drawn as training draws them (seed 1), in units:

| Kind | Games | Random play exploitable for | Solver | "Always the bold move" | "Always the mild move" | Plays as if higher won |
|---|---:|---:|---:|---:|---:|---:|
| bet, higher wins | 36 | 0.40 | 0.003 | 0.33 | 0.34 | |
| bet, lower wins | 16 | 0.38 | 0.005 | 0.29 | 0.34 | 0.83 |
| bet, closest to a number | 16 | 0.40 | 0.004 | 0.25 | 0.32 | 0.41 |
| bet, wild card | 21 | 0.42 | 0.003 | 0.23 | 0.31 | 0.31 |
| claims, highest | 43 | 0.79 | 0.017 | 0.79 | 1.19 | |
| claims, total | 68 | 0.85 | 0.020 | 1.06 | 1.35 | |

- **There is something to learn in every kind:** random play is far from the solver everywhere, and the
  solver's play depends strongly on the holding (its chance of an action differs by 0.81 to 0.91 between
  holdings, averaged over histories). 2 of 200 games give little to learn.
- **No rule of thumb wins:** playing the same way whatever is held is exploitable for 0.23 to 1.35 units.
  The best habit in betting games, always betting, gets to about 0.6 to 0.8 of random play. In claims games
  the best habit (challenge whenever allowed) gets to 0.91 of random play when the claims are about the
  total, and none beats random play when they are about the highest number.
- **The rule has to be read:** a player who has learned "a high number is strong" is twice as exploitable
  as random play when the lower card wins, and no better than random play when the closest wins.
- A second draw (300 games, seed 2) gives the same figures for random play (0.37 to 0.45 and 0.81 to 0.85),
  the solver and the dependence on the holding.

What this check cannot say: whether the model learns a way of playing that carries from one game to the
next, and whether that carries to the named games. Those need the GPU runs.

## The probe (2026-11-27 18:33, one A40, 35 minutes, $0.35; `runs/gamekit/probe-s1`)

Six training steps of `configs/gamekit/probe.toml`, measured before and after, to see where the untrained
Qwen3.5-2B starts and what a run costs. Six steps change nothing, so the second measurement is a second
reading of the same model.

| Game | Exploitable for, as a share of random play's (two readings) | Loses to the solver, units a game (two readings) | Answers that finish | Name a legal move |
|---|---:|---:|---:|---:|
| The twelve fixed kit games | 0.95, 0.96 | 0.370, 0.365 | 86% | 75% |
| Kuhn | 0.66, 0.79 | 0.163, 0.179 | 93% | 85% |
| Liar's dice | 1.09, 1.07 | 1.089, 1.071 | 84% | 75% |
| Leduc, one raise | 0.98, 0.97 | 0.229, 0.222 | 94% | 87% |
| Leduc | 0.73, 0.68 | 0.111, 0.103 | 92% | 88% |

- **The untrained model has everything to learn at the kit's games:** as exploitable as random play, and
  it loses 0.37 units a game to the solver (a unit is half the most a player can lose). By kind: claims
  games are its worst (0.85 to 1.24 of random play; it loses 0.6 to 1.1 units a game), betting games run
  from 0.62 to 1.27.
- **The named games have room too.** At liar's dice it is worse than random play and loses more than a unit
  a game, which is more than half a chip of the one chip at stake. Kuhn and Leduc start where the earlier
  poker measurements put them (0.62 and 0.69 there).
- **Quote losses to the solver, not the share.** Two readings of the same model differ by up to 0.13 in the
  share at Kuhn (12 decision points, 16 answers each) and by at most 0.02 in losses to the solver, which
  sampling does not bias. After the probe, small named games are read from at least 768 answers
  (`measure.named_answers`), 64 a decision point at Kuhn.
- **A flaw of mine in the rules text, fixed after the probe.** Of 256 kept replies at the kit games, 179
  named a legal move, 35 an illegal one, 32 ran out of room and 10 gave no "Action:" line. 17 of the 35
  illegal ones were "WAIT", in the tile vocabulary, whose rules said MATCH "waits when there is none". The
  rules now say "passes", and PASS and WAIT are read as MATCH. So the kit-game figures above are slightly
  worse than a later run's will be at step 0; the named games do not use that vocabulary. The other
  illegal answers are real mistakes (a move not on offer, a claim lower than the last).
- **Cost:** a training step of 192 answers takes 85 seconds and a full measurement (14,400 answers) 527
  seconds. A 300-step run with the fixed games every 30 steps and the named games every 100 comes to about
  8.4 hours, about $5 on an A40 (my estimate).

## Prior work (a search by a subagent on 2026-11-27; I read none of the papers myself)

Three papers were found and their abstract pages confirmed to exist; details beyond the abstracts are the
subagent's reading and unchecked.

- MARSHAL (arXiv 2510.15414): self-play on a few fixed games with Qwen3-4B; the abstract reports gains of
  up to 28.7% at held-out games. The subagent's reading is that these include Leduc after training on Kuhn.
- GameSmith (arXiv 2610.13995): a model writes game variants inside fixed templates, a Qwen3-4B base model
  is distilled from a larger teacher and then trained by self-play on them, measured on reasoning
  benchmarks; transfer grows with the number of game families.
- GENSTRAT (arXiv 2605.23238): a generator of two-player betting games used to evaluate models, not train
  them.

What looked open: self-play on a family assembled from rule parts, a new game every step, measured by
exact play at named games outside the family, on a 2B model without a teacher.

## Run

```bash
.venv/bin/python -m selfplay.gamekit games                 # the fixed and named games (no model)
.venv/bin/python -m selfplay.gamekit show liars-dice --point 40
.venv/bin/python scripts/gamekit_signal.py --games 200     # the free check
.venv-trl/bin/python -m unittest tests.test_gamekit        # 16 tests, toy training included
```
