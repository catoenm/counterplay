# Order-book lab: how much profit the game holds

Measured on 2026-11-22 with `scripts/orderbook_lab_ceiling.py`. CPU only: no model,
nothing rented.

## Question

On the final panel the signal bot earns +29.84 per game and the best trained policy
so far earns +34.77 (`rl-fixed-small-cont`, see [orderbook-lab.md](orderbook-lab.md)).
Is that close to the most this game pays, or far below it? If it were close, the
environment could not show large gains whatever the training method.

## Answer

Far below. A scripted planner that knows the hidden value and how every trader
behaves, but not how chance will fall, earns +52.29 per game. One that also knows
how chance will fall earns +92.84. Knowing the hidden value alone adds almost
nothing: the limit is how a trader places orders, not what it knows about the value.

## The traders

Each plays one seat against three signal bots or three random traders on the lab's
final panel: 32 scenario families, 256 games, 32 rounds, the same games and random
streams as `selfplay.orderbook_lab.game.evaluate`.

| Trader | Hidden value | How every trader behaves, private beliefs included | Other seats' choices this round, and future luck |
|---|---|---|---|
| Signal bot | no (noisy signal) | no | no |
| Rule with the true value | yes | no | no |
| Planner without luck | yes | yes | no |
| All-knowing planner | yes | yes | yes |

- **Rule with the true value.** The signal bot's rule, with the true value in place
  of its private signal.
- **Planners.** At each decision the planner tries every legal action on a copy of
  the game, plays the copy to the end with the rule above, and takes the action whose
  copy ends richest. It leaves the rule only when another action ends strictly richer.
- **Without luck.** In the copies, the order of events from the current round on is
  reshuffled and the random traders draw from fresh streams, so the planner cannot
  place an order because it knows a random trader is about to hit it. Each action is
  scored by its average over three such futures.

## Results

Profit per game on the final panel. Intervals are 95%, from resampling the 32
scenario families.

| Trader | Profit | vs signal bots | vs random traders | Units filled | Minus signal bot |
|---|---|---|---|---|---|
| Signal bot | +29.84 | +20.76 | +38.92 | 11.2 | |
| Rule with the true value | +30.81 | +20.92 | +40.70 | 11.5 | +0.97 (−2.48 to +4.55) |
| Trained policy, `rl-fixed-small-cont` | +34.77 | +24.55 | +44.99 | 10.7 | +4.93 (+2.18 to +7.95) |
| Planner without luck | +52.29 | +45.66 | +58.91 | 25.5 | +22.45 (+15.97 to +29.63) |
| All-knowing planner | +92.84 | +63.47 | +122.22 | 24.9 | +63.00 (+53.00 to +73.75) |

Against the trained policy, the planner without luck is +17.52 ahead (+10.27 to
+25.04; ahead in 26 of 32 families) and the all-knowing planner +58.07 ahead
(+48.42 to +68.71; 32 of 32).

Per game, the planner without luck ranges from −6 to +216 (median +43) and the
all-knowing planner from +21 to +284 (median +80).

Changing the rule's one free setting, the weight on an order that would rest in the
book instead of trading at once, moves it little:

| Weight on resting orders | Profit | Minus signal bot |
|---|---|---|
| 0 (only takes what trades at once) | +31.52 | +1.68 (−1.96 to +5.15) |
| 0.1 (the bot's setting) | +30.81 | +0.97 (−2.48 to +4.55) |
| 0.5 | +30.69 | +0.85 (−3.15 to +4.83) |
| 1 or 3 | +27.50 | −2.34 (−5.83 to +1.23) |

Never cancelling gives results identical to the bot's setting.

## How to read it

- **The hidden value is not the limit.** With the true value the bot's rule gains
  about +1, inside the noise. The trained policy, which sees only the noisy signal,
  already beats that value-seeing rule.
- **Both planner figures are floors for what they know, not maxima.** The planner
  improves on one rule one decision at a time. A deeper search could find more.
- **The figure without luck is conservative.** Three futures per action make noisy
  averages: this planner did worse than the plain rule in 55 of 256 games, where the
  all-knowing planner never did.
- **Both planners know more than a real trader.** They simulate every background
  trader exactly, private beliefs and budgets included. A real trader has to infer
  those from the book.
- **A practical ceiling is therefore not measured.** It lies above +34.77, which a
  trained policy has reached, and a rough guess from these two planners is around +50.

## What the planner does differently

Counted on the planner without luck, whose changes cannot come from knowing luck.
It changes 21.0 of 32 decisions per game.

- **It trades more.** 25.5 units per game against 11.5 for the rule. A seat starts
  with 600 cash and 4 units and cannot borrow, so this is the same small stake going
  round several times.
- **It waits for better prices.** 4.1 times per game it replaces an order that would
  trade at once with one on the same side that rests at a better price. 2.9 times per
  game it holds instead of acting.
- **It often trades on the losing side of the value.** 6.5 times per game it chooses
  to buy above the hidden value or sell below it. Such a trade loses against
  settlement, so any gain has to come from later trades it sets up, for example by
  moving the prices that background traders react to. Some of these choices will be
  noise from the three-future averages. The two were not separated.

## Who pays

Profit per game by the kind of trader on the other side of each fill, marked at
the settlement value. The six background kinds are scripted; two of each sit in
every game.

| Other side | Signal bot | Rule with the true value | Planner without luck | All-knowing planner |
|---|---|---|---|---|
| Momentum traders | +9.73 | +9.69 | +19.87 | +36.52 |
| Market makers | +7.08 | +7.48 | +12.73 | +21.89 |
| Scheduled buyers | +4.99 | +3.89 | +14.12 | +16.11 |
| Urgent sellers | +1.00 | +1.53 | −0.03 | +2.83 |
| Value traders | +1.07 | +2.11 | −1.04 | +0.45 |
| Patient buyers | +0.23 | +0.36 | −0.45 | +0.01 |
| The other three seats | +5.74 | +5.75 | +7.08 | +15.04 |
| **Total** | **+29.84** | **+30.81** | **+52.29** | **+92.84** |

- **The extra profit comes from three scripted kinds.** Of the +21.5 the planner
  without luck earns over the rule, momentum traders pay +10.2, scheduled buyers
  +10.2 and market makers +5.3. Momentum traders buy or sell after the last trades
  trend one way, and scheduled buyers buy at the ask on a timetable whatever the
  price, so both can be led. This fits the planner's trades on the losing side of
  the value being set-ups, but it does not prove it.
- **Capable seats pay nothing extra.** Against three signal bots the planners take
  −2.2 (without luck) and −1.0 (all-knowing) per game from the other seats: all of
  their profit there comes from background traders. Against three random traders
  they take +16.4 and +31.1 from the seats.

## Checks

- The numbers above come from the script as saved. They equal, game for game, an
  earlier run of the same logic from separate scratch files.
- Every run first replays the signal bot through the script's own game loop and
  stops unless it equals the lab's signal bot family by family. It did: +29.84 over
  256 games.
- The all-knowing run checks that a copy of the game behaves like the game: at the
  first decision, the simulated ending of the rule's own action equals what the rule
  really earned. True in all 256 games.

## Limits

- One panel and one setting: the final panel, the training regime, 32-round games.
- The comparison with a trained policy rests on one training run.
- One base rule, one step of lookahead, three futures.
- Profit here is against scripted opponents. Nothing in this check says whether
  playing against copies of itself would teach a policy any of this.

## Rerun

```sh
# The rule with the true value, and its variants (about 3 minutes)
.venv/bin/python scripts/orderbook_lab_ceiling.py rules

# All-knowing planner (about 7 minutes on 8 cores)
.venv/bin/python scripts/orderbook_lab_ceiling.py plan

# Planner without luck (about 25 minutes on 10 cores)
.venv/bin/python scripts/orderbook_lab_ceiling.py plan --futures 3 --workers 10
```

Results are deterministic and are written to `runs/lab/ceiling/`, which is not in
git. `--families 2` runs the first two scenario families only, for a quick look.
