# Environments to investigate next

Ideas noted on 2026-11-20. None of these is built. The order-book game
(`selfplay/arena/orderbook_v3.py`, trained with `selfplay/orderbook_lab`) is the
only working environment; finish its first experiments before starting these.

## When self-play is worth it

If reality can grade an answer directly (for example a forecast scored against
what happened after the model's knowledge cutoff), build a standalone
environment with a ground-truth grader. A second model adds nothing.

Self-play is worth it when the other model changes the task: it is the
opponent, or it writes the problems. The two ideas below are the second kind.
In both, one model plants something and the other has to find it, so the
planted item is the ground truth and scoring is automatic.

## 1. Fraud versus detection

- **Writer:** produces a set of transaction histories or expense claims, some
  containing fraud it has hidden, and declares which records are fraudulent
  and why.
- **Detector:** sees only the records and flags the ones it believes are
  fraudulent.
- **Reward:** zero-sum on detection. The detector scores for correct flags and
  loses for false alarms; the writer scores when planted fraud is missed.

Open questions to settle before building:

- **Validity check.** The writer must not win by declaring fraud that is not
  really in the record, or by producing records no real business would have.
  Something independent has to confirm that the declared fraud is present and
  that the clean records are clean. A rule-based checker over structured
  records is the safest start (fraud types defined as checkable properties,
  such as a duplicated invoice, a split payment just under an approval limit,
  or a vendor that shares bank details with an employee).
- **Realism.** Start from a generator of ordinary structured records and let
  the writer edit them, so the clean background does not drift.
- **Base rate.** Fix how many records are fraudulent per batch, or the
  detector learns the rate instead of the signs.

## 2. Analyst versus auditor

- **Planter:** takes a correct financial model or report and introduces one
  known error (a wrong discount rate, double-counted revenue, a mismatched
  period, a broken sum), and records where it is.
- **Auditor:** receives the altered document and has to locate and name the
  error.
- **Reward:** the auditor scores for finding the planted error; the planter
  scores when it is missed.

This is the closer fit for financial-analyst work and the easier one to check.

Open questions to settle before building:

- **Source of correct documents.** Generated spreadsheets with formulas that
  can be recomputed are the simplest start: an error is then anything that
  changes a recomputed total, which a script can verify.
- **The error must matter.** Require that the planted error changes a headline
  number by more than some threshold, so the planter cannot win with changes
  nobody could be expected to notice.
- **Exactly one error.** Verify the altered document differs from the original
  only where the planter says it does.
- **Scripted baselines.** As with the order book's `hold`, `random` and
  `signal` bots, write a scripted planter and a scripted auditor first. They
  give a reference score and a fixed-opponent control arm.

## Also noted

- **Forecasts traded in the order book.** Keep the existing order book, but
  make the settlement value a real outcome from after the knowledge cutoff and
  give each seat different documents as its private signal. Profit then
  rewards being right, judging confidence, and reading other traders' orders.
  This is a modest change to `orderbook_v3`, where the signal and settlement
  value are currently synthetic.
- **Question writer versus forecaster.** One model writes forecast questions
  that resolve after the cutoff and is rewarded when they are resolvable and
  the forecaster gets them wrong.
- **Negotiation and auctions.** Loan terms, acquisition prices, bond auctions:
  each side has private limits and the reward is the surplus captured.
- **Debate with a judge** was considered and set aside: without a real outcome
  behind the judge, models learn to persuade, not to be correct.

## What to reuse

The lab trainer's pieces are not specific to the order book: fixed evaluation
panels compared with paired intervals, seats played by frozen earlier
snapshots, a scripted-opponent control arm, and several seeds per result. A new
environment should plug into those and not grow its own trainer.
