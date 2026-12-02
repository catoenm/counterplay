# Does targeted practice help at different starting strengths?

This RunPod experiment uses Qwen/Qwen3.5-2B throughout. All GPU runs for this comparison have a combined quoted ceiling of $58.50, including the checkpoint calibration run. The previous six-step probe is outside this comparison.

## Starting checkpoints

Use the unmodified model as the anchor. Produce four candidate adapters in one 160-step random-game self-play trajectory at steps 40, 80, 120 and 160 (seed 4901). No named games are measured in this trajectory. At each checkpoint, measure two disjoint sets of twelve kit games, each balanced across six rule types. Rank by average normalized payoff against the solver on the first set. Among triples containing the anchor, choose the one maximizing the smaller adjacent gap on this set. Break ties by the larger total gap, then earlier steps. Freeze the identities before looking at the second set.

Confirm the order on the second set. Use a paired game bootstrap within rule type (20,000 draws, seed 8101) and a one-sided 97.5% lower bound for each adjacent gap. Call them three demonstrated skill levels only if both lower bounds exceed zero. Otherwise compare the three checkpoint identities and describe the strength evidence as inconclusive. The base pair can start immediately because its identity is fixed under every selection.

## Paired practice

Each starting checkpoint gets two arms of 96 updates, three paired training seeds per arm. The seed sets are 5101–5103 for base, 5201–5203 and 5301–5303 for the selected adapters in chronological order. Within a checkpoint and seed the arms get identical six-game menus. Each menu has one fresh example of each rule type. Both players train against their own current play, with 24 decision prompts and eight generations per prompt at every step (18,432 generations per run). This matches sampling opportunities; generated tokens and elapsed time can differ.

Both arms take identical-size, gradient-free diagnostic readings at steps 0, 24, 48 and 72 on a separate set of twelve practice games. The targeted selector draws from the two most exploitable rule types 75% of the time, otherwise uniformly from all six. The random selector always draws uniformly from the six. Both use the same prompt, reward, optimizer, and model settings. No evaluation scores enter the selector. The practice menus exclude every calibration-training game and all fixed panels. No exact named game or defining held-out structure appears in training. These are experiment holdouts; the pretrained model's original corpus is unknown.

## Outcomes

Use the base and step-96 readings only. The main quantity per game is the change in expected payoff against the fixed solver, averaged across seats in normalized units. Report both the change for each arm and the paired targeted-minus-random difference for each training seed. Higher is better. Report Kuhn poker, Leduc poker, and small liar's dice separately. Show the mean of the twelve untouched kit games as the within-family endpoint. Also report exploitability, legal-answer rates, and returns with a uniform legal fallback for invalid replies. The primary strategy follows the existing kit estimator (legal replies with a half-count per action).

With three training seeds the individual paired differences matter. Report a consistent direction as descriptive evidence, retaining uncertainty when the seeds disagree. Keep incomplete pairs out of the matched 96-step comparison and identify them. Any comparison across levels is conditional on the three checkpoints from this one model lineage.
