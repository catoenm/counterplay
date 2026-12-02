"""Learning the exchange game one decision at a time, with an established RL trainer.

    python -m selfplay.exchange_grpo run configs/grpo/smoke-qwen35-2b.toml --seed 1

A situation from a game is given to the model several times; each answer is
scored by replaying the game from that exact point (selfplay/exchange_lab/decisions.py);
and Hugging Face TRL's GRPO trainer pushes the model toward the answers that
scored above the others. Text generation runs on vLLM. The game, the prompt,
the order format, the evaluation panels and the scripted strategies are the
exchange lab's own.

A run has three stages: score the starting model on the development panel
through a vLLM server, train, then score the trained adapter the same way.
See docs/exchange.md.
"""
