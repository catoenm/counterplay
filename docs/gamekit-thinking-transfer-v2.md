# Thinking through a move in poker and liar’s dice

This follow-up asks how the saved checkpoints play when they can finish reasoning before choosing a move. The first evaluation allowed 2,048 output tokens per decision in both modes. With thinking enabled, 89.1% of replies reached that limit. [First evaluation results](../runs/gamekit-thinking-transfer-v1/results.md)

## Generation

Run both modes with native end-of-answer stopping. Give each request the space left after its prompt in the model context that fits on the worker. Record that context for each checkpoint, together with the token count and finish reason for every draw. Count a response that exhausts the context as truncated, even if its reasoning mentions a legal move. Only a completed final answer can supply a move. Wall-clock and spending limits apply to the whole job. [vLLM request handling](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/engine/input_processor.py)

## Comparison

Use the same five checkpoints, poker and dice variants, positions, draw seeds, sampling settings, payoff calculations and paired uncertainty estimates as the first evaluation. Report how often each mode completes a legal move, its payoff against the fixed opponent, and its actual token use and generation time. Within each mode, if the checkpoints in a comparison had different context sizes and any reply in that comparison exhausted its context, report their payoff differences as descriptive. [Panel and scoring method](gamekit-thinking-transfer.md)

Store the follow-up under `runs/gamekit-thinking-transfer-v2`. It measures completion and payoff under the revised generation policy on a previously evaluated panel. Keep its results separate from the original equal-budget comparison.
