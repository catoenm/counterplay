"""Command line for the exchange lab.

    python -m selfplay.exchange_lab run CONFIG.toml --seed 1
    python -m selfplay.exchange_lab strategies CONFIG.toml
    python -m selfplay.exchange_lab endpoint CONFIG.toml --url http://127.0.0.1:8000/v1 --model NAME --thinking
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import config


def _config_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("config", type=Path, help="TOML experiment file")
    parser.add_argument("--set", action="append", default=[], metavar="section.key=value",
                        help="override one setting (repeatable), e.g. --set train.updates=8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m selfplay.exchange_lab", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="train and evaluate one experiment")
    _config_arguments(run)
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--out", type=Path, help="output folder (default runs/exchange/<config name>-s<seed>)")
    run.add_argument("--resume", action="store_true", help="continue an interrupted run in --out")
    strategies = commands.add_parser("strategies", help="score the scripted strategies on the evaluation panels (no model)")
    _config_arguments(strategies)
    endpoint = commands.add_parser("endpoint", help="score a model served by an OpenAI-compatible server (no torch here)")
    _config_arguments(endpoint)
    endpoint.add_argument("--url", required=True, help="server base URL, e.g. http://127.0.0.1:8000/v1")
    endpoint.add_argument("--model", required=True, help="the model or adapter name the server knows")
    endpoint.add_argument("--panel", choices=("dev", "final"), default="dev")
    endpoint.add_argument("--thinking", action="store_true", help="let the model reason before its orders")
    endpoint.add_argument("--max-tokens", type=int, default=512)
    endpoint.add_argument("--temperature", type=float, default=0.0)
    endpoint.add_argument("--concurrency", type=int, default=64)
    endpoint.add_argument("--out", type=Path, help="write the full result here as JSON")
    args = parser.parse_args(argv)

    cfg = config.load(args.config, args.set)
    if args.command == "run":
        from .train import run as run_experiment   # imports torch only when training
        out = args.out or Path("runs/exchange") / f"{args.config.stem}-s{args.seed}"
        run_experiment(cfg, args.seed, out, resume=args.resume)
    elif args.command == "endpoint":
        from . import game
        from .remote import endpoint_actor
        actor = endpoint_actor(args.url, args.model, thinking=args.thinking, max_tokens=args.max_tokens,
                               temperature=args.temperature, concurrency=args.concurrency)
        result = game.evaluate(cfg, "learner", {"learner": actor}, args.panel)
        used = actor.usage
        result.update(model=args.model, thinking=args.thinking, usage=used,
                      completion_tokens_per_turn=used["completion_tokens"] / max(1, used["requests"]),
                      completion_tokens_per_second=used["completion_tokens"] / max(1e-9, used["seconds"]))
        print(f"{args.panel} panel, {args.model}, thinking {'on' if args.thinking else 'off'}: "
              f"profit ${result['mean_profit']:+.2f} (from trading ${result['mean_trading_profit']:+.2f}), "
              f"same as the teacher on {result['teacher_agreement']:.0%} of turns, {result['lines_per_turn']:.1f} lines a turn, "
              f"{result['refused_line_share']:.0%} refused, {result['unreadable_line_share']:.0%} unreadable; "
              f"{result['completion_tokens_per_turn']:.0f} tokens written a turn, "
              f"{result['completion_tokens_per_second']:.0f} a second, {used['unfinished']} of {used['requests']} answers "
              f"ran out of room while reasoning, {used['seconds']:.0f}s in the model")
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, indent=2, sort_keys=True))
    else:
        from selfplay.exchange.traders import STRATEGIES
        from . import game
        for panel in ("dev", "final"):
            for name in STRATEGIES:
                result = game.evaluate(cfg, name, {}, panel)
                print(f"{panel:5} {name:7} profit ${result['mean_profit']:+8.2f}  from trading ${result['mean_trading_profit']:+8.2f}  "
                      + " ".join(f"vs {k} ${v:+.0f}" for k, v in result["mean_profit_by_opponent"].items())
                      + f"  lines a turn {result['lines_per_turn']:.1f}  refused {result['refused_line_share']:.0%}")


if __name__ == "__main__":
    main()
