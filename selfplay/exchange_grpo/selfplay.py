"""Self-play in generations: the model learns from games against itself, and each generation is measured.

One generation:

1. **Measure** the current model (generation g), every time the same way:
   - against scripted strategies, which it never trains against (the development panel);
   - on a market with changed settings, also never trained on (``[shifted_market]``, optional);
   - four copies of itself in one game (what they earn together, and the baseline for the next comparison);
   - one seat of it among three seats of the previous generation, on the same games in which the previous
     generation played all four seats. The difference is what the new model gains by replacing the old
     one in a seat, game by game. (``selfplay.null_check`` plays generation 0 against itself the same way,
     to show what this difference reads when nothing has changed.)
2. **Play**: the current model plays every seat of some new games; turns from those games are the
   situations to train on.
3. **Train**: GRPO from the current model on those situations. An answer is scored by replaying the game
   with the frozen current model writing every seat's later turns. The result is generation g + 1.

With ``selfplay.promote`` a best model is kept: a new generation replaces it only if it earned more than the
best did in the best's own seat, and otherwise is dropped, so that a bad generation is never built on. The
finished run then checks its best model against generation 0 on game seeds that played no part in choosing it.

No scripted strategy takes part in steps 2 and 3. The scripted background traders (market makers, noise
traders, the informed trader) are the game itself and stay.

Written to the output folder: config.json, reference.json (the scripted strategies' own scores, for scale),
generations.jsonl (one line per generation measured), gNN/ (that generation's situations, training log and
adapter) and summary.json.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Callable

from selfplay.exchange_lab import decisions, game
from selfplay.exchange_lab.remote import endpoint_actor

from . import server
from .config import Config
from .run import REFERENCES, run_stage


def _actor(cfg: Config, url: str, temperature: float = 0.0):
    extra = {"top_p": cfg.train.top_p, "top_k": cfg.train.top_k} if temperature > 0 else None
    return endpoint_actor(url, server.SERVED_NAME, thinking=False, max_tokens=cfg.eval.plain_tokens,
                          temperature=temperature, concurrency=cfg.server.concurrency, extra=extra)


def _answered(actor, what: str) -> None:
    """A request the server refuses plays as a hold, so that one bad turn cannot end a long evaluation. If the
    server refuses them wholesale (a setting it does not accept, say), the games are not the model's at all:
    stop there instead of measuring or training on them."""
    used = actor.usage
    if used["refused"] > 0.02 * max(1, used["requests"]):
        raise RuntimeError(f"The server refused {used['refused']} of {used['requests']} requests in {what}: {used['first_refusal'][:300]}")


def _scripted(cfg: Config, actor, shifted: bool = False) -> dict[str, Any]:
    """The model as the candidate against scripted strategies: the measure of what carries over."""
    result = game.evaluate(cfg.lab(shifted), "learner", {"learner": actor}, "dev")
    keep = ("mean_profit", "mean_trading_profit", "mean_profit_by_opponent", "mean_parts", "lines_per_turn",
            "refused_line_share", "unreadable_line_share", "family_mean_profit", "family_mean_trading_profit")
    return {key: result[key] for key in keep}


def _seat_results(cfg: Config, lineups: list[list[str]], seeds: list[int], actors: dict[str, Any], sample: str) -> list[dict[str, Any]]:
    """Per game: every seat's profit and its profit from trading alone."""
    games = game.play_games(cfg.lab(), seeds, lineups, actors, sample_seed=decisions.derive_seed("selfplay-panel", sample))
    return [{"seed": g.seed, "profit": list(g.profit),
             "trading": [g.profit[seat] - g.parts[seat]["drift"] for seat in range(cfg.market.agents)]} for g in games]


def _versus(cfg: Config, seed: int, new: list[dict[str, Any]], old: list[dict[str, Any]]) -> dict[str, Any]:
    """New model in one seat among three old ones, against the old model in that seat among three old ones,
    on the same games. ``new`` holds one game per (seed, candidate seat); ``old`` one game per seed."""
    baseline = {row["seed"]: row for row in old}
    out: dict[str, Any] = {}
    for measure in ("trading", "profit"):
        before: dict[str, list[float]] = {}
        after: dict[str, list[float]] = {}
        for row in new:
            before.setdefault(str(row["seed"]), []).append(baseline[row["seed"]][measure][row["seat"]])
            after.setdefault(str(row["seed"]), []).append(row[measure][row["seat"]])
        mean = lambda values: sum(values) / len(values)   # noqa: E731
        out[measure] = game.paired_difference({"family_mean_profit": {k: mean(v) for k, v in before.items()}},
                                              {"family_mean_profit": {k: mean(v) for k, v in after.items()}}, 10000, seed)
        out[f"{measure}_old"], out[f"{measure}_new"] = mean([x for v in before.values() for x in v]), mean([x for v in after.values() for x in v])
    return out


def run(cfg: Config, seed: int, out: str | Path, *, config_path: str | Path | None = None, overrides: list[str] | None = None,
        merged: Path | None = None, launch: Callable[..., list[str]] | None = None,
        train_command: Callable[[int], list[str]] | None = None, start_command: list[str] | None = None,
        echo=print, clock=time.time) -> dict[str, Any]:
    """Run the generations. ``launch(model, port, memory)`` builds a server command, ``train_command(g)``
    replaces generation g's training process and ``start_command`` the merge that makes generation 0 (all three
    are for tests; the defaults are vLLM and this package's trainers)."""
    out, p = Path(out), cfg.selfplay
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    if (out / "summary.json").exists():
        echo(f"{out} already has a finished run; choose another --out or delete it to rerun.")
        return json.loads((out / "summary.json").read_text())
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} holds an unfinished self-play run, which cannot be continued; move it or choose another --out")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"config": cfg.to_dict(), "seed": seed}, indent=2, sort_keys=True))
    merged = merged or Path("/workspace/merged") / out.name
    model = lambda g: Path(f"{merged}-g{g}")   # noqa: E731
    launch = launch or (lambda name, port, memory: server.command(name, port=port, memory=memory,
                                                                  context_tokens=cfg.model.context_tokens))
    settings = [str(config_path), *[item for override in overrides or [] for item in ("--set", override)]]
    started = clock()
    minutes = lambda: (clock() - started) / 60   # noqa: E731
    seeds = game.panel_seeds("dev", p.versus_families or cfg.eval.dev_families)   # for games between generations
    seats = cfg.market.agents

    reference = {"dev": {name: game.evaluate(cfg.lab(), name, {}, "dev") for name in REFERENCES}}
    if cfg.shifted_market is not None:
        reference["shifted"] = {name: game.evaluate(cfg.lab(True), name, {}, "dev") for name in REFERENCES}
    (out / "reference.json").write_text(json.dumps(reference, indent=2, sort_keys=True))
    echo("Scripted strategies on the dev panel, from trading: " + ", ".join(
        f"{name} ${result['mean_trading_profit']:+.2f}" for name, result in reference["dev"].items()))

    # Generation 0: the configured model with the starting adapter folded in.
    if not model(0).exists():
        echo(f"Generation 0: {cfg.model.name} with the adapter in {cfg.train.init_from}")
        run_stage(out, "Merge", start_command or [sys.executable, "-m", "selfplay.exchange_grpo.imitation", "merge", *settings,
                                                  "--adapter", cfg.train.init_from, "--merged", str(model(0))], "merge.log", echo)

    def serving(g: int, port: int, memory: float, log: str):
        return server.serving(launch(str(model(g)), port, memory), port=port, log=out / log, start_seconds=cfg.server.start_seconds,
                              model=str(model(g)))

    def play_against(old: int, now_actor, tag: str, on: list[int] | None = None, baseline: bool = False):
        """One seat of the model being measured among three of generation ``old`` (served here), per panel game.
        With ``baseline`` the games in which ``old`` holds all four seats are played too and returned second."""
        on = on or seeds
        with serving(old, cfg.server.port + 1, p.rival_memory, f"g{old:02d}/server-rival.log") as rival_url:
            actors = {"now": now_actor, "old": _actor(cfg, rival_url)}
            rows = []
            for seat in cfg.eval.candidate_seats:
                lineups = [["old"] * seats for _ in on]
                for lineup in lineups:
                    lineup[seat] = "now"
                for row in _seat_results(cfg, lineups, on, actors, tag):
                    rows.append({**row, "seat": seat})
            if baseline:
                return rows, _seat_results(cfg, [["old"] * seats for _ in on], on, actors, tag + "-baseline")
            return rows

    def collect(g: int, url: str, folder: Path) -> int:
        """Generation ``g`` plays every seat of new games; turns from them are the situations to train on next."""
        rng = random.Random(decisions.derive_seed("selfplay-situations", seed, attempt))
        player = _actor(cfg, url, p.play_temperature)
        situations = decisions.collect_selfplay(
            cfg.market, decisions.training_seeds(seed, p.games, start=10_000_000 + 100_000 * attempt),
            player, per_game=p.per_game, rng=rng, sample_seed=decisions.derive_seed("selfplay-games", seed, attempt))
        _answered(player, "the model's own games")
        (folder / "situations.jsonl").write_text("".join(s.to_json() + "\n" for s in situations))
        return len(situations)

    records: list[dict[str, Any]] = []
    selfplay_games: dict[int, list[dict[str, Any]]] = {}       # generation -> its four-copies games on the panel
    lasted: list[float] = []                                   # minutes each trained generation took, measuring included
    g, best, attempt = 0, 0, 0             # the generation being measured; the one training starts from; a game-seed counter
    while True:
        began = minutes()
        attempt = g
        folder = out / f"g{g:02d}"
        folder.mkdir(exist_ok=True)
        # Time for one more generation? It has to fit with the measuring of the model it produces.
        more = g < p.generations
        if more and p.max_minutes and lasted and minutes() + 1.25 * max(lasted) > p.max_minutes:
            echo(f"Stopping at generation {g}: {minutes():.0f} of {p.max_minutes:g} minutes are used and a generation takes "
                 f"about {max(lasted):.0f}")
            more = False
        record: dict[str, Any] = {"generation": g}
        parent = best                                          # what generation g was trained from, and is compared with
        with serving(g, cfg.server.port, cfg.server.memory, f"g{g:02d}/server.log") as url:
            now = _actor(cfg, url)
            record["scripted"] = _scripted(cfg, now)
            if cfg.shifted_market is not None:
                record["shifted"] = _scripted(cfg, now, shifted=True)
            _answered(now, f"measuring generation {g}")
            selfplay_games[g] = _seat_results(cfg, [["now"] * seats for _ in seeds], seeds, {"now": now}, "copies")
            record["copies"] = {"profit_a_seat": sum(sum(r["profit"]) for r in selfplay_games[g]) / (seats * len(seeds)),
                                "trading_a_seat": sum(sum(r["trading"]) for r in selfplay_games[g]) / (seats * len(seeds))}
            if g == 0 and p.null_check:
                record["versus_self"] = _versus(cfg, seed, play_against(0, now, "versus-self"), selfplay_games[0])
            if g >= 1:
                record["parent"] = parent
                record["versus_previous"] = _versus(cfg, seed, play_against(parent, now, f"versus-{parent}"), selfplay_games[parent])
                gained = record["versus_previous"]["trading"]["mean_difference"]
                record["promoted"] = not p.promote or gained > p.promote_margin
                if record["promoted"]:
                    best = g
            if not more and g >= 2 and p.first_versus_last and not p.promote:      # with promotion: the closing check instead
                record["versus_first"] = _versus(cfg, seed, play_against(0, now, "versus-0"), selfplay_games[0])
            if more and best == g:
                record["situations"] = collect(g, url, folder)
        if more and best != g:                                 # dropped: the best model plays the next training games
            with serving(best, cfg.server.port, cfg.server.memory, f"g{g:02d}/server-best.log") as url:
                record["situations"] = collect(best, url, folder)
        record["measure_minutes"] = minutes() - began
        line = (f"generation {g}: against scripted traders ${record['scripted']['mean_trading_profit']:+.2f} a game from trading"
                + (f"; on the changed market ${record['shifted']['mean_trading_profit']:+.2f}" if "shifted" in record else "")
                + f"; four copies of it earn ${record['copies']['trading_a_seat']:+.2f} a seat"
                + f"; {record['scripted']['lines_per_turn']:.1f} lines a turn, {record['scripted']['refused_line_share']:.0%} refused, "
                  f"{record['scripted']['unreadable_line_share']:.0%} unreadable")
        echo(line)
        if "versus_self" in record:
            same = record["versus_self"]["trading"]
            echo(f"generation 0 in one seat among three copies served separately, where nothing differs: difference "
                 f"${same['mean_difference']:+.2f}, 95% interval {[round(x, 2) for x in same['interval_95']]}")
        for key, rival in (("versus_previous", parent), ("versus_first", 0)):
            if key in record:
                gain = record[key]["trading"]
                echo(f"generation {g} in one seat among three of generation {rival}: ${record[key]['trading_new']:+.2f} from trading "
                     f"where generation {rival} earned ${record[key]['trading_old']:+.2f}; difference ${gain['mean_difference']:+.2f}, "
                     f"95% interval {[round(x, 2) for x in gain['interval_95']]}")
        if p.promote and g >= 1:
            echo(f"generation {g} " + ("becomes the best model" if record["promoted"] else
                                       f"is dropped; generation {best} stays the best model"))
        if not more:
            records.append(record)
            with (out / "generations.jsonl").open("a") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
            break

        # Models that have played their last game go: a folder is several gigabytes. The first is kept for the
        # last comparison, and the best is what training starts from.
        for earlier in range(1, g + 1):
            if earlier != best:
                shutil.rmtree(model(earlier), ignore_errors=True)
        # Train generation g + 1 from the best generation, which also plays every seat of the replays.
        echo(f"Training generation {g + 1}: {cfg.train.steps} steps of {cfg.train.situations_per_step} situations x "
             f"{cfg.train.generations} answers from {record['situations']} situations of generation {best}'s own games")
        with serving(best, cfg.server.port + 2, p.players_memory, f"g{g:02d}/server-players.log") as players_url:
            run_stage(out, "Training", train_command(g) if train_command else
                      [sys.executable, "-m", "selfplay.exchange_grpo.trainer", *settings,
                       "--seed", str(decisions.derive_seed("selfplay-train", seed, g) % 1_000_000), "--out", str(folder),
                       "--merged", str(model(g + 1)), "--base", str(model(best)),
                       "--situations", str(folder / "situations.jsonl"), "--players-url", players_url],
                      f"g{g:02d}/training.log", echo)
        history = json.loads((folder / "training.json").read_text()) if (folder / "training.json").exists() else []
        if history:
            fifth = max(1, len(history) // 5)
            record["training"] = {"steps": len(history), "seconds_per_step": history[-1]["seconds"] / len(history),
                                  "first_fifth_reward": sum(h["reward"] for h in history[:fifth]) / fifth,
                                  "last_fifth_reward": sum(h["reward"] for h in history[-fifth:]) / fifth}
        record["minutes"] = minutes() - began
        lasted.append(record["minutes"])
        records.append(record)
        with (out / "generations.jsonl").open("a") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
        g += 1

    # With promotion, the run's result is its best model, and the claim about it is checked on games that
    # played no part in choosing it: fresh game seeds, the best model in one seat among three of generation 0,
    # against generation 0 in all four.
    confirmation = None
    if p.promote and best >= 1 and p.first_versus_last:
        fresh = game.panel_seeds("final", len(seeds))
        with serving(best, cfg.server.port, cfg.server.memory, f"g{best:02d}/server-confirm.log") as url:
            new, old = play_against(0, _actor(cfg, url), "confirm", on=fresh, baseline=True)
        confirmation = _versus(cfg, seed, new, old)
        gain = confirmation["trading"]
        echo(f"The best model, generation {best}, on {len(fresh)} game seeds not used to choose it: ${confirmation['trading_new']:+.2f} "
             f"from trading in one seat among three of generation 0, where generation 0 earned ${confirmation['trading_old']:+.2f}; "
             f"difference ${gain['mean_difference']:+.2f}, 95% interval {[round(x, 2) for x in gain['interval_95']]}")

    first, last = records[0], records[-1]
    if p.promote:
        last = next(r for r in records if r["generation"] == best)     # the result is the best model, not the last one tried
    summary: dict[str, Any] = {
        "seed": seed, "model": cfg.model.name, "start": cfg.train.init_from, "generations": records[-1]["generation"],
        "generations_planned": p.generations, "minutes": minutes(),
        "best": best if p.promote else None,
        "promoted": [r["generation"] for r in records if r.get("promoted")] if p.promote else None,
        "best_versus_first_on_fresh_games": confirmation,
        "strategies": {name: {"profit": r["mean_profit"], "trading": r["mean_trading_profit"]} for name, r in reference["dev"].items()},
        "curve": [{"generation": r["generation"],
                   "scripted_trading": r["scripted"]["mean_trading_profit"],
                   "shifted_trading": r["shifted"]["mean_trading_profit"] if "shifted" in r else None,
                   "copies_trading_a_seat": r["copies"]["trading_a_seat"],
                   "versus_previous": r["versus_previous"]["trading"] if "versus_previous" in r else None,
                   "parent": r.get("parent"), "promoted": r.get("promoted"),
                   "training": r.get("training")} for r in records],
    }
    if last["generation"] >= 1:
        # Did what was learned against itself carry over to opponents and a market it never trained on?
        for name in ("scripted", "shifted"):
            if name in first:
                summary[f"{name}_trading_change_first_to_last"] = game.paired_difference(
                    {"family_mean_profit": first[name]["family_mean_trading_profit"]},
                    {"family_mean_profit": last[name]["family_mean_trading_profit"]}, 10000, seed)
        # With one trained generation, "the one before" is the first.
        against_first = last.get("versus_first") or (last["versus_previous"] if last["generation"] == 1 else None)
        summary["last_versus_first"] = against_first["trading"] if against_first else None
        wins = [r["versus_previous"]["trading"]["mean_difference"] > 0 for r in records if "versus_previous" in r]
        summary["generations_that_beat_the_one_before"] = f"{sum(wins)} of {len(wins)}"
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    if records[-1]["generation"] >= 1:
        echo(f"Self-play, {records[-1]['generation']} generations in {minutes():.0f} minutes: "
             f"{summary['generations_that_beat_the_one_before']} beat the one they were trained from in its own games"
             + (f"; the best is generation {best}" if p.promote else ""))
        for name, label in (("scripted", "against scripted traders"), ("shifted", "on the changed market")):
            change = summary.get(f"{name}_trading_change_first_to_last")
            if change:
                echo(f"First to {'best' if p.promote else 'last'} generation, {label}: trading profit changed by "
                     f"${change['mean_difference']:+.2f}, 95% interval {[round(x, 2) for x in change['interval_95']]}")
    echo("Run complete.")
    return summary
