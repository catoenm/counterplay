"""Freeze authored practice menus, run one arm, and score the predeclared comparison."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from statistics import mean

from selfplay.gamekit import config, engine, family, named, solve
from selfplay.gamekit.spec import Bet, Claims, Game, Showdown, Source
from selfplay.poker.game import Rules

ROOT = Path("runs/gamekit-teacher-120-v1")
OLD = Path("runs/gamekit-practice-durable-v1/recovered/runs")
SOURCE = OLD / "gamekit/practice-skill-screen-s4901/adapter-0120"
REMOTE_START = Path("runs/gamekit/teacher-start-0120")
ARMS = ("random", "teacher")
SEEDS = (5401, 5402, 5403)
STEPS = 96
BANK = ROOT / "frozen-curriculum.json"


def load(path):
    return json.loads(path.read_text())


def save_new(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def decode(d):
    s = d["source"]
    source = Source(tuple(s["values"]), tuple(s["names"]), s["copies"], s["hand"])
    a, = d["phases"]
    phase = Bet(**a) if "size" in a else Claims(a["kind"], tuple(map(tuple, a["levels"])), a["stake"], a["step"])
    return Game(source, (phase,), Showdown(**d["showdown"]) if d["showdown"] else None, ante=d["ante"], skin=d["skin"])


def proposals(path, lesson):
    raw = load(path)["response"]
    match = re.search(r"\{[^{}]*\}", raw)
    if match is None:
        raise ValueError("No JSON specification")
    d = json.loads(match[0])
    values = tuple(d["values"])
    if len(values) not in (3, 4) or not all(type(v) is int and 0 < v < 30 for v in values):
        raise ValueError("Expected three or four small positive values")
    if lesson == "bet":
        if len(d["rules"]) != 2 or len(d["targets"]) != 2 or d["bet"] == d["ante"] or not (0 < d["bet"] < 30 and 0 < d["ante"] < 30):
            raise ValueError("Malformed betting contrast")
        pair = [Game(Source(values), (Bet(d["bet"]),), Showdown(r, t if r in ("near","wild") else 0), ante=d["ante"])
                for r, t in zip(d["rules"], d["targets"])]
    else:
        if len(d["ladders"]) != 2 or any(len(ladder) != 3 for ladder in d["ladders"]):
            raise ValueError("Expected two three-rung ladders")
        if not (0 < d["stake"] < 30 and 0 <= d["increment"] < 30):
            raise ValueError("Out-of-range stake")
        pair = [Game(Source(values, copies=0), (Claims("total", tuple((n,) for n in ladder), d["stake"], d["increment"]),), ante=0)
                for ladder in d["ladders"]]
        if any(n > 2 * max(values) or n <= 2 * min(values) for ladder in d["ladders"] for n in ladder):
            raise ValueError("Trivial or impossible claim")
    if any(family.kept_out(g) or len(engine.infosets(g)) > 24 for g in pair):
        raise ValueError("Game failed structural exclusions")
    answers = []
    for g in pair:
        uniform = solve.uniform(g)
        answers.append(solve.action_values(g, uniform, uniform))
    for point, first in answers[0].items():
        if ("fold" if lesson == "bet" else "challenge") not in first:
            continue
        options = [sorted(q[point], key=q[point].get, reverse=True) for q in answers]
        moves = [z[0] for z in options]
        if moves[0] == moves[1] or (lesson == "claims" and "challenge" not in moves):
            continue
        if all(q[point][a] - q[point][b] > 0.1 * engine.unit(g) for q,g,(a,b,*_) in zip(answers,pair,options)):
            return pair, {"point":point,"best":moves,"payoffs":[q[point] for q in answers]}
    raise ValueError("No verified reversal")


def translate(g, shift, skin):
    source = Source(tuple(v + shift for v in g.source.values), copies=g.source.copies)
    phase = g.phases[0]
    if isinstance(phase, Claims):
        phase = Claims("total", tuple((n + 2*shift,) for n, in phase.levels), phase.stake, phase.step)
    show = g.showdown
    if show and show.rule in ("near","wild"):
        show = Showdown(show.rule, show.target + shift)
    return Game(source, (phase,), show, g.ante, skin)


def endpoint_tables():
    standard = [named.GAMES[n]() for n in ("kuhn", "leduc", "liars-dice")]
    fresh = [named._poker("four-rank-kuhn", Rules(ranks=4, suits=1, bets=(1,), raises=1)),
             named._poker("changed-leduc", Rules(bets=(3,5), raises=1)),
             named._liars_dice("rising-dice", 3, increment=1)]
    probes = [named.family_game("forced-"+r, Game(Source((13,24,37,42)),(Bet(5),),Showdown(r),ante=3,skin="tiles"))
              for r in ("high","low")]
    return fresh + standard + probes


def freeze():
    accepted = {"bet":[], "claims":[]}
    origins = []
    for lesson, pairs in accepted.items():
        for path in sorted((ROOT/"teacher").glob(lesson+"-*.json")):
            try:
                pair,witness = proposals(path, lesson)
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                origins.append({"path":path.name, "sha256":digest(path), "rejected":str(exc)})
                continue
            if pair in pairs or pair[::-1] in pairs:
                continue
            if len(pairs) < 4:
                pairs.append(pair)
                origins.append({"path":path.name, "sha256":digest(path), "games":[asdict(g) for g in pair], "witness":witness})
        if not pairs:
            raise ValueError(f"No validated {lesson} designs")
    panels=family.practice_panels()
    avoid=[g for panel in panels.values() for g in panel]
    avoid += family.training(4901,160,avoid=avoid)
    avoid += family.evaluation(12, panel="practice-diagnostic-v1",avoid=tuple(avoid))
    fixed=family.evaluation(12,panel="teacher-transfer-120-v1",avoid=tuple(avoid))
    avoid += fixed+[t.game for t in endpoint_tables()]
    previous_names={family.name(g) for g in avoid}
    for p in (OLD/"gamekit").glob("practice-*/steps.json"):
        previous_names.update(z["game"] for z in load(p))
    plans={}
    for seed in SEEDS:
        rng=random.Random(f"teacher120-curriculum-{seed}")
        used=set(previous_names)
        def fresh_random():
            kind=rng.choice(family.KINDS)
            while True:
                g=family.draw(rng,kind.split("/")[0])
                if family.kind(g)==kind and family.name(g) not in used:
                    used.add(family.name(g))
                    return g
        rand=[fresh_random() for _ in range(STEPS)]
        teacher=[]
        for block in range(STEPS//6):
            units=[]
            for lesson, pairs in accepted.items():
                pair=pairs[block % len(pairs)]
                for _ in range(10000):
                    shift=rng.randrange(0,60)
                    skin=rng.choice(family.SKINS)
                    gs=[translate(g,shift,skin) for g in pair]
                    if all(family.name(g) not in used for g in gs):
                        break
                else:
                    raise RuntimeError("Could not draw an unused contrast")
                used.update(family.name(g) for g in gs)
                rng.shuffle(gs)
                units.append(gs)
            units.append(None)
            rng.shuffle(units)
            for j,u in enumerate(units):
                teacher.extend(rand[6*block+j*2:6*block+j*2+2] if u is None else u)
        assert sum(a==b for a,b in zip(rand,teacher))==32
        plans[str(seed)]={arm:[asdict(g) for g in games] for arm,games in zip(ARMS,(rand,teacher))}
    weight=digest(SOURCE/"adapter_model.safetensors")
    assert weight==load(OLD/"gamekit-practice-study-v1/checkpoint-selection.json")["weights"]["120"]
    save_new(BANK,{"weights":weight,"protocol":digest(Path("docs/gamekit-teacher-120.md")),"origins":origins,
                   "fixed":[asdict(g) for g in fixed],"schedules":plans})
    print("Frozen teacher pairs", {k:len(v) for k,v in accepted.items()}, "curriculum", digest(BANK), flush=True)


def train(arm, seed):
    from selfplay.gamekit.run import run
    frozen=load(BANK)
    assert arm in ARMS and seed in SEEDS and digest(REMOTE_START/"adapter_model.safetensors")==frozen["weights"]
    out=ROOT/f"{arm}-{seed}"
    out.mkdir(exist_ok=False)
    games=[decode(g) for g in frozen["schedules"][str(seed)][arm]]
    save_new(out/"inputs.json",{"arm":arm,"seed":seed,"bank":digest(BANK),"start":frozen["weights"],
                              "games":[family.name(g) for g in games]})
    cfg=config.load(None,['train.steps=96','measure.every=96','measure.named_every=96',
                          'train.init_from='+json.dumps(str(REMOTE_START))])
    run(cfg,seed,out,training_games=games,fixed_games_override=[decode(g) for g in frozen["fixed"]],
        named_tables_override=endpoint_tables(),echo=lambda s:print(s,flush=True))


if __name__=="__main__":
    if sys.argv[1]=="freeze":
        freeze()
    else:
        train(sys.argv[1],int(sys.argv[2]))
