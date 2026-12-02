"""Reconstruct named-game strategies, payoffs and paired outcomes from the saved raw replies."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
from statistics import mean

from scripts import gamekit_warm_transfer as study
from scripts.gamekit_rule_flip_results import adapter_change, durable
from selfplay.gamekit import engine, family, named, solve
from selfplay.gamekit.config import Config
from selfplay.gamekit.run import point_name, score_game


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f]


@lru_cache(maxsize=8)
def reference(game):
    return solve.solve(game,300)


def assess(folder,bank):
    fresh = records(folder/"fresh.jsonl.gz")
    assert len(fresh)==2*len(bank["fresh"])==192
    paired = defaultdict(list)
    outcomes = Counter()
    for i,data in enumerate(bank["fresh"]):
        h = study.flip.make_hand(data)
        both = []
        for j,(table,point,prompt,best,_) in enumerate(study.task_pair(h)):
            r = fresh[2*i+j]
            assert (r["index"],r["prompt"],r["best"])==(2*i+j,prompt,best)
            reply = r["reply"]
            a,answered = table.read(reply["text"],point,"brief")
            success = bool(answered and reply["finished"] and a==best)
            both.append(success)
            outcomes[best+"_correct"]+=int(success)
            outcomes["invalid"]+=int(not (answered and reply["finished"] and a in engine.legal(table.game,point[3])))
        paired[h.wording].append(all(both))
    result = {"fresh":dict(correct=sum(map(sum,paired.values())),pairs=96,
                           accuracy=sum(map(sum,paired.values()))/96,
                           by_wording={w:mean(v) for w,v in paired.items()},decisions=dict(outcomes))}
    for name,ns in study.PANEL:
        table = named.GAMES[name]()
        game = table.game
        points = engine.infosets(game)
        raw = records(folder/(name+".jsonl.gz"))
        acts,positions = [],[]
        operational = {}
        for pt,rec in zip(points,raw,strict=True):
            assert rec["point"]==point_name(game,pt) and rec["prompt"]==table.show(pt,"brief")
            legal = engine.legal(game,pt[3])
            local = []
            assert len(rec["replies"])==ns
            for reply in rec["replies"]:
                a,ans = table.read(reply["text"],pt,"brief")
                local.append(a if ans and reply["finished"] and a in legal else None)
            acts.extend(local)
            positions.extend([pt]*ns)
            counts = Counter(local)
            operational[pt]={a:(counts[a]+counts[None]/len(legal))/ns for a in legal}
        policy=family.strategy_from_answers(game,acts,positions)
        ref=reference(game)
        unit=engine.unit(game)
        result[name]={"against_solver":solve.edge(game,policy,ref)/unit,
                      "fallback":solve.edge(game,operational,ref)/unit,
                      "exploitability":solve.exploitability(game,policy)/unit,
                      "valid":1-acts.count(None)/len(acts),"draws":len(acts)}
    result["poker"]={k:mean(result[n][k] for n in ("kuhn","leduc-1-raise"))
                     for k in ("against_solver","fallback","exploitability","valid")}
    return result


def audit_training(folder,bank,warm_hash,label):
    receipt=study.read(folder/"complete.json")
    assert receipt==study.read(folder/"trained.json")
    assert receipt["label"]==label and receipt["bank"]==study.digest(study.ROOT/"bank.json")
    start=study.flip.START_HASH if label=="warm" else warm_hash
    assert receipt["start"]==start and receipt["end"]==study.digest(folder/"adapter/adapter_model.safetensors")
    steps=records(folder/"steps.jsonl")
    assert receipt["steps"]==len(steps) and [s["step"] for s in steps]==list(range(1,len(steps)+1))
    assert all(math.isfinite(s["loss"]) for s in steps) and receipt["training_seconds"]>0
    signal=Counter()
    if label=="warm":
        assert len(steps)==study.WARM_STEPS
    elif label.startswith("selfplay"):
        assert len(steps)==study.PRACTICE_STEPS
        gs=records(folder/"rewards.jsonl")
        cfg=Config().train
        for ix,(g,spec) in enumerate(zip(gs,bank["menus"][label.split("-")[1]],strict=True)):
            table,points=study.practice(spec)
            assert g["step"]==ix+1 and Counter(g["points"])=={p:cfg.answers for p in range(len(points))}
            p=[points[j] for j in g["points"]]
            assert len(p)==len(g["replies"])==len(g["rewards"])
            vals,unfinished,illegal=score_game(table,g["replies"],p,rival="latest",pull=cfg.pull,illegal_cost=cfg.illegal_cost,
                                  style="brief",min_reason_words=cfg.min_reason_words)
            assert (vals,unfinished,illegal)==(g["rewards"],g["unfinished"],g["illegal"])
            for j,pt in enumerate(points):
                where=[k for k,index in enumerate(g["points"]) if index==j]
                choices=[]
                for k in where:
                    reply=g["replies"][k]
                    act,answered=table.read(reply,pt,"brief")
                    if answered and act in engine.legal(table.game,pt[3]) and study.reasoning_words(reply)>=25:
                        choices.append(act)
                rs=[vals[k] for k in where]
                signal["groups"]+=1
                signal["groups_with_multiple_eligible_actions"]+=int(len(set(choices))>1)
                signal["groups_with_reward_spread"]+=int(max(rs)-min(rs)>1.e-8)
                rank=pt[1][0]
                if study.FOLD in engine.legal(table.game,pt[3]) and rank in (0,2):
                    best=study.CALL if (rank==2)==(table.game.showdown.rule=="high") else study.FOLD
                    signal["forced_"+best+"_replies"]+=len(where)
                    signal["forced_"+best+"_correct_eligible"]+=choices.count(best)
    else:
        assert steps[-1]["seconds"]==receipt["training_seconds"]
        assert steps[-2]["seconds"]<receipt["target_seconds"]<=steps[-1]["seconds"]
    start_dir=study.OLD if label=="warm" else study.ROOT/"recovered/warm/adapter"
    delta=adapter_change(start_dir/"adapter_model.safetensors",folder/"adapter/adapter_model.safetensors")
    return dict(receipt,delta=delta,training_signal=dict(signal))


def metrics(r):
    return {n:(r[n]["accuracy"] if n=="fresh" else r[n]["against_solver"])
            for n in ("fresh","poker","kuhn","leduc-1-raise","liars-dice")}


def report():
    root=study.ROOT
    bank=study.read(root/"bank.json")
    for name,sha in study.read(root/"intent.json")["hashes"].items():
        assert study.digest(Path(name))==sha
    assert bank["protocol"]==study.digest(Path("docs/gamekit-warm-transfer-120.md"))
    assert bank["panel"]==[list(p) for p in study.PANEL]
    recovered=root/"recovered"
    warm_hash=study.read(recovered/"warm/complete.json")["end"]
    run={}
    outcomes={"original":assess(recovered/"warm/original",bank)}
    for label in study.LABELS:
        folder=recovered/label
        run[label]=audit_training(folder,bank,warm_hash,label)
        outcomes[label]=assess(folder/"endpoint",bank)
    def by_arm(arm):
        return [outcomes[f"{arm}-{s}"] for s in study.SEEDS]
    timing={}
    for s in study.SEEDS:
        rl,demo=(run[f"{a}-{s}"] for a in ("selfplay","demo"))
        assert demo["target_seconds"]==rl["training_seconds"]
        diff=demo["training_seconds"]/rl["training_seconds"]-1
        timing[s]=dict(selfplay_seconds=rl["training_seconds"],demo_seconds=demo["training_seconds"],fraction_difference=diff,
                       matched=abs(diff)<=.02)
    match=all(t["matched"] for t in timing.values())
    results={}
    for n,base in metrics(outcomes["warm"]).items():
        rl=[metrics(r)[n] for r in by_arm("selfplay")]
        demo=[metrics(r)[n] for r in by_arm("demo")]
        diffs=[a-b for a,b in zip(rl,demo)]
        edge=mean(diffs)
        leader=("selfplay" if edge>0 and sum(x>0 for x in diffs)>=2 else
                "demo" if edge<0 and sum(x<0 for x in diffs)>=2 else None) if match else None
        results[n]=dict(original=metrics(outcomes["original"])[n],warm=base,selfplay=mean(rl),demo=mean(demo),
                        selfplay_minus_demo=edge,paired=diffs,leader=leader)
    lines=["# Equal-time self-play and demonstrations after a shared warm-up","",
           "All branches began at the same warmed Qwen3.5-2B adapter. The test required both decisions in a fresh rule-flip pair to be correct. Full-game scores are normalized expected payoff against a fixed solver, averaged over seats. Higher is better.","",
           "| Held-out test | Checkpoint 120 | After warm-up | Self-play | Demonstrations |",
           "|---|---:|---:|---:|---:|"]
    for n,r in results.items():
        vals=[r[key] for key in ("original","warm","selfplay","demo")]
        formatted=[f"{v:.1%}" if n=="fresh" else f"{v:+.4f}" for v in vals]
        lines.append("| "+" | ".join([n,*formatted])+" |")
    lines.extend(["","## Training time and paired differences","",
                  "| Seed | Self-play seconds / updates | Demo seconds / updates | Fresh accuracy difference | Poker payoff difference | Dice payoff difference |",
                  "|---|---:|---:|---:|---:|---:|"])
    for i,s in enumerate(study.SEEDS):
        a,b=(run[f"{arm}-{s}"] for arm in ("selfplay","demo"))
        lines.append(f"| {s} | {a['training_seconds']:.1f} / {a['steps']} | {b['training_seconds']:.1f} / {b['steps']} | "
                     f"{results['fresh']['paired'][i]:+.1%} | {results['poker']['paired'][i]:+.4f} | {results['liars-dice']['paired'][i]:+.4f} |")
    broad=[]
    for arm in ("selfplay","demo"):
        other="demo" if arm=="selfplay" else "selfplay"
        broad_pass=True
        for n in ("poker","liars-dice"):
            fallback=mean(r[n]["fallback"] for r in by_arm(arm))
            broad_pass &= (results[n]["leader"]==arm and results[n][arm]>results[n]["warm"] and
                           fallback>mean(r[n]["fallback"] for r in by_arm(other)) and fallback>outcomes["warm"][n]["fallback"])
        if broad_pass: broad.append(arm)
    lines.extend(["","Differences above are self-play minus demonstrations. Higher values favor self-play. "
                  "The poker score weights Kuhn and one-raise Leduc equally. The three training seeds share one warm-up, one model lineage and one fixed evaluation panel.","",
                  "Method meeting the broad transfer criterion: "+(", ".join(broad) if broad else "neither")+".",
                  "", "[Protocol](../../docs/gamekit-warm-transfer-120.md) · [Raw-reply reconstruction, per-seed metrics and timing](results.json)"])
    data=dict(outcomes=outcomes,training=run,timing=timing,all_pairs_time_matched=match,results=results,broad_transfer=broad)
    durable(root/"results.json",json.dumps(data,indent=2,allow_nan=False)+"\n")
    durable(root/"results.md","\n".join(lines)+"\n")
    return data


if __name__=="__main__":
    report()
