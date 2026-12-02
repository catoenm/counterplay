"""Verify and score the conditional matched-time mixed-practice experiment."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import random
from statistics import mean

from scripts import gamekit_mixed_transfer as study
from scripts.gamekit_rule_flip_results import adapter_change,durable
from scripts.gamekit_warm_results import records,reference
from selfplay.gamekit import engine,family,solve
from selfplay.gamekit.config import Config
from selfplay.gamekit.run import point_name,score_game,step_points

DOMAINS=("poker","dice")
METRICS=("against_solver","fallback","exploitability","against_random","valid","finished")


def verify_bank(bank):
    assert bank["start"]==study.START_HASH and bank["seeds"]==list(study.SEEDS)
    assert bank["protocol"]==study.digest(Path("docs/gamekit-mixed-transfer.md"))
    assert bank["target_seconds"]==study.TRAIN_SECONDS
    panels=study.endpoints()
    assert bank["evaluation"]==json.loads(json.dumps([dict(name=t.name,game=study.asdict(t.game),draws=ns)
                                               for t,ns in zip(panels,study.PANEL_SAMPLES)]))
    valid={}
    for seed in study.SEEDS:
        chosen=random.Random(f"warm-mixed-game-choice-v1-{seed}")
        seq=bank["menus"][str(seed)]
        assert len(seq)==study.CAPACITY
        assert all({q["shape"] for q in seq[i:i+2]}=={"bet","claims"} for i in range(0,len(seq),2))
        seen=set()
        valid[seed]={"mixed":[],"random":[]}
        for q in seq:
            games=[study.decode(g) for g in q["games"]]
            assert len(games)==len(set(games))==study.CANDIDATES
            assert seen.isdisjoint(games) and not any(t.game in games for t in panels)
            seen.update(games)
            assert all(family.kind(g).split("/")[0]==q["shape"] and not family.kept_out(g) for g in games)
            scores=[study.design_score(g) for g in games]
            assert scores==q["design"]
            assert q["mixed"]==max(range(study.CANDIDATES),key=lambda j:scores[j]["score"])
            assert q["random"]==chosen.randrange(study.CANDIDATES)
            for a,selected in valid[seed].items():
                selected.append(games[q[a]])
    return valid


def scores(folder):
    results={}
    for table,ns in zip(study.endpoints(),study.PANEL_SAMPLES,strict=True):
        g=table.game
        raw=records(folder/(table.name+".jsonl.gz"))
        positions=[]
        actions=[]
        fallback={}
        finished=Counter()
        for p,row in zip(engine.infosets(g),raw,strict=True):
            assert row["point"]==point_name(g,p) and row["prompt"]==table.show(p,"brief") and len(row["replies"])==ns
            legal=engine.legal(g,p[3])
            counts=Counter()
            for reply in row["replies"]:
                action,answered=table.read(reply["text"],p,"brief")
                good=bool(reply["finished"] and answered and action in legal)
                a=action if good else None
                finished[bool(reply["finished"])]+=1
                counts[a]+=1
                positions.append(p)
                actions.append(a)
            fallback[p]={a:(counts[a]+counts[None]/len(legal))/ns for a in legal}
        policy=family.strategy_from_answers(g,actions,positions)
        ref=reference(g)
        unit=engine.unit(g)
        results[table.name]={"against_solver":solve.edge(g,policy,ref)/unit,
                             "fallback":solve.edge(g,fallback,ref)/unit,
                             "exploitability":solve.exploitability(g,policy)/unit,
                             "against_random":solve.edge(g,policy,solve.uniform(g))/unit,
                             "valid":1-actions.count(None)/len(positions),"finished":finished[True]/len(positions),
                             "samples":len(positions)}
    kuhn,leduc,dice=study.endpoints()
    results["poker"]={k:mean(results[n.name][k] for n in (kuhn,leduc)) for k in METRICS}
    results["dice"]=results[dice.name].copy()
    return results


def audit_run(folder,bank_sha,games):
    label=folder.name
    info=study.read(folder/"complete.json")
    assert info==study.read(folder/"trained.json")
    assert info["label"]==label and info["start"]==study.START_HASH and info["bank"]==bank_sha
    if label=="warm":
        assert info["steps"]==0 and info["end"]==study.START_HASH
        return info
    arm,s=label.split("-")
    assert info["seed"]==int(s) and info["issued_steps"]<=len(games[int(s)][arm])
    clocks=records(folder/"clock.jsonl")
    rewards=records(folder/"rewards.jsonl.gz")
    assert len(clocks)==len(rewards)==info["issued_steps"] and len(clocks)>=2
    assert 0.<clocks[0]["seconds"] and all(x["seconds"]<y["seconds"] for x,y in zip(clocks,clocks[1:]))
    bracket=[x["seconds"] for x in clocks[-2:]]
    assert bracket==info["bracket_seconds"] and bracket[0]<study.TRAIN_SECONDS<=bracket[1]
    nearest=min(bracket,key=lambda v:abs(v-study.TRAIN_SECONDS))
    assert math.isclose(info["selected_seconds"],nearest) and clocks[info["steps"]-1]["seconds"]==nearest
    train=Config().train
    for step,(clock,group) in enumerate(zip(clocks,rewards,strict=True),1):
        game=games[int(s)][arm][step-1]
        assert clock["step"]==group["step"]==step and clock["game"]==group["game"]==family.name(game)
        assert Counter(group["indices"])=={j:train.answers for j in range(study.POINTS)}
        assert len(group["replies"])==len(group["indices"])
        table=study.named.family_game(family.name(game),game)
        keys=step_points(game,study.POINTS)
        points=[keys[j] for j in group["indices"]]
        vals,u,illegal=score_game(table,group["replies"],points,rival="latest",pull=train.pull,
                                  illegal_cost=train.illegal_cost,style="brief",min_reason_words=train.min_reason_words)
        assert (group["rewards"],group["unfinished"],group["illegal"])==(vals,u,illegal)
    file=folder/"adapter/adapter_model.safetensors"
    assert study.digest(file)==info["end"]
    return dict(info,change_from_warm=adapter_change(study.OLD/"adapter_model.safetensors",file))


def decision(outcomes,metric,matched):
    base=outcomes["warm"]
    rows=[]
    for s in study.SEEDS:
        mix=outcomes[f"mixed-{s}"]
        rand=outcomes[f"random-{s}"]
        differences={n:{"gain":mix[n][metric]-base[n][metric],"advantage":mix[n][metric]-rand[n][metric]} for n in DOMAINS}
        both=all(min(d.values())>0 for d in differences.values())
        rows.append(dict(seed=s,domains=differences,both=both))
    domain_means={n:{k:mean(x["domains"][n][k] for x in rows) for k in ("gain","advantage")} for n in DOMAINS}
    passes=matched and all(min(d.values())>0 for d in domain_means.values()) and sum(r["both"] for r in rows)>=2
    return {"passes":passes,"means":domain_means,"paired":rows}


def report():
    root=study.ROOT
    bank=study.read(root/"bank.json")
    bank_sha=study.digest(root/"bank.json")
    assert study.digest(study.OLD/"adapter_model.safetensors")==study.START_HASH
    games=verify_bank(bank)
    runs={}
    outcome={}
    for label in study.LABELS:
        folder=root/"recovered"/label
        runs[label]=audit_run(folder,bank_sha,games)
        outcome[label]=scores(folder/"endpoint")
    pairs={}
    for s in study.SEEDS:
        a,b=(runs[f"{arm}-{s}"] for arm in ("mixed","random"))
        diffs=[(x["selected_seconds"]-study.TRAIN_SECONDS)/study.TRAIN_SECONDS for x in (a,b)]
        gap=diffs[0]-diffs[1]
        pairs[s]=dict(mixed=a["selected_seconds"],random=b["selected_seconds"],relative_gap=gap,
                      matched=max(abs(gap),*(abs(d) for d in diffs))<=.04)
    valid=all(p["matched"] for p in pairs.values())
    primary=decision(outcome,"against_solver",valid)
    fallback=decision(outcome,"fallback",valid)
    def arm_mean(arm,n,key):
        return mean(outcome[f"{arm}-{s}"][n][key] for s in study.SEEDS)
    robust=all(arm_mean("mixed",n,"exploitability")<=min(outcome["warm"][n]["exploitability"],arm_mean("random",n,"exploitability"))
               for n in DOMAINS)
    broad=primary["passes"] and fallback["passes"]
    result={"bank_sha256":bank_sha,"timing":pairs,"broad_transfer":broad,
            "broad_and_no_worse_exploitability":broad and robust,"primary":primary,"fallback":fallback,
            "training":runs,"evaluations":outcome}
    text=["# Curated betting and bluff practice from the common warm checkpoint","",
          "Normalized payoff against a fixed reference strategy, averaged across both seats. Higher is better.","",
          "| Held-out game | Warm | Curated mix | Random mix | Curated minus random |",
          "|---|---:|---:|---:|---:|"]
    for n in (*DOMAINS,*(t.name for t in study.endpoints())):
        m,r=(arm_mean(arm,n,"against_solver") for arm in ("mixed","random"))
        text.append(f"| {n} | {outcome['warm'][n]['against_solver']:+.4f} | {m:+.4f} | {r:+.4f} | {m-r:+.4f} |")
    text.extend(["","## Individual seeds","",
        "| Seed | Seconds, curated / random | Updates, curated / random | Poker gain over warm / random | Dice gain over warm / random |",
        "|---|---:|---:|---:|---:|"])
    for row in primary["paired"]:
        s=row["seed"]
        m,r=(runs[f"{a}-{s}"] for a in ("mixed","random"))
        p,d=(row["domains"][n] for n in DOMAINS)
        text.append(f"| {s} | {m['selected_seconds']:.1f} / {r['selected_seconds']:.1f} | {m['steps']} / {r['steps']} | "
                    f"{p['gain']:+.4f} / {p['advantage']:+.4f} | {d['gain']:+.4f} / {d['advantage']:+.4f} |")
    text.extend(["",f"All pairs met the time-matching rule: {valid}. Predeclared simultaneous transfer criterion met: {broad}. "
                    f"The same criterion with the added exploitability check: {broad and robust}.",
                 "","[Protocol](../../docs/gamekit-mixed-transfer.md) · [Raw-response reconstruction and per-seed results](results.json)"])
    durable(root/"results.json",json.dumps(result,indent=2,allow_nan=False)+"\n")
    durable(root/"results.md","\n".join(text)+"\n")
    return result


if __name__=="__main__":
    report()
