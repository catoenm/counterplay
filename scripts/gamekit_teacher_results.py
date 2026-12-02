"""Validate the matched training runs and report the frozen transfer endpoints."""
from __future__ import annotations

import json
from statistics import mean
from pathlib import Path

from scripts import gamekit_teacher_study as study
from selfplay.gamekit import family

METRICS=("against_solver","exploitability","fallback_against_solver","legal")
POKER=("four-rank-kuhn","changed-leduc")
DICE="rising-dice"


def scores(row):
    out={n:{k:r[k] for k in METRICS} for n,r in row["named"].items()}
    out["kit"]={k:mean(g[k] for g in row["family"]["games"]) for k in METRICS}
    out["fresh-poker"]={k:mean(out[n][k] for n in POKER) for k in METRICS}
    for rule,action in (("low","fold"),("high","call")):
        r=row["named"]["forced-"+rule]["action_counts"]["second, holds 42, after r"]
        out["forced-"+rule]["correct"]=r[action]/sum(r.values())
    return out


def report():
    root=study.ROOT
    recovered=root/"recovered"
    bank=study.load(study.BANK)
    pairs=[]
    for seed in study.SEEDS:
        complete=study.load(recovered/f"end-{seed}.json")
        assert set(complete["completed"])=={f"{a}-{seed}" for a in study.ARMS}
        runs={}
        for arm in study.ARMS:
            path=recovered/f"{arm}-{seed}"
            inputs=study.load(path/"inputs.json")
            assert inputs["bank"]==study.digest(study.BANK) and inputs["start"]==bank["weights"]
            assert inputs["seed"]==seed and inputs["arm"]==arm
            cfg=study.load(path/"config.json")
            assert cfg["seed"]==seed and cfg["config"]["train"]["init_from"]==str(study.REMOTE_START)
            assert cfg["config"]["train"]["rival"]=="latest"
            steps=study.load(path/"steps.json")
            games=[family.name(study.decode(g)) for g in bank["schedules"][str(seed)][arm]]
            assert [x["step"] for x in steps]==list(range(1,study.STEPS+1))
            assert [x["game"] for x in steps]==inputs["games"]==games
            summary=study.load(path/"summary.json")
            assert summary["steps"]==study.STEPS
            curve=[json.loads(l) for l in (path/"curve.jsonl").read_text().splitlines()]
            assert [r["step"] for r in curve]==[0,study.STEPS]
            assert all(set(r["named"])=={t.name for t in study.endpoint_tables()} for r in curve)
            expected=[family.name(study.decode(g)) for g in bank["fixed"]]
            assert all([g["game"] for g in r["family"]["games"]]==expected for r in curve)
            before,after=map(scores,curve)
            delta={n:{k:after[n][k]-v for k,v in ms.items()} for n,ms in before.items()}
            sha=study.digest(path/"adapter/adapter_model.safetensors")
            assert sha!=inputs["start"]
            runs[arm]=dict(before=before,after=after,change=delta,final_sha256=sha)
        assert runs["teacher"]["final_sha256"]!=runs["random"]["final_sha256"]
        diff={n:{k:v-runs["random"]["change"][n][k] for k,v in ms.items()} for n,ms in runs["teacher"]["change"].items()}
        pairs.append(dict(seed=seed,arms=runs,paired=diff))
    decision={}
    for n in ("fresh-poker",DICE):
        gain=mean(p["arms"]["teacher"]["change"][n]["against_solver"] for p in pairs)
        edges=[p["paired"][n]["against_solver"] for p in pairs]
        exp=mean(p["arms"]["teacher"]["change"][n]["exploitability"] for p in pairs)
        decision[n]=dict(mean_teacher_gain=gain,mean_paired_gain=mean(edges),paired_advantages=sum(x>0 for x in edges),
                         mean_teacher_exploitability_change=exp,
                         passes=gain>0 and mean(edges)>0 and sum(x>0 for x in edges)>=2)
    data={"bank_sha256":study.digest(study.BANK),"decisions":decision,"transfer_both":all(v["passes"] for v in decision.values()),
          "robust_both":all(v["passes"] and v["mean_teacher_exploitability_change"]<0 for v in decision.values()),"pairs":pairs}
    path=root/"paired-results.json"
    if path.exists():
        assert data==study.load(path)
    else:
        study.save_new(path,data)
    lines=["# LLM-authored practice from checkpoint 120","",
           "Mean changes in normalized expected payoff against a fixed solver. Positive means the model improved from its own starting reading.",
           "", "| Game | Random | Teacher | Teacher minus random | Paired differences, seeds 5401–5403 |",
           "|---|---:|---:|---:|---|"]
    for n in ("fresh-poker",*POKER,DICE,"kuhn","leduc","liars-dice","kit"):
        r,t=(mean(p["arms"][a]["change"][n]["against_solver"] for p in pairs) for a in study.ARMS)
        e=[p["paired"][n]["against_solver"] for p in pairs]
        lines.append(f"| {n} | {r:+.4f} | {t:+.4f} | {mean(e):+.4f} | "+", ".join(f"{v:+.4f}" for v in e)+" |")
    lines.extend(["","Fresh poker is the equally weighted mean of the two new poker variants. The rising-stakes dice game is the other primary endpoint. Three paired seeds give descriptive evidence for this checkpoint.",
                  "", "[Trial protocol](../../docs/gamekit-teacher-120.md) · [Per-seed scores, exploitability, legality, fallback results and forced-hand probes](paired-results.json)"])
    (root/"results.md").write_text("\n".join(lines)+"\n")
    print("Verified three pairs. Primary endpoints",decision,flush=True)
