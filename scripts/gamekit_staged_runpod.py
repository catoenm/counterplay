"""Run game-kit stages on bounded, independently recoverable RunPod workers.

`thinking` selects the new evaluation. Use `thinking-v1 costs` to read the
closed 2,048-token trial's saved reconciliation.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import io
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from urllib.parse import urlencode

from scripts import gamekit_rule_flip as flip
from scripts import gamekit_warm_runpod as transfer
from selfplay.orderbook_lab import cloud

SHARED_MODULES = ("gamekit_rule_flip", "gamekit_rule_flip_runpod", "gamekit_warm_transfer",
                  "gamekit_warm_runpod", "gamekit_staged_runpod")
PREVIOUS = Path("runs/gamekit-warm-transfer-120-v1/recovered")


@dataclass
class Stage:
    key: str
    root: Path
    module: str
    slot: str
    hours: float
    labels: tuple[str, ...]
    files: list[Path]
    adapters: dict[Path, Path]
    name: str


def stage_for(key):
    if key == "thinking":
        from scripts import gamekit_thinking_eval as thinking
        root = thinking.ROOT
        paths = {root/"inputs"/label: (flip.OLD if label == "original" else PREVIOUS/label/"adapter")
                 for label in thinking.LABELS}
        stage = Stage(key, root, "gamekit_thinking_eval", "gkthinkv2", 10., thinking.LABELS,
                      [Path("docs/gamekit-thinking-transfer-v2.md")], paths, name=root.name)
    elif key == "mixed":
        from scripts import gamekit_mixed_transfer as mixed
        root = mixed.ROOT
        stage = Stage(key, root, "gamekit_mixed_transfer", "gkmixboth", 9., tuple(mixed.LABELS),
                      [root/"bank.json", Path("docs/gamekit-mixed-transfer.md")],
                      {mixed.START: PREVIOUS/"warm/adapter"}, name="gamekit-mixed-20261202")
    else:
        raise ValueError(key)
    stage.files += [Path("scripts")/(n+".py") for n in (*SHARED_MODULES,stage.module)]
    transfer.ROOT = stage.root
    transfer.LABELS = (*stage.labels, "end")
    transfer.transport.ROOT = stage.root
    return stage


def remote_worker(stage):
    assert transfer.transport.STORE.is_mount()
    done = []
    try:
        for label in stage.labels:
            out = stage.root/(label+".log")
            with out.open("x") as stream:
                subprocess.run([sys.executable, "-u", "-m", "scripts."+stage.module, label],
                               stdout=stream,stderr=subprocess.STDOUT,check=True)
            assert (stage.root/label/"complete.json").exists()
            transfer.transport.publish(label,[stage.root/label,out])
            done.append(label)
    finally:
        end = stage.root/"worker-end.json"
        flip.save(end,{"completed":done,"time":time.time()})
        partial = [p for label in stage.labels if label not in done
                   for p in (stage.root/label,stage.root/(label+".log")) if p.exists()]
        transfer.transport.publish("end",[end,*partial])


def upload(remote, source_to_target, root_hashes):
    data = io.BytesIO()
    with tarfile.open(fileobj=data,mode="w:gz",compresslevel=1) as archive:
        for source,target in source_to_target:
            archive.add(source,arcname=target)
            root_hashes[str(target)] = flip.digest(source)
    remote.run("cd /workspace/lab && tar xzf -",data=data.getvalue(),timeout=600,again=2)


def delete_volume(api, stage, volume):
    for _ in range(40):
        try:
            meta = api.call("GET", "/global-volumes/"+volume)
            assert meta["name"] == stage.name
            api.call("DELETE","/global-volumes/"+volume)
        except cloud.ApiError as e:
            if e.status == 404:
                return
            if e.status not in (409,429,500,502,503,504):
                raise
        time.sleep(6)
    raise RuntimeError("Waiting for storage deletion")


def close_worker(api,stage,state):
    transfer.transport.close(api,stage.slot,state)


def finish(api,stage,volume):
    cloud.SLOT = stage.slot
    while (state := cloud.load_state()):
        try:
            if time.time() >= state["deadline_unix"] or cloud._gone(api,state["id"]):
                close_worker(api,stage,state)
                break
            remote = cloud.remote_for(state)
            transfer.collect(remote)
            status = remote.text("cat /workspace/gamekit-stage.exit 2>/dev/null || true",timeout=20)
            if status.strip().isdigit():
                transfer.collect(remote)
                diagnostic = stage.root/"process-terminal.json"
                if not diagnostic.exists():
                    flip.save(diagnostic,{"exit_code":int(status),"time":time.time()})
                close_worker(api,stage,state)
                break
        except (OSError,subprocess.SubprocessError):
            pass
        except cloud.ApiError as e:
            if e.status < 500 and e.status != 429:
                raise
        time.sleep(30)
    end = stage.root/"recovered/worker-end.json"
    if not end.exists():
        slot = stage.slot+"read"
        cloud.SLOT=slot
        reader=cloud.load_state() or transfer.transport.rent(api,slot,.65,volume)
        try:
            while time.time() < reader["deadline_unix"]-90:
                try:
                    transfer.collect(cloud.remote_for(reader))
                    if end.exists():
                        break
                except (OSError,subprocess.SubprocessError):
                    pass
                time.sleep(12)
        finally:
            transfer.transport.close(api,slot,reader)
    terminal = flip.read(end)
    for label in [*terminal["completed"],"end"]:
        mark = stage.root/"archives"/(label+".ready.json")
        info = flip.read(mark)
        assert flip.digest(mark.parent/info["name"]) == info["sha256"]
    delete_volume(api,stage,volume)
    if not (stage.root/"closed.json").exists():
        flip.save(stage.root/"closed.json",dict(volume_removed=volume,completed=terminal["completed"],time=time.time()))
    assert terminal["completed"] == list(stage.labels), "See preserved incomplete-worker evidence"


def start(stage):
    api=cloud.Api()
    root=stage.root
    budget=flip.read(root/"budget.json")
    assert (not api.pods() and cloud.quote(api,"NVIDIA A40",stage.hours,40)["usd_per_hour"]<.596
            and budget["commitments_usd"]<=budget["limit_usd"])
    snap={str(p):flip.digest(p) for p in stage.files}
    weights = {}
    for target,source in stage.adapters.items():
        expected = flip.START_HASH if target.name == "original" else flip.read(PREVIOUS/target.name/"complete.json")["end"]
        assert flip.digest(source/"adapter_model.safetensors") == expected
        weights[str(target)] = expected
    flip.save(root/"intent.json",dict(time=time.time(),hours=stage.hours,files=snap,
              weights=weights,labels=stage.labels,budget=flip.digest(root/"budget.json")))
    vol=api.call("POST","/global-volumes",{"name":stage.name})
    volume=vol["id"]
    flip.save(root/"volume.json",{"id":volume,"name":vol["name"]})
    state=transfer.transport.rent(api,stage.slot,stage.hours,volume)
    remote=cloud.remote_for(state)
    dispatched=False
    try:
        remote.run("mountpoint -q /gamekit-store")
        cloud.push(remote)
        checks={}
        upload(remote,[(p,p) for p in stage.files],checks)
        for target,source in stage.adapters.items():
            upload(remote,[(source/n,target/n) for n in ("adapter_model.safetensors","adapter_config.json")],checks)
        for p in Path("selfplay/gamekit").glob("*.py"):
            checks[str(p)] = flip.digest(p)
        remote.run("cd /workspace/lab && sha256sum -c -",data="".join(f"{v}  {k}\n" for k,v in checks.items()).encode())
        script=f"""#!/bin/bash
cd /workspace/lab || exit 1
export HF_HOME=/workspace/hf PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
python3 -m venv /workspace/grpo-venv &&
/workspace/grpo-venv/bin/pip install --quiet --disable-pip-version-check {cloud.GRPO_DEPENDENCIES} &&
/workspace/grpo-venv/bin/python -u -m scripts.gamekit_staged_runpod {stage.key} worker
rc=$?
echo "$rc" > /workspace/gamekit-stage.exit
sleep 180
exec bash /workspace/lab-deadline.sh 0
"""
        remote.run("cat > /workspace/gamekit-stage.sh",data=script.encode())
        flip.save(root/"dispatch-intent.json",dict(time=time.time(),id=state["id"],hashes=checks))
        dispatched=True
        remote.run("nohup setsid bash /workspace/gamekit-stage.sh >/workspace/gamekit-stage.log 2>&1 </dev/null &",timeout=35)
        flip.save(root/"dispatch.json",dict(id=state["id"],time=time.time()))
    finally:
        if not dispatched:
            close_worker(api,stage,state)
            delete_volume(api,stage,volume)
    finish(api,stage,volume)


def costs(stage):
    root=stage.root
    closed = flip.read(root/"closed.json")
    api=cloud.Api()
    now=datetime.now(timezone.utc)
    pods=[(p,flip.read(p)) for p in sorted(root.glob("*-pod.json"))]
    start_time=min(p["created_unix"] for _,p in pods)
    stamp=lambda d: d.isoformat(timespec="seconds").replace("+00:00","Z")
    dateparams={"startTime":stamp(datetime.fromtimestamp(start_time,timezone.utc).replace(minute=0,second=0,microsecond=0)),
                "endTime":stamp(now.replace(minute=0,second=0,microsecond=0)+timedelta(hours=1)),"bucketSize":"hour"}
    items=[("pods","pods","podId",p["id"]) for _,p in pods]+[("global-volumes","network-volumes","networkVolumeId",closed["volume_removed"])]
    observations={}; total=Decimal(0)
    for resource,route,key,i in items:
        try:
            api.call("GET","/"+resource+"/"+i)
        except cloud.ApiError as e:
            assert e.status==404
        else:
            raise RuntimeError("Resource is still deployed")
        data=api.call("GET","/billing/"+route+"?"+urlencode({**dateparams,key:i}))
        rows=data["records"]
        assert len(rows)==data["metadata"]["recordCount"] and all(row[key]==i for row in rows)
        assert len({row["startTime"] for row in rows})==len(rows)
        amount=sum((Decimal(str(row["totalAmount"])) for row in rows),Decimal(0))
        observations[i]=dict(kind=resource,status=404,posted_usd=str(amount),rows=len(rows))
        total+=amount
    estimated=sum((flip.read(p.with_name(p.name.replace("-pod.json","-closed.json")))["time"]-s["created_unix"])/3600*s["usd_per_hour"] for p,s in pods)
    result=dict(time=stamp(now),account_pods=len(api.pods()),resources=observations,compute_disk_estimate=estimated,
                posted_so_far=str(total),settled=False,budget=flip.read(root/"budget.json"))
    flip.save(root/"cost-reconciliation.json",result)
    print("Cost estimate",round(estimated,3),"posted",total,"pods",result["account_pods"])


if __name__=="__main__":
    key, action = sys.argv[1:]
    if (key, action) == ("thinking-v1", "costs"):
        print(Path("runs/gamekit-thinking-transfer-v1/cost-reconciliation.json").read_text())
        sys.exit(0)
    stage=stage_for(key)
    if action=="start":
        start(stage)
    elif action=="finish":
        finish(cloud.Api(),stage,flip.read(stage.root/"volume.json")["id"])
    elif action=="worker":
        remote_worker(stage)
    elif action=="costs":
        costs(stage)
    else:
        raise ValueError(action)
