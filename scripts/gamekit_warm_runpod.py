"""One bounded A40 run with durable per-branch archives."""
from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time

from scripts import gamekit_rule_flip_runpod as transport
from scripts import gamekit_warm_transfer as study
from selfplay.orderbook_lab import cloud

ROOT = study.ROOT
NAME = "warm-transfer-120-v1-20261201"
SLOT = "gkwarm120"
HOURS = 4.75
LABELS = (*study.LABELS,"end")
# The previous transport's rent, close and publish helpers accept the experiment root via module configuration.
transport.ROOT = ROOT


def worker():
    assert transport.STORE.is_mount()
    done = []
    try:
        for label in study.LABELS:
            path = ROOT/(label+".log")
            with path.open("x") as out:
                subprocess.run([sys.executable,"-u","-m","scripts.gamekit_warm_transfer",label],
                               stdout=out,stderr=subprocess.STDOUT,check=True)
            assert study.read(ROOT/label/"complete.json")["label"]==label
            transport.publish(label,[ROOT/label,path])
            done.append(label)
    finally:
        end = ROOT/"worker-end.json"
        study.save(end,{"completed":done,"time":time.time()})
        partial = [p for label in study.LABELS if label not in done for p in (ROOT/label,ROOT/(label+".log")) if p.exists()]
        transport.publish("end",[end,*partial])


def collect(remote):
    dest = ROOT/"archives"
    dest.mkdir(exist_ok=True)
    names = remote.text("cd /gamekit-store && find . -maxdepth 1 -name '*.ready.json' -printf '%f\\n'",timeout=25).splitlines()
    for label in LABELS:
        name = label+".ready.json"
        if name not in names or (dest/name).exists():
            continue
        info = json.loads(remote.text("cat /gamekit-store/"+name))
        assert info["name"]==label+".tar" and info["bytes"]>0
        archive = dest/info["name"]
        if not archive.exists():
            part = archive.with_suffix(".part")
            offset = part.stat().st_size if part.exists() else 0
            if offset<info["bytes"]:
                with part.open("ab") as f:
                    remote.run(f"tail -c +{offset+1} /gamekit-store/{archive.name}",stdout=f,timeout=420)
            if part.stat().st_size!=info["bytes"] or study.digest(part)!=info["sha256"]:
                part.rename(dest/f"{label}-bad-{time.time_ns()}")
                raise OSError("Archive did not verify")
            part.rename(archive)
        assert study.digest(archive)==info["sha256"]
        with tarfile.open(archive) as t:
            t.extractall(ROOT/"recovered",filter="data")
        study.save(dest/name,info)
        print("Retrieved",label,flush=True)


def finish(api,volume):
    cloud.SLOT = SLOT
    while (pod:=cloud.load_state()):
        try:
            if time.time()>=pod["deadline_unix"] or cloud._gone(api,pod["id"]):
                transport.close(api,SLOT,pod)
                break
            remote = cloud.remote_for(pod)
            collect(remote)
            if remote.text("cat /workspace/warm.exit 2>/dev/null || true",timeout=25).isdigit():
                collect(remote)
                transport.close(api,SLOT,pod)
                break
        except (OSError,subprocess.SubprocessError):
            pass
        except cloud.ApiError as e:
            if e.status<500 and e.status!=429:
                raise
        time.sleep(25)
    if not (ROOT/"recovered/worker-end.json").exists():
        slot = SLOT+"read"
        reader = transport.rent(api,slot,.50,volume)
        try:
            while time.time()<reader["deadline_unix"]-75:
                try:
                    collect(cloud.remote_for(reader))
                    if (ROOT/"recovered/worker-end.json").exists():
                        break
                except (OSError,subprocess.SubprocessError):
                    pass
                time.sleep(10)
        finally:
            transport.close(api,slot,reader)
    for mark in (ROOT/"archives").glob("*.ready.json"):
        info=study.read(mark)
        assert study.digest(mark.parent/info["name"])==info["sha256"]
    end=study.read(ROOT/"recovered/worker-end.json")
    assert all((ROOT/"archives"/(label+".ready.json")).exists() for label in end["completed"])
    for attempt in range(15):
        try:
            meta=api.call("GET","/global-volumes/"+volume)
            assert meta["name"]==NAME
            api.call("DELETE","/global-volumes/"+volume)
        except cloud.ApiError as e:
            if e.status==404:
                break
            if e.status not in (409,429,500,502,503,504):
                raise
        time.sleep(8)
    else:
        raise RuntimeError("Volume deletion unconfirmed")
    if not (ROOT/"closed.json").exists():
        study.save(ROOT/"closed.json",dict(volume_removed=volume,completed=end["completed"],time=time.time()))
    assert end["completed"]==list(study.LABELS)


def start():
    api=cloud.Api()
    assert not api.pods() and cloud.quote(api,"NVIDIA A40",HOURS,40)["estimate_usd"]<2.84
    files = [Path(f"scripts/{n}.py") for n in ("gamekit_warm_transfer","gamekit_warm_runpod","gamekit_rule_flip","gamekit_rule_flip_runpod")]
    files.extend([ROOT/"bank.json",Path("docs/gamekit-warm-transfer-120.md")])
    study.save(ROOT/"intent.json",dict(time=time.time(),hours=HOURS,ceiling=3.55,hashes={str(p):study.digest(p) for p in files}))
    vol=api.call("POST","/global-volumes",{"name":NAME})
    study.save(ROOT/"volume.json",{"id":vol["id"],"name":vol["name"]})
    pod=transport.rent(api,SLOT,HOURS,vol["id"])
    try:
        remote=cloud.remote_for(pod)
        remote.run("mountpoint -q /gamekit-store")
        cloud.push(remote)
        bundle=io.BytesIO()
        checks={}
        with tarfile.open(fileobj=bundle,mode="w:gz") as tar:
            for p in files:
                tar.add(p,arcname=p)
                checks[str(p)]=study.digest(p)
            for name in ("adapter_model.safetensors","adapter_config.json"):
                tar.add(study.OLD/name,arcname=study.START/name)
                checks[str(study.START/name)]=study.digest(study.OLD/name)
        for path in Path("selfplay/gamekit").glob("*.py"):
            checks[str(path)]=study.digest(path)
        remote.run("cd /workspace/lab && tar xzf -",data=bundle.getvalue(),timeout=600,again=2)
        remote.run("cd /workspace/lab && sha256sum -c -",data="".join(f"{v}  {k}\n" for k,v in checks.items()).encode())
        script=f"""#!/bin/bash
cd /workspace/lab || exit 1
export HF_HOME=/workspace/hf PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
python3 -m venv /workspace/grpo-venv &&
/workspace/grpo-venv/bin/pip install --quiet --disable-pip-version-check {cloud.GRPO_DEPENDENCIES} &&
/workspace/grpo-venv/bin/python -u -m scripts.gamekit_warm_runpod worker
rc=$?
echo "$rc" > /workspace/warm.exit
sleep 180
exec bash /workspace/lab-deadline.sh 0
"""
        remote.run("cat > /workspace/warm.sh",data=script.encode())
        remote.run("nohup setsid bash /workspace/warm.sh >/workspace/warm.log 2>&1 </dev/null &",timeout=35)
        study.save(ROOT/"dispatch.json",dict(id=pod["id"],hashes=checks,time=time.time()))
    except Exception:
        transport.close(api,SLOT,pod)
        raise
    finish(api,vol["id"])


if __name__=="__main__":
    if sys.argv[1]=="start":
        start()
    elif sys.argv[1]=="worker":
        worker()
    elif sys.argv[1]=="finish":
        finish(cloud.Api(),study.read(ROOT/"volume.json")["id"])
