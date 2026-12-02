"""One finite RunPod job. Publish every completed arm on durable storage before deletion."""
from __future__ import annotations
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time

from selfplay.orderbook_lab import cloud
from scripts import gamekit_rule_flip as study

ROOT=study.ROOT
STORE=Path("/gamekit-store")
NAME="rule-flip-120-v1-20261201"
SLOT="gkflip120"
HOURS=8.25


def publish(label,paths):
    tmp=Path("/workspace")/(label+".tar")
    with tarfile.open(tmp,"w") as tar:
        for p in paths:
            tar.add(p,arcname=p.relative_to(ROOT))
    sha=study.digest(tmp)
    remote=STORE/tmp.name
    shutil.copyfile(tmp,remote)
    if study.digest(remote)!=sha:raise OSError("Backup hash mismatch")
    pending=STORE/(label+".ready.tmp")
    study.save(pending,{"name":tmp.name,"bytes":tmp.stat().st_size,"sha256":sha})
    pending.rename(STORE/(label+".ready.json"))
    tmp.unlink()


def worker():
    assert STORE.is_mount()
    complete=[]
    try:
        for s in study.SEEDS:
            for arm in (study.ARMS if s%2 else study.ARMS[::-1]):
                label=f"{arm}-{s}"
                log=ROOT/(label+".log")
                with log.open("x") as f:
                    subprocess.run([sys.executable,"-u","-m","scripts.gamekit_rule_flip",arm,str(s)],
                                   stdout=f,stderr=subprocess.STDOUT,check=True)
                assert study.read(ROOT/label/"complete.json")["steps"]==study.STEPS
                publish(label,[ROOT/label,log])
                complete.append(label)
    finally:
        marker=ROOT/"worker-end.json"
        study.save(marker,{"completed":complete,"time":time.time()})
        files=[marker]
        for p in ROOT.glob("*-61??*"):
            if p.name.split(".")[0] not in complete:files.append(p)
        publish("end",files)


def rent(api,slot,hours,vol):
    cloud.SLOT=slot
    if cloud.load_state() or (ROOT/(slot+"-pod.json")).exists():raise RuntimeError("Existing allocation")
    study.save(ROOT/(slot+"-intent.json"),{"hours":hours,"volume":vol,"time":time.time()})
    for i in range(12):
        try:
            p=cloud.up(api,gpu="NVIDIA A40",hours=hours,max_usd=round(hours*.596+.01,2),confirm=True,
                       closed_lid_ok=True,min_cuda="13.0",global_volume=vol)
            break
        except cloud.ApiError as e:
            if e.status!=400 or "no longer any instances available" not in str(e) or cloud.load_state() or i==11:raise
            time.sleep(10)
    study.save(ROOT/(slot+"-pod.json"),{k:p[k] for k in ("id","name","deadline_unix","usd_per_hour","created_unix")})
    return p


def close(api,slot,p):
    cloud.SLOT=slot
    if not cloud._gone(api,p["id"]):
        try:api.call("DELETE","/pods/"+p["id"])
        except cloud.ApiError as e:
            if e.status!=404:raise
    for i in range(20):
        if cloud._gone(api,p["id"]):
            path=ROOT/(slot+"-closed.json")
            if not path.exists():study.save(path,{"id":p["id"],"time":time.time()})
            state=cloud.load_state()
            if state and state.get("id")==p["id"]:cloud._state_file().unlink()
            return
        time.sleep(3)
    raise RuntimeError("Deletion unconfirmed")


def collect(r):
    dest=ROOT/"archives";dest.mkdir(exist_ok=True)
    names=r.text("cd /gamekit-store && find . -maxdepth 1 -name '*.ready.json' -printf '%f\\n'",timeout=30).splitlines()
    for name in names:
        if not re.fullmatch(r"(?:(?:solver|selfplay)-610[123]|end)\.ready\.json",name) or (dest/name).exists():continue
        info=json.loads(r.text(f"cat /gamekit-store/{name}"))
        assert info["name"]==name.replace(".ready.json",".tar") and re.fullmatch(r"[a-f0-9]{64}",info["sha256"])
        archive=dest/info["name"]
        if not archive.exists():
            part=archive.with_suffix(".part")
            offset=part.stat().st_size if part.exists() else 0
            with part.open("ab") as f:
                if offset<info["bytes"]:
                    r.run(f"tail -c +{offset+1} /gamekit-store/{archive.name}",stdout=f,timeout=420)
            if part.stat().st_size!=info["bytes"] or study.digest(part)!=info["sha256"]:
                part.rename(dest/f"{archive.name}.invalid-{time.time_ns()}")
                raise OSError("Archive readback mismatch")
            part.rename(archive)
        assert study.digest(archive)==info["sha256"]
        with tarfile.open(archive) as tar:tar.extractall(ROOT/"recovered",filter="data")
        study.save(dest/name,info);print("Verified",name,flush=True)


def finish(api,volume):
    cloud.SLOT=SLOT
    while (p:=cloud.load_state()):
        try:
            if time.time()>=p["deadline_unix"] or cloud._gone(api,p["id"]):
                close(api,SLOT,p);break
            r=cloud.remote_for(p)
            collect(r)
            code=r.text("cat /workspace/rule-flip.exit 2>/dev/null || true",timeout=25)
            if code.isdigit():close(api,SLOT,p);break
        except (OSError,subprocess.SubprocessError):pass
        except cloud.ApiError as e:
            if e.status<500 and e.status!=429:raise
        time.sleep(35)
    if not (ROOT/"archives/end.ready.json").exists() or not all((ROOT/f"archives/{a}-{s}.ready.json").exists() for a in study.ARMS for s in study.SEEDS):
        slot=SLOT+"read";reader=rent(api,slot,.65,volume)
        try:
            while time.time()<reader["deadline_unix"]-120:
                try:collect(cloud.remote_for(reader));break
                except (OSError,subprocess.SubprocessError):time.sleep(10)
        finally:close(api,slot,reader)
    end=study.read(ROOT/"recovered/worker-end.json")
    assert set(end["completed"])=={f"{a}-{s}" for a in study.ARMS for s in study.SEEDS}
    from scripts.gamekit_rule_flip_results import report
    report()
    for marker in (ROOT/"archives").glob("*.ready.json"):
        m=study.read(marker)
        assert study.digest(marker.parent/m["name"])==m["sha256"]
    assert api.call("GET","/global-volumes/"+volume)["name"]==NAME
    api.call("DELETE","/global-volumes/"+volume)
    try:api.call("GET","/global-volumes/"+volume)
    except cloud.ApiError as e:
        if e.status!=404:raise
    else:raise RuntimeError("Storage still active")
    study.save(ROOT/"closed.json",{"study_volume_removed":volume,"time":time.time(),"complete_arms":6})


def start():
    api=cloud.Api()
    assert not api.pods() and cloud.quote(api,"NVIDIA A40",HOURS,40)["estimate_usd"]<4.93
    study.save(ROOT/"intent.json",{"time":time.time(),"hours":HOURS,"ceiling":5.90,"bank":study.digest(ROOT/"hands.json")})
    vol=api.call("POST","/global-volumes",{"name":NAME})
    study.save(ROOT/"volume.json",{"id":vol["id"],"name":vol["name"]})
    p=rent(api,SLOT,HOURS,vol["id"])
    try:
        r=cloud.remote_for(p);r.run("mountpoint -q /gamekit-store")
        cloud.push(r)
        data=io.BytesIO(); checks={}
        with tarfile.open(fileobj=data,mode="w:gz") as tar:
            for path in (Path("scripts/gamekit_rule_flip.py"),Path("scripts/gamekit_rule_flip_runpod.py"),ROOT/"hands.json"):
                tar.add(path,arcname=path);checks[str(path)]=study.digest(path)
            for name in ("adapter_model.safetensors","adapter_config.json"):
                tar.add(study.OLD/name,arcname=study.START/name);checks[str(study.START/name)]=study.digest(study.OLD/name)
        for path in Path("selfplay/gamekit").glob("*.py"):checks[str(path)]=study.digest(path)
        r.run("cd /workspace/lab && tar xzf -",data=data.getvalue(),timeout=600,again=2)
        r.run("cd /workspace/lab && sha256sum -c -",data="".join(f"{v}  {k}\n" for k,v in checks.items()).encode())
        shell=f"""#!/bin/bash
cd /workspace/lab || exit 1
export HF_HOME=/workspace/hf PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
python3 -m venv /workspace/grpo-venv &&
/workspace/grpo-venv/bin/pip install --quiet --disable-pip-version-check {cloud.GRPO_DEPENDENCIES} &&
/workspace/grpo-venv/bin/python -u -m scripts.gamekit_rule_flip_runpod worker
rc=$?
echo "$rc" >/workspace/rule-flip.exit
sleep 180
exec bash /workspace/lab-deadline.sh 0
"""
        r.run("cat > /workspace/rule-flip.sh",data=shell.encode())
        r.run("nohup setsid bash /workspace/rule-flip.sh >/workspace/rule-flip.log 2>&1 </dev/null &",timeout=35)
        study.save(ROOT/"dispatch.json",{"id":p["id"],"hashes":checks,"time":time.time()})
    except Exception:
        close(api,SLOT,p);raise
    finish(api,vol["id"])


if __name__=="__main__":
    if sys.argv[1]=="worker":worker()
    elif sys.argv[1]=="finish":finish(cloud.Api(),study.read(ROOT/"volume.json")["id"])
    elif sys.argv[1]=="start":start()
