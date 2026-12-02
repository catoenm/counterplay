"""One bounded RunPod job per paired seed, with durable outputs and exact cleanup."""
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

from scripts import gamekit_teacher_study as study
from selfplay.orderbook_lab import cloud

ROOT = study.ROOT
STORE = Path("/gamekit-store")
HOURS = 7.65
ARCHIVE = re.compile(r"(?:random|teacher)-540[123]|end-540[123]")
VOLUME_NAME = "gk-teacher-120-20261130-v1"


def publish(label, paths):
    tmp = Path("/workspace") / (label+".tar")
    with tarfile.open(tmp,"w") as tar:
        for path in paths:
            tar.add(path,arcname=path.relative_to(ROOT))
    name = tmp.name
    committed = STORE/(label+".json")
    if committed.exists():
        raise FileExistsError(committed)
    shutil.copyfile(tmp,STORE/name)
    sha = study.digest(tmp)
    if study.digest(STORE/name) != sha:
        raise OSError("Uploaded file hash mismatch")
    study.save_new(committed,{"name":name,"bytes":tmp.stat().st_size,"sha256":sha})
    tmp.unlink()


def worker(seed):
    if not STORE.is_mount() or seed not in study.SEEDS:
        raise ValueError("Expected dedicated training volume and valid seed")
    arms = study.ARMS if seed % 2 else study.ARMS[::-1]
    completed = []
    marker = ROOT/f"end-{seed}.json"
    try:
        for arm in arms:
            label=f"{arm}-{seed}"
            log=ROOT/(label+".log")
            with log.open("x") as stream:
                subprocess.run([sys.executable,"-u","-m","scripts.gamekit_teacher_study",arm,str(seed)],
                               stdout=stream,stderr=subprocess.STDOUT,check=True)
            folder=ROOT/label
            if study.load(folder/"summary.json")["steps"]!=study.STEPS:
                raise RuntimeError("Short training run")
            publish(label,[folder,log])
            completed.append(label)
    finally:
        study.save_new(marker,{"completed":completed,"time":time.time()})
        paths=[marker]
        if len(completed)<2:
            paths += list(ROOT.glob(f"*-{seed}.log"))
            paths += [p for p in ROOT.glob(f"*-{seed}") if p.is_dir() and p.name not in completed]
        publish(f"end-{seed}",paths)


def rent(api,slot,hours,volume):
    cloud.SLOT=slot
    if cloud.load_state() or (ROOT/(slot+"-pod.json")).exists():
        raise ValueError("Slot already allocated")
    study.save_new(ROOT/(slot+"-intent.json"),{"hours":hours,"volume":volume,"time":time.time()})
    for attempt in range(12):
        try:
            pod=cloud.up(api,gpu="NVIDIA A40",hours=hours,max_usd=round(0.596*hours+0.01,2),
                         confirm=True,closed_lid_ok=True,min_cuda="13.0",global_volume=volume)
            break
        except cloud.ApiError as e:
            if e.status!=400 or "no longer any instances available" not in str(e) or cloud.load_state() or attempt==11:
                raise
            time.sleep(10)
    study.save_new(ROOT/(slot+"-pod.json"),{k:pod[k] for k in ("id","name","usd_per_hour","created_unix","deadline_unix")})
    return pod


def close(api,slot,pod):
    cloud.SLOT=slot
    if not cloud._gone(api,pod["id"]):
        try:
            api.call("DELETE","/pods/"+pod["id"])
        except cloud.ApiError as e:
            if e.status!=404:
                raise
    for _ in range(15):
        if cloud._gone(api,pod["id"]):
            if not (ROOT/(slot+"-closed.json")).exists():
                study.save_new(ROOT/(slot+"-closed.json"),{"id":pod["id"],"verified":time.time()})
            state=cloud.load_state()
            if state and state.get("id")==pod["id"]:
                cloud._state_file().unlink()
            return
        time.sleep(3)
    raise RuntimeError("Exact resource deletion unconfirmed")


def package():
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode="w:gz") as tar:
        for path in (Path("scripts/gamekit_teacher_study.py"),Path("scripts/gamekit_teacher_runpod.py"),study.BANK):
            tar.add(path,arcname=path)
        for name in ("adapter_config.json","adapter_model.safetensors"):
            tar.add(study.SOURCE/name,arcname=study.REMOTE_START/name)
    return buf.getvalue()


def launch(api,seed,volume,payload):
    slot=f"gkteach{seed}"
    pod=rent(api,slot,HOURS,volume)
    remote=cloud.remote_for(pod)
    try:
        remote.run("mountpoint -q /gamekit-store")
        cloud.push(remote)
        remote.run("cd /workspace/lab && tar xzf -",data=payload,timeout=600,again=2)
        checks={study.BANK:study.digest(study.BANK),study.REMOTE_START/"adapter_model.safetensors":study.digest(study.SOURCE/"adapter_model.safetensors")}
        checks.update({p:study.digest(p) for p in [Path("scripts/gamekit_teacher_runpod.py"),Path("scripts/gamekit_teacher_study.py"),*Path("selfplay/gamekit").glob("*.py")]})
        remote.run("cd /workspace/lab && sha256sum -c -",data="".join(f"{v}  {p}\n" for p,v in checks.items()).encode())
        cmd=f"""#!/bin/bash
cd /workspace/lab || exit 1
export HF_HOME=/workspace/hf PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
python3 -m venv /workspace/grpo-venv &&
/workspace/grpo-venv/bin/pip install --quiet --disable-pip-version-check {cloud.GRPO_DEPENDENCIES} &&
/workspace/grpo-venv/bin/python -u -m scripts.gamekit_teacher_runpod worker {seed}
rc=$?
echo "$rc" > /workspace/teacher.exit
sleep 150
exec bash /workspace/lab-deadline.sh 0
"""
        remote.run("cat > /workspace/teacher.sh",data=cmd.encode())
        remote.run("nohup setsid bash /workspace/teacher.sh >/workspace/teacher.log 2>&1 </dev/null &",timeout=30)
        study.save_new(ROOT/(slot+"-dispatch.json"),{"id":pod["id"],"seed":seed,"source_hashes":{str(k):v for k,v in checks.items()},"time":time.time()})
    except Exception:
        close(api,slot,pod)
        raise


def collect(remote):
    dest=ROOT/"archives"
    dest.mkdir(exist_ok=True)
    names=remote.text("cd /gamekit-store && find . -maxdepth 1 -name '*.json' -printf '%f\\n'",timeout=35).splitlines()
    for filename in sorted(names):
        label=filename.removesuffix(".json")
        if not ARCHIVE.fullmatch(label) or (dest/filename).exists():
            continue
        info=json.loads(remote.text(f"cat /gamekit-store/{filename}"))
        if info["name"] != label+".tar" or not re.fullmatch("[a-f0-9]{64}",info["sha256"]):
            raise ValueError("Unexpected archive identity")
        path=dest/info["name"]
        part=path.with_suffix(".part")
        if not path.exists():
            offset=part.stat().st_size if part.exists() else 0
            with part.open("ab") as f:
                if offset<info["bytes"]:
                    remote.run(f"tail -c +{offset+1} /gamekit-store/{label}.tar",stdout=f,timeout=360)
            if part.stat().st_size!=info["bytes"] or study.digest(part)!=info["sha256"]:
                part.rename(dest/f"{label}.incomplete-{time.time_ns()}")
                raise OSError("Archive readback mismatch")
            part.rename(path)
        if study.digest(path)!=info["sha256"]:
            raise ValueError("Local archive verification failed")
        with tarfile.open(path) as tar:
            tar.extractall(ROOT/"recovered",filter="data")
        study.save_new(dest/filename,info)
        print("Retrieved and verified",label,flush=True)


def receipts():
    return all((ROOT/"archives"/f"{kind}-{s}.json").exists() for s in study.SEEDS for kind in (*study.ARMS,"end"))


def manage(api,volume):
    while True:
        active=[]
        for seed in study.SEEDS:
            slot=f"gkteach{seed}"
            path=ROOT/(slot+"-pod.json")
            if not path.exists() or (ROOT/(slot+"-closed.json")).exists():
                continue
            cloud.SLOT=slot
            state=cloud.load_state() or study.load(path)
            if time.time()>=state["deadline_unix"] or cloud._gone(api,state["id"]):
                close(api,slot,state)
            else:
                active.append((slot,state))
        if not active:
            break
        for slot,state in active:
            try:
                remote=cloud.remote_for(state)
                collect(remote)
                rc=remote.text("cat /workspace/teacher.exit 2>/dev/null || true",timeout=30)
                if rc.isdigit():
                    close(api,slot,state)
                break
            except (OSError,subprocess.SubprocessError):
                continue
        time.sleep(45)
    if not receipts():
        slot="gkteachread"
        reader=rent(api,slot,0.65,volume)
        try:
            remote=cloud.remote_for(reader)
            while time.time()<reader["deadline_unix"]-90:
                try:
                    collect(remote)
                    break
                except (OSError,subprocess.SubprocessError):
                    time.sleep(10)
        finally:
            close(api,slot,reader)
    if not receipts():
        raise RuntimeError("Some arms did not finish; inspect saved partial results before removing cloud storage")
    from scripts.gamekit_teacher_results import report
    report()
    for marker in (ROOT/"archives").glob("*.json"):
        data=study.load(marker)
        if study.digest(marker.parent/data["name"])!=data["sha256"]:
            raise ValueError("Backup verification failed")
    if api.call("GET","/global-volumes/"+volume)["name"]!=VOLUME_NAME:
        raise ValueError("Study storage identity mismatch")
    api.call("DELETE","/global-volumes/"+volume)
    try:
        api.call("GET","/global-volumes/"+volume)
    except cloud.ApiError as e:
        if e.status!=404:
            raise
    else:
        raise RuntimeError("Storage deletion not confirmed")
    study.save_new(ROOT/"closed.json",{"paired_seeds":3,"verified_archives":9,"volume_removed":True,"time":time.time()})


def start():
    api=cloud.Api()
    if api.pods() or not study.BANK.exists():
        raise RuntimeError("Expected no active pods and a frozen experiment")
    if cloud.quote(api,"NVIDIA A40",HOURS,40)["estimate_usd"]>4.56:
        raise RuntimeError("Price exceeds frozen per-worker budget")
    study.save_new(ROOT/"intent.json",{"time":time.time(),"limit_usd":14.80,"prior_committed":235.11,"seeds":study.SEEDS,
                                      "volume_name":VOLUME_NAME,"curriculum":study.digest(study.BANK)})
    volume=api.call("POST","/global-volumes",{"name":VOLUME_NAME})
    study.save_new(ROOT/"volume.json",{k:volume[k] for k in ("name","id")})
    payload=package()
    for seed in study.SEEDS:
        launch(api,seed,volume["id"],payload)
    manage(api,volume["id"])


if __name__=="__main__":
    if sys.argv[1]=="worker":
        worker(int(sys.argv[2]))
    elif sys.argv[1]=="monitor":
        manage(cloud.Api(),study.load(ROOT/"volume.json")["id"])
    elif sys.argv[1]=="start":
        start()
