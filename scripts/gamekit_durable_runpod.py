"""Run and retrieve the practice study with independent RunPod storage and on-pod handoffs."""
from __future__ import annotations

import argparse
import fcntl
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time
from statistics import mean

from selfplay.orderbook_lab import cloud
from scripts import gamekit_practice_study as study

ROOT = cloud.ROOT / "runs/gamekit-practice-durable-v1"
HOURS = {1: 26, 2: 21.5, 3: 21.5}
VOLUME = study.load(ROOT / "volume.json")["id"] if (ROOT / "volume.json").exists() else ""
SLUG = re.compile(r"(?:screen|practice-(?:random|targeted)-s5[123]0[123])-(?:scores|full)|worker-[123]-partial")


def exclusive(path, data):
    with path.open("x") as handle:
        json.dump(data, handle, indent=2)


def upload_scripts(remote):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name in ("gamekit_practice_study", "gamekit_durable_worker"):
            file = Path(f"scripts/{name}.py")
            tar.add(file, arcname=str(file))
    remote.run("cd /workspace/lab && tar xf -", data=buffer.getvalue(), timeout=90, again=2)


def close_exact(api, state, reason):
    if not cloud._gone(api, state["id"]):
        try:
            api.call("DELETE", "/pods/" + state["id"])
        except cloud.ApiError as error:
            if error.status != 404:
                raise
    for _ in range(15):
        if cloud._gone(api, state["id"]):
            break
        time.sleep(4)
    else:
        raise RuntimeError(f"Deletion unconfirmed for {state['id']}")
    exclusive(ROOT / f"{cloud.SLOT}-closed.json", {"id": state["id"], "reason": reason, "verified_gone": time.time()})
    if cloud.load_state() and cloud.load_state().get("id") == state["id"]:
        cloud._state_file().unlink()


def watch_dispatched(index):
    """A lost SSH connection or provider read must never terminate a healthy dispatched job."""
    cloud.SLOT = f"gkdsv{index}"
    state = cloud.load_state()
    if not state or state["id"] != study.load(ROOT / f"{cloud.SLOT}-pod.json")["id"]:
        raise ValueError("Cannot identify the exact dispatched worker")
    api, remote = cloud.Api(), cloud.remote_for(state)
    while True:
        if time.time() >= state["deadline_unix"]:
            reason = "deadline"
            break
        try:
            if cloud._gone(api, state["id"]):
                reason = "provider no longer lists worker"
                break
            code = remote.text("cat /workspace/lab/durable.exit 2>/dev/null || true", timeout=30)
            if code in ("0", "1", "2") or code.isdigit():
                reason = f"worker exit {code}"
                break
        except (OSError, subprocess.SubprocessError, cloud.ApiError):
            pass
        time.sleep(50)
    for attempt in range(10):
        try:
            close_exact(api, state, reason)
            return
        except (OSError, cloud.ApiError):
            if attempt == 9:
                raise
            time.sleep(20)


def launch(index, retry_capacity=False):
    cloud.SLOT = f"gkdsv{index}"
    hours = HOURS[index]
    api = cloud.Api()
    if retry_capacity:
        previous = (ROOT / f"launch-{index}.log").read_text()
        if ("RunPod returned HTTP 400" not in previous or "no longer any instances available" not in previous
                or "Rented pod " in previous or cloud.load_state() or (ROOT / f"{cloud.SLOT}-pod.json").exists()):
            raise ValueError("The earlier launch is not a confirmed capacity rejection")
        exclusive(ROOT / f"{cloud.SLOT}-capacity-retry.json", {"started": time.time()})
    else:
        exclusive(ROOT / f"{cloud.SLOT}-intent.json", {"hours": hours, "volume": VOLUME})
    for attempt in range(15):
        try:
            state = cloud.up(api, gpu="NVIDIA A40", hours=hours, max_usd=round(0.596 * hours, 2) + 0.01,
                             confirm=True, min_cuda="13.0", global_volume=VOLUME)
            break
        except cloud.ApiError as error:
            if (error.status != 400 or "no longer any instances available" not in str(error)
                    or cloud.load_state() or attempt == 14):
                raise
            time.sleep(40 + index * 3)
    exclusive(ROOT / f"{cloud.SLOT}-pod.json", {k: state[k] for k in ("id", "name", "deadline_unix", "usd_per_hour")})
    remote = cloud.remote_for(state)
    try:
        remote.run("mountpoint -q /gamekit-store", again=2)
        cloud.push(remote)
        upload_scripts(remote)
        # Both successful and failed workers publish their records, then release their own GPU.
        script = f"""#!/bin/bash
cd /workspace/lab || exit 1
export HF_HOME=/workspace/hf PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
python3 -m venv /workspace/grpo-venv &&
/workspace/grpo-venv/bin/pip install --quiet --disable-pip-version-check {cloud.GRPO_DEPENDENCIES} &&
/workspace/grpo-venv/bin/python -u -m scripts.gamekit_durable_worker {index}
echo $? > /workspace/lab/durable.exit
sleep 120
exec bash /workspace/lab-deadline.sh 0 2
"""
        remote.run("cat > /workspace/lab/durable.sh", data=script.encode(), again=2)
        remote.run("nohup setsid bash /workspace/lab/durable.sh >/workspace/lab/durable.log 2>&1 </dev/null &", timeout=40)
    except Exception:
        close_exact(api, state, "bootstrap failed")
        raise
    watch_dispatched(index)


def download(remote, marker):
    label = marker.removesuffix(".ready.json")
    if not SLUG.fullmatch(label):
        raise ValueError("Unexpected receipt in study volume")
    archive = label + ".tar"
    dest = ROOT / "archives"
    dest.mkdir(exist_ok=True)
    ready = dest / marker
    if ready.is_file():
        return
    info = json.loads(remote.text(f"cat /gamekit-store/{marker}", timeout=30))
    if info["archive"] != archive or not re.fullmatch(r"[0-9a-f]{64}",info["sha256"]):
        raise ValueError("Invalid archive manifest")
    partial = dest / (archive + ".part")
    final = dest / archive
    if not final.exists():
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > info["bytes"]:
            raise ValueError("Invalid partial download")
        with partial.open("ab") as handle:
            if offset < info["bytes"]:
                remote.run(f"tail -c +{offset+1} /gamekit-store/{archive}", stdout=handle, timeout=420)
        if partial.stat().st_size != info["bytes"] or study.digest(partial) != info["sha256"]:
            # Preserve the bad copy for inspection and restart the next transfer from byte zero.
            partial.rename(dest / f"{archive}.invalid-{time.time_ns()}")
            raise OSError("Incomplete or mismatched archive")
        partial.rename(final)
    elif study.digest(final) != info["sha256"]:
        raise ValueError("Saved archive hash mismatch")
    if label.endswith("-full"):
        with tarfile.open(final) as tar:
            tar.extractall(ROOT / "recovered", filter="data")
    exclusive(ready, info)
    print(f"Verified {label}", flush=True)


def collect(remote):
    # Read only complete, explicitly committed archives. Small score files are transferred first.
    markers = remote.text("cd /gamekit-store && find . -maxdepth 1 -name '*.ready.json' -printf '%f\\n'", timeout=40).splitlines()
    for marker in sorted(markers, key=lambda m: ("-full.ready" in m, m)):
        download(remote, marker)
    signals = remote.text("cd /gamekit-store && find . -maxdepth 1 -name 'worker-*.json' ! -name '*.ready.json' -printf '%f\\n'", timeout=40)
    for name in signals.splitlines():
        if re.fullmatch(r"worker-[123]-(started|complete|error)\.json", name) and not (ROOT / name).exists():
            exclusive(ROOT / name, json.loads(remote.text(f"cat /gamekit-store/{name}")))


def expected_archives():
    labels = ["screen"] + [f"practice-{arm}-s{b+i}" for arm in study.ARMS for b in (5100, 5200, 5300) for i in (1,2,3)]
    return [ROOT / "archives" / f"{label}-{part}.ready.json" for label in labels for part in ("scores","full")]


def finalize():
    if not all(p.is_file() for p in expected_archives()):
        return False
    previous = Path.cwd()
    try:
        os.chdir(ROOT / "recovered")
        selected = study.load(study.STUDY / "checkpoint-selection.json")["selected_by_strength"]
        result_path = study.STUDY / "paired-results.json"
        if not result_path.exists():
            study.report(selected)
        result = study.load(result_path)
        if len(result["pairs"]) != 9 or result["missing"]:
            raise RuntimeError("Data are preserved; result verification needs investigation")
    finally:
        os.chdir(previous)
    return True


def write_results():
    base = ROOT / "recovered" / study.STUDY
    result = study.load(base / "paired-results.json")
    selected = study.load(base / "checkpoint-selection.json")["selected_by_strength"]
    confirmed = result["confirmation"]["three_levels_confirmed"]
    lines = ["# Game-kit practice results", "",
             f"Checkpoint steps in screening order: {selected}. Independent confirmation of all three levels: {confirmed}.",
             "", "Mean change in expected payoff against the solver, in normalized units. Higher is better.",
             "", "| Starting step | Game | Random gain | Targeted gain | Targeted minus random | Three paired differences |",
             "|---:|---|---:|---:|---:|---|"]
    for step in selected:
        pairs = sorted((p for p in result["pairs"] if p["start_step"] == step), key=lambda p: p["training_seed"])
        for game in study.ENDPOINTS:
            random_gain, targeted_gain = [mean(p[arm][game]["against_solver"]["change"] for p in pairs) for arm in study.ARMS]
            effects = [p["paired"][game]["against_solver"] for p in pairs]
            lines.append(f"| {step} | {game} | {random_gain:+.4f} | {targeted_gain:+.4f} | {mean(effects):+.4f} | "
                         + ", ".join(f"{x:+.4f}" for x in effects) + " |")
    lines.extend(["", "Each arm received 96 updates for each of three seeds. The paired data file includes starting and "
                  "ending scores, legal reply rates, exploitability, and a sensitivity check that plays a random legal move "
                  "when a reply is invalid. The skill ranking uses separate calibration games."])
    (ROOT / "results.md").write_text("\n".join(lines) + "\n")


def finish():
    with (ROOT / "manager.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        while any((cloud.CLOUD / f"pod-gkdsv{i}.json").exists() for i in HOURS):
            time.sleep(45)
        api = cloud.Api()
        if not finalize():
            cloud.SLOT = "gkdsread1"
            exclusive(ROOT / "reader-intent.json", {"hours": 1.5, "max_usd": 0.91, "volume": VOLUME})
            reader = cloud.up(api, gpu="NVIDIA A40", hours=1.5, max_usd=0.91, confirm=True, global_volume=VOLUME)
            try:
                remote = cloud.remote_for(reader)
                while time.time() < reader["deadline_unix"] - 120:
                    try:
                        collect(remote)
                    except (OSError, subprocess.SubprocessError):
                        time.sleep(15)
                        continue
                    if finalize():
                        break
                    if any(ROOT.glob("worker-*-error.json")):
                        break
                    if all((ROOT / f"worker-{i}-complete.json").exists() for i in HOURS):
                        time.sleep(10)
                    else:
                        break   # compute has ended; another reader cannot create missing results
            finally:
                close_exact(api, reader, "readback ended")
        if not finalize():
            raise RuntimeError("Incomplete experiment. All available artifacts are preserved on the study volume.")
        write_results()
        # Remove our temporary cloud copy only after verifying all archive bytes on the Mac.
        for marker in expected_archives():
            info = study.load(marker)
            if study.digest(marker.parent / info["archive"]) != info["sha256"]:
                raise ValueError("Local backup verification failed; keep the volume")
        volume = api.call("GET", "/global-volumes/" + VOLUME)
        if volume["name"] != study.load(ROOT / "volume.json")["name"]:
            raise ValueError("Storage identity mismatch")
        api.call("DELETE", "/global-volumes/" + VOLUME)
        try:
            api.call("GET", "/global-volumes/" + VOLUME)
        except cloud.ApiError as err:
            if err.status != 404:
                raise
        else:
            raise RuntimeError("Volume deletion not confirmed")
        exclusive(ROOT / "complete.json", {"verified_archive_count": 38, "verified_seed_pairs": 9,
                                          "temporary_volume_removed": True, "time": time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, choices=[1,2,3])
    parser.add_argument("--retry-capacity", action="store_true")
    parser.add_argument("--watch-dispatched", type=int, choices=[1,2,3])
    parser.add_argument("--finish", action="store_true")
    args = parser.parse_args()
    if args.finish:
        finish()
        return
    if args.watch_dispatched:
        watch_dispatched(args.watch_dispatched)
        return
    if args.worker:
        launch(args.worker, args.retry_capacity)
        return
    with (ROOT / "manager.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        children = []
        for i in HOURS:
            if not (ROOT / f"gkdsv{i}-intent.json").exists():
                with (ROOT / f"launch-{i}.log").open("a") as log:
                    children.append(subprocess.Popen([sys.executable, "-u", "-m", "scripts.gamekit_durable_runpod", "--worker", str(i)],
                                                     stdout=log, stderr=subprocess.STDOUT))
        while True:
            for i in HOURS:
                path = cloud.CLOUD / f"pod-gkdsv{i}.json"
                if path.exists():
                    state = study.load(path)
                    if state.get("phase") == "ready":
                        try:
                            collect(cloud.remote_for(state))
                            break
                        except (OSError, ValueError, subprocess.SubprocessError) as error:
                            print(f"Collecting via worker {i}: {type(error).__name__}", flush=True)
            if all(p.poll() is not None for p in children) and not any((cloud.CLOUD/f"pod-gkdsv{i}.json").exists() for i in HOURS):
                break
            time.sleep(45)
        if not finalize():
            raise SystemExit("Outputs remain on durable storage; attach a reader to retrieve outstanding archives.")
        print("Verified all nine paired comparisons.", flush=True)


if __name__ == "__main__":
    main()
