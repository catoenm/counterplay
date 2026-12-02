"""One RunPod worker per paired seed. No laptop or account credential is needed after dispatch."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

from scripts import gamekit_practice_study as study

STORE = Path("/gamekit-store")


def publish(label, paths, *, scores_only=False):
    """Close and hash the completed archive before publishing its separate commit record."""
    name = f"{label}.tar"
    local = Path("/workspace") / name
    def include(info):
        if scores_only and (info.name.endswith((".safetensors", ".bin")) or "adapter" in Path(info.name).parts
                            or any(part.startswith("adapter-") for part in Path(info.name).parts)):
            return None
        return info
    with tarfile.open(local, "w") as tar:
        for path in paths:
            tar.add(path, arcname=path.as_posix(), filter=include)
    marker = STORE / f"{label}.ready.json"
    if marker.exists():
        raise FileExistsError(marker)
    expected = study.digest(local)
    for attempt in range(3):
        try:
            with local.open("rb") as src, (STORE / name).open("wb") as dest:
                shutil.copyfileobj(src, dest, 4 << 20)
            if study.digest(STORE / name) != expected:
                raise OSError(f"Storage readback mismatch: {name}")
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(10)
    marker.write_text(json.dumps({"archive": name, "sha256": expected, "bytes": local.stat().st_size}))
    local.unlink()


def read_calibration():
    marker = STORE / "screen-full.ready.json"
    deadline = time.monotonic() + 8 * 3600
    while not marker.exists():
        if time.monotonic() >= deadline or (STORE / "worker-1-error.json").is_file():
            raise RuntimeError("Calibration did not publish its checkpoint selection")
        time.sleep(45)
    info = json.loads(marker.read_text())
    local = Path("/workspace/screen-copy.tar")
    shutil.copyfile(STORE / info["archive"], local)
    if study.digest(local) != info["sha256"]:
        raise OSError("Calibration archive failed verification")
    with tarfile.open(local) as archive:
        archive.extractall(".", filter="data")
    local.unlink()


def train(config, seed, checkpoint=""):
    folder = study.RUNS / f"{config}-s{seed}"
    if folder.exists():
        raise FileExistsError(folder)
    args = [sys.executable, "-u", "-m", "selfplay.gamekit", "run", f"configs/gamekit/{config}.toml", "--seed", str(seed)]
    if checkpoint:
        args.extend(["--set", f"train.init_from={json.dumps(checkpoint)}"])
    log = Path(f"{config}-s{seed}.log")
    with log.open("x") as output:
        subprocess.run(args, stdout=output, stderr=subprocess.STDOUT, check=True)
    expected = 160 if config == "practice-skill-screen" else 96
    if study.load(folder / "summary.json")["steps"] != expected:
        raise ValueError(f"{folder} stopped before its planned endpoint")
    return folder


def pair(index, block, step):
    seed = block + index
    # Alternate the execution order across workers. The same hardware serves both arms in a pair.
    for arm in (study.ARMS if index % 2 else reversed(study.ARMS)):
        config = f"practice-{arm}"
        folder = train(config, seed, study.checkpoint_path(step))
        paths = [folder, Path(f"{config}-s{seed}.log")]
        publish(f"{config}-s{seed}-scores", paths, scores_only=True)
        publish(f"{config}-s{seed}-full", paths)
        study.verify_run(arm, seed, step)


def main(index):
    if not os.path.ismount(STORE) or index not in (1, 2, 3):
        raise RuntimeError("Expected the study's persistent RunPod mount and a valid worker index")
    if (STORE / f"worker-{index}-started.json").exists():
        raise RuntimeError("This durable worker already has a start record")
    (STORE / f"worker-{index}-started.json").write_text(json.dumps({"time": time.time(), "pid": os.getpid()}))
    try:
        if index == 1:
            folder = train("practice-skill-screen", 4901)
            study.STUDY.mkdir(exist_ok=True)
            selected = study.select_and_confirm()
            paths = [folder, study.STUDY, Path("practice-skill-screen-s4901.log")]
            publish("screen-scores", paths, scores_only=True)
            publish("screen-full", paths)
        else:
            pair(index, 5100, 0)
            read_calibration()
            selected = study.load(study.STUDY / "checkpoint-selection.json")["selected_by_strength"]
        for step, block in study.comparisons(selected):
            if step or index == 1:
                pair(index, block, step)
        (STORE / f"worker-{index}-complete.json").write_text(json.dumps({"time": time.time(), "selected": selected}))
    except Exception as err:
        (STORE / f"worker-{index}-error.json").write_text(json.dumps({"time": time.time(), "error_type": type(err).__name__,
                                                                    "reason": str(err)[:800]}))
        # Even a failure keeps its existing readings and logs.
        paths = [p for p in study.RUNS.glob("practice*") if p.is_dir()] + list(Path(".").glob("practice*.log"))
        if paths:
            publish(f"worker-{index}-partial", paths)
        raise


if __name__ == "__main__":
    main(int(sys.argv[1]))
