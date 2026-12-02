"""Run lab experiments on one rented RunPod GPU, then delete it.

    python -m selfplay.orderbook_lab.cloud prices
    python -m selfplay.orderbook_lab.cloud status
    python -m selfplay.orderbook_lab.cloud go configs/lab/sft-signal.toml --seeds 1 --hours 2 --max-usd 3 --yes
    python -m selfplay.orderbook_lab.cloud down

Nothing is rented without ``--yes``; without it the plan and cost are printed
and the command stops. Every pod is also given a deadline it is meant to enforce
itself, by deleting or stopping itself with the pod-scoped key RunPod provides.
That is not reliable: on 2026-11-20 it worked on two pods and was refused
(HTTP 403) on another, for reasons not yet known. The self-delete is checked at
teardown and recorded in ``runs/lab/cloud/history/``. Treat this launcher as the
only thing that ends a pod.
"""
from __future__ import annotations

import argparse
import importlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parents[2]
API = "https://api.runpod.io/v2"
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
PREFIX = "orderbook-lab-"                      # only pods with this name prefix are ever touched
DEFAULT_GPU = "NVIDIA GeForce RTX 4090"
DEFAULT_KEY = ROOT / ".secrets/cardinal-gpu/rental_ed25519"
CLOUD = ROOT / "runs/lab/cloud"                # local state; /runs/ is not tracked by git
REMOTE = "/workspace/lab"
SHIPPED = ("selfplay/__init__.py", "selfplay/orderbook_screen.py", "selfplay/arena",
           "selfplay/orderbook_lab", "selfplay/exchange", "selfplay/exchange_lab", "selfplay/exchange_grpo", "selfplay/poker", "selfplay/battery", "selfplay/duel", "selfplay/gamekit", "configs")
GRPO_DEPENDENCIES = "'trl[vllm]==1.18.2' 'peft==0.22.0' pillow ninja"   # brings vllm 0.33 and a torch built for CUDA 13
# Three kinds of experiment share this launcher. A config under configs/exchange/ belongs to the exchange lab and
# one under configs/grpo/ to the GRPO trainer, which needs its own software and a newer GPU driver.
# "start" names the files that make up a starting point (``train.init_from``) in each lab: a checkpoint's
# weights, or a trained adapter.
LABS = {"lab": {"module": "selfplay.orderbook_lab", "runs": "runs/lab", "venv": "/workspace/lab-venv",
                "packages": None, "system_packages": True, "cuda": "12.8", "check": "torch, transformers",
                "start": ("state.pt",)},
        "exchange": {"module": "selfplay.exchange_lab", "runs": "runs/exchange", "venv": "/workspace/lab-venv",
                     "packages": None, "system_packages": True, "cuda": "12.8", "check": "torch, transformers",
                     "start": ("state.pt",)},
        "grpo": {"module": "selfplay.exchange_grpo", "runs": "runs/grpo", "venv": "/workspace/grpo-venv",
                 "packages": GRPO_DEPENDENCIES, "system_packages": False, "cuda": "13.0",
                 "check": "torch, transformers, trl, vllm, peft",
                 "start": ("adapter_config.json", "adapter_model.safetensors")},
        "poker": {"module": "selfplay.poker", "runs": "runs/poker", "venv": "/workspace/grpo-venv",
                  "packages": GRPO_DEPENDENCIES, "system_packages": False, "cuda": "13.0",
                  "check": "torch, transformers, trl, vllm, peft",
                  "start": ("adapter_config.json", "adapter_model.safetensors")},
        "duel": {"module": "selfplay.duel", "runs": "runs/duel", "venv": "/workspace/grpo-venv",
                 "packages": GRPO_DEPENDENCIES, "system_packages": False, "cuda": "13.0",
                 "check": "torch, transformers, trl, vllm, peft",
                 "start": ("adapter_config.json", "adapter_model.safetensors")},
        "gamekit": {"module": "selfplay.gamekit", "runs": "runs/gamekit", "venv": "/workspace/grpo-venv",
                    "packages": GRPO_DEPENDENCIES, "system_packages": False, "cuda": "13.0",
                    "check": "torch, transformers, trl, vllm, peft",
                    "start": ("adapter_config.json", "adapter_model.safetensors")}}
DEPENDENCIES = "transformers==5.20.2 safetensors==0.8.0 tokenizers==0.23.3"
STORAGE_USD_PER_GB_HOUR = 0.10 / 720           # container disk while running
SELF_DELETE_WAIT = 90                          # seconds to watch a pod delete itself
TICK = 5.0                                     # seconds between checks of a remote command's real-time limit
RETRY_PAUSE = 8.0                              # seconds before repeating a command whose SSH connection failed (grows each time)
SLOT = ""                                      # set by --slot: a launch running beside another keeps its own records

DEADLINE_SCRIPT = r"""#!/bin/bash
# Deletes this pod after the given number of seconds, using RunPod's pod-scoped key.
for name in RUNPOD_POD_ID RUNPOD_API_KEY; do
  if [ -z "${!name}" ]; then export "$name=$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$name=//p")"; fi
done
echo $$ > /workspace/lab-deadline.pid
sleep "$1"
pause=${2:-15}
# Every way of ending the pod is tried in turn, deleting before stopping. One that works kills this
# script, so reaching the next line means the previous one failed. Output is logged without the key.
clean() { local text=${1//"$RUNPOD_API_KEY"/[key]}; echo "${text:0:300}" | tr '\n' ' '; }
attempt() {
  local label=$1 out status; shift
  out=$("$@" 2>&1); status=$?
  echo "$label: exit $status: $(clean "$out")"
  sleep "$pause"
}
api() { curl -sS -m 30 -w ' http %{http_code}' -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' "$@"; }
echo "version: $(clean "$(runpodctl version 2>&1 | head -n 1)")"
attempt "runpodctl pod delete" runpodctl pod delete "$RUNPOD_POD_ID"
attempt "api delete" api -X DELETE "@API@/pods/$RUNPOD_POD_ID"
attempt "runpodctl remove pod" runpodctl remove pod "$RUNPOD_POD_ID"
attempt "runpodctl pod stop" runpodctl pod stop "$RUNPOD_POD_ID"
attempt "api stop" api -X POST -d '{"action":"stop"}' "@API@/pods/$RUNPOD_POD_ID/action"
attempt "runpodctl stop pod" runpodctl stop pod "$RUNPOD_POD_ID"
echo "nothing ended the pod"
""".replace("@API@", API)
DEADLINE_CHECK = r"""#!/bin/bash
# Reports whether the self-delete above can work, without printing the key.
for name in RUNPOD_POD_ID RUNPOD_API_KEY; do
  if [ -z "${!name}" ]; then export "$name=$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^$name=//p")"; fi
done
yesno() { if "$@" >/dev/null 2>&1; then echo yes; else echo no; fi; }
echo "tool=$(yesno command -v runpodctl) id=$(yesno test -n "$RUNPOD_POD_ID") key=$(yesno test -n "$RUNPOD_API_KEY")" \
     "running=$(yesno kill -0 "$(cat /workspace/lab-deadline.pid 2>/dev/null)")"
"""


class ApiError(RuntimeError):
    def __init__(self, status: int, detail: str = ""):
        self.status = status
        super().__init__(f"RunPod returned HTTP {status}" + (f": {detail}" if detail else ""))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise RuntimeError("Refusing to follow a redirect with the API key attached")


def _api_key() -> str:
    if os.environ.get("RUNPOD_API_KEY"):
        return os.environ["RUNPOD_API_KEY"]
    path = ROOT / ".env"
    for line in path.read_text().splitlines() if path.exists() else []:
        line = line.strip().removeprefix("export ")
        if line.startswith("RUNPOD_API_KEY="):
            parts = shlex.split(line.split("=", 1)[1], comments=True)
            if len(parts) == 1 and parts[0]:
                return parts[0]
    raise RuntimeError("RUNPOD_API_KEY is not set in the environment or in .env")


class Api:
    def __init__(self, key: str | None = None):
        self._key = key or _api_key()
        self._opener = urllib.request.build_opener(_NoRedirect)

    def call(self, method: str, path: str, body: dict | None = None):
        request = urllib.request.Request(
            API + path, data=json.dumps(body).encode() if body is not None else None, method=method,
            headers={"Authorization": "Bearer " + self._key, "Content-Type": "application/json"})
        try:
            with self._opener.open(request, timeout=60) as response:
                raw = response.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as error:
            detail = error.read(2000).decode(errors="replace").replace(self._key, "[key]")
            raise ApiError(error.code, detail) from None

    def pods(self) -> list[dict]:
        rows, cursor = [], None
        for _ in range(100):
            query = {"includeClusterPods": "true", **({"cursor": cursor} if cursor else {})}
            page = self.call("GET", "/pods?" + urllib.parse.urlencode(query))
            rows += page["pods"]
            if not page["pagination"]["hasNextPage"]:
                return rows
            cursor = page["pagination"]["nextCursor"]
        raise RuntimeError("Pod listing did not end")

    def gpus(self) -> list[dict]:
        return self.call("GET", "/catalog/gpus")["gpus"]


class Remote:
    """Runs shell commands on the pod over SSH."""

    def __init__(self, host: str, port: int, key: Path, known_hosts: Path):
        if not re.fullmatch(r"[A-Za-z0-9.-]+", host) or host.startswith("-") or not 0 < int(port) < 65536:
            raise ValueError("Unexpected SSH endpoint from the provider")
        self.base = ["ssh", "-i", str(key), "-p", str(port), "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
                     "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={known_hosts}",
                     "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", f"root@{host}"]

    def run(self, command: str, *, data: bytes | None = None, timeout: int = 600, check: bool = True,
            stdout=subprocess.PIPE, again: int = 0) -> subprocess.CompletedProcess:
        """``timeout`` is real elapsed time. A plain subprocess timeout does not count time this computer
        spends asleep, so a command that stalled across a sleep would never be ended by it.

        ``again`` repeats the command that many times when SSH itself fails (exit 255: the connection was
        refused or dropped, which happens when several launches share this computer's link). Only for
        commands that are safe to run twice."""
        for attempt in range(again + 1):
            done = self._once(command, data=data, timeout=timeout, stdout=stdout)
            if done.returncode != 255 or attempt == again:
                break
            time.sleep(RETRY_PAUSE * (attempt + 1))
        if check:
            done.check_returncode()
        return done

    def _once(self, command: str, *, data: bytes | None, timeout: int, stdout) -> subprocess.CompletedProcess:
        deadline, result = time.time() + timeout, {}
        with subprocess.Popen(self.base + [command], stdin=subprocess.PIPE, stdout=stdout, stderr=subprocess.PIPE) as process:
            # communicate() runs once, to the end, in a helper thread while this thread watches the clock.
            # Calling it again after a timeout does not send the rest of the input: that stalled two uploads.
            def work():
                try:
                    result["out"], result["err"] = process.communicate(data if data is not None else b"")
                except BaseException as error:
                    result["error"] = error

            helper = threading.Thread(target=work, daemon=True)
            helper.start()
            try:
                while helper.is_alive():
                    helper.join(TICK)
                    if helper.is_alive() and time.time() >= deadline:
                        process.kill()
                        helper.join(30)
                        raise subprocess.TimeoutExpired(process.args, timeout, output=result.get("out"))
            except BaseException:
                process.kill()
                raise
        if "error" in result:
            raise result["error"]
        return subprocess.CompletedProcess(process.args, process.returncode, result.get("out"), result.get("err"))

    def text(self, command: str, **kwargs) -> str:
        return self.run(command, **kwargs).stdout.decode(errors="replace").strip()


# ----- local state -----
def _state_file() -> Path:
    return CLOUD / (f"pod-{SLOT}.json" if SLOT else "pod.json")


def load_state() -> dict | None:
    path = _state_file()
    return json.loads(path.read_text()) if path.exists() else None


def save_state(state: dict) -> None:
    CLOUD.mkdir(parents=True, exist_ok=True)
    scratch = _state_file().with_suffix(".tmp")   # replaced in one step, so another launch never reads half a file
    scratch.write_text(json.dumps(state, indent=2, sort_keys=True))
    os.replace(scratch, _state_file())


def remote_for(state: dict) -> Remote:
    return Remote(state["host"], state["port"], Path(state["key"]), CLOUD / f"known_hosts-{state['name']}")


def lab_pods(api) -> list[dict]:
    return [pod for pod in api.pods() if str(pod.get("name", "")).startswith(PREFIX)]


def unclaimed_pods(api) -> list[dict]:
    """Orderbook-lab pods that no other launch on this machine has recorded, by id or by name.

    A launch records its pod's name before creating it, so a pod another launch is
    still renting counts as claimed. This launch's own pod is not claimed by others.
    """
    claimed = set()
    for path in CLOUD.glob("pod*.json"):
        if path != _state_file():
            try:
                other = json.loads(path.read_text())
            except (OSError, ValueError):   # that launch finished and removed its record meanwhile
                continue
            claimed |= {str(other[key]) for key in ("id", "name") if other.get(key)}
    return [pod for pod in lab_pods(api) if pod["id"] not in claimed and pod.get("name") not in claimed]


def lid_is_closed() -> bool:
    """True on a Mac laptop with its lid shut. It then sleeps whatever else is done, and a sleeping
    computer cannot copy results back or delete the pod."""
    try:
        found = subprocess.run(["ioreg", "-r", "-k", "AppleClamshellState", "-d", "4"], capture_output=True, text=True,
                               timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return '"AppleClamshellState" = Yes' in found


# ----- cost -----
def quote(api, gpu: str, hours: float, disk_gb: int) -> dict:
    match = [g for g in api.gpus() if g.get("id") == gpu]
    price = (match[0].get("price") or {}).get("secure") if match else None
    if not match or not match[0].get("secure") or not price:
        raise ValueError(f"{gpu!r} is not offered in the secure cloud; run the 'prices' command")
    rate = price + disk_gb * STORAGE_USD_PER_GB_HOUR
    return {"gpu": gpu, "gpu_usd_per_hour": price, "usd_per_hour": rate, "hours": hours,
            "estimate_usd": rate * hours, "memory_gb": match[0].get("memory")}


# ----- lifecycle -----
def up(api, *, gpu: str, hours: float, max_usd: float, disk_gb: int = 40, key: Path = DEFAULT_KEY,
       confirm: bool = False, closed_lid_ok: bool = False, connect=Remote, echo=print,
       wait_seconds: int = 900, min_cuda: str = "12.8", global_volume: str | None = None) -> dict | None:
    if load_state():
        raise RuntimeError(f"A pod is already recorded in runs/lab/cloud/{_state_file().name}; run 'down' first")
    if unclaimed_pods(api):
        raise RuntimeError("The account already has an orderbook-lab pod that no launch here owns; "
                           "run 'status', then 'down'")
    if not key.is_file() or not Path(str(key) + ".pub").is_file():
        raise ValueError(f"SSH key pair not found at {key}")
    public = Path(str(key) + ".pub").read_text().strip()
    if not public.startswith("ssh-") or "\n" in public:
        raise ValueError(f"{key}.pub is not a single public key")
    q = quote(api, gpu, hours, disk_gb)
    echo(f"Plan: one {gpu} ({q['memory_gb']} GB) at ${q['gpu_usd_per_hour']:.2f}/hour for at most {hours:g} hours; "
         f"most it can cost ${q['estimate_usd']:.2f} (limit ${max_usd:.2f}).")
    if q["estimate_usd"] > max_usd:
        raise ValueError(f"Estimated ${q['estimate_usd']:.2f} exceeds --max-usd {max_usd:.2f}; nothing was rented")
    if not confirm:
        echo("Dry run: nothing was rented. Add --yes to rent it.")
        return None
    if lid_is_closed() and not closed_lid_ok:
        raise RuntimeError("This laptop's lid is closed, so it will sleep and could not end the pod; "
                           "open it and keep it open until the pod is deleted. Nothing was rented")
    name = PREFIX + uuid.uuid4().hex[:8]
    state = {"name": name, "phase": "creating", "gpu": gpu, "key": str(key), "created_unix": time.time(),
             "deadline_unix": time.time() + hours * 3600, "max_usd": max_usd, **q}
    save_state(state)   # written first, so a create with an unclear outcome is still findable by name
    try:
        mounts = {"global": [{"volumeId": global_volume, "path": "/gamekit-store"}]} if global_volume else {}
        pod = api.call("POST", "/pods", {
            "name": name, "cloud": "SECURE", "image": IMAGE, "env": {"PUBLIC_KEY": public}, "mounts": mounts,
            "gpu": {"id": gpu, "count": 1, "minCudaVersion": min_cuda}, "disk": disk_gb,
            "ports": ["22/tcp"], "startSsh": True, "startJupyter": False})
        state.update(id=pod["id"], phase="starting")
        save_state(state)
        echo(f"Rented pod {pod['id']} ({name}).")
        if pod.get("cost") is not None and pod["cost"] > q["gpu_usd_per_hour"] + 0.01:
            raise RuntimeError(f"Pod costs ${pod['cost']}/hour, more than the quoted ${q['gpu_usd_per_hour']}")
        started = time.time()
        while True:   # wait for the provider to publish a direct SSH endpoint, then for SSH to answer
            direct = (api.call("GET", f"/pods/{pod['id']}").get("ssh") or {}).get("direct")
            if direct:
                remote = connect(direct["host"], direct["port"], key, CLOUD / f"known_hosts-{name}")
                if remote.run("true", check=False, timeout=40).returncode == 0:
                    break
            if time.time() - started > wait_seconds:
                raise RuntimeError("The pod did not become reachable over SSH in time")
            time.sleep(10)
        state.update(host=direct["host"], port=direct["port"], phase="ready")
        seconds = max(60, int(state["deadline_unix"] - time.time()))
        remote.run("cat > /workspace/lab-deadline.sh", data=DEADLINE_SCRIPT.encode(), again=3)
        remote.run(f"nohup setsid bash /workspace/lab-deadline.sh {seconds} > /workspace/lab-deadline.log 2>&1 "
                   "< /dev/null & sleep 1", timeout=60)
        remote.run("cat > /workspace/lab-deadline-check.sh", data=DEADLINE_CHECK.encode(), again=3)
        state["deadline_check"] = remote.text("bash /workspace/lab-deadline-check.sh", again=3)
        state["deadline_armed"] = state["deadline_check"] == "tool=yes id=yes key=yes running=yes"
        save_state(state)
        if not state["deadline_armed"]:
            raise RuntimeError(f"Could not arm the pod's own deadline ({state['deadline_check']})")
        echo(f"Pod is ready. Its own self-delete is set for {seconds / 3600:.2f} hours, but that has been refused on "
             "some pods, so this launcher is what ends the pod.")
        return state
    except BaseException:
        echo("Renting or setup failed; deleting any orderbook-lab pod.")
        down(api, echo=echo)
        raise


def _pod_status(api, pod_id: str) -> str | None:
    """The provider's status for a pod, or None once it no longer lists the pod."""
    try:
        return str(api.call("GET", f"/pods/{pod_id}").get("status"))
    except ApiError as error:
        if error.status == 404:
            return None
        raise


def _gone(api, pod_id: str) -> bool:
    return _pod_status(api, pod_id) is None


def check_self_delete(api, remote, state: dict, echo=print) -> None:
    """Ask the pod to end itself the way its deadline would, and record what happened.

    This is the only way to know the deadline can really fire. The script's output
    (key removed on the pod) is kept, so a failure says which step refused.
    """
    try:
        done = remote.run("bash /workspace/lab-deadline.sh 0 2>&1", check=False, timeout=240)
        output = done.stdout
    except subprocess.TimeoutExpired as error:   # the connection can hang when the pod dies under it
        output = error.stdout
    except (subprocess.SubprocessError, OSError):
        output = b""
    state["self_delete_log"] = (output or b"").decode(errors="replace").strip()[-2000:]
    started = time.time()
    while (status := _pod_status(api, state["id"])) is not None and time.time() - started < SELF_DELETE_WAIT:
        time.sleep(5)
    state["self_delete_worked"] = status is None
    state["self_stop_worked"] = status is not None and status != "RUNNING"
    if state["self_delete_worked"]:
        echo("The pod deleted itself, so its deadline mechanism works.")
    elif state["self_stop_worked"]:
        echo(f"The pod could not delete itself but did stop itself (status {status}), so its deadline would have "
             "ended the GPU charge. Deleting it now.")
    else:
        echo("WARNING: the pod could not delete itself; its deadline would not have fired. Deleting it now.")
    if not state["self_delete_worked"]:
        for line in state["self_delete_log"].splitlines():
            echo("  on the pod: " + line)


def down(api, *, echo=print, wait_seconds: int = 180, remote=None) -> list[str]:
    """Delete every orderbook-lab pod in the account and confirm each is gone.

    Pods recorded by a launch running under another ``--slot`` are left for that
    launch to delete. With ``remote``, the pod is first asked to delete itself the
    way its deadline would. The account-level delete below runs either way.
    """
    state = load_state()
    ids = {pod["id"] for pod in unclaimed_pods(api)} | ({state["id"]} if state and state.get("id") else set())
    if remote is not None and state and state.get("id"):
        check_self_delete(api, remote, state, echo)
    for pod_id in sorted(ids):
        try:
            api.call("DELETE", f"/pods/{pod_id}")
        except ApiError as error:
            if error.status != 404:
                raise
        started = time.time()
        while not _gone(api, pod_id):
            if time.time() - started > wait_seconds:
                raise RuntimeError(f"Pod {pod_id} still exists after the delete request; check the RunPod console")
            time.sleep(5)
        echo(f"Pod {pod_id} is deleted (the provider no longer lists it).")
    if state:
        hours = (time.time() - state["created_unix"]) / 3600
        state.update(phase="deleted", deleted_unix=time.time(),
                     approximate_cost_usd=round(hours * state["usd_per_hour"], 2))
        (CLOUD / "history").mkdir(parents=True, exist_ok=True)
        (CLOUD / "history" / f"{state['name']}.json").write_text(json.dumps(state, indent=2, sort_keys=True))
        _state_file().unlink()
        if state.get("id"):
            echo(f"Ran about {hours:.2f} hours, roughly ${state['approximate_cost_usd']:.2f} at the quoted rate "
                 "(the RunPod bill is the authority).")
    if not ids:
        echo("No orderbook-lab pods exist.")
    return sorted(ids)


# ----- work on the pod -----
def lab_for(config: str) -> dict[str, str]:
    """Which lab runs this config: configs/exchange/..., configs/grpo/..., configs/poker/..., configs/duel/... and
    configs/gamekit/... have their own, the order-book lab takes everything else."""
    folder = Path(config).parts[1:2]
    return LABS[folder[0] if folder and folder[0] in LABS and folder[0] != "lab" else "lab"]


def starting_checkpoint(config: str, overrides: list[str]) -> str | None:
    """Check the experiment's settings here, before anything is rented, and return the checkpoint
    folder it starts from (``train.init_from``), which has to be copied to the pod."""
    lab = lab_for(config)
    load = importlib.import_module(lab["module"] + ".config").load   # no torch needed
    start = load(ROOT / config, overrides).train.init_from
    if not start:
        return None
    path = Path(start)
    if path.is_absolute() or ".." in path.parts or path.parts[:2] != tuple(lab["runs"].split("/")) \
            or not all((ROOT / path / name).is_file() for name in lab["start"]):
        raise ValueError(f"train.init_from must be a folder under {lab['runs']}/ on this machine that holds "
                         f"{' and '.join(lab['start'])}")
    return path.as_posix()


def code_archive(checkpoint: str | None = None) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for relative in SHIPPED:
            archive.add(ROOT / relative, arcname=relative,
                        filter=lambda item: None if "__pycache__" in item.name or item.name.endswith(".pyc") else item)
        if checkpoint:
            lab = next(lab for lab in LABS.values() if Path(checkpoint).parts[:2] == tuple(lab["runs"].split("/")))
            for name in lab["start"]:
                archive.add(ROOT / checkpoint / name, arcname=f"{checkpoint}/{name}")
    return buffer.getvalue()


def push(remote, echo=print, checkpoint: str | None = None) -> None:
    remote.run(f"mkdir -p {REMOTE} && tar xzf - -C {REMOTE}", data=code_archive(checkpoint), timeout=900, again=2)
    echo("Code copied to the pod." + (f" Starting checkpoint {checkpoint} copied too." if checkpoint else ""))


def setup(remote, echo=print, lab: dict | None = None) -> None:
    lab = lab or LABS["lab"]
    venv, names = lab["venv"], [name.strip() for name in lab["check"].split(",")]
    site = " --system-site-packages" if lab["system_packages"] else ""
    try:
        # The marker makes this safe to repeat: an install cut off halfway is thrown away, not taken for finished.
        remote.run(f"test -f {venv}/.ready || (rm -rf {venv} && python3 -m venv{site} {venv} "
                   f"&& {venv}/bin/pip install --quiet --disable-pip-version-check {lab['packages'] or DEPENDENCIES} "
                   f"&& touch {venv}/.ready)", timeout=1800, again=2)
    except subprocess.CalledProcessError as error:        # say why: a failed install is otherwise a bare exit code
        said = b" ".join(part for part in (error.stdout, error.stderr) if part).decode(errors="replace")
        echo("The software install on the pod failed: " + " ".join(said.split())[-700:])
        raise
    versions = ", ".join(f"'{name}', {name}.__version__" for name in names)
    echo("Pod check: " + remote.text(
        f"{venv}/bin/python -c \"import {', '.join(names)}; print({versions}, "
        f"'gpu', torch.cuda.get_device_name(0))\"", timeout=300, again=2)
        + " driver " + remote.text("nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1", timeout=60, again=2))


def job_script(config: str, seeds: list[int], overrides: list[str]) -> str:
    """Runs one experiment per seed, in order. ``--resume`` makes restarting the job safe."""
    path = Path(config)
    if path.is_absolute() or ".." in path.parts or path.parts[0] != "configs":
        raise ValueError("The config must be a path under configs/ in this repository")
    sets = " ".join("--set " + shlex.quote(item) for item in overrides)
    lines = ["#!/bin/bash", f"cd {REMOTE}", "export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1", "status=0"]
    for seed in seeds:
        lines.append(f"{lab_for(config)['venv']}/bin/python -m {lab_for(config)['module']} run {shlex.quote(config)} "
                     f"--seed {int(seed)} --resume {sets} || status=$?")
    lines += [f"echo $status > {REMOTE}/job.exit", ""]
    return "\n".join(lines)


def check_outputs_are_new(config: str, seeds: list[int]) -> None:
    """Copying results back merges into the lab's runs folder, so an earlier run of the same name would be overwritten."""
    runs = lab_for(config)["runs"]
    existing = [f"{runs}/{Path(config).stem}-s{int(seed)}" for seed in seeds
                if (ROOT / f"{runs}/{Path(config).stem}-s{int(seed)}").exists()]
    if existing:
        raise ValueError(f"{', '.join(existing)} already holds results that this run would overwrite; "
                         "move it, or copy the config under a new name")


def start(remote, config: str, seeds: list[int], overrides: list[str], echo=print) -> None:
    remote.run(f"cat > {REMOTE}/job.sh && rm -f {REMOTE}/job.exit", data=job_script(config, seeds, overrides).encode())
    # One simple backgrounded command with every stream redirected. A `cd X && ... &` list would run in a
    # subshell that keeps the SSH output open, so this call would not return until the job ended.
    remote.run(f"nohup setsid bash {REMOTE}/job.sh > {REMOTE}/job.log 2>&1 < /dev/null & sleep 1", timeout=60)
    echo(f"Started {config} for seeds {seeds}.")


def poll(remote) -> dict:
    exit_code = remote.text(f"cat {REMOTE}/job.exit 2>/dev/null || true", timeout=60)
    tail = remote.text(f"grep -v 'Loading weights' {REMOTE}/job.log 2>/dev/null | tail -n 4 || true", timeout=60)
    return {"done": exit_code != "", "exit": int(exit_code) if exit_code else None, "tail": tail}


def extract_results(archive: Path, destination: Path = ROOT) -> None:
    with tarfile.open(archive) as bundle:
        bundle.extractall(destination, filter="data")   # refuses paths that escape the destination


def pull(remote, *, checkpoints: bool = True, echo=print, skip: str | None = None, live: bool = False) -> None:
    """Copy both labs' run folders and the job log back. ``skip`` is a folder not to bring back (a checkpoint sent up).
    ``live`` is for a copy taken while the job is still writing: a file that changes as it is read makes tar
    exit 1, and the copy is still worth having."""
    exclude = ("" if checkpoints else "--exclude='*.pt' ") + (f"--exclude={shlex.quote(skip)} " if skip else "")
    folders = [lab["runs"] for lab in LABS.values()]
    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder) / "results.tar.gz"
        with archive.open("wb") as stream:
            remote.run(f"cd {REMOTE} && mkdir -p {' '.join(folders)} && touch job.log && "
                       f"tar czf - {exclude}{' '.join(folders)} job.log" + (" || [ $? -eq 1 ]" if live else ""),
                       stdout=stream, timeout=1800)
        extract_results(archive, Path(folder) / "incoming")
        for runs in folders:
            if (Path(folder) / "incoming" / runs).is_dir():
                shutil.copytree(Path(folder) / "incoming" / runs, ROOT / runs, dirs_exist_ok=True)
        CLOUD.mkdir(parents=True, exist_ok=True)
        log = CLOUD / (f"job-{SLOT}.log" if SLOT else "job.log")
        shutil.copy(Path(folder) / "incoming/job.log", log)
    echo(f"Results copied to {' and '.join(f'{runs}/' for runs in folders)} (log at runs/lab/cloud/{log.name}).")


def go(api, config: str, seeds: list[int], overrides: list[str], *, poll_seconds: int = 60, pull_minutes: float = 0,
       echo=print, **up_arguments):
    """Rent, run, copy results back, delete. The pod is deleted even when a step fails. With ``pull_minutes``
    the results so far are also copied back that often while the job runs, so a long run that is cut off (this
    computer sleeping, the deadline) leaves what it had finished."""
    job_script(config, seeds, overrides)   # reject a bad config path before renting anything
    check_outputs_are_new(config, seeds)
    checkpoint = starting_checkpoint(config, overrides)   # also rejects bad settings before renting
    lab = lab_for(config)
    state = up(api, echo=echo, min_cuda=lab["cuda"], **up_arguments)
    if state is None:
        return None
    remote, collect = None, False
    try:
        remote = remote_for(state)
        push(remote, echo, checkpoint)
        setup(remote, echo, lab)
        collect = True   # from here the pod may hold results, even if starting or watching the job fails
        start(remote, config, seeds, overrides, echo)
        last, failures, seen, copied = "", 0, time.time(), time.time()
        while True:
            time.sleep(poll_seconds)
            if time.time() - seen > poll_seconds + 180:   # far longer than one round of this loop can take
                echo(f"This computer was asleep for about {(time.time() - seen - poll_seconds) / 60:.0f} minutes; "
                     "the pod kept running and billing.")
            seen = time.time()
            if time.time() > state["deadline_unix"] - 300:
                echo("Close to the deadline: collecting what exists and stopping.")
                break
            try:
                progress = poll(remote)
                failures = 0
            except (subprocess.SubprocessError, OSError):
                failures += 1
                if failures >= 5:
                    echo("Lost contact with the pod.")
                    break
                continue
            if progress["tail"] != last:
                last = progress["tail"]
                echo(last.splitlines()[-1] if last else "(no output yet)")
            if progress["done"]:
                echo(f"Job finished with exit code {progress['exit']}.")
                break
            if pull_minutes and time.time() - copied >= pull_minutes * 60:
                copied = time.time()
                try:
                    pull(remote, echo=lambda _: None, skip=checkpoint, live=True)
                except Exception as error:   # a copy along the way is a convenience; the run goes on without it
                    echo(f"Could not copy results along the way ({type(error).__name__}).")
    finally:
        try:
            if collect:
                pull(remote, echo=echo, skip=checkpoint)
        except Exception as error:   # the pod must be deleted whether or not the copy worked
            echo(f"Could not copy results back ({type(error).__name__}).")
        finally:
            down(api, echo=echo, remote=remote)
    return state


def status(api, echo=print) -> None:
    pods = api.pods()
    echo(f"{len(pods)} pod(s) in the account.")
    for pod in pods:
        mine = str(pod.get("name", "")).startswith(PREFIX)
        echo(f"  {pod.get('id')}  {pod.get('name')}  {pod.get('status')}  ${pod.get('cost')}/hour"
             + ("  <- orderbook-lab" if mine else ""))
    recorded = [json.loads(path.read_text()) for path in sorted(CLOUD.glob("pod*.json"))]   # every slot
    for state in recorded:
        left = (state["deadline_unix"] - time.time()) / 3600
        echo(f"Recorded pod: {state['name']} phase {state['phase']}, deadline in {left:.2f} hours, "
             f"self-delete armed: {state.get('deadline_armed', False)}")
    if not recorded:
        echo("No pod is recorded locally.")


def main(argv: list[str] | None = None) -> None:
    global SLOT
    parser = argparse.ArgumentParser(prog="python -m selfplay.orderbook_lab.cloud", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--slot", default="", help="a short name for this launch, so that two can run at the same "
                                                   "time; goes before the command")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prices", help="list GPUs and hourly prices (read-only)")
    commands.add_parser("status", help="list pods and the locally recorded pod (read-only)")
    commands.add_parser("down", help="delete every orderbook-lab pod and confirm")
    for name, text in (("up", "rent a pod and arm its deadline"), ("go", "rent, run, copy results back, delete")):
        command = commands.add_parser(name, help=text)
        if name == "go":
            command.add_argument("config", help="config path under configs/")
            command.add_argument("--seeds", type=int, nargs="+", default=[1])
            command.add_argument("--set", action="append", default=[], metavar="section.key=value")
        command.add_argument("--gpu", default=DEFAULT_GPU)
        command.add_argument("--hours", type=float, required=True, help="deadline; the pod deletes itself after this")
        command.add_argument("--max-usd", type=float, required=True, help="refuse if the worst case costs more")
        command.add_argument("--disk-gb", type=int, default=40)
        command.add_argument("--yes", action="store_true", help="actually rent; without it this is a dry run")
        if name == "go":
            command.add_argument("--pull-every", type=float, default=0, metavar="MINUTES",
                                 help="also copy results back this often while the job runs (0: only at the end)")
        command.add_argument("--closed-lid-ok", action="store_true",
                             help="rent although the laptop lid is closed; only when something is known to keep "
                                  "this computer awake that way")
    run = commands.add_parser("run", help="start an experiment on the recorded pod")
    run.add_argument("config")
    run.add_argument("--seeds", type=int, nargs="+", default=[1])
    run.add_argument("--set", action="append", default=[], metavar="section.key=value")
    commands.add_parser("logs", help="show the job's latest output")
    fetch = commands.add_parser("pull", help="copy results from the pod to runs/lab/")
    fetch.add_argument("--no-checkpoints", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9]{0,12}", args.slot):
        raise SystemExit("Stopped: --slot takes up to 12 lowercase letters or digits")
    SLOT = args.slot
    try:
        _dispatch(args)
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        raise SystemExit(f"Stopped: {error}") from None


def _dispatch(args) -> None:
    global SLOT
    api = Api()
    if args.command == "prices":
        for g in sorted(api.gpus(), key=lambda g: (g.get("price") or {}).get("secure") or 1e9):
            if g.get("secure") and (g.get("price") or {}).get("secure"):
                print(f"${g['price']['secure']:5.2f}/hour  {g.get('memory'):>4} GB  {g['id']}")
    elif args.command == "status":
        status(api)
    elif args.command == "down":   # every launch's pod: each named slot with a record, then the unnamed one
        for slot in [path.stem[len("pod-"):] for path in sorted(CLOUD.glob("pod-*.json"))] + [""]:
            SLOT = slot
            state = load_state()   # a reachable pod is first asked to delete itself, which tests its deadline
            down(api, remote=remote_for(state) if state and state.get("phase") == "ready" else None)
    elif args.command in ("up", "go"):
        arguments = dict(gpu=args.gpu, hours=args.hours, max_usd=args.max_usd, disk_gb=args.disk_gb, confirm=args.yes,
                         closed_lid_ok=args.closed_lid_ok)
        if args.command == "up":
            up(api, **arguments)
        else:
            go(api, args.config, args.seeds, args.set, pull_minutes=args.pull_every, **arguments)
    else:
        state = load_state()
        if not state or state.get("phase") != "ready":
            raise SystemExit("No ready pod is recorded; use 'up' or 'go' first")
        remote = remote_for(state)
        if args.command == "run":
            job_script(args.config, args.seeds, args.set)
            check_outputs_are_new(args.config, args.seeds)
            push(remote, checkpoint=starting_checkpoint(args.config, args.set))
            setup(remote, lab=lab_for(args.config))
            start(remote, args.config, args.seeds, args.set)
        elif args.command == "logs":
            progress = poll(remote)
            print(progress["tail"])
            print("finished with exit code " + str(progress["exit"]) if progress["done"] else "still running")
        else:
            pull(remote, checkpoints=not args.no_checkpoints)


if __name__ == "__main__":
    main()
