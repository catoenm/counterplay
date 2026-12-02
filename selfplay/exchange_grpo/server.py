"""Start a vLLM server for a stage of a run, wait until it answers, and always stop it afterwards."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from typing import Iterator
import urllib.error
import urllib.request

SERVED_NAME = "candidate"


def command(model: str, *, port: int, memory: float, context_tokens: int) -> list[str]:
    """The server command. ``model`` is a Hugging Face id or a folder holding a merged model."""
    executable = Path(sys.executable).parent / "vllm"
    return [str(executable), "serve", model, "--host", "127.0.0.1", "--port", str(port),
            "--served-model-name", SERVED_NAME, "--gpu-memory-utilization", str(memory),
            "--max-model-len", str(context_tokens)]


def _ready(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/models", timeout=5) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
        return False


def _in_use(port: int) -> bool:
    """Whether something on this machine already accepts connections on the port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(2)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def _serves(url: str) -> str | None:
    """The model folder or id the server at ``url`` says it loaded, when it says."""
    try:
        with urllib.request.urlopen(url + "/models", timeout=5) as response:
            listed = json.loads(response.read()).get("data") or [{}]
            return listed[0].get("root")
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, ValueError):
        return None


@contextmanager
def serving(launch: list[str], *, port: int, log: Path, start_seconds: float = 900.0, poll: float = 2.0,
            model: str | None = None) -> Iterator[str]:
    """Run a server command and yield its base URL once it answers. The server is stopped on the way out,
    whatever happened inside.

    The port must be free first, and with ``model`` the server that answers must say it loaded that model.
    Without these checks a port that something else already answers on looks like a server that started:
    on RunPod, port 8001 is a proxy to port 8000, so a second server asked to listen there died while every
    request meant for it was answered by the first. Games "between two models" were one model against itself.
    """
    url = f"http://127.0.0.1:{port}/v1"
    if _in_use(port):
        raise RuntimeError(f"Port {port} is already in use on this machine, so a server cannot be started on it")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as stream:
        process = subprocess.Popen(launch, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.time() + start_seconds
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"The inference server stopped while starting (exit {process.returncode}); "
                                       f"last lines of {log}:\n{_tail(log)}")
                if _ready(url):
                    break
                if time.time() > deadline:
                    raise RuntimeError(f"The inference server did not answer within {start_seconds:.0f} seconds; "
                                       f"last lines of {log}:\n{_tail(log)}")
                time.sleep(poll)
            loaded = _serves(url) if model is not None else None
            if model is not None and loaded is not None and loaded != model:
                raise RuntimeError(f"The server on port {port} says it loaded {loaded}, not {model}")
            yield url
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=30)


def _tail(path: Path, lines: int = 12) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return "(no log)"
