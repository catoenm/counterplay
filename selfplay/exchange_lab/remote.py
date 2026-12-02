"""A seat played by a model behind an OpenAI-compatible server (vLLM and the like).

The server does the generation; this side only builds prompts, sends them in
parallel and reads the orders out of each answer. Nothing here needs torch, and
only the standard library is used.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import random
import threading
import time
from typing import Any
import urllib.error
import urllib.request

from selfplay.exchange.text import render

from .decisions import orders_text


class Refused(Exception):
    """The server understood the request and would not serve it (for example, a prompt too long for it)."""


def _post(url: str, body: dict[str, Any], timeout: float, attempts: int = 3) -> dict[str, Any]:
    data = json.dumps(body).encode()
    for attempt in range(attempts):
        request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            if error.code < 500:
                raise Refused(f"HTTP {error.code}: {error.read().decode(errors='replace')[:300]}") from None
            if attempt == attempts - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == attempts - 1:
                raise
        time.sleep(1.0 + attempt)
    raise AssertionError("unreachable")


def endpoint_actor(base_url: str, model: str, *, thinking: bool = False, max_tokens: int = 512, temperature: float = 0.0,
                   concurrency: int = 64, timeout: float = 300.0, extra: dict[str, Any] | None = None):
    """An actor (see ``game.play_games``) that asks a chat-completions server for each turn.

    ``thinking`` switches the model's reasoning on or off through the chat
    template. The actor returns only the orders; ``actor.usage`` counts requests,
    tokens and seconds, the answers that ran out of tokens while still reasoning
    (``unfinished``) and the requests the server refused (``refused``, with the
    first reason). A refused request plays as a hold: one bad turn must not end
    an evaluation. A server that is down still raises.
    """
    url = base_url.rstrip("/") + "/chat/completions"
    lock = threading.Lock()
    usage = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0, "unfinished": 0,
             "refused": 0, "first_refusal": ""}

    def one(item: dict[str, Any], rng: random.Random) -> tuple[str, None]:
        body = {"model": model, "max_tokens": max_tokens, "temperature": temperature, "seed": rng.getrandbits(31),
                "messages": [{"role": "user", "content": render(item["observation"], item.get("last"))}],
                "chat_template_kwargs": {"enable_thinking": thinking}, **(extra or {})}
        try:
            reply = _post(url, body, timeout)
        except Refused as refusal:
            with lock:
                usage["requests"] += 1
                usage["refused"] += 1
                usage["first_refusal"] = usage["first_refusal"] or str(refusal)
            return "", None
        message = reply["choices"][0]["message"]
        content = message.get("content") or ""
        # A server may hand the reasoning back separately; otherwise it is in the content, and when the chat
        # template opened it, an answer that never closes it has no orders.
        separated = bool(message.get("reasoning_content") or message.get("reasoning"))
        orders = orders_text(content, reasoning_expected=thinking and not separated)
        counted = reply.get("usage") or {}
        with lock:
            usage["requests"] += 1
            usage["prompt_tokens"] += counted.get("prompt_tokens", 0)
            usage["completion_tokens"] += counted.get("completion_tokens", 0)
            usage["unfinished"] += reply["choices"][0].get("finish_reason") == "length" and not orders
        return orders, None

    def act(items: list[dict[str, Any]], rngs: list[random.Random]) -> list[tuple[str, None]]:
        if not items:
            return []
        started = time.time()
        with ThreadPoolExecutor(max_workers=min(concurrency, len(items))) as pool:
            results = list(pool.map(one, items, rngs))
        with lock:
            usage["seconds"] += time.time() - started
        return results

    act.usage = usage
    return act
