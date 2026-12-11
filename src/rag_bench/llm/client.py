"""Run many LLM requests with caching, via batch APIs or concurrent calls.

Requests are provider-neutral (model, system prompt, user prompt, optional pydantic
response schema). The provider is picked from the model name: `gemini-*` goes to the
Google Gen AI SDK, `claude-*` to the Anthropic SDK. Both have a batch mode at half price.

No automatic fallback to another model is ever used: an answer silently produced by a
different model would contaminate the comparison. Refusals and safety blocks are errors.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel

from rag_bench.llm.cache import ResponseCache, request_key

Body = dict  # {"text", "input_tokens", "output_tokens", "stop_reason"} or {"error"}


@dataclass(frozen=True)
class LLMRequest:
    tag: str  # caller's own id, e.g. "gen|<config>|<qid>"
    model: str
    system: str
    user: str
    schema: type[BaseModel] | None = None  # structured JSON output when set
    max_tokens: int = 4000
    effort: str = ""  # "low" | "medium" | "high"; empty = provider default
    expected_output_tokens: int = 400

    def key_material(self) -> dict:
        return {
            "model": self.model,
            "system": self.system,
            "user": self.user,
            "schema": self.schema.model_json_schema() if self.schema else None,
            "max_tokens": self.max_tokens,
            "effort": self.effort,
        }

    @property
    def key(self) -> str:
        return request_key(self.key_material())


@dataclass
class LLMResult:
    tag: str
    text: str
    parsed: dict | None
    input_tokens: int
    output_tokens: int
    stop_reason: str | None
    error: str | None = None
    from_cache: bool = False


class Backend(Protocol):
    def run(self, requests: list[LLMRequest]) -> list[LLMResult]: ...


Sender = Callable[[list[LLMRequest]], dict[str, Body]]


def _to_result(req: LLMRequest, body: Body, from_cache: bool) -> LLMResult:
    parsed, error = None, body.get("error")
    if not error and body.get("stop_reason") in {"refusal", "SAFETY", "PROHIBITED_CONTENT"}:
        error = "refusal"
    elif not error and body.get("stop_reason") in {"max_tokens", "MAX_TOKENS"}:
        error = "max_tokens"
    elif not error and req.schema is not None:
        try:
            parsed = json.loads(body["text"])
        except (json.JSONDecodeError, KeyError):
            error = "invalid_json"
    return LLMResult(
        tag=req.tag,
        text=body.get("text", ""),
        parsed=parsed,
        input_tokens=body.get("input_tokens", 0),
        output_tokens=body.get("output_tokens", 0),
        stop_reason=body.get("stop_reason"),
        error=error,
        from_cache=from_cache,
    )


class CachedBackend:
    """Serves cached responses and sends only the misses to `send`."""

    def __init__(self, cache: ResponseCache, send: Sender, slice_size: int | None = 8):
        self.cache = cache
        self.send = send
        self.slice_size = slice_size

    def misses(self, requests: list[LLMRequest]) -> list[LLMRequest]:
        unique = {r.key: r for r in requests}
        return [r for k, r in unique.items() if self.cache.get(k) is None]

    def run(self, requests: list[LLMRequest]) -> list[LLMResult]:
        todo = self.misses(requests)
        failed: dict[str, Body] = {}
        # Send in slices and cache each slice right away, so an interrupted run keeps its work.
        # Batch APIs get everything in one go (that is where the discount is).
        step = len(todo) if self.slice_size is None else self.slice_size
        for start in range(0, len(todo), max(step, 1)):
            for key, body in self.send(todo[start : start + step]).items():
                if body.get("error"):
                    failed[key] = body  # transient failures are reported, never cached
                else:
                    self.cache.put(key, body)
        fresh = {r.key for r in todo}
        results = []
        for r in requests:
            body = self.cache.get(r.key) or failed.get(r.key, {"error": "missing"})
            results.append(_to_result(r, body, from_cache=r.key not in fresh))
        return results


def provider_of(model: str) -> str:
    if model.startswith("ollama/"):
        return "ollama"
    if model.startswith("gemini"):
        return "gemini"
    if model.startswith("claude"):
        return "anthropic"
    raise ValueError(f"unknown provider for model {model!r}")


def routing_sender(mode: str = "batch", rpm: dict[str, float] | None = None, log=print) -> Sender:
    """Send each request to its provider; SDK clients are created only when needed."""
    senders: dict[str, Sender] = {}

    def send(requests: list[LLMRequest]) -> dict[str, Body]:
        out: dict[str, Body] = {}
        by_provider: dict[str, list[LLMRequest]] = {}
        for r in requests:
            by_provider.setdefault(provider_of(r.model), []).append(r)
        for provider, reqs in by_provider.items():
            if provider not in senders:
                if provider == "ollama":
                    senders[provider] = ollama_sender(log=log)
                elif provider == "gemini":
                    senders[provider] = gemini_sender(mode, rpm=rpm, log=log)
                else:
                    senders[provider] = anthropic_sender(mode, log=log)
            out.update(senders[provider](reqs))
        return out

    return send


def _concurrent(requests: list[LLMRequest], one, workers: int, log) -> dict[str, Body]:
    out: dict[str, Body] = {}
    with ThreadPoolExecutor(workers) as pool:
        for i, (key, body) in enumerate(pool.map(one, requests), start=1):
            out[key] = body
            if i % 25 == 0:
                log(f"  {i}/{len(requests)} done")
    return out


# ---------------------------------------------------------------- Gemini


class Pacer:
    """Spaces calls to each model to stay under a requests-per-minute limit (thread-safe)."""

    def __init__(self, rpm: dict[str, float] | None = None):
        self.interval = {m: 60.0 / v for m, v in (rpm or {}).items() if v}
        self.next_slot: dict[str, float] = {}
        self.lock = threading.Lock()

    def wait(self, model: str) -> None:
        gap = self.interval.get(model)
        if not gap:
            return
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_slot.get(model, now))
            self.next_slot[model] = slot + gap
        time.sleep(max(0.0, slot - now))


_RETRY_DELAY = re.compile(r"retry(?:Delay)?['\"]?\s*[:=]?\s*['\"]?(?:in\s+)?([\d.]+)\s*s", re.I)
MAX_RETRIES = 6


def retry_delay(message: str, attempt: int) -> float:
    """Server-suggested delay when the error carries one, else exponential backoff."""
    match = _RETRY_DELAY.search(message or "")
    if match:
        return float(match.group(1)) + 1.0
    return min(120.0, 5.0 * 2**attempt)


def is_daily_quota(message: str) -> bool:
    return bool(re.search(r"per ?day|PerDay|daily", message or "", re.I))


def gemini_sender(
    mode: str = "batch",
    workers: int = 4,
    poll_seconds: int = 30,
    rpm: dict[str, float] | None = None,
    log=print,
):
    """Gemini via google-genai. Batch mode needs a paid project; on the free tier use "sync",
    which paces calls per model (`rpm`), retries rate-limit and server errors, and stops
    cleanly when the daily quota is gone (cached answers are kept; re-run to resume)."""
    from google import genai
    from google.genai import errors

    client = genai.Client()  # reads GEMINI_API_KEY / GOOGLE_API_KEY
    pacer = Pacer(rpm)
    out_of_quota = threading.Event()

    def config(r: LLMRequest) -> dict:
        cfg: dict = {"system_instruction": r.system, "max_output_tokens": r.max_tokens}
        if r.schema is not None:
            cfg["response_mime_type"] = "application/json"
            cfg["response_json_schema"] = r.schema.model_json_schema()
        if r.effort:
            cfg["thinking_config"] = {"thinking_level": r.effort.upper()}
        return cfg

    def body(response) -> Body:
        cand = response.candidates[0] if response.candidates else None
        finish = cand.finish_reason.name if cand and cand.finish_reason else None
        usage = response.usage_metadata
        return {
            "text": response.text or "",
            "input_tokens": (usage.prompt_token_count or 0) if usage else 0,
            # Thinking tokens are billed as output.
            "output_tokens": ((usage.candidates_token_count or 0)
                              + (usage.thoughts_token_count or 0)) if usage else 0,
            "stop_reason": finish,
        }  # fmt: skip

    def send_sync(requests: list[LLMRequest]) -> dict[str, Body]:
        def one(r: LLMRequest) -> tuple[str, Body]:
            for attempt in range(MAX_RETRIES):
                if out_of_quota.is_set():
                    return r.key, {"error": "daily_quota"}
                pacer.wait(r.model)
                try:
                    resp = client.models.generate_content(
                        model=r.model, contents=r.user, config=config(r)
                    )
                    return r.key, body(resp)
                except errors.APIError as e:
                    text = f"{e.message} {e.details}"
                    if e.code == 429 and is_daily_quota(text):
                        if not out_of_quota.is_set():
                            log("  daily quota reached: progress is cached, re-run later")
                        out_of_quota.set()
                        return r.key, {"error": "daily_quota"}
                    if e.code in (429, 500, 503) and attempt < MAX_RETRIES - 1:
                        time.sleep(retry_delay(text, attempt))
                        continue
                    return r.key, {"error": f"api_{e.code}: {e.message}"}
            return r.key, {"error": "retries_exhausted"}

        return _concurrent(requests, one, workers, log)

    def send_batch(requests: list[LLMRequest]) -> dict[str, Body]:
        out: dict[str, Body] = {}
        done = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED",
                "JOB_STATE_EXPIRED", "JOB_STATE_PARTIALLY_SUCCEEDED"}  # fmt: skip
        by_model: dict[str, list[LLMRequest]] = {}
        for r in requests:
            by_model.setdefault(r.model, []).append(r)
        for model, reqs in by_model.items():
            job = client.batches.create(
                model=model,
                src=[
                    {
                        "contents": [{"role": "user", "parts": [{"text": r.user}]}],
                        "config": config(r),
                    }
                    for r in reqs
                ],  # fmt: skip
                config={"display_name": "rag-bench"},
            )
            log(f"  batch {job.name} ({model}): {len(reqs)} requests submitted")
            while job.state.name not in done:
                time.sleep(poll_seconds)
                job = client.batches.get(name=job.name)
                log(f"  batch {job.name}: {job.state.name}")
            responses = (job.dest.inlined_responses or []) if job.dest else []
            for r, item in zip(reqs, responses, strict=False):  # same order as the input
                if item.error:
                    out[r.key] = {"error": f"batch: {item.error.message}"}
                else:
                    out[r.key] = body(item.response)
            for r in reqs[len(responses) :]:
                out[r.key] = {"error": f"batch_{job.state.name}"}
        return out

    return send_batch if mode == "batch" else send_sync


# ---------------------------------------------------------------- Ollama (local)

OLLAMA_URL = "http://127.0.0.1:11434"


def ollama_sender(workers: int = 1, num_ctx: int = 8192, log=print):
    """A local model served by Ollama: free and unlimited, slower on CPU.

    Model names look like "ollama/qwen3:4b". Thinking is off unless an effort is set,
    because on CPU the hidden reasoning tokens dominate the run time.
    """
    import httpx

    client = httpx.Client(base_url=OLLAMA_URL, timeout=600)

    def one(r: LLMRequest) -> tuple[str, Body]:
        payload: dict = {
            "model": r.model.removeprefix("ollama/"),
            "messages": [
                {"role": "system", "content": r.system},
                # Qwen3 keeps reasoning out loud unless told; harmless for other models.
                {"role": "user", "content": r.user + ("" if r.effort else "\n/no_think")},
            ],
            "stream": False,
            "think": bool(r.effort),
            "options": {"num_predict": r.max_tokens, "temperature": 0, "num_ctx": num_ctx},
        }
        if r.schema is not None:
            payload["format"] = r.schema.model_json_schema()
        try:
            resp = client.post("/api/chat", json=payload)
            resp.raise_for_status()
        except httpx.HTTPError as e:
            return r.key, {"error": f"ollama: {e}"}
        data = resp.json()
        return r.key, {
            "text": data.get("message", {}).get("content", ""),
            "input_tokens": data.get("prompt_eval_count", 0),
            "output_tokens": data.get("eval_count", 0),
            "stop_reason": "max_tokens" if data.get("done_reason") == "length" else "end_turn",
        }

    def send(requests: list[LLMRequest]) -> dict[str, Body]:
        return _concurrent(requests, one, workers, log)

    return send


# ---------------------------------------------------------------- Anthropic


def anthropic_sender(mode: str = "batch", workers: int = 8, poll_seconds: int = 30, log=print):
    import anthropic
    from anthropic import transform_schema

    client = anthropic.Anthropic()

    def params(r: LLMRequest) -> dict:
        p: dict = {
            "model": r.model,
            "max_tokens": r.max_tokens,
            "system": r.system,
            "messages": [{"role": "user", "content": r.user}],
        }
        output_config: dict = {}
        if r.schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": transform_schema(r.schema)}
        if r.effort:
            output_config["effort"] = r.effort
        if output_config:
            p["output_config"] = output_config
        return p

    def body(message) -> Body:
        return {
            "text": "".join(b.text for b in message.content if b.type == "text"),
            "input_tokens": message.usage.input_tokens,
            "output_tokens": message.usage.output_tokens,
            "stop_reason": message.stop_reason,
        }

    def send_sync(requests: list[LLMRequest]) -> dict[str, Body]:
        def one(r: LLMRequest) -> tuple[str, Body]:
            try:
                return r.key, body(client.messages.create(**params(r)))
            except anthropic.APIStatusError as e:
                return r.key, {"error": f"api_{e.status_code}: {e.message}"}
            except anthropic.APIConnectionError:
                return r.key, {"error": "connection"}

        return _concurrent(requests, one, workers, log)

    def send_batch(requests: list[LLMRequest]) -> dict[str, Body]:
        from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
        from anthropic.types.messages.batch_create_params import Request

        out: dict[str, Body] = {}
        for start in range(0, len(requests), 10_000):
            part = requests[start : start + 10_000]
            batch = client.messages.batches.create(
                requests=[
                    Request(custom_id=r.key, params=MessageCreateParamsNonStreaming(**params(r)))
                    for r in part
                ]
            )
            log(f"  batch {batch.id}: {len(part)} requests submitted")
            while batch.processing_status != "ended":
                time.sleep(poll_seconds)
                batch = client.messages.batches.retrieve(batch.id)
                c = batch.request_counts
                log(f"  batch {batch.id}: {c.succeeded} ok, {c.errored} errors, "
                    f"{c.processing} pending")  # fmt: skip
            for item in client.messages.batches.results(batch.id):
                res = item.result
                if res.type == "succeeded":
                    out[item.custom_id] = body(res.message)
                elif res.type == "errored":
                    out[item.custom_id] = {"error": f"batch_{res.error.error.type}"}
                else:
                    out[item.custom_id] = {"error": f"batch_{res.type}"}
        return out

    return send_batch if mode == "batch" else send_sync


# ---------------------------------------------------------------- cost


def estimate_cost(
    requests: list[LLMRequest], prices: dict[str, tuple[float, float]], batch: bool
) -> float:
    """Rough USD cost: ~4 characters per input token, expected output per request."""
    total = 0.0
    for r in requests:
        price_in, price_out = prices.get(r.model, (0.0, 0.0))  # local models cost nothing
        chars = len(r.system) + len(r.user)
        total += chars / 4 / 1e6 * price_in + r.expected_output_tokens / 1e6 * price_out
    return total / 2 if batch else total
