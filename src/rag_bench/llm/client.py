"""Run many Claude requests with caching, via the Message Batches API or concurrent calls.

Requests are plain Messages API parameter dicts. Responses that use structured outputs
(`output_config.format`) are parsed into `LLMResult.parsed`.

No server-side refusal fallback is used on purpose: a request silently answered by a
different model would contaminate the comparison. Refusals are recorded as errors.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol

from anthropic import transform_schema
from pydantic import BaseModel

from rag_bench.llm.cache import ResponseCache, request_key

MAX_BATCH = 10_000


@dataclass(frozen=True)
class LLMRequest:
    tag: str  # caller's own id, e.g. "gen:<config>:<qid>"
    params: dict
    expected_output_tokens: int = 400

    @property
    def key(self) -> str:
        return request_key(self.params)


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


def structured(model_cls: type[BaseModel]) -> dict:
    """output_config for a pydantic response schema."""
    return {"format": {"type": "json_schema", "schema": transform_schema(model_cls)}}


class Backend(Protocol):
    def run(self, requests: list[LLMRequest]) -> list[LLMResult]: ...


def _body_from_message(message) -> dict:
    text = "".join(b.text for b in message.content if b.type == "text")
    return {
        "text": text,
        "input_tokens": message.usage.input_tokens,
        "output_tokens": message.usage.output_tokens,
        "stop_reason": message.stop_reason,
    }


def _to_result(req: LLMRequest, body: dict, from_cache: bool) -> LLMResult:
    parsed, error = None, body.get("error")
    if body.get("stop_reason") == "refusal":
        error = "refusal"
    elif body.get("stop_reason") == "max_tokens":
        error = "max_tokens"
    elif not error and "format" in req.params.get("output_config", {}):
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

    def __init__(self, cache: ResponseCache, send: Callable[[list[LLMRequest]], dict[str, dict]]):
        self.cache = cache
        self.send = send

    def misses(self, requests: list[LLMRequest]) -> list[LLMRequest]:
        unique = {r.key: r for r in requests}
        return [r for k, r in unique.items() if self.cache.get(k) is None]

    def run(self, requests: list[LLMRequest]) -> list[LLMResult]:
        todo = self.misses(requests)
        failed: dict[str, dict] = {}
        if todo:
            for key, body in self.send(todo).items():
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


def anthropic_sender(mode: str = "batch", workers: int = 8, poll_seconds: int = 30, log=print):
    """Build the function that actually calls the API ("batch" = 50% price, slower)."""
    import anthropic

    client = anthropic.Anthropic()

    def send_sync(requests: list[LLMRequest]) -> dict[str, dict]:
        def one(req: LLMRequest) -> tuple[str, dict]:
            try:
                return req.key, _body_from_message(client.messages.create(**req.params))
            except anthropic.BadRequestError as e:
                return req.key, {"error": f"bad_request: {e.message}"}
            except anthropic.APIStatusError as e:
                return req.key, {"error": f"api_{e.status_code}: {e.message}"}
            except anthropic.APIConnectionError:
                return req.key, {"error": "connection"}

        out: dict[str, dict] = {}
        with ThreadPoolExecutor(workers) as pool:
            for i, (key, body) in enumerate(pool.map(one, requests), start=1):
                out[key] = body
                if i % 50 == 0:
                    log(f"  {i}/{len(requests)} done")
        return out

    def send_batch(requests: list[LLMRequest]) -> dict[str, dict]:
        from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
        from anthropic.types.messages.batch_create_params import Request

        out: dict[str, dict] = {}
        for start in range(0, len(requests), MAX_BATCH):
            part = requests[start : start + MAX_BATCH]
            batch = client.messages.batches.create(
                requests=[
                    Request(custom_id=r.key, params=MessageCreateParamsNonStreaming(**r.params))
                    for r in part
                ]
            )
            log(f"  batch {batch.id}: {len(part)} requests submitted")
            while batch.processing_status != "ended":
                time.sleep(poll_seconds)
                batch = client.messages.batches.retrieve(batch.id)
                c = batch.request_counts
                log(
                    f"  batch {batch.id}: {c.succeeded} ok, {c.errored} errors, "
                    f"{c.processing} pending"
                )
            for item in client.messages.batches.results(batch.id):
                res = item.result
                if res.type == "succeeded":
                    out[item.custom_id] = _body_from_message(res.message)
                elif res.type == "errored":
                    out[item.custom_id] = {"error": f"batch_{res.error.error.type}"}
                else:
                    out[item.custom_id] = {"error": f"batch_{res.type}"}
        return out

    return send_batch if mode == "batch" else send_sync


def estimate_cost(
    requests: list[LLMRequest], prices: dict[str, tuple[float, float]], batch: bool
) -> float:
    """Rough USD cost: ~4 characters per input token, expected output per request."""
    total = 0.0
    for r in requests:
        price_in, price_out = prices[r.params["model"]]
        chars = len(json.dumps(r.params.get("system", ""))) + len(json.dumps(r.params["messages"]))
        total += chars / 4 / 1e6 * price_in + r.expected_output_tokens / 1e6 * price_out
    return total / 2 if batch else total
