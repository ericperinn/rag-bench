import contextlib

from rag_bench.llm.cache import ResponseCache, request_key
from rag_bench.llm.client import CachedBackend, LLMRequest, estimate_cost


def req(text, tag="t", model="gemini-3.1-flash-lite"):
    return LLMRequest(tag=tag, model=model, system="sys", user=text, max_tokens=10)


def test_request_key_ignores_dict_order():
    assert request_key({"a": 1, "b": 2}) == request_key({"b": 2, "a": 1})


def test_cache_hits_are_not_resent_and_errors_are_not_cached(tmp_path):
    sent = []

    def send(requests):
        sent.extend(r.tag for r in requests)
        return {
            r.key: {"error": "api_529"} if "bad" in r.tag
            else {"text": "hi", "input_tokens": 3, "output_tokens": 1, "stop_reason": "end_turn"}
            for r in requests
        }  # fmt: skip

    backend = CachedBackend(ResponseCache(tmp_path / "c.sqlite"), send)
    first = backend.run([req("a", "ok"), req("b", "bad")])
    assert [r.error for r in first] == [None, "api_529"]
    second = backend.run([req("a", "ok"), req("b", "bad")])
    assert sent == ["ok", "bad", "bad"]
    assert second[0].from_cache and second[0].text == "hi"


def test_refusal_is_an_error(tmp_path):
    backend = CachedBackend(
        ResponseCache(tmp_path / "c.sqlite"),
        lambda rs: {r.key: {"text": "", "stop_reason": "refusal"} for r in rs},
    )
    assert backend.run([req("x")])[0].error == "refusal"


def test_batch_costs_half():
    prices = {"gemini-3.1-flash-lite": (1.0, 5.0)}
    rs = [req("x" * 4000)]
    assert estimate_cost(rs, prices, batch=True) == estimate_cost(rs, prices, batch=False) / 2


def test_provider_routing():
    from rag_bench.llm.client import provider_of

    assert provider_of("gemini-3.8-flash") == "gemini"
    assert provider_of("claude-opus-5-5") == "anthropic"


def test_key_changes_with_model_and_schema():
    from rag_bench.llm.prompts import Verdict

    base = req("x")
    other_model = req("x", model="gemini-3.8-flash")
    with_schema = LLMRequest(tag="t", model=base.model, system="sys", user="x", max_tokens=10,
                             schema=Verdict)  # fmt: skip
    assert len({base.key, other_model.key, with_schema.key}) == 3
    assert req("x", tag="other").key == base.key  # the tag is not part of the request


def test_gemini_safety_block_is_an_error(tmp_path):
    backend = CachedBackend(
        ResponseCache(tmp_path / "c.sqlite"),
        lambda rs: {r.key: {"text": "", "stop_reason": "SAFETY"} for r in rs},
    )
    assert backend.run([req("x")])[0].error == "refusal"


def test_retry_delay_uses_server_hint_then_backoff():
    from rag_bench.llm.client import retry_delay

    assert retry_delay("Please retry in 12.5s.", 0) == 13.5
    assert retry_delay("'retryDelay': '30s'", 3) == 31.0
    assert retry_delay("overloaded", 0) == 5.0
    assert retry_delay("overloaded", 10) == 120.0


def test_daily_quota_detection():
    from rag_bench.llm.client import is_daily_quota

    assert is_daily_quota("Quota exceeded for metric: GenerateRequestsPerDayPerProjectPerModel")
    assert not is_daily_quota("Quota exceeded for metric: GenerateRequestsPerMinutePerProject")


def test_pacer_spaces_calls():
    import time

    from rag_bench.llm.client import Pacer

    pacer = Pacer({"m": 600})  # one call every 0.1 s
    t0 = time.monotonic()
    for _ in range(4):
        pacer.wait("m")
    assert time.monotonic() - t0 >= 0.29
    pacer.wait("unpaced-model")  # no limit configured: returns at once


def test_ollama_routing_and_free_cost():
    from rag_bench.llm.client import provider_of

    assert provider_of("ollama/qwen3:4b") == "ollama"
    assert estimate_cost([req("x" * 4000, model="ollama/qwen3:4b")], {}, batch=False) == 0.0


def test_progress_is_cached_slice_by_slice(tmp_path):
    calls = []

    def send(requests):
        calls.append(len(requests))
        if len(calls) == 2:
            raise KeyboardInterrupt  # the run dies in the middle
        return {r.key: {"text": "ok", "stop_reason": "end_turn"} for r in requests}

    cache = ResponseCache(tmp_path / "c.sqlite")
    backend = CachedBackend(cache, send, slice_size=3)
    with contextlib.suppress(KeyboardInterrupt):
        backend.run([req(str(i)) for i in range(7)])
    assert len(backend.misses([req(str(i)) for i in range(7)])) == 4  # first slice survived
