from rag_bench.llm.cache import ResponseCache, request_key
from rag_bench.llm.client import CachedBackend, LLMRequest, estimate_cost


def req(text, tag="t"):
    return LLMRequest(tag, {"model": "claude-haiku-5-5", "max_tokens": 10,
                            "messages": [{"role": "user", "content": text}]})  # fmt: skip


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
    prices = {"claude-haiku-5-5": (1.0, 5.0)}
    rs = [req("x" * 4000)]
    assert estimate_cost(rs, prices, batch=True) == estimate_cost(rs, prices, batch=False) / 2
