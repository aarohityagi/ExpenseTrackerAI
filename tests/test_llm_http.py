"""HttpxClient against httpx.MockTransport: no socket is ever opened. Skipped when httpx is not installed."""
import json

import pytest

httpx = pytest.importorskip("httpx")

from tracker.llm_fallback import HttpxClient, LLMConfig, LLMError, LLMFallback  # noqa: E402

MSG = "Sent Rs.304.25 from Kotak Bank AC X6703 to bluetokai@ybl on 13-04-26.UPI Ref 115108589860."
CONTENT = json.dumps(
    dict(amount=304.25, txn_type="debit", date="2026-04-13", merchant="bluetokai@ybl",
         upi_ref="115108589860", account_last4="6703", bank="kotak")
)


@pytest.fixture
def env(tmp_path):
    return {
        "LLM_BASE_URL": "http://llm.test/v1/", "LLM_MODEL": "m1", "LLM_API_KEY": "secret-key",
        "LLM_CACHE_DIR": str(tmp_path / "cache"),
    }


def ok_body(content=CONTENT, usage=None):
    body = {"choices": [{"message": {"role": "assistant", "content": content}}]}
    if usage is not None:
        body["usage"] = usage
    return body


def client_for(handler, **cfg):
    config = LLMConfig(base_url=cfg.get("base_url", "http://llm.test/v1/"), model="m1", api_key=cfg.get("api_key"))
    return HttpxClient(config, transport=httpx.MockTransport(handler))


def test_request_shape_and_auth_header():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=ok_body(usage={"prompt_tokens": 90, "completion_tokens": 20}))

    reply = client_for(handler, api_key="secret-key").complete([{"role": "user", "content": "hi"}])
    req = seen[0]
    assert req.method == "POST"
    assert str(req.url) == "http://llm.test/v1/chat/completions"  # trailing slash on the base is dropped
    assert req.headers["authorization"] == "Bearer secret-key"
    body = json.loads(req.content)
    assert body["model"] == "m1" and body["temperature"] == 0
    assert body["response_format"] == {"type": "json_object"}
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert (reply.text, reply.prompt_tokens, reply.completion_tokens) == (CONTENT, 90, 20)


def test_no_authorization_header_without_a_key():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=ok_body())

    reply = client_for(handler).complete([])
    assert "authorization" not in seen[0].headers
    assert (reply.prompt_tokens, reply.completion_tokens) == (None, None)  # no usage block, so not measured


def test_end_to_end_sends_only_masked_text(env):
    seen = []

    def handler(request):
        seen.append(request.content.decode())
        return httpx.Response(200, json=ok_body(usage={"prompt_tokens": 7, "completion_tokens": 3}))

    raw = "Sent Rs.500.00 from Kotak Bank AC 5010012345678 to rahul.sharma@oksbi on 05-11-26.UPI Ref 631234567890. Call +91 9876543210"
    fb = LLMFallback.from_env(env, transport=httpx.MockTransport(handler))
    result = fb.extract(raw)
    for secret in ("9876543210", "5010012345678", "rahul.sharma"):
        assert secret not in seen[0]
    assert "<UPI_PERSON>" in seen[0] and "<PHONE>" in seen[0]
    assert result.reason.startswith("rejected")  # this canned content is for another message; it is not repaired
    assert (result.prompt_tokens, result.completion_tokens) == (7, 3)


def test_end_to_end_accepts_a_grounded_reply(env):
    fb = LLMFallback.from_env(env, transport=httpx.MockTransport(lambda r: httpx.Response(200, json=ok_body())))
    result = fb.extract(MSG)
    assert result.reason == "ok" and result.txn.upi_ref == "115108589860"
    assert result.latency_s is not None


def test_http_error_status_is_a_failed_request_and_never_echoes_the_body(env):
    handler = lambda r: httpx.Response(500, text=f"upstream exploded while reading {MSG}")  # noqa: E731
    fb = LLMFallback.from_env(env, transport=httpx.MockTransport(handler))
    result = fb.extract(MSG)
    assert result.txn is None and result.reason == "request failed: HTTP 500"
    assert "bluetokai" not in result.reason


@pytest.mark.parametrize("exc", [httpx.ConnectError("boom"), httpx.ReadTimeout("slow")], ids=["connect", "timeout"])
def test_transport_errors_are_failed_requests(env, exc):
    def handler(request):
        raise exc

    fb = LLMFallback.from_env(env, transport=httpx.MockTransport(handler))
    result = fb.extract(MSG)
    assert result.txn is None
    assert result.reason == f"request failed: {type(exc).__name__}"
    assert result.latency_s is not None


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, json={"nope": 1}),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": [{"message": {"content": None}}]}),
        httpx.Response(200, text="<html>not json</html>"),
        httpx.Response(200, json=[1, 2, 3]),
    ],
    ids=["no choices key", "empty choices", "null content", "not json", "json array"],
)
def test_malformed_envelope_is_a_failed_request(response):
    with pytest.raises(LLMError, match="malformed response envelope"):
        client_for(lambda r: response).complete([])
