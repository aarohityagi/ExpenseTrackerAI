import datetime as dt
import json
import socket
import sys
from decimal import Decimal

import pytest

import tracker.llm_fallback as llm
from tracker.llm_fallback import ChatReply, FakeLLMClient, LLMError, LLMFallback, config_from_env, validate
from tracker.masking import PERSON_TOKEN

MSG = "Sent Rs.304.25 from Kotak Bank AC X6703 to bluetokai@ybl on 13-04-26.UPI Ref 115108589860."
GOOD = dict(
    amount=304.25, currency="INR", txn_type="debit", date="2026-04-13",
    merchant="bluetokai@ybl", upi_ref="115108589860", account_last4="6703", bank="kotak",
)

RAW = (
    "Sent Rs.500.00 from Kotak Bank AC 5010012345678 to rahul.sharma@oksbi on 05-11-26."
    "UPI Ref 631234567890. Call +91 9876543210"
)
RAW_OTHER_PEOPLE = (
    "Sent Rs.500.00 from Kotak Bank AC 5010012345678 to amit92@okicici on 05-11-26."
    "UPI Ref 631234567890. Call 9123456780"
)
RAW_REPLY = dict(
    amount=500, txn_type="debit", date="2026-11-05", merchant=PERSON_TOKEN,
    upi_ref="631234567890", account_last4="5678", bank="kotak",
)


def reply(**over):
    data = {**GOOD, **over}
    return json.dumps({k: v for k, v in data.items() if v is not ...})


def fallback(replies, tmp_path=None, **kw):
    client = FakeLLMClient(replies)
    return LLMFallback(client, model="test-model", cache_dir=tmp_path, **kw), client


# disabled configuration

def test_disabled_without_config_returns_none_with_a_reason(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fb = LLMFallback.from_env({})
    result = fb.extract(MSG)
    assert not fb.enabled
    assert result.txn is None
    assert result.reason == "disabled: LLM_BASE_URL and LLM_MODEL not set"
    assert result.latency_s is None
    assert not (tmp_path / ".cache").exists()
    assert fb.summary()["disabled"] == 1


@pytest.mark.parametrize(
    "env, missing",
    [
        ({"LLM_BASE_URL": "http://x/v1"}, "LLM_MODEL"),
        ({"LLM_MODEL": "m"}, "LLM_BASE_URL"),
        ({"LLM_BASE_URL": "  ", "LLM_MODEL": "m"}, "LLM_BASE_URL"),
        ({"LLM_BASE_URL": "http://x/v1", "LLM_MODEL": ""}, "LLM_MODEL"),
    ],
)
def test_disabled_when_only_one_of_the_two_is_set(env, missing):
    result = LLMFallback.from_env(env).extract(MSG)
    assert result.txn is None
    assert result.reason == f"disabled: {missing} not set"


def test_disabled_when_the_environment_has_no_llm_settings():
    fb = LLMFallback.from_env()  # reads os.environ, which conftest has cleaned
    assert not fb.enabled
    assert fb.extract(MSG).reason.startswith("disabled")


def test_disabled_on_a_bad_timeout():
    env = {"LLM_BASE_URL": "http://x/v1", "LLM_MODEL": "m", "LLM_TIMEOUT_S": "soon"}
    assert LLMFallback.from_env(env).extract(MSG).reason == "disabled: LLM_TIMEOUT_S is not a number"


def test_disabled_when_httpx_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "httpx", None)
    fb = LLMFallback.from_env({"LLM_BASE_URL": "http://x/v1", "LLM_MODEL": "m"})
    assert fb.extract(MSG).reason == "disabled: httpx is not installed"


def test_config_from_env_reads_every_setting():
    cfg, reason = config_from_env(
        {"LLM_BASE_URL": "http://x/v1", "LLM_MODEL": "m", "LLM_API_KEY": "k", "LLM_TIMEOUT_S": "5", "LLM_CACHE_DIR": "/c"}
    )
    assert reason == ""
    assert (cfg.base_url, cfg.model, cfg.api_key, cfg.timeout_s, str(cfg.cache_dir)) == ("http://x/v1", "m", "k", 5.0, "/c")
    cfg, _ = config_from_env({"LLM_BASE_URL": "http://x/v1", "LLM_MODEL": "m"})
    assert cfg.api_key is None and cfg.timeout_s == 30.0


# accepting and rejecting replies

def test_valid_reply_becomes_a_transaction():
    fb, client = fallback([reply()])
    result = fb.extract(MSG)
    t = result.txn
    assert result.reason == "ok"
    assert (t.amount, t.txn_type, t.date) == (Decimal("304.25"), "debit", dt.date(2026, 4, 13))
    assert (t.upi_ref, t.account_last4, t.source_bank) == ("115108589860", "6703", "kotak")
    assert (t.merchant_raw, t.merchant) == ("bluetokai@ybl", "Blue Tokai Coffee")
    assert t.category is None and t.category_tier is None
    assert len(client.calls) == 1


def test_json_in_a_code_fence_is_accepted():
    fb, _ = fallback([f"```json\n{reply()}\n```"])
    assert fb.extract(MSG).reason == "ok"


def test_amount_as_a_string_and_null_optionals_are_accepted():
    fb, _ = fallback([reply(amount="304.25", merchant=None, upi_ref=None, account_last4=None)])
    t = fb.extract(MSG).txn
    assert t.amount == Decimal("304.25")
    assert (t.merchant, t.upi_ref, t.account_last4) == (None, None, None)


INVALID = {
    "not json": "Sure! Here is the transaction.",
    "empty reply": "",
    "json array": "[1, 2]",
    "extra key (category)": reply(category="Food"),
    "bad txn_type": reply(txn_type="refund"),
    "missing amount": reply(amount=...),
    "zero amount": reply(amount=0),
    "negative amount": reply(amount=-304.25),
    "amount is text": reply(amount="abc"),
    "amount is a boolean": reply(amount=True),
    "date not ISO": reply(date="13-04-26"),
    "impossible date": reply(date="2026-02-31"),
    "month 13 (swapped)": reply(date="2026-13-04"),
    "foreign currency": reply(currency="USD"),
    "amount not in message": reply(amount=999),
    "date not in message": reply(date="2026-04-14"),
    "reference not in message": reply(upi_ref="999999999999"),
    "account digits not in message": reply(account_last4="1111"),
    "account digits too short": reply(account_last4="670"),
    "merchant invented": reply(merchant="Swiggy"),
    "model says not a transaction": json.dumps({"error": "not a transaction"}),
}


@pytest.mark.parametrize("raw_reply", INVALID.values(), ids=INVALID.keys())
def test_invalid_reply_is_rejected_not_repaired(raw_reply):
    fb, _ = fallback([raw_reply])
    result = fb.extract(MSG)
    assert result.txn is None
    assert result.reason.startswith("rejected:")
    for leaked in ("999", "Swiggy", "1111"):
        assert leaked not in result.reason  # reasons never echo model output


def test_dates_are_read_day_first():
    right = json.dumps(RAW_REPLY)
    wrong = json.dumps({**RAW_REPLY, "date": "2026-05-11"})  # 05-11-26 read as May 11
    assert fallback([right])[0].extract(RAW).txn.date == dt.date(2026, 11, 5)
    result = fallback([wrong])[0].extract(RAW)
    assert result.txn is None and result.reason.startswith("rejected: date not found")


def test_validate_works_without_any_client():
    txn, reason = validate(MSG, reply())
    assert reason == "ok" and txn.amount == Decimal("304.25")


# masking before any call

def test_nothing_unmasked_is_sent():
    fb, client = fallback([json.dumps(RAW_REPLY)])
    assert fb.extract(RAW).reason == "ok"
    sent = "\n".join(m["content"] for m in client.calls[0])
    for secret in ("9876543210", "5010012345678", "rahul.sharma", "oksbi"):
        assert secret not in sent
    for kept in (PERSON_TOKEN, "<PHONE>", "XX5678", "631234567890"):
        assert kept in sent


def test_masking_runs_before_the_call(monkeypatch):
    events = []
    real_mask = llm.mask

    def spy(text):
        events.append("mask")
        return real_mask(text)

    class Recording(FakeLLMClient):
        def complete(self, messages):
            events.append("call")
            return super().complete(messages)

    monkeypatch.setattr(llm, "mask", spy)
    LLMFallback(Recording([json.dumps(RAW_REPLY)]), model="m").extract(RAW)
    assert events == ["mask", "call"]


def test_the_system_prompt_treats_the_sms_as_data():
    fb, client = fallback([reply()])
    fb.extract(MSG)
    system, user = client.calls[0]
    assert system["role"] == "system" and "untrusted" in system["content"]
    assert user["role"] == "user" and MSG in user["content"]


# cache

def test_second_identical_call_uses_the_cache(tmp_path):
    fb, client = fallback([reply()], tmp_path)
    first, second = fb.extract(MSG), fb.extract(MSG)
    assert len(client.calls) == 1
    assert (first.cached, second.cached) == (False, True)
    assert second.txn == first.txn and second.latency_s is None


def test_cache_survives_a_new_instance(tmp_path):
    fallback([reply()], tmp_path)[0].extract(MSG)
    fb2, client2 = fallback([], tmp_path)  # no canned replies: any call would raise
    assert fb2.extract(MSG).cached and not client2.calls


def test_cache_is_keyed_by_the_masked_message_and_holds_no_raw_text(tmp_path):
    fb, client = fallback([json.dumps(RAW_REPLY)], tmp_path)
    fb.extract(RAW)
    assert fb.extract(RAW_OTHER_PEOPLE).cached  # different phone and person, same masked text
    assert len(client.calls) == 1
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    stored = files[0].read_text()
    for secret in ("9876543210", "9123456780", "5010012345678", "rahul", "amit92"):
        assert secret not in stored


def test_rejected_replies_are_cached_too(tmp_path):
    fb, client = fallback(["not json"], tmp_path)
    assert fb.extract(MSG).reason.startswith("rejected")
    assert fb.extract(MSG).reason.startswith("rejected") and len(client.calls) == 1


def test_failed_requests_are_not_cached(tmp_path):
    fb, client = fallback([LLMError("HTTP 500"), reply()], tmp_path)
    assert fb.extract(MSG).reason == "request failed: HTTP 500"
    assert list(tmp_path.glob("*.json")) == []
    assert fb.extract(MSG).reason == "ok" and len(client.calls) == 2


def test_a_different_model_does_not_reuse_the_cache(tmp_path):
    client = FakeLLMClient([reply(), reply()])
    LLMFallback(client, model="a", cache_dir=tmp_path).extract(MSG)
    LLMFallback(client, model="b", cache_dir=tmp_path).extract(MSG)
    assert len(client.calls) == 2


def test_no_cache_dir_means_every_call_goes_out():
    fb, client = fallback([reply(), reply()])
    fb.extract(MSG)
    fb.extract(MSG)
    assert len(client.calls) == 2


def test_a_corrupt_cache_file_is_a_miss(tmp_path):
    fb, client = fallback([reply()], tmp_path)
    fb.extract(MSG)
    (next(tmp_path.glob("*.json"))).write_text("{not json")
    fb2, client2 = fallback([reply()], tmp_path)
    assert fb2.extract(MSG).reason == "ok" and len(client2.calls) == 1


# latency and tokens

def ticks(*values):
    it = iter(values)
    return lambda: next(it)


def test_latency_and_tokens_are_recorded():
    fb, _ = fallback([ChatReply(reply(), 120, 35)], clock=ticks(10.0, 10.25))
    r = fb.extract(MSG)
    assert (r.latency_s, r.prompt_tokens, r.completion_tokens) == (0.25, 120, 35)
    s = fb.summary()
    assert (s["endpoint_calls"], s["mean_latency_s"], s["prompt_tokens"], s["completion_tokens"]) == (1, 0.25, 120, 35)
    assert s["calls_without_token_counts"] == 0


def test_missing_token_counts_stay_none_not_zero():
    fb, _ = fallback([reply()], clock=ticks(1.0, 1.5))
    r = fb.extract(MSG)
    assert (r.prompt_tokens, r.completion_tokens) == (None, None)
    s = fb.summary()
    assert (s["prompt_tokens"], s["completion_tokens"], s["calls_without_token_counts"]) == (None, None, 1)


def test_a_failed_call_still_records_latency():
    fb, _ = fallback([LLMError("HTTP 503")], clock=ticks(5.0, 7.0))
    r = fb.extract(MSG)
    assert r.txn is None and r.latency_s == 2.0
    assert fb.summary()["request_failed"] == 1


def test_cache_hits_are_counted_but_not_timed(tmp_path):
    fb, _ = fallback([ChatReply(reply(), 10, 5)], tmp_path, clock=ticks(0.0, 1.0))
    fb.extract(MSG)
    fb.extract(MSG)
    s = fb.summary()
    assert (s["messages"], s["endpoint_calls"], s["cache_hits"], s["accepted"]) == (2, 1, 1, 2)
    assert (s["mean_latency_s"], s["prompt_tokens"]) == (1.0, 10)  # the cache hit adds nothing


def test_summary_with_no_calls_says_not_measured():
    s = LLMFallback.from_env({}).summary()
    assert (s["mean_latency_s"], s["prompt_tokens"], s["completion_tokens"]) == (None, None, None)


# the offline guard itself

def test_the_suite_cannot_reach_the_network():
    with pytest.raises(RuntimeError, match="network access attempted"):
        socket.create_connection(("example.com", 80), timeout=1)
