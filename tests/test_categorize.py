import datetime as dt
import json
import sys
from decimal import Decimal

import make_synthetic as ms
import pytest

from tracker import categorize as cz
from tracker.categorize import Categorizer, load_embedder, load_seed, load_threshold
from tracker.corrections import record_correction
from tracker.embed import FakeEmbedder
from tracker.llm_fallback import ChatReply, FakeLLMClient, LLMError
from tracker.masking import PERSON_TOKEN
from tracker.parsers import parse_message
from tracker.schema import CATEGORIES, Transaction
from tracker.store import MemoryStore

SEED = {"Swiggy": "Food", "Uber": "Transport", "Netflix": "Entertainment"}
VEC = {
    "Swiggy": [1, 0, 0], "Uber": [0, 1, 0], "Netflix": [0, 0, 1],
    "Zomatoo": [0.9, 0.1, 0],  # close to Swiggy: cosine 0.994
    "Qwerty": [0.5, 0.5, 0.7],  # close to nothing in particular
    "Kroger": [0.1, 0.1, 1],
    "Qwertyy": [0.5, 0.5, 0.69],
}


def mem(merchants):
    store = MemoryStore()
    for txn_id, merchant in merchants.items():
        store.add_transaction(txn_id, Transaction(
            amount=Decimal("450.00"), txn_type="debit", date=dt.date(2026, 11, 11), source_bank="hdfc", merchant=merchant,
        ))
    return store


def cat(**kw):
    return Categorizer(SEED, **kw)


def tier2(threshold=0.9, **kw):
    return cat(embedder=FakeEmbedder(VEC), threshold=threshold, **kw)


def llm(*replies):
    return FakeLLMClient(list(replies))


# tier 1

def test_table_lookup_ignores_case_and_punctuation():
    for name in ("Swiggy", "SWIGGY", "swig-gy"):
        r = cat().categorize(name)
        assert (r.category, r.tier, r.reason) == ("Food", 1, "merchant table")


def test_a_correction_beats_the_seed_table():
    c = Categorizer(SEED, corrections={"Swiggy": "Groceries"})
    r = c.categorize("Swiggy")
    assert (r.category, r.tier, r.reason) == ("Groceries", 1, "your correction")


@pytest.mark.parametrize(
    "name, want",
    [
        ("Apollo Clinic", "Health"), ("City Diagnostics", "Health"), ("Raj Supermarket", "Groceries"),
        ("Raj Chai Stall", "Food"), ("Indian Oil Fuel Station", "Transport"), ("PVR Cinemas Mall", "Entertainment"),
        ("Taj Hotel", "Travel"), ("BESCOM Electricity", "Bills"), ("Lifestyle Fashion", "Shopping"),
    ],
)
def test_keyword_rules(name, want):
    r = cat().categorize(name)
    assert (r.category, r.tier, r.reason) == (want, 1, "keyword rule")


def test_keywords_match_whole_words_only():
    assert cat().categorize("Chaitanya Enterprises").tier is None  # contains chai, is not chai
    assert cat().categorize("Smartwatch Lab").category != "Groceries"  # mart inside a word


def test_fuzzy_lookup_without_rapidfuzz_is_skipped(monkeypatch):
    monkeypatch.setitem(sys.modules, "rapidfuzz", None)
    assert cat().categorize("Swigy Foods").tier is None


def test_fuzzy_lookup_fixes_a_typo():
    pytest.importorskip("rapidfuzz")
    r = cat().categorize("Swigyy")
    assert (r.category, r.tier) == ("Food", 1) and r.reason.startswith("fuzzy")


# masked and unknown counterparties

def test_a_masked_person_is_a_transfer_and_never_reaches_the_llm():
    client = llm()
    r = cat(llm=client).categorize(PERSON_TOKEN)
    assert (r.category, r.tier) == ("Transfers", 1) and client.calls == []


@pytest.mark.parametrize("merchant", [None, "", "   "])
def test_a_missing_merchant_is_uncategorized_and_never_reaches_the_llm(merchant):
    client = llm()
    r = cat(llm=client).categorize(merchant)
    assert (r.category, r.tier) == ("Uncategorized", None) and client.calls == []


@pytest.mark.parametrize("merchant", ["9876543210", "+91 98765 43210", "rahul.sharma@oksbi"])
def test_a_merchant_that_is_only_a_phone_or_personal_id_is_a_transfer_and_not_sent(merchant):
    client = llm()
    r = cat(llm=client).categorize(merchant)
    assert (r.category, r.tier) == ("Transfers", 1) and client.calls == []


def test_a_masked_person_inside_a_longer_name_is_uncategorized_and_not_sent():
    client = llm()
    for name in (f"Wxyz {PERSON_TOKEN}", f"Cafe {PERSON_TOKEN} Corner"):
        r = cat(llm=client).categorize(name)
        assert (r.category, r.tier) == ("Uncategorized", None), name
    assert client.calls == []


# tier 2

def test_a_close_neighbour_above_the_threshold_is_accepted():
    r = tier2().categorize("Zomatoo")
    assert (r.category, r.tier, r.reason) == ("Food", 2, "similar to Swiggy")
    assert r.confidence == pytest.approx(0.994, abs=1e-3)


def test_a_neighbour_below_the_threshold_is_not():
    assert tier2().categorize("Qwerty").tier is None


def test_the_threshold_is_inclusive():
    exact = tier2().nearest("Zomatoo")[2]
    assert tier2(threshold=exact).categorize("Zomatoo").tier == 2


def test_tier_1_hits_do_not_touch_the_embedder():
    emb = FakeEmbedder(VEC)
    Categorizer(SEED, embedder=emb, threshold=0.9).categorize("Swiggy")
    assert emb.calls == []


def test_user_corrections_are_reference_points_for_tier_2():
    assert tier2().categorize("Qwertyy").tier is None  # nearest seed entry is Netflix at about 0.70
    c = tier2()
    c.correct("Qwerty", "Health")
    r = c.categorize("Qwertyy")
    assert (r.category, r.tier, r.reason) == ("Health", 2, "similar to Qwerty")


def test_tier_2_reports_not_run_without_an_embedder():
    c = cat()
    assert c.tier2_status.startswith("not run")
    assert c.categorize("Zomatoo").tier is None


def test_tier_2_reports_not_run_without_a_threshold():
    c = cat(embedder=FakeEmbedder(VEC))
    assert c.tier2_status.startswith("not run: no threshold")
    assert c.categorize("Zomatoo").tier is None


def test_tier_2_is_ran_with_both():
    assert tier2().tier2_status == "ran"


def test_a_model_that_cannot_load_means_not_run(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    emb, why = load_embedder()
    assert emb is None and "not installed" in why
    assert Categorizer(SEED, embedder=emb, embedder_status=why).tier2_status == "not run: " + why


def test_threshold_file_cases(tmp_path):
    f = tmp_path / "t.json"
    assert load_threshold("m", f)[0] is None  # no file
    f.write_text(json.dumps({"m": {"threshold": 0.8}, "n": {"threshold": None}}))
    assert load_threshold("m", f) == (0.8, "")
    assert "no threshold met" in load_threshold("n", f)[1]
    assert "no threshold has been chosen" in load_threshold("other", f)[1]
    f.write_text("not json")
    assert load_threshold("m", f)[0] is None


# tier 3

def test_the_llm_places_what_tiers_1_and_2_could_not():
    client = llm('{"category": "Shopping"}')
    r = tier2(llm=client).categorize("Qwerty")
    assert (r.category, r.tier, r.reason) == ("Shopping", 3, "llm")
    assert len(client.calls) == 1


def test_only_the_masked_merchant_name_is_sent():
    client = llm('{"category": "Other"}')
    cat(llm=client).categorize("Qwerty Wxyz 9876543210 Pvt")
    system, user = client.calls[0]
    assert user["content"] == "Merchant: <<<Qwerty Wxyz <PHONE> Pvt>>>"
    assert "9876543210" not in str(client.calls)


def test_the_prompt_lists_the_fixed_categories_and_not_transfers():
    client = llm('{"category": "Other"}')
    cat(llm=client).categorize("Qwerty")
    system = client.calls[0][0]["content"]
    assert "Food" in system and "Transfers" not in system and "Uncategorized" not in system


@pytest.mark.parametrize("reply", ['{"category": "Crypto"}', '{"category": "Transfers"}', '{"category": "Income"}', "Food", "[]", '{"x": 1}'])
def test_an_answer_outside_the_list_is_not_used(reply):
    r = cat(llm=llm(reply)).categorize("Qwerty")
    assert (r.category, r.tier) == ("Uncategorized", None) and r.reason.startswith("not placed")


def test_a_fenced_reply_is_read():
    assert cat(llm=llm('```json\n{"category": "Bills"}\n```')).categorize("Qwerty").category == "Bills"


def test_a_failed_request_leaves_it_uncategorized_and_is_retried_next_time():
    client = llm(LLMError("HTTP 500"), '{"category": "Bills"}')
    c = cat(llm=client)
    first = c.categorize("Qwerty")
    assert first.category == "Uncategorized" and "request failed" in first.reason
    assert c.categorize("Qwerty").category == "Bills"


def test_the_same_merchant_is_asked_once():
    client = llm('{"category": "Bills"}')
    c = cat(llm=client)
    c.categorize("Qwerty")
    c.categorize("QWERTY")
    assert len(client.calls) == 1


def test_without_an_llm_it_is_uncategorized_with_no_tier():
    r = cat().categorize("Qwerty")
    assert (r.category, r.tier, r.reason) == ("Uncategorized", None, "not placed: llm disabled")


def test_token_counts_and_latency_are_recorded_when_given():
    c = cat(llm=llm(ChatReply('{"category": "Other"}', 30, 5)))
    c.categorize("Qwerty")
    assert (c.llm_prompt_tokens, c.llm_completion_tokens) == ([30], [5]) and len(c.llm_latencies) == 1


# tier is stored on every transaction

def test_apply_stores_the_tier_for_each_way_of_being_placed():
    parsed = parse_message("Rs.450.00 debited from A/c XX1234 on 11-11-26 to VPA swiggy@icici (UPI Ref 631234567890). -HDFC Bank").txn
    c = tier2(llm=llm('{"category": "Bills"}'))
    assert (c.apply(parsed).category, c.apply(parsed).category_tier) == ("Food", 1)
    for merchant, want in (("Zomatoo", ("Food", 2)), ("Qwerty", ("Bills", 3)), (PERSON_TOKEN, ("Transfers", 1)), (None, ("Uncategorized", None))):
        out = c.apply(parsed.model_copy(update={"merchant": merchant}))
        assert (out.category, out.category_tier) == want, merchant
    assert parsed.category is None  # the input is not modified


# corrections

def test_a_correction_changes_the_next_result_to_tier_1():
    c = cat(llm=llm('{"category": "Shopping"}'))
    before = c.categorize("Kroger Foods")
    assert (before.category, before.tier) == ("Shopping", 3)

    store = mem({"t1": "Kroger Foods"})
    res = record_correction(store, c, "t1", "Groceries")
    assert res.lookup_added

    after = c.categorize("Kroger Foods")
    assert (after.category, after.tier, after.reason) == ("Groceries", 1, "your correction")


def test_a_correction_survives_a_restart_through_the_store():
    store = mem({"t1": "Kroger Foods"})
    record_correction(store, cat(), "t1", "Groceries")
    fresh = Categorizer(SEED, corrections=store.corrections())  # new process, same store
    assert (fresh.categorize("Kroger Foods").category, fresh.categorize("Kroger Foods").tier) == ("Groceries", 1)


def test_the_corrected_transaction_itself_becomes_tier_1():
    store = mem({"t1": "Kroger Foods"})
    record_correction(store, cat(), "t1", "Groceries")
    assert (store.get_transaction("t1").category, store.get_transaction("t1").category_tier) == ("Groceries", 1)
    assert store.rows == [("t1", "Kroger Foods", "Groceries", True)]


def test_correcting_a_masked_person_changes_only_that_transaction():
    c = cat()
    store = mem({"t1": PERSON_TOKEN})
    res = record_correction(store, c, "t1", "Food")
    assert not res.lookup_added and store.get_transaction("t1").category == "Food"
    assert c.categorize(PERSON_TOKEN).category == "Transfers"  # other people are not affected
    assert store.corrections() == {}


def test_correcting_a_transaction_without_a_merchant_adds_nothing_to_the_lookup():
    store = mem({"t1": None})
    assert not record_correction(store, cat(), "t1", "Health").lookup_added


@pytest.mark.parametrize("bad", ["Crypto", "", "food", "Uncategorized"])
def test_a_category_outside_the_list_is_refused_and_nothing_is_stored(bad):
    store = mem({"t1": "Kroger Foods"})
    c = cat()
    with pytest.raises(ValueError):
        record_correction(store, c, "t1", bad)
    assert store.rows == [] and c.categorize("Kroger Foods").tier is None


def test_an_unknown_transaction_id_is_a_key_error():
    with pytest.raises(KeyError):
        record_correction(MemoryStore(), cat(), "nope", "Food")


def test_a_second_correction_replaces_the_first():
    store = mem({"t1": "Kroger Foods", "t2": "Kroger Foods"})
    c = cat()
    record_correction(store, c, "t1", "Groceries")
    record_correction(store, c, "t2", "Shopping")
    assert c.categorize("Kroger Foods").category == "Shopping"


def test_a_correction_for_a_table_merchant_overrides_it():
    store = mem({"t1": "Swiggy"})
    c = cat()
    record_correction(store, c, "t1", "Groceries")
    assert c.categorize("Swiggy").category == "Groceries"


# the shipped table

def test_shipped_table_has_a_valid_category_for_every_merchant():
    seed = load_seed()
    assert len(seed) >= 30 and set(seed.values()) <= set(CATEGORIES)


def test_a_bad_category_in_the_table_is_an_error(tmp_path):
    f = tmp_path / "m.csv"
    f.write_text("canonical,aliases,category\nFoo,,Crypto\n")
    with pytest.raises(ValueError, match="Crypto"):
        load_seed(f)


def test_every_generator_merchant_and_employer_resolves_at_tier_1_to_its_label():
    c = Categorizer(load_seed())
    for name, _, label, *_ in ms.MERCHANTS:
        r = c.categorize(name)
        assert (r.category, r.tier) == (label, 1), name
    for label, _ in ms.EMPLOYERS:
        assert c.categorize(label).category == "Income"
