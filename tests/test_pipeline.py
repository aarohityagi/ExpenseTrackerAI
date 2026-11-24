import datetime as dt
import json
import threading
from decimal import Decimal

import pytest

from tracker.anomaly import RULE_OUTLIER
from tracker.categorize import Categorizer, load_seed
from tracker.llm_fallback import FakeLLMClient, LLMFallback
from tracker.parsers import parse_message
from tracker.pipeline import MessageIn, Tracker, message_id, naive_utc
from tracker.store import MemoryStore

REF = "631234567890"
SWIGGY = "Rs.450.00 debited from A/c XX1234 on 11-11-26 to VPA swiggy@icici (UPI Ref 631234567890). -HDFC Bank"
SWIGGY_APP = "Paid ₹450.00 to SWIGGY on 11-11-2026. Txn ID T2611111945123456789012. UPI Ref 631234567890. -PhonePe"
PERSON = "Rs.500.00 debited from A/c XX1234 on 11-11-26 to VPA rahul.sharma@oksbi (UPI Ref 631234567001). -HDFC Bank"
OTP = "Your OTP is 482913. Do not share it with anyone."
KOTAK = "Kotak Bank: Rs.350.00 debited from AC XX5678 on 12-11-26 for Zomato. Ref 631234567111"


def hdfc(amount, day, ref, vpa="swiggy@icici", month="10"):
    return f"Rs.{amount} debited from A/c XX1234 on {day:02d}-{month}-26 to VPA {vpa} (UPI Ref {ref}). -HDFC Bank"


def tracker(fallback=None, store=None, **kw):
    return Tracker(store or MemoryStore(), lambda corr: Categorizer(load_seed(), corr), fallback, **kw)


def one(t, text, **kw):
    return t.ingest([MessageIn(text, **kw)]).results[0]


def test_the_shipped_samples_used_here_really_parse():
    for text in (SWIGGY, SWIGGY_APP, PERSON):
        assert parse_message(text).txn is not None
    assert parse_message(OTP).txn is None and parse_message(KOTAK).txn is None  # the fallback cases below depend on this


# create

def test_a_message_becomes_a_categorized_transaction():
    t = tracker()
    r = one(t, SWIGGY)
    assert (r.status, r.reason) == ("created", "ok") and r.txn_id == r.id
    ((tid, txn),) = t.transactions()
    assert tid == r.id and txn.amount == Decimal("450.00") and txn.merchant == "Swiggy"
    assert (txn.category, txn.category_tier) == ("Food", 1)


def test_a_person_becomes_a_transfer_and_the_stored_text_is_masked():
    t = tracker()
    one(t, PERSON)
    ((_, txn),) = t.transactions()
    assert (txn.category, txn.category_tier) == ("Transfers", 1)
    (msg,) = t.store.list_messages()
    stored = repr((msg, txn))
    assert "rahul" not in stored.lower() and "<UPI_PERSON>" in msg.masked_body


def test_the_raw_body_is_never_stored():
    t = tracker()
    one(t, "Rs.500.00 debited from A/c 50100123456789 on 11-11-26 to VPA rahul@oksbi. Call 9876543210. -HDFC Bank")
    stored = repr(t.store.list_messages())
    assert "50100123456789" not in stored and "9876543210" not in stored and "rahul@oksbi" not in stored


# idempotence and what counts as the same message

def test_importing_the_same_message_twice_is_a_no_op():
    t = tracker()
    first, second = one(t, SWIGGY), one(t, SWIGGY)
    assert second.status == "already_imported" and second.id == first.id
    assert t.store.counts() == {"messages": 1, "transactions": 1, "corrections": 0}


def test_the_same_text_at_two_times_is_two_payments():
    t = tracker()
    a = one(t, SWIGGY.replace(" (UPI Ref 631234567890)", ""), received_at=dt.datetime(2026, 11, 11, 10, 0))
    b = one(t, SWIGGY.replace(" (UPI Ref 631234567890)", ""), received_at=dt.datetime(2026, 11, 11, 10, 5))
    assert (a.status, b.status) == ("created", "created") and a.id != b.id
    assert len(t.transactions()) == 2  # same source twice: two 450 rupee payments, not one


def test_a_batch_with_the_same_text_twice_and_no_time_imports_it_once():
    t = tracker()
    rep = t.ingest([MessageIn(SWIGGY), MessageIn(SWIGGY)])
    assert [r.status for r in rep.results] == ["created", "already_imported"]


def test_a_client_id_is_used_for_the_message_and_the_transaction():
    t = tracker()
    r = one(t, SWIGGY, id="sms-1")
    assert (r.id, r.txn_id) == ("sms-1", "sms-1")
    assert one(t, SWIGGY_APP, id="sms-1").status == "already_imported"


def test_message_id_depends_on_text_and_time():
    base = message_id("x", None)
    assert base == message_id("x", None) != message_id("y", None) != message_id("x", dt.datetime(2026, 1, 1))


def test_aware_times_are_stored_as_naive_utc():
    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    assert naive_utc(dt.datetime(2026, 11, 11, 15, 30, tzinfo=ist)) == dt.datetime(2026, 11, 11, 10, 0)
    assert naive_utc(dt.datetime(2026, 11, 11, 10, 0)) == dt.datetime(2026, 11, 11, 10, 0)
    assert naive_utc(None) is None


# duplicates

def test_bank_sms_and_app_notification_for_one_payment_become_one_transaction():
    t = tracker()
    a, b = one(t, SWIGGY), one(t, SWIGGY_APP)
    assert (a.status, b.status) == ("created", "merged") and b.txn_id == a.txn_id and b.reason == "upi_ref"
    ((_, txn),) = t.transactions()
    assert txn.account_last4 == "1234" and txn.upi_ref == REF
    assert [m.status for m in t.store.list_messages()] == ["created", "merged"]


def test_the_notification_arriving_first_gains_the_bank_account_digits():
    t = tracker()
    one(t, SWIGGY_APP)
    one(t, SWIGGY)
    ((_, txn),) = t.transactions()
    assert txn.account_last4 == "1234" and txn.source_bank == "hdfc"


def test_a_merge_keeps_a_correction_the_user_made():
    t = tracker()
    tid = one(t, SWIGGY).txn_id
    t.set_category(tid, "Groceries")
    one(t, SWIGGY_APP)
    ((_, txn),) = t.transactions()
    assert (txn.category, txn.category_tier) == ("Groceries", 1)


def test_different_references_are_different_payments():
    t = tracker()
    one(t, SWIGGY)
    one(t, SWIGGY_APP.replace(REF, "631234567999"))
    assert len(t.transactions()) == 2


def test_a_duplicate_is_found_across_batches_with_received_times():
    t = tracker()
    plain = "You paid ₹299.00 to Netflix on 09 Nov 2026."
    bank = "Rs.299.00 debited from A/c XX1234 on 09-11-26 to VPA netflix@icici. -HDFC Bank"
    one(t, bank, received_at=dt.datetime(2026, 11, 9, 8, 0, tzinfo=dt.timezone.utc))
    r = one(t, plain, received_at=dt.datetime(2026, 11, 9, 13, 35, tzinfo=dt.timezone(dt.timedelta(hours=5, minutes=30))))
    assert r.status == "merged" and r.reason == "amount+date+merchant+account"


# unparsed and the LLM fallback

def test_a_message_no_parser_handles_is_recorded_as_unparsed_when_the_llm_is_off():
    t = tracker()
    r = one(t, OTP)
    assert (r.status, r.txn_id) == ("unparsed", None) and r.reason.startswith("disabled")
    assert t.transactions() == []
    (msg,) = t.store.list_messages()
    assert msg.status == "unparsed" and msg.txn_id is None


def test_the_llm_fallback_handles_what_the_parsers_miss():
    reply = json.dumps({
        "amount": 350.00, "currency": "INR", "txn_type": "debit", "date": "2026-11-12", "merchant": "Zomato",
        "upi_ref": "631234567111", "account_last4": "5678", "bank": "kotak",
    })
    client = FakeLLMClient([reply])
    t = tracker(LLMFallback(client, "m"))
    r = one(t, KOTAK)
    assert r.status == "created"
    ((_, txn),) = t.transactions()
    assert (txn.merchant, txn.category, txn.category_tier, txn.source_bank) == ("Zomato", "Food", 1, "kotak")
    assert t.store.list_messages()[0].parser == "llm"


def test_a_rejected_llm_reply_leaves_the_message_unparsed_with_the_reason():
    t = tracker(LLMFallback(FakeLLMClient(['{"error": "not a transaction"}']), "m"))
    r = one(t, OTP)
    assert r.status == "unparsed" and r.reason.startswith("rejected")


# corrections end to end

def test_a_correction_makes_the_next_message_from_that_merchant_tier_1():
    t = tracker()
    first = one(t, hdfc("300.00", 1, "631234567201", vpa="nykaa@icici"))
    ((_, txn),) = t.transactions()
    assert (txn.category, txn.category_tier) == ("Uncategorized", None)
    assert t.set_category(first.txn_id, "Groceries").lookup_added
    one(t, hdfc("320.00", 2, "631234567202", vpa="nykaa@icici"))
    second = [x for i, x in t.transactions() if i != first.txn_id][0]
    assert (second.category, second.category_tier) == ("Groceries", 1)


def test_corrections_are_reloaded_when_a_tracker_starts_on_an_existing_store():
    store = MemoryStore()
    t = tracker(store=store)
    t.set_category(one(t, hdfc("300.00", 1, "631234567201", vpa="nykaa@icici")).txn_id, "Groceries")
    again = tracker(store=store)
    one(again, hdfc("320.00", 2, "631234567202", vpa="nykaa@icici"))
    assert {x.category for _, x in again.transactions()} == {"Groceries"}


def test_set_category_errors():
    t = tracker()
    with pytest.raises(KeyError):
        t.set_category("nope", "Food")
    tid = one(t, SWIGGY).txn_id
    with pytest.raises(ValueError):
        t.set_category(tid, "Crypto")


# alerts

def normal_month():
    amounts = ["60.00", "70.00", "80.00", "90.00", "100.00", "110.00", "120.00", "130.00", "140.00", "100.00", "95.00", "105.00"]
    return [MessageIn(hdfc(a, i + 1, f"6312345675{i:02d}")) for i, a in enumerate(amounts)]


def test_an_unusual_amount_raises_an_alert_in_the_batch_report_and_in_the_alert_list():
    t = tracker()
    assert t.ingest(normal_month()).alerts == []
    rep = t.ingest([MessageIn(hdfc("1500.00", 20, "631234567600"))])
    assert [(a.rule, a.txn_id) for a in rep.alerts] == [(RULE_OUTLIER, rep.results[0].txn_id)]
    txn_alerts, weekly = t.alerts()
    assert [a.txn_id for a in txn_alerts] == [rep.results[0].txn_id] and isinstance(weekly, list)


def test_a_batch_report_lists_only_alerts_for_its_own_transactions():
    t = tracker()
    t.ingest(normal_month() + [MessageIn(hdfc("1500.00", 20, "631234567600"))])
    rep = t.ingest([MessageIn(hdfc("100.00", 21, "631234567601"))])
    assert rep.alerts == [] and len(t.alerts()[0]) == 1


# reads

def test_filters_and_the_monthly_summary():
    t = tracker()
    t.ingest([
        MessageIn(hdfc("450.00", 5, "631234567701", month="10")),
        MessageIn(hdfc("200.00", 6, "631234567702", vpa="uber@icici", month="10")),
        MessageIn(hdfc("700.00", 3, "631234567703", month="11")),
        MessageIn("Rs.50000.00 credited to A/c XX1234 on 01-11-26 by NEFT from INFOSYS LTD. Avl bal Rs.60000.00. -HDFC Bank"),
    ])
    assert [x.merchant for _, x in t.transactions(month="2026-10")] == ["Swiggy", "Uber"]
    assert [x.merchant for _, x in t.transactions(category="Transport")] == ["Uber"]
    assert [x.merchant for _, x in t.transactions(month="2026-10", category="Food")] == ["Swiggy"]
    assert t.transactions(month="2025-01") == []
    s = {m.month: m for m in t.monthly_summary()}
    assert list(s) == ["2026-10", "2026-11"]
    assert (s["2026-10"].count, s["2026-10"].debit_total, s["2026-10"].credit_total) == (2, Decimal("650.00"), Decimal("0.00"))
    assert s["2026-10"].debit_by_category == {"Food": Decimal("450.00"), "Transport": Decimal("200.00")}
    assert (s["2026-11"].debit_total, s["2026-11"].credit_total) == (Decimal("700.00"), Decimal("50000.00"))
    assert s["2026-11"].debit_by_category == {"Food": Decimal("700.00")}  # a credit is not spending


def test_the_summary_of_nothing_is_empty():
    assert tracker().monthly_summary() == []


# delete

def test_delete_all_empties_everything_and_forgets_corrections(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "abc.json").write_text("{}")
    fb = LLMFallback(None, cache_dir=cache)
    t = tracker(fb)
    tid = one(t, hdfc("300.00", 1, "631234567201", vpa="nykaa@icici")).txn_id
    t.set_category(tid, "Groceries")
    one(t, OTP)
    assert t.store.counts() == {"messages": 2, "transactions": 1, "corrections": 1}

    deleted = t.delete_all()
    assert deleted == {"messages": 2, "transactions": 1, "corrections": 1, "llm_cache_files": 1}
    assert t.store.counts() == {"messages": 0, "transactions": 0, "corrections": 0}
    assert list(cache.iterdir()) == []
    one(t, hdfc("300.00", 1, "631234567201", vpa="nykaa@icici"))  # the correction is gone from memory too
    assert t.transactions()[0][1].category == "Uncategorized"


def test_delete_all_on_an_empty_tracker():
    assert tracker().delete_all() == {"messages": 0, "transactions": 0, "corrections": 0, "llm_cache_files": 0}


# threads

def test_concurrent_batches_lose_nothing():
    t = tracker()
    errors = []

    def work(k):
        try:
            t.ingest([MessageIn(hdfc("100.00", 1 + (k * 3 + j) % 28, f"6312345{k:02d}{j:03d}")) for j in range(5)])
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    [th.start() for th in threads]
    [th.join() for th in threads]
    assert errors == [] and len(t.transactions()) == 40
