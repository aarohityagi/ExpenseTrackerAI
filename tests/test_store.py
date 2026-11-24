"""The same behavior checks for MemoryStore and SqlStore (the SQL one is skipped without sqlalchemy)."""
import datetime as dt
from decimal import Decimal

import pytest

from tracker.schema import Transaction
from tracker.store import MemoryStore, MessageRecord, month_range


@pytest.fixture(params=["memory", "sql"])
def store(request, tmp_path):
    if request.param == "memory":
        return MemoryStore()
    pytest.importorskip("sqlalchemy")
    from tracker.db import SqlStore

    return SqlStore(f"sqlite:///{tmp_path / 'store.db'}")


def txn(**over):
    base = dict(
        amount=Decimal("450.00"), txn_type="debit", date=dt.date(2026, 11, 11), source_bank="hdfc",
        merchant_raw="swiggy@icici", merchant="Swiggy", upi_ref="631234567890", account_last4="1234",
        category="Food", category_tier=1, confidence=1.0, received_at=dt.datetime(2026, 11, 11, 10, 0),
    )
    return Transaction(**(base | over))


def msg(i, txn_id=None, status="created", body="masked"):
    return MessageRecord(f"m{i}", body, dt.datetime(2026, 11, 11, 10, i), status, "ok", "hdfc", txn_id)


def test_a_transaction_round_trips_every_field(store):
    t = txn()
    store.add_transaction("t1", t)
    assert store.get_transaction("t1") == t
    assert store.get_transaction("nope") is None


@pytest.mark.parametrize("amount", ["0.01", "0.10", "5.00", "1234567.89", "99999999.99"])
def test_amounts_round_trip_exactly(store, amount):
    store.add_transaction("t1", txn(amount=Decimal(amount)))
    assert store.get_transaction("t1").amount == Decimal(amount)


def test_optional_fields_round_trip_as_none(store):
    t = txn(merchant_raw=None, merchant=None, upi_ref=None, account_last4=None, category=None, category_tier=None, received_at=None)
    store.add_transaction("t1", t)
    assert store.get_transaction("t1") == t


def test_update_replaces_the_stored_record(store):
    store.add_transaction("t1", txn())
    store.update_transaction("t1", txn(account_last4="9999", category="Groceries"))
    got = store.get_transaction("t1")
    assert (got.account_last4, got.category) == ("9999", "Groceries")
    assert store.counts()["transactions"] == 1
    with pytest.raises(KeyError):
        store.update_transaction("nope", txn())


def test_messages_keep_arrival_order_and_ids_are_unique(store):
    store.add_transaction("t1", txn())
    for i in (3, 1, 2):
        store.add_message(msg(i, "t1" if i == 1 else None, "created" if i == 1 else "unparsed"))
    assert [m.id for m in store.list_messages()] == ["m3", "m1", "m2"]
    assert store.has_message("m1") and not store.has_message("m9")
    assert store.list_messages()[1] == msg(1, "t1")
    with pytest.raises(Exception):
        store.add_message(msg(1))


def test_listing_is_ordered_by_date_then_id_and_filters_by_month_and_category(store):
    store.add_transaction("b", txn(date=dt.date(2026, 11, 2)))
    store.add_transaction("a", txn(date=dt.date(2026, 11, 2), category="Transport"))
    store.add_transaction("c", txn(date=dt.date(2026, 10, 31)))
    store.add_transaction("d", txn(date=dt.date(2026, 12, 1)))
    ids = lambda **kw: [i for i, _ in store.list_transactions(**kw)]  # noqa: E731
    assert ids(month=None, category=None) == ["c", "a", "b", "d"]
    assert ids(month="2026-11", category=None) == ["a", "b"]
    assert ids(month="2026-10", category=None) == ["c"]
    assert ids(month="2026-12", category=None) == ["d"]
    assert ids(month=None, category="Transport") == ["a"]
    assert ids(month="2026-11", category="Food") == ["b"]
    assert ids(month="2027-01", category=None) == []


def test_month_range_handles_december_and_rejects_junk():
    assert month_range("2026-12") == (dt.date(2026, 12, 1), dt.date(2027, 1, 1))
    assert month_range("2026-02") == (dt.date(2026, 2, 1), dt.date(2026, 3, 1))
    for bad in ("2026-13", "2026", "11-2026", "", "2026-1x"):
        with pytest.raises(ValueError):
            month_range(bad)


def test_candidates_are_within_a_day_or_share_the_reference(store):
    store.add_transaction("same", txn(date=dt.date(2026, 11, 11), upi_ref=None))
    store.add_transaction("before", txn(date=dt.date(2026, 11, 10), upi_ref=None))
    store.add_transaction("after", txn(date=dt.date(2026, 11, 12), upi_ref=None))
    store.add_transaction("far", txn(date=dt.date(2026, 11, 20), upi_ref=None))
    store.add_transaction("far_ref", txn(date=dt.date(2026, 10, 1), upi_ref="777777777777"))
    on = dt.date(2026, 11, 11)
    assert [i for i, _ in store.candidates(on, None)] == ["before", "same", "after"]
    assert [i for i, _ in store.candidates(on, "777777777777")] == ["far_ref", "before", "same", "after"]
    assert [i for i, _ in store.candidates(on, "000000000000")] == ["before", "same", "after"]


def test_a_correction_updates_the_transaction_and_is_listed_latest_first_wins(store):
    store.add_transaction("t1", txn(merchant="Nykaa", category="Uncategorized", category_tier=None, confidence=0.0))
    assert store.get_merchant("t1") == "Nykaa"
    store.save_correction("t1", "Nykaa", "Shopping", True)
    store.save_correction("t1", "Nykaa", "Health", True)
    got = store.get_transaction("t1")
    assert (got.category, got.category_tier, got.confidence) == ("Health", 1, 1.0)
    assert store.corrections() == {"Nykaa": "Health"}
    assert store.counts()["corrections"] == 2


def test_a_correction_not_added_to_the_lookup_is_stored_but_not_listed(store):
    store.add_transaction("t1", txn(merchant="<UPI_PERSON>"))
    store.save_correction("t1", "<UPI_PERSON>", "Food", False)
    assert store.corrections() == {} and store.counts()["corrections"] == 1


def test_unknown_ids_are_key_errors(store):
    with pytest.raises(KeyError):
        store.get_merchant("nope")
    with pytest.raises(KeyError):
        store.save_correction("nope", "x", "Food", True)


def test_delete_all_removes_every_row_and_reports_counts(store):
    store.add_transaction("t1", txn())
    store.add_message(msg(1, "t1"))
    store.save_correction("t1", "Swiggy", "Food", True)
    assert store.delete_all() == {"messages": 1, "transactions": 1, "corrections": 1}
    assert store.counts() == {"messages": 0, "transactions": 0, "corrections": 0}
    assert store.list_transactions(None, None) == [] and store.list_messages() == [] and store.corrections() == {}
    assert store.delete_all() == {"messages": 0, "transactions": 0, "corrections": 0}
    store.add_transaction("t1", txn())  # usable afterwards
    assert store.counts()["transactions"] == 1


def test_deleted_text_is_gone_from_the_database_file(tmp_path):
    pytest.importorskip("sqlalchemy")
    from tracker.db import SqlStore

    path = tmp_path / "x.db"
    store = SqlStore(f"sqlite:///{path}")
    store.add_transaction("t1", txn(merchant="Zzyzx Unique Merchant", merchant_raw="zzyzx unique"))
    store.add_message(msg(1, "t1", body="Rs.450.00 paid to Zzyzx Unique Merchant"))
    assert b"Zzyzx Unique Merchant" in path.read_bytes()  # the check can see the text while it is stored
    store.delete_all()
    data = path.read_bytes()
    assert b"Zzyzx" not in data and b"zzyzx" not in data
