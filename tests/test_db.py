import datetime as dt
from decimal import Decimal

import pytest

pytest.importorskip("sqlalchemy")

from tracker.categorize import Categorizer
from tracker.corrections import record_correction
from tracker.db import SqlStore
from tracker.schema import Transaction


def txn(merchant="Kroger Foods"):
    return Transaction(
        amount=Decimal("450.00"), txn_type="debit", date=dt.date(2026, 11, 11), source_bank="hdfc", merchant=merchant,
    )


@pytest.fixture
def store(tmp_path):
    return SqlStore(f"sqlite:///{tmp_path / 't.db'}")


def test_correction_updates_the_transaction_and_the_corrections_table(store):
    store.add("t1", txn())
    c = Categorizer({"Swiggy": "Food"})
    assert record_correction(store, c, "t1", "Groceries").lookup_added
    row = store.get("t1")
    assert (row.category, row.category_tier) == ("Groceries", 1)
    assert store.corrections() == {"Kroger Foods": "Groceries"}
    assert c.categorize("Kroger Foods").tier == 1


def test_corrections_survive_a_new_store_on_the_same_file(store, tmp_path):
    store.add("t1", txn())
    record_correction(store, Categorizer({}), "t1", "Groceries")
    again = SqlStore(f"sqlite:///{tmp_path / 't.db'}")
    assert Categorizer({}, again.corrections()).categorize("Kroger Foods").tier == 1


def test_the_latest_correction_for_a_merchant_wins(store):
    store.add("t1", txn())
    store.add("t2", txn())
    c = Categorizer({})
    record_correction(store, c, "t1", "Groceries")
    record_correction(store, c, "t2", "Shopping")
    assert store.corrections() == {"Kroger Foods": "Shopping"}


def test_a_masked_person_is_saved_but_not_added_to_the_lookup(store):
    store.add("t1", txn("<UPI_PERSON>"))
    record_correction(store, Categorizer({}), "t1", "Food")
    assert store.get("t1").category == "Food" and store.corrections() == {}


def test_unknown_transaction(store):
    with pytest.raises(KeyError):
        store.get_merchant("nope")
