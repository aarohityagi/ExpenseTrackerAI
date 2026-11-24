import datetime as dt
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

import pytest

from tracker.masking import PERSON_TOKEN, mask
from tracker.schema import CATEGORIES, read_labeled

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples" / "samples.csv"
ROWS = read_labeled(SAMPLES)


def test_ids_are_unique():
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids))


def test_messages_per_bank():
    per_bank = Counter(r["bank"] for r in ROWS)
    for bank in ("hdfc", "sbi", "icici", "axis"):
        assert 5 <= per_bank[bank] <= 10, bank
    for app in ("paytm", "phonepe", "gpay"):
        assert per_bank[app] >= 5, app


@pytest.mark.parametrize("row", ROWS, ids=[r["id"] for r in ROWS])
def test_row_is_well_formed(row):
    assert Decimal(row["amount"]) > 0
    dt.date.fromisoformat(row["date"])
    assert row["txn_type"] in ("debit", "credit")
    assert row["category"] in (*CATEGORIES, "")
    assert row["source"] == "synthetic"
    assert row["split"] == ""
    assert row["upi_ref"] in row["message"]
    assert mask(row["message"]) == row["message"]  # samples are stored already masked
    if row["merchant"] == PERSON_TOKEN:
        assert row["category"] == ""


def test_awkward_cases_are_present():
    messages = [r["message"] for r in ROWS]
    assert any(not r["upi_ref"] for r in ROWS)
    assert any(re.search(r"\d{1,2},\d{2},\d{3}", m) for m in messages)
    assert any(re.search(r"\bRs \d", m) for m in messages)
    assert any(re.search(r"\bINR \d", m) for m in messages)
    assert any("₹" in m for m in messages)
    for word in ("credited", "received", "Sent", "paid"):
        assert any(word in m for m in messages), word


def test_ambiguous_date_is_5_november():
    row = next(r for r in ROWS if r["id"] == "s-hdfc-03")
    assert "05-11-26" in row["message"]
    assert row["date"] == "2026-11-05"
