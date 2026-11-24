import datetime as dt
from decimal import Decimal

import pytest
from pydantic import ValidationError

from tracker.schema import LABELED_COLUMNS, Transaction, read_labeled, write_labeled


def txn(**over):
    base = dict(amount=Decimal("450"), txn_type="debit", date=dt.date(2026, 11, 11), source_bank="hdfc")
    return Transaction(**(base | over))


def test_amount_is_quantized_to_paise():
    assert txn().amount == Decimal("450.00")


def test_defaults():
    t = txn()
    assert (t.currency, t.category, t.category_tier, t.confidence) == ("INR", None, None, 0.0)


def test_rejects_zero_amount():
    with pytest.raises(ValidationError):
        txn(amount=Decimal("0"))


def test_rejects_sub_paise_amount():
    with pytest.raises(ValidationError):
        txn(amount=Decimal("450.005"))


def test_rejects_unknown_txn_type():
    with pytest.raises(ValidationError):
        txn(txn_type="refund")


def test_upi_ref_must_be_digits():
    assert txn(upi_ref="631234567890").upi_ref == "631234567890"
    with pytest.raises(ValidationError):
        txn(upi_ref="T26111119")


def test_three_digit_account_is_rejected():
    # ICICI shows XX123, so parsers must leave account_last4 as None there
    with pytest.raises(ValidationError):
        txn(account_last4="123")


def test_tier_must_be_1_2_or_3():
    with pytest.raises(ValidationError):
        txn(category_tier=4)


def test_labeled_roundtrip(tmp_path):
    row = dict.fromkeys(LABELED_COLUMNS, "")
    row.update(id="x1", message="Rs 1,25,000.50 debited, ₹ sign", source="synthetic", split="train")
    path = tmp_path / "out.csv"
    write_labeled(path, [row])
    assert read_labeled(path) == [row]


def test_append_writes_header_once(tmp_path):
    row = dict.fromkeys(LABELED_COLUMNS, "")
    path = tmp_path / "out.csv"
    write_labeled(path, [row], append=True)
    write_labeled(path, [row], append=True)
    assert path.read_text().count("id,message") == 1
    assert len(read_labeled(path)) == 2


def test_read_labeled_rejects_wrong_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("id,message\n1,hello\n")
    with pytest.raises(ValueError):
        read_labeled(path)
