import datetime as dt
from decimal import Decimal
from pathlib import Path

import pytest

from tracker.masking import PERSON_TOKEN
from tracker.parsers import PARSERS, axis, generic_upi, hdfc, icici, parse_message, sbi
from tracker.schema import read_labeled

SAMPLES = read_labeled(Path(__file__).resolve().parent.parent / "data" / "samples" / "samples.csv")
BY_ID = {r["id"]: r for r in SAMPLES}
PARSER_FOR = {
    "hdfc": "hdfc", "sbi": "sbi", "icici": "icici", "axis": "axis",
    "paytm": "generic_upi", "phonepe": "generic_upi", "gpay": "generic_upi",
}
MODULE_FOR = {"hdfc": hdfc, "sbi": sbi, "icici": icici, "axis": axis,
              "paytm": generic_upi, "phonepe": generic_upi, "gpay": generic_upi}


def rows(*banks):
    return [r for r in SAMPLES if r["bank"] in banks]


def ids(rs):
    return [r["id"] for r in rs]


def check(row, txn):
    assert txn is not None, row["message"]
    assert txn.amount == Decimal(row["amount"])
    assert txn.txn_type == row["txn_type"]
    assert txn.date.isoformat() == row["date"]
    assert txn.upi_ref == (row["upi_ref"] or None)
    assert txn.source_bank == row["bank"]
    if row["merchant"] == PERSON_TOKEN:
        assert txn.merchant == PERSON_TOKEN
    else:
        assert (txn.merchant or "").lower() == row["merchant"].lower()  # canonical name, not the raw text


# Each parser: every sample of its own bank is read correctly, and it rejects the other banks' samples.

@pytest.mark.parametrize("row", rows("hdfc"), ids=ids(rows("hdfc")))
def test_hdfc_samples(row):
    check(row, hdfc.parse(row["message"]))


@pytest.mark.parametrize("row", rows("sbi"), ids=ids(rows("sbi")))
def test_sbi_samples(row):
    check(row, sbi.parse(row["message"]))


@pytest.mark.parametrize("row", rows("icici"), ids=ids(rows("icici")))
def test_icici_samples(row):
    check(row, icici.parse(row["message"]))


@pytest.mark.parametrize("row", rows("axis"), ids=ids(rows("axis")))
def test_axis_samples(row):
    check(row, axis.parse(row["message"]))


@pytest.mark.parametrize("row", rows("paytm", "phonepe", "gpay"), ids=ids(rows("paytm", "phonepe", "gpay")))
def test_generic_upi_samples(row):
    check(row, generic_upi.parse(row["message"]))


@pytest.mark.parametrize("bank", ["hdfc", "sbi", "icici", "axis", "paytm"])
def test_each_parser_rejects_other_banks_samples(bank):
    parse = MODULE_FOR[bank].parse
    for row in SAMPLES:
        if MODULE_FOR[row["bank"]] is not MODULE_FOR[bank]:
            assert parse(row["message"]) is None, (bank, row["id"])


@pytest.mark.parametrize("row", SAMPLES, ids=ids(SAMPLES))
def test_dispatcher_records_the_one_parser_that_matched(row):
    matching = [name for name, parse in PARSERS if parse(row["message"])]
    assert matching == [PARSER_FOR[row["bank"]]]
    assert parse_message(row["message"]).parser == PARSER_FOR[row["bank"]]


# Edge cases, one test each.

def test_message_from_the_brief():
    msg = "Rs.450.00 debited from A/c XX1234 on 11-11-26 to VPA swiggy@icici (UPI Ref 631234567890). -HDFC Bank"
    txn, parser = parse_message(msg)
    assert parser == "hdfc"
    assert (txn.amount, txn.txn_type, txn.date, txn.upi_ref) == (Decimal("450.00"), "debit", dt.date(2026, 11, 11), "631234567890")
    assert txn.merchant == "Swiggy"
    assert txn.account_last4 == "1234"


def test_ambiguous_date_05_11_26_is_5_november():
    txn = parse_message(BY_ID["s-hdfc-03"]["message"]).txn
    assert "05-11-26" in BY_ID["s-hdfc-03"]["message"]
    assert txn.date == dt.date(2026, 11, 5)


def test_lakh_grouping():
    assert parse_message(BY_ID["s-hdfc-02"]["message"]).txn.amount == Decimal("125000.50")
    assert parse_message(BY_ID["s-axis-06"]["message"]).txn.amount == Decimal("1250000.00")


@pytest.mark.parametrize("cur", ["Rs.", "Rs ", "Rs", "INR ", "INR", "₹", "₹ "])
def test_currency_prefix_variants(cur):
    msg = f"{cur}450.00 debited from A/c XX1234 on 11-11-26 to VPA swiggy@icici (UPI Ref 631234567890). -HDFC Bank"
    assert parse_message(msg).txn.amount == Decimal("450.00")


def test_rs_without_a_dot_and_without_decimals():
    txn = parse_message(BY_ID["s-sbi-04"]["message"]).txn
    assert txn.amount == Decimal("75.00")


def test_missing_reference_number():
    for sid in ("s-hdfc-04", "s-icici-02", "s-sbi-05", "s-gpay-03"):
        assert parse_message(BY_ID[sid]["message"]).txn.upi_ref is None, sid


def test_credited_wording():
    assert parse_message(BY_ID["s-sbi-03"]["message"]).txn.txn_type == "credit"


def test_received_wording():
    assert parse_message(BY_ID["s-hdfc-06"]["message"]).txn.txn_type == "credit"
    assert parse_message(BY_ID["s-gpay-02"]["message"]).txn.txn_type == "credit"


def test_sent_wording_is_a_debit():
    assert parse_message(BY_ID["s-hdfc-05"]["message"]).txn.txn_type == "debit"
    assert parse_message(BY_ID["s-paytm-02"]["message"]).txn.txn_type == "debit"


def test_paid_wording_is_a_debit():
    assert parse_message(BY_ID["s-paytm-01"]["message"]).txn.txn_type == "debit"
    assert parse_message(BY_ID["s-gpay-01"]["message"]).txn.txn_type == "debit"


def test_balance_figure_is_not_the_amount():
    assert parse_message(BY_ID["s-hdfc-07"]["message"]).txn.amount == Decimal("3499.00")
    assert parse_message(BY_ID["s-icici-02"]["message"]).txn.amount == Decimal("120000.00")
    assert parse_message(BY_ID["s-axis-04"]["message"]).txn.amount == Decimal("230.00")


def test_icici_three_digit_account_is_none_and_hdfc_four_digit_is_kept():
    assert parse_message(BY_ID["s-icici-01"]["message"]).txn.account_last4 is None
    assert parse_message(BY_ID["s-hdfc-01"]["message"]).txn.account_last4 == "1234"


def test_phonepe_txn_id_is_not_taken_as_the_upi_ref():
    assert parse_message(BY_ID["s-phonepe-01"]["message"]).txn.upi_ref == "631234567401"


def test_masked_person_is_an_unknown_merchant_not_an_error():
    txn = parse_message(BY_ID["s-hdfc-03"]["message"]).txn
    assert txn.merchant == PERSON_TOKEN
    assert txn.category is None


def test_dispatcher_masks_before_parsing():
    raw = "Rs.500.00 credited to A/c XX1234 on 05-11-26 by VPA rahul.sharma@oksbi (UPI Ref 631234567890). -HDFC Bank"
    txn = parse_message(raw).txn
    assert txn.merchant == PERSON_TOKEN
    assert "rahul" not in (txn.merchant_raw or "").lower()


def test_invalid_calendar_date_is_not_parsed():
    msg = "Rs.450.00 debited from A/c XX1234 on 31-02-26 to VPA swiggy@icici (UPI Ref 631234567890). -HDFC Bank"
    assert parse_message(msg) == (None, None)


def test_mm_dd_date_is_not_guessed():
    msg = "Rs.450.00 debited from A/c XX1234 on 11-13-26 to VPA swiggy@icici (UPI Ref 631234567890). -HDFC Bank"
    assert parse_message(msg) == (None, None)


@pytest.mark.parametrize(
    "msg",
    [
        "",
        "Your OTP is 482913. Do not share it with anyone. -HDFC Bank",
        "Get Rs.500 cashback on your next order. Offer ends 30-11-26.",
        "Aapke A/c XX1234 se Rs.450.00 kate gaye on 11-11-26 Swiggy ko. Ref 631234567890 -HDFC Bank",
        "Sent Rs.450.00 from Kotak Bank AC X1234 to swiggy@icici on 11-11-26.UPI Ref 631234567890.",
    ],
)
def test_messages_no_parser_covers_return_none(msg):
    assert parse_message(msg) == (None, None)
