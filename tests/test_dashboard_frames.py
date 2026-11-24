import datetime as dt
from decimal import Decimal

import pandas as pd
import pytest

import frames
from tracker.anomaly import WeekFlag
from tracker.pipeline import Alert, IngestReport, MessageResult, MonthSummary
from tracker.schema import Transaction


def T(amount="450.00", merchant="Swiggy", category="Food", tier=1, day=11, kind="debit"):
    return Transaction(
        amount=Decimal(amount), txn_type=kind, date=dt.date(2026, 11, day), source_bank="hdfc", merchant=merchant,
        category=category, category_tier=tier, confidence=1.0,
    )


# splitting pasted text

def test_each_line_is_a_message_when_there_are_no_blank_lines():
    assert frames.split_messages("one\ntwo\n three ") == (["one", "two", "three"], 0)


def test_blank_lines_separate_messages_that_span_lines():
    text = "Rs.450 debited\nfrom A/c XX1234\n\nPaid 299 to Netflix\n\n\n\nthird"
    assert frames.split_messages(text) == (["Rs.450 debited from A/c XX1234", "Paid 299 to Netflix", "third"], 0)


def test_windows_and_old_mac_line_endings():
    assert frames.split_messages("a\r\nb\rc")[0] == ["a", "b", "c"]
    assert frames.split_messages("a\r\n\r\nb")[0] == ["a", "b"]


def test_whitespace_inside_a_message_is_collapsed():
    assert frames.split_messages("Rs.450   debited\t\tfrom   A/c")[0] == ["Rs.450 debited from A/c"]


@pytest.mark.parametrize("text", ["", "   ", "\n\n\n", "\r\n"])
def test_nothing_in_nothing_out(text):
    assert frames.split_messages(text) == ([], 0)


def test_too_long_messages_are_skipped_and_counted():
    ok, long = "a" * frames.MAX_BODY, "b" * (frames.MAX_BODY + 1)
    assert frames.split_messages(f"{ok}\n{long}\nshort") == ([ok, "short"], 1)


# frames

def test_txn_frame_is_indexed_by_id_with_display_columns():
    df = frames.txn_frame([("t1", T()), ("t2", T("10.50", None, None, None))])
    assert df.index.name == "id" and list(df.index) == ["t1", "t2"]
    assert list(df.columns) == ["date", "amount", "type", "merchant", "category", "tier", "confidence", "source"]
    assert df.at["t1", "amount"] == 450.0 and df.at["t1", "tier"] == "1"
    assert (df.at["t2", "merchant"], df.at["t2", "category"], df.at["t2", "tier"]) == ("", "Uncategorized", "-")


def test_an_empty_txn_frame_still_has_its_columns():
    df = frames.txn_frame([])
    assert df.empty and "category" in df.columns


def summary(month, by, debit=None, credit="0.00", count=1):
    by = {k: Decimal(v) for k, v in by.items()}
    return MonthSummary(month, count, Decimal(debit) if debit else sum(by.values(), Decimal("0.00")), Decimal(credit), by)


def test_spend_frame_has_a_row_per_month_a_column_per_category_and_zeros_for_gaps():
    df = frames.spend_frame([summary("2026-10", {"Food": "100.00"}), summary("2026-11", {"Food": "50.50", "Bills": "900.00"})])
    assert list(df.index) == ["2026-10", "2026-11"] and list(df.columns) == ["Bills", "Food"]
    assert df.loc["2026-10"].tolist() == [0.0, 100.0] and df.loc["2026-11"].tolist() == [900.0, 50.5]


def test_spend_frame_of_nothing_is_empty():
    assert frames.spend_frame([]).empty


def test_totals_frame():
    df = frames.totals_frame([summary("2026-11", {"Food": "50.00"}, credit="1000.00", count=3)])
    assert df.loc["2026-11"].to_dict() == {"transactions": 3, "spent": 50.0, "received": 1000.0}


# corrections from the editable table

def table(*cats):
    return pd.DataFrame({"category": list(cats), "amount": [1.0] * len(cats)}, index=[f"t{i}" for i in range(len(cats))])


def test_only_changed_categories_are_returned():
    assert frames.changed_categories(table("Food", "Bills", "Other"), table("Food", "Health", "Shopping")) == {"t1": "Health", "t2": "Shopping"}


def test_no_change_means_no_corrections():
    assert frames.changed_categories(table("Food"), table("Food")) == {}


def test_other_columns_are_ignored():
    edited = table("Food")
    edited["amount"] = 999.0
    assert frames.changed_categories(table("Food"), edited) == {}


def test_rows_missing_from_either_side_and_non_text_values_are_ignored():
    orig = table("Food", "Bills")
    assert frames.changed_categories(orig, table("Health")) == {"t0": "Health"}
    odd = table("Food")
    odd["category"] = [None]
    assert frames.changed_categories(table("Food"), odd) == {}


# alerts

def test_alert_frame_joins_the_transaction_and_survives_a_missing_one():
    df = frames.alert_frame([Alert("t1", "category_outlier", "why"), Alert("gone", "new_merchant_high", "x")], {"t1": T("1500.00")})
    assert df.loc[0, ["amount", "merchant", "category", "rule", "why"]].tolist() == [1500.0, "Swiggy", "Food", "category_outlier", "why"]
    assert df.loc[1, "merchant"] == "" and pd.isna(df.loc[1, "amount"])
    assert frames.alert_frame([], {}).empty


def test_weekly_frame():
    df = frames.weekly_frame([WeekFlag("Food", dt.date(2026, 11, 9), 5000.123, 502.5)])
    assert df.iloc[0].tolist() == [dt.date(2026, 11, 9), "Food", 5000.12, 502.5]


# import summary

def result(status, reason="ok"):
    return MessageResult("id", status, reason, None)


def test_import_summary_counts_and_groups_reasons():
    rep = IngestReport(
        [result("created"), result("created"), result("merged"), result("already_imported"),
         result("unparsed", "disabled: LLM_BASE_URL not set"), result("unparsed", "disabled: LLM_BASE_URL not set"),
         result("unparsed", "rejected: amount not found in message")],
        [Alert("t", "category_outlier", "d")],
    )
    lines = frames.import_summary(rep)
    assert lines[0] == "7 messages: 2 new transactions, 1 merged into an existing one, 1 already imported, 3 not understood."
    assert "not understood (2): disabled: LLM_BASE_URL not set" in lines
    assert "not understood (1): rejected: amount not found in message" in lines
    assert lines[-1] == "1 new alert(s), see Alerts below."


def test_import_summary_with_nothing_unusual_is_one_line():
    assert len(frames.import_summary(IngestReport([result("created")], []))) == 1
