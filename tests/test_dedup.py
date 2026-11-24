import datetime as dt
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from tracker.dedup import RULE_FALLBACK, RULE_REF, dedupe, same_payment
from tracker.masking import PERSON_TOKEN
from tracker.parsers import parse_message
from tracker.schema import Transaction, read_labeled

REF = "631234567890"
SAMPLES = {r["id"]: r for r in read_labeled(Path(__file__).resolve().parent.parent / "data" / "samples" / "samples.csv")}


def t(**over):
    base = dict(
        amount=Decimal("450.00"), txn_type="debit", date=dt.date(2026, 11, 11),
        source_bank="hdfc", merchant="Swiggy", merchant_raw="swiggy@icici",
    )
    return Transaction(**(base | over))


def at(hour, minute, day=11):
    return dt.datetime(2026, 11, day, hour, minute)


def bank(**over):
    return t(source_bank="hdfc", account_last4="1234", **over)


def app(**over):
    return t(source_bank="phonepe", **over)


# rule 1: same UPI reference

def test_same_reference_is_one_payment():
    res = dedupe([bank(upi_ref=REF), app(upi_ref=REF)])
    assert len(res.kept) == 1
    assert [m.rule for m in res.merged] == [RULE_REF]


def test_same_reference_merges_even_when_the_dates_in_the_messages_differ():
    res = dedupe([bank(upi_ref=REF), app(upi_ref=REF, date=dt.date(2026, 11, 12))])
    assert len(res.kept) == 1


def test_same_reference_but_different_amount_is_not_a_duplicate():
    res = dedupe([bank(upi_ref=REF), app(upi_ref=REF, amount=Decimal("451.00"))])
    assert len(res.kept) == 2 and res.merged == []


def test_a_debit_and_a_credit_with_one_reference_are_both_kept():
    # a transfer between your own accounts: one reference, two real transactions
    res = dedupe([bank(upi_ref=REF), t(source_bank="sbi", upi_ref=REF, txn_type="credit", account_last4="9999")])
    assert len(res.kept) == 2


def test_same_reference_from_the_same_source_is_still_a_duplicate():
    res = dedupe([bank(upi_ref=REF), bank(upi_ref=REF)])  # the same SMS imported twice
    assert len(res.kept) == 1


def test_the_kept_record_is_the_more_complete_one_and_gains_the_missing_fields():
    res = dedupe([app(upi_ref=REF), bank(upi_ref=REF)])
    (kept,) = res.kept
    assert (kept.source_bank, kept.account_last4, kept.upi_ref) == ("hdfc", "1234", REF)


def test_gaps_are_filled_from_the_dropped_record():
    res = dedupe([bank(), app(upi_ref=REF)])
    (kept,) = res.kept
    assert (kept.upi_ref, kept.account_last4) == (REF, "1234")


def test_inputs_are_not_modified():
    a, b = bank(), app(upi_ref=REF)
    dedupe([a, b])
    assert a.upi_ref is None and b.account_last4 is None


# rule 2: no shared reference

def test_bank_sms_and_app_notification_without_a_shared_reference_merge():
    res = dedupe([bank(), app()])  # same amount, date, merchant; account None is a wildcard
    assert len(res.kept) == 1
    assert [m.rule for m in res.merged] == [RULE_FALLBACK]
    assert res.kept[0].account_last4 == "1234"


def test_merchant_match_ignores_case():
    assert len(dedupe([bank(merchant="Swiggy"), app(merchant="SWIGGY")]).kept) == 1


def test_two_identical_payments_from_the_same_source_are_both_kept():
    # two 20 rupee teas on one day
    res = dedupe([bank(amount=Decimal("20.00"), merchant="Chai"), bank(amount=Decimal("20.00"), merchant="Chai")])
    assert len(res.kept) == 2


def test_different_references_mean_different_payments():
    res = dedupe([bank(upi_ref=REF), app(upi_ref="631234567999")])
    assert len(res.kept) == 2


def test_different_amount_date_merchant_or_direction_do_not_merge():
    base = bank()
    for other in (
        app(amount=Decimal("451.00")),
        app(date=dt.date(2026, 11, 12)),
        app(merchant="Zomato"),
        app(txn_type="credit"),
    ):
        assert not same_payment(base, other), other


def test_conflicting_account_digits_do_not_merge_but_a_missing_one_does():
    assert not same_payment(bank(), t(source_bank="phonepe", account_last4="9999"))
    assert same_payment(bank(), app())


def test_a_known_and_an_unknown_merchant_do_not_merge():
    assert not same_payment(bank(), app(merchant=None))
    assert not same_payment(bank(), app(merchant=PERSON_TOKEN))


def test_unknown_merchants_need_a_known_arrival_time_to_merge():
    a, b = bank(merchant=PERSON_TOKEN), app(merchant=PERSON_TOKEN)
    assert not same_payment(a, b)  # same day and amount alone is weak evidence
    a, b = bank(merchant=PERSON_TOKEN, received_at=at(10, 0)), app(merchant=PERSON_TOKEN, received_at=at(10, 3))
    assert same_payment(a, b)


# the time window

def test_arrival_times_inside_the_window_merge():
    assert same_payment(bank(received_at=at(10, 0)), app(received_at=at(10, 14)))


def test_arrival_times_outside_the_window_do_not_merge():
    assert not same_payment(bank(received_at=at(10, 0)), app(received_at=at(10, 20)))


def test_the_window_is_configurable():
    a, b = bank(received_at=at(10, 0)), app(received_at=at(10, 20))
    assert same_payment(a, b, window=timedelta(minutes=30))
    assert len(dedupe([a, b], window=timedelta(minutes=30)).kept) == 1
    assert len(dedupe([a, b]).kept) == 2


def test_a_payment_near_midnight_merges_across_the_date_change():
    a = bank(received_at=at(23, 58), date=dt.date(2026, 11, 11))
    b = app(received_at=at(0, 3, day=12), date=dt.date(2026, 11, 12))
    assert same_payment(a, b)


def test_close_arrival_times_cannot_hide_dates_days_apart():
    a, b = bank(received_at=at(10, 0)), app(received_at=at(10, 1), date=dt.date(2026, 11, 14))
    assert not same_payment(a, b)


# order and bookkeeping

def test_order_is_first_seen_and_everything_else_is_kept():
    other = bank(amount=Decimal("99.00"), merchant="Uber")
    res = dedupe([bank(), other, app()])
    assert [k.merchant for k in res.kept] == ["Swiggy", "Uber"]
    assert len(res.merged) == 1


def test_three_copies_of_one_payment_collapse_to_one():
    res = dedupe([bank(), app(), t(source_bank="gpay")])
    assert len(res.kept) == 1 and len(res.merged) == 2


def test_a_reference_gained_in_a_merge_catches_later_copies():
    res = dedupe([bank(), app(upi_ref=REF), t(source_bank="gpay", upi_ref=REF)])
    assert len(res.kept) == 1
    assert [m.rule for m in res.merged] == [RULE_FALLBACK, RULE_REF]


def test_empty_input():
    res = dedupe([])
    assert res.kept == [] and res.merged == []


# parsed messages end to end

def test_bank_sms_and_phonepe_notification_with_the_same_reference():
    sms = parse_message(SAMPLES["s-hdfc-01"]["message"]).txn
    note = parse_message(
        "Paid ₹450.00 to SWIGGY on 11-11-2026. Txn ID T2611111945123456789012. UPI Ref 631234567890. -PhonePe"
    ).txn
    res = dedupe([sms, note])
    assert len(res.kept) == 1 and res.merged[0].rule == RULE_REF
    assert res.kept[0].merchant == "Swiggy" and res.kept[0].account_last4 == "1234"


def test_bank_sms_and_gpay_notification_with_no_reference_at_all():
    sms = parse_message(SAMPLES["s-hdfc-04"]["message"]).txn  # Netflix 299.00, no reference
    note = parse_message("You paid ₹299.00 to Netflix on 09 Nov 2026.").txn
    assert sms.upi_ref is None and note.upi_ref is None
    res = dedupe([sms, note])
    assert len(res.kept) == 1 and res.merged[0].rule == RULE_FALLBACK


def test_every_sample_stays_distinct():
    txns = [parse_message(r["message"]).txn for r in SAMPLES.values()]
    assert len(dedupe(txns).kept) == len(SAMPLES)


# find_duplicate: one new record against records already stored

def sequential(txns):
    """dedupe() done the way the pipeline does it: store as you go, ask find_duplicate for each new one."""
    from tracker.dedup import find_duplicate, merge

    stored = []
    for x in txns:
        hit = find_duplicate(stored, x)
        if hit is None:
            stored.append(x)
        else:
            stored[hit[0]] = merge(stored[hit[0]], x)
    return stored


def test_find_duplicate_reports_the_index_and_the_rule():
    from tracker.dedup import find_duplicate

    stored = [bank(amount=Decimal("10.00")), bank(upi_ref=REF), bank(merchant="Zomato")]
    assert find_duplicate(stored, app(upi_ref=REF)) == (1, RULE_REF)
    assert find_duplicate(stored, app(merchant="Zomato")) == (2, RULE_FALLBACK)
    assert find_duplicate(stored, app(amount=Decimal("999.00"))) is None


def test_find_duplicate_does_not_fall_back_when_the_reference_is_known_with_another_amount():
    from tracker.dedup import find_duplicate

    stored = [bank(upi_ref=REF, amount=Decimal("451.00")), bank()]
    assert find_duplicate(stored, app(upi_ref=REF)) is None


def test_storing_as_you_go_matches_dedupe_on_mixed_inputs():
    rng = __import__("random").Random(3)
    makers = [bank, app, lambda **kw: t(source_bank="gpay", **kw)]
    for _ in range(300):
        txns = []
        for _ in range(rng.randrange(1, 7)):
            kw = {}
            if rng.random() < 0.5:
                kw["upi_ref"] = rng.choice([REF, "631234567999"])
            if rng.random() < 0.3:
                kw["amount"] = rng.choice([Decimal("450.00"), Decimal("451.00")])
            if rng.random() < 0.2:
                kw["merchant"] = rng.choice(["Zomato", PERSON_TOKEN, None])
            if rng.random() < 0.3:
                kw["received_at"] = at(10, rng.randrange(0, 40))
            txns.append(rng.choice(makers)(**kw))
        assert sequential(txns) == dedupe(txns).kept, txns
