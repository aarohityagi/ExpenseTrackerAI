import datetime as dt
import random
from decimal import Decimal

import pytest

from tracker.anomaly import RULE_NEW_MERCHANT, RULE_OUTLIER, Config, detect, week_start, weekly_flags
from tracker.masking import PERSON_TOKEN
from tracker.schema import Transaction

DAY0 = dt.date(2026, 1, 1)
# 12 ordinary Food amounts: mean 100, std 23.5, so z = 3 starts at 170.4, the IQR fence at 150, P95 at 134.5
NORMAL = [60, 70, 80, 90, 100, 110, 120, 130, 140, 100, 95, 105]


def T(day, amount, category="Food", merchant="Swiggy", txn_type="debit"):
    return Transaction(
        amount=Decimal(str(amount)), txn_type=txn_type, date=DAY0 + dt.timedelta(days=day),
        source_bank="hdfc", merchant=merchant, category=category,
    )


def history(amounts=NORMAL, **kw):
    return [T(i, a, **kw) for i, a in enumerate(amounts)]


def rules(txns, cfg=Config()):
    return [(f.index, f.rule) for f in detect(txns, cfg)]


# category outlier

def test_a_large_amount_after_enough_history_is_flagged():
    txns = history() + [T(20, 1500)]
    assert rules(txns) == [(12, RULE_OUTLIER)]


def test_an_ordinary_amount_is_not_flagged():
    assert rules(history() + [T(20, 108)]) == []
    assert rules(history() + [T(20, 165)]) == []  # above the fence, below z = 3


def test_nothing_is_flagged_before_the_minimum_history():
    for n in range(0, 10):
        txns = history(NORMAL[:n]) + [T(30, 99999)]
        assert rules(txns) == [], n
    assert rules(history(NORMAL[:10]) + [T(30, 99999)], Config(min_history=10)) == [(10, RULE_OUTLIER)]


def test_the_minimum_history_is_per_category():
    txns = history() + [T(20, 99999, category="Travel")]
    assert rules(txns) == []


def test_the_zscore_alone_is_not_enough():
    # half 100, half 1000: mean 550, std about 477, so z = 3 starts near 1980; the IQR fence is 2350
    txns = history([100, 1000] * 10) + [T(30, 2200)]
    assert rules(txns) == []
    assert rules(history([100, 1000] * 10) + [T(30, 2400)]) == [(20, RULE_OUTLIER)]


def test_the_iqr_fence_alone_is_not_enough():
    # one huge past amount inflates the std, so 5000 clears the IQR fence (100) but not mean + 3 std
    txns = history([100] * 19 + [100000]) + [T(30, 5000)]
    assert rules(txns) == []


def test_a_history_with_no_spread_flags_nothing():
    assert rules(history([649] * 12) + [T(20, 5000)]) == []


def test_only_the_past_counts():
    assert detect([T(0, 1500)]) == []  # nothing before it
    txns = history() + [T(20, 1500)]
    assert [f.index for f in detect(txns)] == [12]


def test_input_order_does_not_matter_dates_do():
    txns = history() + [T(20, 1500)]
    shuffled = txns[:]
    random.Random(1).shuffle(shuffled)
    flagged = {(shuffled[f.index].date, shuffled[f.index].amount) for f in detect(shuffled)}
    assert flagged == {(DAY0 + dt.timedelta(days=20), Decimal("1500"))}


def test_a_later_spike_does_not_change_an_earlier_decision():
    base = history() + [T(20, 108)]
    assert [i for i, _ in rules(base + [T(40, 50000)]) if i < 13] == rules(base) == []


@pytest.mark.parametrize(
    "kw",
    [dict(category="Income"), dict(category="Transfers"), dict(category="Uncategorized"), dict(category=None),
     dict(txn_type="credit")],
)
def test_out_of_scope_rows_are_never_flagged(kw):
    txns = history(**kw) + [T(20, 99999, **kw)]
    assert rules(txns) == []


def test_credits_do_not_enter_the_baseline():
    txns = history() + [T(15, 5000, txn_type="credit"), T(20, 1500)]
    assert rules(txns) == [(13, RULE_OUTLIER)]  # the 5000 credit is not flagged and does not widen the baseline


def test_thresholds_are_configurable():
    txns = history() + [T(20, 160)]
    assert rules(txns) == []
    assert rules(txns, Config(z=2.0, iqr_k=1.0)) == [(12, RULE_OUTLIER)]


# first-time merchant

def test_a_new_merchant_above_the_percentile_is_flagged():
    txns = history() + [T(20, 150, merchant="Brand New Cafe")]  # above P95, below the outlier line
    assert rules(txns) == [(12, RULE_NEW_MERCHANT)]


def test_a_new_merchant_with_an_ordinary_amount_is_not():
    assert rules(history() + [T(20, 99, merchant="Brand New Cafe")]) == []


def test_a_known_merchant_is_not_a_first_time_merchant():
    assert rules(history() + [T(20, 150, merchant="Swiggy")]) == []


def test_the_second_visit_to_a_new_merchant_is_not_flagged_again():
    txns = history() + [T(20, 150, merchant="Brand New Cafe"), T(21, 150, merchant="Brand New Cafe")]
    assert rules(txns) == [(12, RULE_NEW_MERCHANT)]


def test_first_time_matching_ignores_case_and_punctuation():
    txns = history(merchant="Blue Tokai") + [T(20, 150, merchant="BLUE-TOKAI")]
    assert rules(txns) == []


@pytest.mark.parametrize("merchant", [None, "", PERSON_TOKEN])
def test_unknown_or_masked_merchants_are_never_first_time(merchant):
    assert rules(history() + [T(20, 150, merchant=merchant)]) == []


def test_a_new_merchant_needs_the_minimum_history_too():
    assert rules(history(NORMAL[:5]) + [T(20, 500, merchant="Brand New Cafe")]) == []


def test_one_transaction_can_trip_both_rules():
    assert rules(history() + [T(20, 1500, merchant="Brand New Cafe")]) == [(12, RULE_OUTLIER), (12, RULE_NEW_MERCHANT)]


# weekly totals

MONDAY = dt.date(2026, 1, 5)


def weekly(totals, category="Food"):
    """One transaction per week (Monday) with that total; None skips the week."""
    return [
        Transaction(
            amount=Decimal(str(a)), txn_type="debit", date=MONDAY + dt.timedelta(weeks=k),
            source_bank="hdfc", merchant="Swiggy", category=category,
        )
        for k, a in enumerate(totals) if a
    ]


def test_a_week_far_above_the_trailing_average_is_flagged():
    out = weekly_flags(weekly([500, 520, 480, 510, 5000]))
    assert [(w.category, w.week_start) for w in out] == [("Food", MONDAY + dt.timedelta(weeks=4))]
    assert out[0].total == 5000 and out[0].trailing_mean == pytest.approx(502.5)


def test_a_modest_week_is_not():
    assert weekly_flags(weekly([500, 520, 480, 510, 1400])) == []


def test_the_threshold_is_strict():
    assert weekly_flags(weekly([500, 500, 500, 500, 1500])) == []
    assert weekly_flags(weekly([500, 500, 500, 500, 1501]))


def test_not_enough_weeks_of_history_flags_nothing():
    assert weekly_flags(weekly([500, 520, 480, 5000])) == []


def test_empty_weeks_count_as_zero():
    # trailing weeks 800, 0, 0, 0 average 200 (without the zeros it would be 800)
    out = weekly_flags(weekly([800, 0, 0, 0, 700]))
    assert [w.trailing_mean for w in out] == [200.0]
    assert weekly_flags(weekly([800, 0, 0, 0, 500])) == []


def test_weeks_run_monday_to_sunday():
    assert week_start(dt.date(2026, 11, 8)) == dt.date(2026, 11, 2)  # a Sunday
    assert week_start(dt.date(2026, 11, 9)) == dt.date(2026, 11, 9)  # a Monday


def test_several_transactions_in_a_week_are_summed():
    base = weekly([500, 500, 500, 500])
    split = [
        Transaction(amount=Decimal("1000"), txn_type="debit", date=MONDAY + dt.timedelta(weeks=4, days=d),
                    source_bank="hdfc", merchant="Swiggy", category="Food")
        for d in (1, 3)
    ]
    assert len(weekly_flags(base + split)) == 1


def test_weekly_totals_are_per_category_and_ignore_out_of_scope_rows():
    txns = weekly([500, 500, 500, 500]) + weekly([0, 0, 0, 0, 9000], category="Travel")
    assert weekly_flags(txns) == []  # Travel has one week only
    assert weekly_flags(weekly([500, 500, 500, 500, 9000], category="Transfers")) == []
    assert weekly_flags(weekly([500, 500, 500, 500, 9000], category="Income")) == []


def test_no_transactions():
    assert detect([]) == [] and weekly_flags([]) == []
