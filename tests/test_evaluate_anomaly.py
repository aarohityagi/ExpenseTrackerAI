import sys
from decimal import Decimal

import evaluate_anomaly as ea
import pytest

from tracker.anomaly import Config, eligible


def test_clean_history_is_repeatable_and_seed_dependent():
    a, b, c = ea.clean_history(42), ea.clean_history(42), ea.clean_history(43)
    assert a == b and a != c


def test_clean_history_is_sorted_debits_in_scope():
    h = ea.clean_history(1)
    assert len(h) == ea.N_TXNS
    assert [t.date for t in h] == sorted(t.date for t in h)
    assert all(eligible(t) and t.amount > 0 for t in h)


def test_clean_history_has_first_time_merchants_that_are_not_all_at_the_start():
    h, seen, late = ea.clean_history(1), set(), 0
    for i, t in enumerate(h):
        if t.merchant not in seen and i > 300:
            late += 1
        seen.add(t.merchant)
    assert late >= 1


def test_injection_is_repeatable_and_does_not_touch_the_input():
    clean = ea.clean_history(5)
    before = list(clean)
    a, ia = ea.inject(clean, 5, 20, 10)
    b, ib = ea.inject(clean, 5, 20, 10)
    assert clean == before and a == b and ia == ib
    assert ea.inject(clean, 6, 20, 10)[1] != ia


def test_injection_count_factors_and_changes():
    clean = ea.clean_history(5)
    data, info = ea.inject(clean, 5, 20, 10)
    assert len(info) == len({x.index for x in info}) == 20
    assert sum(x.kind == "new_merchant" for x in info) == 5
    changed = {i for i, (a, b) in enumerate(zip(clean, data)) if a != b}
    assert changed == {x.index for x in info}
    for x in info:
        assert ea.MULT_LOW <= x.factor <= ea.MULT_HIGH
        assert data[x.index].amount == (clean[x.index].amount * Decimal(str(x.factor))).quantize(Decimal("0.01"))
        assert data[x.index].merchant.startswith("Injected Vendor") == (x.kind == "new_merchant")


def test_only_transactions_with_enough_history_are_injected():
    clean = ea.clean_history(5)
    _, info = ea.inject(clean, 5, 40, 10)
    for x in info:
        before = sum(1 for t in clean[: x.index] if t.category == clean[x.index].category)
        assert before >= 10


def test_asking_for_more_anomalies_than_candidates_fails_loudly():
    with pytest.raises(ValueError):
        ea.inject(ea.clean_history(5, 30), 5, 500, 10)


def test_score_arithmetic():
    s = ea.score({1, 2, 3, 4}, {3, 4, 5})
    assert (s.tp, s.fp, s.fn) == (2, 2, 1)
    assert s.precision == 0.5 and s.recall == pytest.approx(2 / 3)


def test_score_with_nothing_flagged_or_nothing_to_find_is_not_a_number():
    assert ea.score(set(), {1}).precision is None and ea.score(set(), {1}).recall == 0.0
    assert ea.score({1}, set()).recall is None


def test_run_counts_add_up():
    r = ea.run(42, 40, Config())
    s = ea.score(r["both"], r["truth"])
    assert s.tp + s.fn == 40 == len(r["info"])
    assert s.tp + s.fp == len(r["both"])
    assert {k: v.tp + v.fn for k, v in r["by_kind"].items()} == {"amount": 30, "new_merchant": 10}


def test_the_evaluation_can_fail_the_detector_finds_some_but_not_all():
    r = ea.run(42, 40, Config())
    found = r["by_kind"]["new_merchant"]
    assert found.tp >= 1
    assert ea.score(r["both"], r["truth"]).recall < 1.0  # the evaluation can fail; that is the point


def test_script_output_has_the_counts_and_the_synthetic_warning(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["evaluate_anomaly.py", "--spread-seeds", "0", "--week-factors"])
    ea.main()
    out = capsys.readouterr().out
    assert "SYNTHETIC" in out and "no real ground truth" in out
    assert "injected 40 anomalies" in out
    assert "TP=" in out and "FP=" in out and "FN=" in out and "precision=" in out and "recall=" in out
    assert "clean history, nothing injected" in out


def test_isolation_forest_is_repeatable_and_in_scope():
    pytest.importorskip("sklearn")
    r = ea.run(42, 40, Config())
    a = ea.iforest(r["data"], 40 / 700, 42, 10)
    assert a == ea.iforest(r["data"], 40 / 700, 42, 10)
    assert all(eligible(r["data"][i]) for i in a)
