import csv
import json
import sys

import evaluate as ev
import pytest

from tracker.categorize import Categorizer
from tracker.llm_fallback import ChatReply, FakeLLMClient, LLMFallback
from tracker.schema import LABELED_COLUMNS, write_labeled

SWIGGY = "Rs.450.00 debited from A/c XX1234 on 11-11-26 to VPA swiggy@icici (UPI Ref 631234567890). -HDFC Bank"
KOTAK = "Kotak Bank: Rs.350.00 debited from AC XX5678 on 12-11-26 for Zomato. Ref 631234567111"
PERSON = "Rs.500.00 debited from A/c XX1234 on 12-11-26 to VPA rahul.sharma@oksbi (UPI Ref 631234567001). -HDFC Bank"


def row(i, message, amount, date, merchant, txn_type="debit", ref="", category="", split="test", source="synthetic"):
    r = dict.fromkeys(LABELED_COLUMNS, "")
    return r | dict(id=i, message=message, bank="hdfc", amount=amount, txn_type=txn_type, date=date, merchant=merchant,
                    upi_ref=ref, category=category, source=source, split=split)


A = row("a", SWIGGY, "450.00", "2026-11-11", "Swiggy", ref="631234567890", category="Food")
B_WRONG = row("b", SWIGGY, "451.00", "2026-11-11", "Swiggy", ref="631234567890", category="Food")  # label disagrees
C_KOTAK = row("c", KOTAK, "350.00", "2026-11-12", "Zomato", ref="631234567111", category="Food")
D_PERSON = row("d", PERSON, "500.00", "2026-11-12", "<UPI_PERSON>", ref="631234567001")
KOTAK_REPLY = json.dumps({
    "amount": 350.0, "currency": "INR", "txn_type": "debit", "date": "2026-11-12", "merchant": "Zomato",
    "upi_ref": "631234567111", "account_last4": "5678", "bank": "kotak",
})
NO_PRICES = (None, None)


# field comparison

def test_a_correct_extraction_has_no_errors():
    from tracker.parsers import parse_message

    assert ev.field_errors(A, parse_message(SWIGGY).txn) == {}


def test_merchant_compares_without_case_but_everything_else_exactly():
    from tracker.parsers import parse_message

    t = parse_message(SWIGGY).txn
    assert ev.field_errors(A | {"merchant": "SWIGGY"}, t) == {}
    assert set(ev.field_errors(B_WRONG, t)) == {"amount"}
    assert set(ev.field_errors(A | {"date": "2026-05-11"}, t)) == {"date"}
    assert set(ev.field_errors(A | {"txn_type": "credit"}, t)) == {"txn_type"}
    assert set(ev.field_errors(A | {"upi_ref": ""}, t)) == {"upi_ref"}


def test_no_transaction_is_wrong_in_every_field():
    assert set(ev.field_errors(A, None)) == set(ev.FIELDS)


def test_cells_carry_the_sample_size_and_say_when_there_is_none():
    assert ev.cell(3, 4) == {"correct": 3, "n": 4, "value": 0.75, "status": "measured"}
    assert ev.cell(0, 0) == {"correct": 0, "n": 0, "value": None, "status": "n=0, not measured"}


# extraction modes

def test_regex_only_is_measured_and_the_llm_modes_say_not_run_when_the_llm_is_off():
    modes, outs = ev.extraction([A, B_WRONG, C_KOTAK, D_PERSON], LLMFallback(None), NO_PRICES)
    ro = modes["regex_only"]
    assert ro["overall"]["overall"] == ev.cell(2, 4)  # A and the person row; B has a wrong label, C is unreadable
    assert ro["overall"]["handled"] == ev.cell(3, 4)
    assert ro["overall"]["amount"] == ev.cell(2, 4)
    assert ro["by_source"]["synthetic"]["overall"] == ev.cell(2, 4)
    assert ro["latency"]["status"] == "measured" and ro["latency"]["n"] == 4
    assert modes["llm_only"]["status"] == modes["hybrid"]["status"] == "not run (LLM not configured)"
    assert list(outs) == ["regex_only"]


def test_real_rows_are_reported_as_n_equals_0_never_omitted():
    modes, _ = ev.extraction([A], LLMFallback(None), NO_PRICES)
    assert modes["regex_only"]["by_source"]["real"]["overall"] == ev.cell(0, 0)
    assert set(modes["regex_only"]["by_source"]["real"]) == {*ev.FIELDS, "overall", "handled"}


def test_real_rows_are_split_out_by_their_source():
    real = row("r", SWIGGY, "450.00", "2026-11-11", "Swiggy", ref="631234567890", source="real")
    modes, _ = ev.extraction([A, real, B_WRONG], LLMFallback(None), NO_PRICES)
    by = modes["regex_only"]["by_source"]
    assert by["synthetic"]["overall"] == ev.cell(1, 2) and by["real"]["overall"] == ev.cell(1, 1)


def fake_llm(rows_for_llm_only, rows_for_hybrid, tokens=(100, 20), cache=None):
    replies = [ChatReply(reply_for_row(r), *tokens) for r in rows_for_llm_only + rows_for_hybrid]
    return LLMFallback(FakeLLMClient(replies), "test-model", cache)


def reply_for_row(r):
    return json.dumps({
        "amount": float(r["amount"]), "currency": "INR", "txn_type": r["txn_type"], "date": r["date"],
        "merchant": r["merchant"], "upi_ref": r["upi_ref"] or None, "bank": "hdfc",
    })


def test_llm_only_sends_every_message_and_hybrid_only_the_ones_the_parsers_missed():
    rows = [A, C_KOTAK, D_PERSON]
    fb = fake_llm(rows, [C_KOTAK])
    modes, outs = ev.extraction(rows, fb, (2.0, 10.0))
    assert len(fb.client.calls) == 4  # 3 for llm_only, 1 for hybrid
    assert modes["llm_only"]["usage"]["endpoint_calls"] == 3 and modes["hybrid"]["usage"]["endpoint_calls"] == 1
    hy = modes["hybrid"]
    assert hy["by_path"]["regex"]["overall"] == ev.cell(2, 2)
    assert hy["by_path"]["llm"]["overall"] == ev.cell(1, 1)
    assert hy["by_path"]["unhandled"] == {"n": 0}
    assert hy["overall"]["overall"] == ev.cell(3, 3)
    assert modes["regex_only"]["overall"]["overall"] == ev.cell(2, 3)
    assert set(outs) == {"regex_only", "llm_only", "hybrid"}


def test_cost_is_computed_from_reported_tokens_and_the_prices_only():
    rows = [A, C_KOTAK]
    modes, _ = ev.extraction(rows, fake_llm(rows, [C_KOTAK], tokens=(1000, 200)), (2.0, 10.0))
    cost = modes["llm_only"]["usage"]["cost"]
    assert cost["status"] == "measured"
    assert cost["usd"] == pytest.approx(2 * 1000 * 2.0 / 1e6 + 2 * 200 * 10.0 / 1e6)
    assert cost["usd_per_1000_messages"] == pytest.approx(cost["usd"] / 2 * 1000)
    assert modes["hybrid"]["usage"]["cost"]["usd"] == pytest.approx(1000 * 2.0 / 1e6 + 200 * 10.0 / 1e6)


def test_without_prices_cost_is_not_measured():
    modes, _ = ev.extraction([A], fake_llm([A], []), NO_PRICES)
    assert modes["llm_only"]["usage"]["cost"]["status"].startswith("not measured (LLM_PRICE_IN_PER_M")
    assert "usd" not in modes["llm_only"]["usage"]["cost"]


def test_without_token_counts_cost_is_not_measured_even_with_prices():
    fb = LLMFallback(FakeLLMClient([reply_for_row(A)]), "m")
    modes, _ = ev.extraction([A], fb, (2.0, 10.0))
    assert modes["llm_only"]["usage"]["cost"]["status"].startswith("not measured")


def test_cached_replies_are_not_passed_off_as_latency_or_cost(tmp_path):
    rows = [A, C_KOTAK]
    ev.extraction(rows, fake_llm(rows, [C_KOTAK], cache=tmp_path), (2.0, 10.0))  # fills the caches
    again, _ = ev.extraction(rows, LLMFallback(FakeLLMClient([]), "test-model", tmp_path), (2.0, 10.0))
    assert again["llm_only"]["usage"]["cache_hits"] == 2 and again["llm_only"]["usage"]["endpoint_calls"] == 0
    assert again["llm_only"]["usage"]["cost"]["status"].startswith("not measured")
    assert again["hybrid"]["latency"]["status"].startswith("not measured")


def test_each_llm_mode_has_its_own_cache(tmp_path):
    rows = [C_KOTAK]
    ev.extraction(rows, fake_llm(rows, rows, cache=tmp_path), NO_PRICES)
    assert (tmp_path / "eval_llm_only").is_dir() and (tmp_path / "eval_hybrid").is_dir()
    fresh = fake_llm(rows, rows, cache=tmp_path)  # replies for live calls; none should be needed if caches are separate and filled
    fresh.client.replies.clear()
    modes, _ = ev.extraction(rows, fresh, NO_PRICES)
    assert modes["hybrid"]["usage"]["cache_hits"] == 1


# categories

TRAIN = [row("t1", SWIGGY, "1.00", "2026-01-01", "Swiggy", category="Food", split="train"),
         row("t2", SWIGGY, "1.00", "2026-01-01", "Uber", category="Transport", split="train"),
         row("t3", SWIGGY, "1.00", "2026-01-01", "<UPI_PERSON>", split="train")]


def cat_row(i, merchant, category, split):
    return row(i, SWIGGY, "1.00", "2026-01-01", merchant, category=category, split=split)


def make(seed):
    return Categorizer(seed)


def test_the_seed_comes_from_train_rows_only_and_skips_people():
    assert ev.seed_from(TRAIN) == {"Swiggy": "Food", "Uber": "Transport"}


def test_a_person_is_expected_to_be_a_transfer_and_an_unlabeled_row_uncategorized():
    assert ev.expected_category(D_PERSON) == "Transfers"
    assert ev.expected_category(row("x", "m", "1", "2026-01-01", "Foo")) == "Uncategorized"


def test_corrections_from_the_correction_split_change_the_test_score():
    test = [cat_row("a", "Swiggy", "Food", "test"), cat_row("b", "Nykaa", "Shopping", "test"), cat_row("c", "<UPI_PERSON>", "", "test")]
    corr = [cat_row("k1", "Nykaa", "Shopping", "correction"), cat_row("k2", "Swiggy", "Food", "correction")]
    out, wrong_before, wrong_after = ev.categories(TRAIN, corr, test, make)
    assert out["before"]["accuracy"] == ev.cell(2, 3) and out["after"]["accuracy"] == ev.cell(3, 3)
    assert out["corrections_made"] == 1  # Swiggy was already right
    assert [w["row"]["id"] for w in wrong_before] == ["b"] and wrong_after == []
    assert out["before"]["tiers"]["unplaced"] == ev.cell(1, 3) and out["after"]["tiers"]["unplaced"] == ev.cell(0, 3)
    assert out["after"]["tiers"]["lookup"] == ev.cell(3, 3)
    assert out["tier2"].startswith("not run") and out["llm"] == "off"


def test_nothing_in_the_test_split_is_used_to_seed_or_correct():
    test = [cat_row("b", "Nykaa", "Shopping", "test")]
    out, _, wrong_after = ev.categories(TRAIN, [], test, make)
    assert out["after"]["accuracy"] == ev.cell(0, 1) and len(wrong_after) == 1


def test_an_empty_test_split_gives_n_equals_0_cells():
    out, _, _ = ev.categories(TRAIN, [], [], make)
    assert out["before"]["accuracy"] == ev.cell(0, 0)


# anomalies

def test_anomaly_counts_add_up_to_the_injected_number():
    a = ev.anomalies(40)
    pt = a["per_transaction"]
    assert pt["tp"] + pt["fn"] == a["injected"] == 40
    assert pt["precision"] == ev.cell(pt["tp"], pt["tp"] + pt["fp"]) and pt["recall"] == ev.cell(pt["tp"], 40)
    assert a["clean_history_false_alarms"]["n"] == a["history_transactions"]


# failures

def test_failures_have_message_expected_and_got_and_the_message_is_masked(tmp_path):
    from tracker.parsers import parse_message

    out = ev.extraction_failures("regex_only", [ev.Outcome(B_WRONG, "regex", parse_message(SWIGGY).txn, "ok", 0.0)])
    assert len(out) == 1 and out[0]["fields"] == "amount"
    assert (out[0]["expected"], out[0]["got"]) == ("amount=451.00", "amount=450.00")
    leaky = A | {"message": "paid by 9876543210 to rahul.sharma@oksbi"}
    f = ev.extraction_failures("regex_only", [ev.Outcome(leaky, "none", None, "no parser matched", 0.0)])[0]
    assert "9876543210" not in f["message"] and "rahul.sharma" not in f["message"]
    assert f["got"] == "(no transaction: no parser matched)"


def test_real_failures_go_to_their_own_file_and_synthetic_ones_to_failures_csv(tmp_path):
    rows = [dict.fromkeys(ev.FAIL_COLUMNS, "x") | {"source": "synthetic", "id": "s1"},
            dict.fromkeys(ev.FAIL_COLUMNS, "x") | {"source": "real", "id": "r1"}]
    ev.write_failures(rows, tmp_path / "failures.csv", tmp_path / "failures_real.csv")
    read = lambda p: list(csv.DictReader(open(p, newline="")))  # noqa: E731
    assert [r["id"] for r in read(tmp_path / "failures.csv")] == ["s1"]
    assert [r["id"] for r in read(tmp_path / "failures_real.csv")] == ["r1"]
    ev.write_failures(rows[:1], tmp_path / "failures.csv", tmp_path / "failures_real.csv")
    assert not (tmp_path / "failures_real.csv").exists()


def test_a_header_only_failures_file_when_nothing_failed(tmp_path):
    ev.write_failures([], tmp_path / "f.csv", tmp_path / "r.csv")
    assert (tmp_path / "f.csv").read_text().strip() == ",".join(ev.FAIL_COLUMNS)


# the whole thing

def walk(x):
    if isinstance(x, dict):
        if "correct" in x and "n" in x:
            yield x
        for v in x.values():
            yield from walk(v)
    elif isinstance(x, list):
        for v in x:
            yield from walk(v)


def test_main_writes_results_and_failures_for_the_shipped_data(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--out", str(tmp_path)])
    ev.main()
    results = json.loads((tmp_path / "results.json").read_text())
    json.dumps(results, allow_nan=False)
    assert results["meta"]["split"] == "test" and results["meta"]["test_rows"] == 75
    assert results["meta"]["test_rows_by_source"] == {"synthetic": 75, "real": 0}
    cells = list(walk(results))
    assert cells and all(c["n"] >= c["correct"] >= 0 for c in cells)
    assert all((c["value"] is None) == (c["n"] == 0) for c in cells)
    assert results["extraction"]["llm_only"]["status"] == "not run (LLM not configured)"
    rows = list(csv.DictReader(open(tmp_path / "failures.csv", newline="")))
    ro = results["extraction"]["regex_only"]["overall"]["overall"]
    assert sum(r["kind"] == "extraction" for r in rows) == ro["n"] - ro["correct"]
    assert all(r["message"] and r["expected"] and r["got"] for r in rows)
    assert not (tmp_path / "failures_real.csv").exists()


def test_only_the_test_split_is_scored_in_extraction(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--out", str(tmp_path)])
    ev.main()
    ids = {r["id"] for r in csv.DictReader(open(tmp_path / "failures.csv", newline=""))}
    from tracker.schema import read_labeled

    test_ids = {r["id"] for r in read_labeled(ev.ROOT / "data" / "labeled" / "synthetic.csv") if r["split"] == "test"}
    assert ids <= test_ids
