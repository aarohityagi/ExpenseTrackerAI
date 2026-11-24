import datetime as dt
import re
import subprocess
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

import make_synthetic as ms
import pytest

from tracker.masking import MERCHANT_WORDS, PERSON_TOKEN
from tracker.schema import CATEGORIES, LABELED_COLUMNS, read_labeled

ROWS, UNCOVERED = ms.generate()
SCRIPT = Path(ms.__file__)


def test_templates_are_consistent():
    for t in ms.TEMPLATES:
        assert t.kind in ("debit", "credit")
        if "person" in t.parties:
            assert "{vpa}" in t.text, t.text
        if "employer" in t.parties:
            assert "{name}" in t.text, t.text
        if "merchant" in t.parties:
            assert "{name}" in t.text or "{vpa}" in t.text, t.text
        if t.kind == "credit":
            assert "merchant" not in t.parties, t.text


def test_every_merchant_handle_survives_masking():
    for name, local, *_ in ms.MERCHANTS:
        first = re.sub(r"\d+$", "", re.split(r"[._-]", local)[0])
        assert first in MERCHANT_WORDS, name


def test_same_seed_same_rows():
    assert ms.generate() == (ROWS, UNCOVERED)


def test_different_seed_differs():
    assert ms.generate(seed=7)[0] != ROWS


def test_script_output_is_byte_identical(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    for out in (a, b):
        subprocess.run([sys.executable, str(SCRIPT), "--out", str(out)], check=True, capture_output=True)
    assert a.read_bytes() == b.read_bytes()
    assert read_labeled(a) == ROWS


def test_row_count_and_columns():
    assert len(ROWS) == ms.N_MESSAGES
    assert all(list(r) == LABELED_COLUMNS for r in ROWS)
    assert len({r["id"] for r in ROWS}) == len(ROWS)


def test_split_sizes_are_close_to_the_plan():
    counts = Counter(r["split"] for r in ROWS)
    assert set(counts) == {"train", "correction", "test"}
    for name, target in (("train", 0.50), ("correction", 0.25), ("test", 0.25)):
        assert abs(counts[name] / len(ROWS) - target) < 0.05, (name, counts)


def test_every_split_sees_every_covered_bank():
    banks = {"hdfc", "sbi", "icici", "axis", "paytm", "phonepe", "gpay"}
    for split in ms.SPLITS:
        assert banks <= {r["bank"] for r in ROWS if r["split"] == split}, split


def test_some_rows_are_left_for_the_llm_fallback():
    assert 0 < UNCOVERED < len(ROWS) * 0.2


@pytest.mark.parametrize("i", range(len(ROWS)))
def test_row_is_consistent_with_its_message(i):
    r = ROWS[i]
    msg = r["message"]
    assert r["source"] == "synthetic"
    assert r["txn_type"] in ("debit", "credit")
    assert r["category"] in (*CATEGORIES, "")
    assert Decimal(r["amount"]) > 0
    day = dt.date.fromisoformat(r["date"])
    assert any(ms.fmt_date(day, s) in msg for s in ms.DATE_STYLES)
    numbers = {Decimal(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", msg)}
    assert Decimal(r["amount"]) in numbers
    if r["upi_ref"]:
        assert r["upi_ref"] in msg
    if r["merchant"] == PERSON_TOKEN:
        assert PERSON_TOKEN in msg
        assert r["category"] == ""
    assert not re.search(r"(?<!\d)[6-9]\d{9}(?!\d)", msg), "phone left in message"
    assert not re.search(r"(?i)a/c\s*(?:no\.?\s*)?\d{5,}", msg), "account number left in message"
    for local in re.findall(r"([\w.-]+)@[A-Za-z]+", msg):
        first = re.sub(r"\d+$", "", re.split(r"[._-]", local.lower())[0])
        assert first in MERCHANT_WORDS, f"personal UPI id left in message: {local}"


def test_split_for_id_is_stable_and_valid():
    assert ms.split_for_id("real-abc") == ms.split_for_id("real-abc")
    got = {ms.split_for_id(f"real-{i}") for i in range(200)}
    assert got == {"train", "correction", "test"}
