import mask_file
from tracker.schema import LABELED_COLUMNS, read_labeled

RAW = (
    "Rs.500.00 credited to A/c 5010012345678 on 05-11-26 by VPA 9876543210@ybl (UPI Ref 631234567890)\n"
    "\n"
    "Rs.450.00 debited from A/c XX1234 on 11-11-26 to VPA swiggy@icici\n"
    "(UPI Ref 631234567891). Call +91 9876543210\n"
)


def test_masks_and_leaves_labels_empty(tmp_path):
    src, out = tmp_path / "in.txt", tmp_path / "real.csv"
    src.write_text(RAW)
    assert mask_file.run(src, out) == (2, 2)
    rows = read_labeled(out)
    text = out.read_text()
    for leaked in ("9876543210", "5010012345678", "ybl"):
        assert leaked not in text
    assert "A/c XX5678" in rows[0]["message"]
    assert "swiggy@icici (UPI Ref 631234567891)" in rows[1]["message"]  # joined onto one line
    for r in rows:
        assert r["source"] == "real"
        assert r["split"] in ("train", "correction", "test")
        assert all(r[c] == "" for c in LABELED_COLUMNS if c not in ("id", "message", "source", "split"))


def test_second_run_adds_nothing(tmp_path):
    src, out = tmp_path / "in.txt", tmp_path / "real.csv"
    src.write_text(RAW)
    mask_file.run(src, out)
    assert mask_file.run(src, out) == (2, 0)
    assert len(read_labeled(out)) == 2


def test_one_message_per_line_when_no_blank_lines():
    assert mask_file.read_messages("first message\nsecond message\n") == ["first message", "second message"]


def test_split_does_not_change_between_runs(tmp_path):
    src = tmp_path / "in.txt"
    src.write_text(RAW)
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    mask_file.run(src, a)
    mask_file.run(src, b)
    assert [r["split"] for r in read_labeled(a)] == [r["split"] for r in read_labeled(b)]
