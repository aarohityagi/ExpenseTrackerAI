"""Mask a text file of real SMS messages and append them to data/labeled/real.csv.

Messages in the input are separated by blank lines. If the file has no blank
lines, each line is one message. Only the masked text is stored. The label
columns are left empty for you to fill by hand, source is real, and the split
comes from a seeded hash of the id. The output file is gitignored. Running the
same input twice adds nothing the second time.

Personal names in the message text are not masked. Read the output before you
share it anywhere.
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from make_synthetic import split_for_id  # noqa: E402
from tracker.masking import mask  # noqa: E402
from tracker.schema import LABELED_COLUMNS, read_labeled, write_labeled  # noqa: E402


def read_messages(text: str) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    blocks = [b for b in re.split(r"\n\s*\n", text) if b.strip()]
    if len(blocks) <= 1:
        blocks = text.splitlines()
    return [" ".join(b.split()) for b in blocks if b.strip()]


def run(src: Path, out: Path) -> tuple[int, int]:
    """Return (messages read, rows added)."""
    messages = read_messages(Path(src).read_text(encoding="utf-8"))
    out = Path(out)
    seen = {r["id"] for r in read_labeled(out)} if out.exists() and out.stat().st_size else set()
    rows = []
    for msg in messages:
        body = mask(msg)
        msg_id = "real-" + hashlib.sha256(body.encode()).hexdigest()[:10]
        if msg_id in seen:
            continue
        seen.add(msg_id)
        row = dict.fromkeys(LABELED_COLUMNS, "")
        row.update(id=msg_id, message=body, source="real", split=split_for_id(msg_id))
        rows.append(row)
    write_labeled(out, rows, append=True)
    return len(messages), len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Mask real SMS messages for hand labeling.")
    ap.add_argument("input", type=Path, help="text file of raw messages")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "labeled" / "real.csv")
    args = ap.parse_args()
    read, added = run(args.input, args.out)
    print(f"read {read} messages, added {added}, skipped {read - added} duplicates -> {args.out}")
    print("fill in the empty label columns by hand. Names of people are not masked: check the file.")


if __name__ == "__main__":
    main()
