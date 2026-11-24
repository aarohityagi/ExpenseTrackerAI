"""Count how many labeled messages the regex parsers handle, and how many they get wrong.

This is a parser diagnostic, not the final evaluation (evaluate.py reports on the
test split only). Use --split train while developing parsers.

Rows without an amount label (real messages not yet labeled) are skipped.
On synthetic data the numbers are optimistic: the parsers and the generator
share the same assumptions.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from make_synthetic import generate  # noqa: E402
from tracker.masking import PERSON_TOKEN  # noqa: E402
from tracker.parsers import parse_message  # noqa: E402
from tracker.schema import SPLITS, read_labeled  # noqa: E402


def wrong_fields(row: dict[str, str], txn) -> list[str]:
    bad = []
    if str(txn.amount) != f"{float(row['amount']):.2f}":
        bad.append("amount")
    if txn.txn_type != row["txn_type"]:
        bad.append("txn_type")
    if txn.date.isoformat() != row["date"]:
        bad.append("date")
    if (txn.upi_ref or "") != row["upi_ref"]:
        bad.append("upi_ref")
    if (txn.merchant or "").lower() != row["merchant"].lower():
        bad.append("merchant")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--file", type=Path, default=ROOT / "data" / "labeled" / "synthetic.csv")
    ap.add_argument("--split", choices=SPLITS, help="only this split (default: all)")
    ap.add_argument("--show", type=int, default=0, help="print this many unhandled messages")
    args = ap.parse_args()

    rows = [r for r in read_labeled(args.file) if r["amount"]]
    if args.split:
        rows = [r for r in rows if r["split"] == args.split]

    handled, unhandled, wrong = [], [], []
    by_parser: Counter[str] = Counter()
    for r in rows:
        txn, parser = parse_message(r["message"])
        if txn is None:
            unhandled.append(r)
            continue
        handled.append(r)
        by_parser[parser] += 1
        if bad := wrong_fields(r, txn):
            wrong.append((r, parser, bad))

    print(f"file: {args.file.name}  split: {args.split or 'all'}  labeled messages: {len(rows)}")
    print(f"handled by a parser: {len(handled)}")
    print(f"handled by no parser: {len(unhandled)}")
    print("handled per parser: " + ", ".join(f"{k}={v}" for k, v in sorted(by_parser.items())))
    hard = [w for w in wrong if w[2] != ["merchant"]]
    alias = [w for w in wrong if w[2] == ["merchant"]]
    print(f"handled but amount/type/date/ref is wrong: {len(hard)}")
    print(f"handled, amount/type/date/ref right but normalized merchant differs from the label: {len(alias)}")
    for r, parser, bad in (hard + alias)[:10]:
        print(f"  {r['id']} [{parser}] wrong={bad}: {r['message']}")

    print("unhandled by bank: " + ", ".join(f"{k}={v}" for k, v in sorted(Counter(r["bank"] for r in unhandled).items())))
    print("unhandled by split: " + ", ".join(f"{s}={sum(r['split'] == s for r in unhandled)}" for s in SPLITS))
    if args.file.name == "synthetic.csv" and not args.split:
        print(f"generator rows built from templates meant to be uncovered: {generate()[1]}")
    for r in unhandled[: args.show]:
        print(f"  {r['id']} [{r['bank']}]: {r['message']}")


if __name__ == "__main__":
    main()
