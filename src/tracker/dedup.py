"""Deduplicate transactions. One payment often gives a bank SMS and an app notification.

Rule 1, same UPI reference: the same payment. Not merged if the amount or the
direction differs (a transfer between your own accounts has one reference, a
debit and a credit).

Rule 2, no shared reference: same payment when amount, direction and merchant
match and the account digits do not conflict (a missing value matches anything),
and the two come from different sources (source_bank). A bank sends one SMS per
payment, so two identical messages from the same source are two payments, such
as two 20 rupee teas in a day. If both carry a reference and the references
differ, they are different payments.

Time: when both records have received_at they must be within `window`, and the
dates in the message bodies at most one day apart (a payment near midnight). If
either has no received_at, the dates in the bodies must be equal. An unknown
merchant (masked person or missing) only merges when received_at is known on
both, because "500 rupees to someone" on the same day is weak evidence alone.

Matching is greedy, in input order. The kept record is the more complete one
(reference, then account digits, then merchant) and the other fills its gaps.
"""
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from typing import NamedTuple

from .masking import is_unknown_merchant
from .schema import Transaction

WINDOW = timedelta(minutes=15)
RULE_REF = "upi_ref"
RULE_FALLBACK = "amount+date+merchant+account"


class Merge(NamedTuple):
    dropped: Transaction
    rule: str


@dataclass(frozen=True)
class DedupResult:
    kept: list[Transaction]
    merged: list[Merge]


def same_payment(a: Transaction, b: Transaction, window: timedelta = WINDOW) -> bool:
    """Rule 2 only: the fallback when there is no shared reference."""
    if (a.amount, a.currency, a.txn_type) != (b.amount, b.currency, b.txn_type):
        return False
    if a.source_bank == b.source_bank:
        return False
    if a.upi_ref and b.upi_ref and a.upi_ref != b.upi_ref:
        return False
    if a.account_last4 and b.account_last4 and a.account_last4 != b.account_last4:
        return False
    unknown = is_unknown_merchant(a.merchant), is_unknown_merchant(b.merchant)
    if unknown[0] != unknown[1]:
        return False
    if not any(unknown) and (a.merchant or "").lower() != (b.merchant or "").lower():
        return False
    if a.received_at and b.received_at:
        close = abs(a.received_at - b.received_at) <= window
        return close and abs((a.date - b.date).days) <= 1
    return a.date == b.date and not any(unknown)


def _completeness(t: Transaction) -> tuple[bool, bool, bool]:
    return bool(t.upi_ref), bool(t.account_last4), not is_unknown_merchant(t.merchant)


def merge(kept: Transaction, other: Transaction) -> Transaction:
    primary, secondary = (other, kept) if _completeness(other) > _completeness(kept) else (kept, other)
    gaps = {
        name: getattr(secondary, name)
        for name in ("upi_ref", "account_last4", "merchant_raw", "merchant", "category", "received_at")
        if getattr(primary, name) is None and getattr(secondary, name) is not None
    }
    return primary.model_copy(update=gaps)


def dedupe(txns: list[Transaction], window: timedelta = WINDOW) -> DedupResult:
    """Return the kept transactions in first-seen order and what was merged away."""
    kept: list[Transaction] = []
    merged: list[Merge] = []
    by_ref: dict[str, int] = {}
    by_amount: dict[tuple[Decimal, str], list[int]] = {}
    for t in txns:
        i, rule = None, RULE_REF
        if t.upi_ref in by_ref:
            j = by_ref[t.upi_ref]
            if (kept[j].amount, kept[j].txn_type) == (t.amount, t.txn_type):
                i = j  # a known reference with another amount or direction is a different record, not a duplicate
        else:
            rule = RULE_FALLBACK
            i = next((j for j in by_amount.get((t.amount, t.txn_type), []) if same_payment(kept[j], t, window)), None)
        if i is None:
            kept.append(t)
            by_amount.setdefault((t.amount, t.txn_type), []).append(len(kept) - 1)
            if t.upi_ref:
                by_ref.setdefault(t.upi_ref, len(kept) - 1)
            continue
        kept[i] = merge(kept[i], t)
        merged.append(Merge(t, rule))
        if kept[i].upi_ref:
            by_ref.setdefault(kept[i].upi_ref, i)
    return DedupResult(kept, merged)


def find_duplicate(existing: list[Transaction], t: Transaction, window: timedelta = WINDOW) -> tuple[int, str] | None:
    """Where t duplicates a record that is already stored: (index in existing, rule), or None.

    The same decision dedupe() makes while scanning a list, for one new record at
    a time against records that are already kept (the pipeline stores as it goes).
    """
    if t.upi_ref:
        for j, e in enumerate(existing):
            if e.upi_ref == t.upi_ref:  # the first record with this reference decides, as in dedupe()
                return (j, RULE_REF) if (e.amount, e.txn_type) == (t.amount, t.txn_type) else None
    for j, e in enumerate(existing):
        if same_payment(e, t, window):
            return j, RULE_FALLBACK
    return None
