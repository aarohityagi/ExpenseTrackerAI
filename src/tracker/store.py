"""The storage interface the pipeline uses, and an in-memory implementation.

SqlStore (db.py) is the real one. MemoryStore has the same behavior, so the
pipeline and the API logic are tested without a database, and the same contract
tests run against both (tests/test_store.py).

Transaction ids are the id of the message that first produced the transaction.
Only masked message bodies are stored, never the raw text.
"""
import datetime as dt
from dataclasses import dataclass
from typing import Protocol

from .schema import Transaction

TABLES = ("messages", "transactions", "corrections")


@dataclass(frozen=True)
class MessageRecord:
    id: str
    masked_body: str
    received_at: dt.datetime | None
    status: str  # created | merged | unparsed
    reason: str
    parser: str | None
    txn_id: str | None


class Store(Protocol):
    def has_message(self, message_id: str) -> bool: ...
    def add_message(self, rec: MessageRecord) -> None: ...
    def list_messages(self) -> list[MessageRecord]: ...
    def add_transaction(self, txn_id: str, txn: Transaction) -> None: ...
    def update_transaction(self, txn_id: str, txn: Transaction) -> None: ...
    def get_transaction(self, txn_id: str) -> Transaction | None: ...
    def candidates(self, on: dt.date, ref: str | None) -> list[tuple[str, Transaction]]:
        """Stored transactions dated within one day of `on`, or carrying this reference."""
        ...

    def list_transactions(self, month: str | None, category: str | None) -> list[tuple[str, Transaction]]:
        """Ordered by (date, id). month is "YYYY-MM"."""
        ...

    def counts(self) -> dict[str, int]: ...
    def delete_all(self) -> dict[str, int]:
        """Remove every row of every table and return how many each held."""
        ...

    # corrections, see tracker.corrections.CorrectionStore
    def get_merchant(self, txn_id: str) -> str | None: ...
    def save_correction(self, txn_id: str, merchant: str | None, category: str, add_to_lookup: bool) -> None: ...
    def corrections(self) -> dict[str, str]: ...


def month_range(month: str) -> tuple[dt.date, dt.date]:
    """First day of the month and first day of the next. Raises ValueError for anything but YYYY-MM."""
    start = dt.datetime.strptime(month, "%Y-%m").date()
    nxt = dt.date(start.year + (start.month == 12), start.month % 12 + 1, 1)
    return start, nxt


class MemoryStore:
    def __init__(self) -> None:
        self.messages: dict[str, MessageRecord] = {}
        self.txns: dict[str, Transaction] = {}
        self.rows: list[tuple[str, str | None, str, bool]] = []  # (txn_id, merchant, category, added_to_lookup)

    def has_message(self, message_id: str) -> bool:
        return message_id in self.messages

    def add_message(self, rec: MessageRecord) -> None:
        if rec.id in self.messages:
            raise KeyError(f"message {rec.id} already stored")
        self.messages[rec.id] = rec

    def list_messages(self) -> list[MessageRecord]:
        return list(self.messages.values())

    def add_transaction(self, txn_id: str, txn: Transaction) -> None:
        if txn_id in self.txns:
            raise KeyError(f"transaction {txn_id} already stored")
        self.txns[txn_id] = txn

    def update_transaction(self, txn_id: str, txn: Transaction) -> None:
        if txn_id not in self.txns:
            raise KeyError(txn_id)
        self.txns[txn_id] = txn

    def get_transaction(self, txn_id: str) -> Transaction | None:
        return self.txns.get(txn_id)

    def _sorted(self, items):
        return sorted(items, key=lambda kv: (kv[1].date, kv[0]))

    def candidates(self, on: dt.date, ref: str | None) -> list[tuple[str, Transaction]]:
        near = lambda t: abs((t.date - on).days) <= 1 or (ref is not None and t.upi_ref == ref)  # noqa: E731
        return self._sorted((i, t) for i, t in self.txns.items() if near(t))

    def list_transactions(self, month: str | None, category: str | None) -> list[tuple[str, Transaction]]:
        lo, hi = month_range(month) if month else (None, None)
        keep = lambda t: (lo is None or lo <= t.date < hi) and (category is None or t.category == category)  # noqa: E731
        return self._sorted((i, t) for i, t in self.txns.items() if keep(t))

    def counts(self) -> dict[str, int]:
        return {"messages": len(self.messages), "transactions": len(self.txns), "corrections": len(self.rows)}

    def delete_all(self) -> dict[str, int]:
        n = self.counts()
        self.messages.clear()
        self.txns.clear()
        self.rows.clear()
        return n

    def get_merchant(self, txn_id: str) -> str | None:
        return self.txns[txn_id].merchant

    def save_correction(self, txn_id: str, merchant: str | None, category: str, add_to_lookup: bool) -> None:
        txn = self.txns[txn_id]  # KeyError for an unknown id
        self.txns[txn_id] = txn.model_copy(update={"category": category, "category_tier": 1, "confidence": 1.0})
        self.rows.append((txn_id, merchant, category, add_to_lookup))

    def corrections(self) -> dict[str, str]:
        return {m: c for _, m, c, added in self.rows if added and m}
