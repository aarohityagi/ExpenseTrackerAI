"""The pipeline: message in, categorized and checked transaction out, stored.

Per message: mask, parse with the regex parsers, LLM fallback if none matched,
(merchant normalization happens inside both of those), check against stored
transactions for a duplicate, categorize, store. After a batch, the anomaly rules
run over everything stored.

Privacy: only the masked body is stored. Raw bodies are held in memory for the
length of one call and are never logged. The LLM, when enabled, masks its input
itself. delete_all() empties every table, forgets corrections held in memory and
deletes the LLM reply cache.

One Tracker is one user's data (a personal tool, no accounts). A lock makes every
call atomic, because the API runs handlers on several threads.
"""
import datetime as dt
import hashlib
import os
import threading
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal

from .anomaly import Config, WeekFlag, detect, weekly_flags
from .categorize import Categorizer
from .corrections import CorrectionResult, record_correction
from .dedup import WINDOW, find_duplicate, merge
from .llm_fallback import LLMFallback
from .masking import mask
from .parsers import parse_message
from .schema import Transaction
from .store import MessageRecord, Store

CATEGORY_FIELDS = ("category", "category_tier", "confidence")


@dataclass(frozen=True)
class MessageIn:
    body: str
    id: str | None = None
    received_at: dt.datetime | None = None


@dataclass(frozen=True)
class MessageResult:
    id: str
    status: str  # created | merged | unparsed | already_imported
    reason: str
    txn_id: str | None


@dataclass(frozen=True)
class Alert:
    txn_id: str
    rule: str
    detail: str


@dataclass(frozen=True)
class IngestReport:
    results: list[MessageResult]
    alerts: list[Alert]  # transaction flags on transactions this call created or changed


@dataclass(frozen=True)
class MonthSummary:
    month: str
    count: int
    debit_total: Decimal
    credit_total: Decimal
    debit_by_category: dict[str, Decimal]


def naive_utc(t: dt.datetime | None) -> dt.datetime | None:
    """Stored times are naive. An aware time is converted to UTC first; a naive one is kept as given."""
    if t is not None and t.tzinfo is not None:
        return t.astimezone(dt.timezone.utc).replace(tzinfo=None)
    return t


def message_id(masked: str, received_at: dt.datetime | None) -> str:
    """Same masked text at the same time is the same message. Without a time, same text is the same message."""
    stamp = received_at.isoformat() if received_at else ""
    return hashlib.sha256(f"{masked}\n{stamp}".encode()).hexdigest()[:16]


class Tracker:
    def __init__(
        self,
        store: Store,
        make_categorizer: Callable[[Mapping[str, str]], Categorizer],
        fallback: LLMFallback | None = None,
        anomaly: Config = Config(),
        window: timedelta = WINDOW,
    ):
        self.store = store
        self._make = make_categorizer
        self.fallback = fallback or LLMFallback(None)
        self.anomaly = anomaly
        self.window = window
        self.cat = make_categorizer(store.corrections())
        self._lock = threading.RLock()

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Tracker":
        """TRACKER_DB_URL picks the database (default sqlite:///expenses.db). LLM_* as in llm_fallback."""
        from .db import SqlStore  # imported here so the rest works without sqlalchemy

        env = os.environ if env is None else env
        store = SqlStore(env.get("TRACKER_DB_URL") or "sqlite:///expenses.db")
        return cls(store, lambda corr: Categorizer.from_env(env, corr), LLMFallback.from_env(env))

    # ingest

    def ingest(self, messages: list[MessageIn]) -> IngestReport:
        with self._lock:
            results = [self._one(m) for m in messages]
            touched = {r.txn_id for r in results if r.status in ("created", "merged")}
            alerts = [a for a in self._txn_alerts() if a.txn_id in touched] if touched else []
            return IngestReport(results, alerts)

    def _one(self, m: MessageIn) -> MessageResult:
        masked = mask(m.body)  # the only form that is ever stored
        received = naive_utc(m.received_at)
        mid = m.id or message_id(masked, received)
        if self.store.has_message(mid):
            return MessageResult(mid, "already_imported", "a message with this id was imported before", None)

        txn, parser = parse_message(m.body)
        reason = "ok"
        if txn is None:
            fb = self.fallback.extract(m.body)
            txn, reason = fb.txn, fb.reason
            parser = "llm" if txn else None
        if txn is None:
            self.store.add_message(MessageRecord(mid, masked, received, "unparsed", reason, None, None))
            return MessageResult(mid, "unparsed", reason, None)

        txn = txn.model_copy(update={"received_at": received})
        near = self.store.candidates(txn.date, txn.upi_ref)
        hit = find_duplicate([t for _, t in near], txn, self.window)
        if hit is not None:
            index, rule = hit
            tid, existing = near[index]
            merged = merge(existing, txn)
            merged = merged.model_copy(update={f: getattr(existing, f) for f in CATEGORY_FIELDS})
            if merged.merchant != existing.merchant:  # the merge learned the merchant
                merged = self.cat.apply(merged)
            self.store.update_transaction(tid, merged)
            self.store.add_message(MessageRecord(mid, masked, received, "merged", rule, parser, tid))
            return MessageResult(mid, "merged", rule, tid)

        self.store.add_transaction(mid, self.cat.apply(txn))
        self.store.add_message(MessageRecord(mid, masked, received, "created", reason, parser, mid))
        return MessageResult(mid, "created", reason, mid)

    # reads

    def transactions(self, month: str | None = None, category: str | None = None) -> list[tuple[str, Transaction]]:
        with self._lock:
            return self.store.list_transactions(month, category)

    def alerts(self) -> tuple[list[Alert], list[WeekFlag]]:
        with self._lock:
            rows = self.store.list_transactions(None, None)
            weekly = weekly_flags([t for _, t in rows], self.anomaly)
            return self._txn_alerts(rows), weekly

    def _txn_alerts(self, rows: list[tuple[str, Transaction]] | None = None) -> list[Alert]:
        rows = self.store.list_transactions(None, None) if rows is None else rows
        flags = detect([t for _, t in rows], self.anomaly)
        return [Alert(rows[f.index][0], f.rule, f.detail) for f in flags]

    def monthly_summary(self) -> list[MonthSummary]:
        with self._lock:
            rows = self.store.list_transactions(None, None)
        groups: dict[str, list[Transaction]] = defaultdict(list)
        for _, t in rows:
            groups[t.date.strftime("%Y-%m")].append(t)
        out = []
        for month in sorted(groups):
            ts = groups[month]
            by_cat: dict[str, Decimal] = defaultdict(Decimal)
            for t in ts:
                if t.txn_type == "debit":
                    by_cat[t.category or "Uncategorized"] += t.amount
            out.append(MonthSummary(
                month, len(ts),
                sum((t.amount for t in ts if t.txn_type == "debit"), Decimal("0.00")),
                sum((t.amount for t in ts if t.txn_type == "credit"), Decimal("0.00")),
                dict(sorted(by_cat.items())),
            ))
        return out

    # writes

    def set_category(self, txn_id: str, category: str) -> CorrectionResult:
        """Raises KeyError for an unknown id and ValueError for a category outside the list."""
        with self._lock:
            return record_correction(self.store, self.cat, txn_id, category)

    def delete_all(self) -> dict[str, int]:
        """Empty every table, forget corrections in memory, delete the LLM reply cache."""
        with self._lock:
            deleted = self.store.delete_all()
            self.cat = self._make({})
            deleted["llm_cache_files"] = self.fallback.forget()
            return deleted
