"""SQLite storage through SQLAlchemy 2.0: messages, transactions and corrections.

Only masked text is stored: messages.masked_body is the SMS after tracker.masking,
and a personal UPI ID is already <UPI_PERSON> in every column. Amounts are stored
as integer paise so no float ever touches them.

SqlStore satisfies tracker.store.Store. Its behavior is checked against
MemoryStore by the same contract tests (tests/test_store.py).

delete_all removes every row and, on SQLite, VACUUMs the file with secure_delete
on, so deleted text does not stay behind in free pages.
"""
import datetime as dt
from decimal import Decimal

from sqlalchemy import (
    BigInteger, Boolean, DateTime, ForeignKey, Integer, String, create_engine, delete, event, func, or_, select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import StaticPool

from .schema import Transaction
from .store import TABLES, MessageRecord, month_range


class Base(DeclarativeBase):
    pass


class TxnRow(Base):
    __tablename__ = "transactions"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    amount_paise: Mapped[int] = mapped_column(BigInteger)
    currency: Mapped[str] = mapped_column(String(3))
    txn_type: Mapped[str] = mapped_column(String)
    date: Mapped[dt.date] = mapped_column(index=True)
    merchant_raw: Mapped[str | None]
    merchant: Mapped[str | None]
    upi_ref: Mapped[str | None] = mapped_column(index=True)
    account_last4: Mapped[str | None]
    source_bank: Mapped[str]
    category: Mapped[str | None] = mapped_column(index=True)
    category_tier: Mapped[int | None] = mapped_column(Integer)
    confidence: Mapped[float] = mapped_column(default=0.0)
    received_at: Mapped[dt.datetime | None]


class MessageRow(Base):
    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    masked_body: Mapped[str]
    received_at: Mapped[dt.datetime | None]
    status: Mapped[str]
    reason: Mapped[str]
    parser: Mapped[str | None]
    txn_id: Mapped[str | None] = mapped_column(ForeignKey("transactions.id"))
    seq: Mapped[int] = mapped_column(Integer, index=True)  # arrival order


class CorrectionRow(Base):
    __tablename__ = "corrections"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    txn_id: Mapped[str] = mapped_column(ForeignKey("transactions.id"))
    merchant: Mapped[str | None]
    category: Mapped[str]
    added_to_lookup: Mapped[bool] = mapped_column(Boolean)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=dt.datetime.now)


MODELS = {"messages": MessageRow, "transactions": TxnRow, "corrections": CorrectionRow}
assert tuple(MODELS) == TABLES


def to_row(txn_id: str, t: Transaction) -> TxnRow:
    return TxnRow(
        id=txn_id, amount_paise=int(t.amount * 100), currency=t.currency, txn_type=t.txn_type, date=t.date,
        merchant_raw=t.merchant_raw, merchant=t.merchant, upi_ref=t.upi_ref, account_last4=t.account_last4,
        source_bank=t.source_bank, category=t.category, category_tier=t.category_tier, confidence=t.confidence,
        received_at=t.received_at,
    )


def to_txn(r: TxnRow) -> Transaction:
    return Transaction(
        amount=Decimal(r.amount_paise).scaleb(-2), currency=r.currency, txn_type=r.txn_type, date=r.date,
        merchant_raw=r.merchant_raw, merchant=r.merchant, upi_ref=r.upi_ref, account_last4=r.account_last4,
        source_bank=r.source_bank, category=r.category, category_tier=r.category_tier, confidence=r.confidence,
        received_at=r.received_at,
    )


class SqlStore:
    def __init__(self, url: str = "sqlite:///expenses.db"):
        sqlite = url.startswith("sqlite")
        kwargs = {}
        if sqlite:
            kwargs["connect_args"] = {"check_same_thread": False}  # the Tracker serializes calls with a lock
            if url in ("sqlite://", "sqlite:///:memory:"):
                kwargs["poolclass"] = StaticPool  # one connection, or each call would see an empty database
        self.engine = create_engine(url, **kwargs)
        self.sqlite = sqlite
        if sqlite:

            @event.listens_for(self.engine, "connect")
            def _pragmas(conn, _):
                cur = conn.cursor()
                cur.execute("PRAGMA foreign_keys=ON")
                cur.execute("PRAGMA secure_delete=ON")
                cur.close()

        Base.metadata.create_all(self.engine)

    # messages

    def has_message(self, message_id: str) -> bool:
        with Session(self.engine) as s:
            return s.get(MessageRow, message_id) is not None

    def add_message(self, rec: MessageRecord) -> None:
        with Session(self.engine) as s, s.begin():
            seq = (s.scalar(select(func.max(MessageRow.seq))) or 0) + 1
            s.add(MessageRow(
                id=rec.id, masked_body=rec.masked_body, received_at=rec.received_at, status=rec.status,
                reason=rec.reason, parser=rec.parser, txn_id=rec.txn_id, seq=seq,
            ))

    def list_messages(self) -> list[MessageRecord]:
        with Session(self.engine) as s:
            rows = s.scalars(select(MessageRow).order_by(MessageRow.seq))
            return [
                MessageRecord(r.id, r.masked_body, r.received_at, r.status, r.reason, r.parser, r.txn_id) for r in rows
            ]

    # transactions

    def add_transaction(self, txn_id: str, txn: Transaction) -> None:
        with Session(self.engine) as s, s.begin():
            s.add(to_row(txn_id, txn))

    def update_transaction(self, txn_id: str, txn: Transaction) -> None:
        with Session(self.engine) as s, s.begin():
            if s.get(TxnRow, txn_id) is None:
                raise KeyError(txn_id)
            s.merge(to_row(txn_id, txn))

    def get_transaction(self, txn_id: str) -> Transaction | None:
        with Session(self.engine) as s:
            row = s.get(TxnRow, txn_id)
            return to_txn(row) if row else None

    def candidates(self, on: dt.date, ref: str | None) -> list[tuple[str, Transaction]]:
        near = TxnRow.date.between(on - dt.timedelta(days=1), on + dt.timedelta(days=1))
        cond = or_(near, TxnRow.upi_ref == ref) if ref else near
        with Session(self.engine) as s:
            rows = s.scalars(select(TxnRow).where(cond).order_by(TxnRow.date, TxnRow.id))
            return [(r.id, to_txn(r)) for r in rows]

    def list_transactions(self, month: str | None, category: str | None) -> list[tuple[str, Transaction]]:
        q = select(TxnRow).order_by(TxnRow.date, TxnRow.id)
        if month:
            lo, hi = month_range(month)
            q = q.where(TxnRow.date >= lo, TxnRow.date < hi)
        if category:
            q = q.where(TxnRow.category == category)
        with Session(self.engine) as s:
            return [(r.id, to_txn(r)) for r in s.scalars(q)]

    def counts(self) -> dict[str, int]:
        with Session(self.engine) as s:
            return {name: s.scalar(select(func.count()).select_from(model)) for name, model in MODELS.items()}

    def delete_all(self) -> dict[str, int]:
        n = self.counts()
        with Session(self.engine) as s, s.begin():
            for model in (MessageRow, CorrectionRow, TxnRow):  # children before parents
                s.execute(delete(model))
        if self.sqlite:
            with self.engine.connect().execution_options(isolation_level="AUTOCOMMIT") as c:
                c.exec_driver_sql("VACUUM")
        return n

    # corrections

    def get_merchant(self, txn_id: str) -> str | None:
        with Session(self.engine) as s:
            row = s.get(TxnRow, txn_id)
            if row is None:
                raise KeyError(txn_id)
            return row.merchant

    def save_correction(self, txn_id: str, merchant: str | None, category: str, add_to_lookup: bool) -> None:
        with Session(self.engine) as s, s.begin():
            row = s.get(TxnRow, txn_id)
            if row is None:
                raise KeyError(txn_id)
            row.category, row.category_tier, row.confidence = category, 1, 1.0
            s.add(CorrectionRow(txn_id=txn_id, merchant=merchant, category=category, added_to_lookup=add_to_lookup))

    def corrections(self) -> dict[str, str]:
        """merchant name -> category, the latest correction per merchant winning."""
        with Session(self.engine) as s:
            rows = s.scalars(select(CorrectionRow).where(CorrectionRow.added_to_lookup).order_by(CorrectionRow.id))
            return {r.merchant: r.category for r in rows if r.merchant}
