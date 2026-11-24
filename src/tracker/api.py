"""HTTP API. Run with:  uvicorn tracker.api:app

TRACKER_DB_URL picks the database (default sqlite:///expenses.db); LLM_* turn on the
optional LLM. The Tracker is built when the server starts, not when this module is
imported. Tests build their own app with create_app(tracker).

There are no accounts: one database is one user's data, and anyone who can reach
the server can read or delete it. Bind it to localhost.

Request bodies are never logged by this code. Responses never repeat a message body.
"""
import datetime as dt
from contextlib import asynccontextmanager
from decimal import Decimal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field, model_validator

from .pipeline import MessageIn, Tracker
from .schema import CATEGORIES, Transaction

MAX_BATCH = 1000
MAX_BODY = 2000
MONTH = r"^\d{4}-(0[1-9]|1[0-2])$"


class MessageModel(BaseModel):
    body: str = Field(min_length=1, max_length=MAX_BODY)
    id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_.:-]{1,64}$")
    received_at: dt.datetime | None = None


class MessagesIn(BaseModel):
    """Either one message (body, optional id and received_at) or a batch (messages)."""

    body: str | None = Field(default=None, min_length=1, max_length=MAX_BODY)
    id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_.:-]{1,64}$")
    received_at: dt.datetime | None = None
    messages: list[MessageModel] | None = None

    @model_validator(mode="after")
    def one_or_many(self):
        if (self.body is None) == (self.messages is None):
            raise ValueError("send either body (one message) or messages (a batch), not both and not neither")
        if self.messages is not None and not 1 <= len(self.messages) <= MAX_BATCH:
            raise ValueError(f"a batch holds 1 to {MAX_BATCH} messages")
        if self.messages is not None and (self.id or self.received_at):
            raise ValueError("id and received_at go on each message of a batch")
        return self

    def to_messages(self) -> list[MessageIn]:
        if self.messages is not None:
            return [MessageIn(m.body, m.id, m.received_at) for m in self.messages]
        return [MessageIn(self.body, self.id, self.received_at)]


class MessageResultOut(BaseModel):
    id: str
    status: str
    reason: str
    txn_id: str | None


class AlertOut(BaseModel):
    txn_id: str
    rule: str
    detail: str


class IngestOut(BaseModel):
    received: int
    created: int
    merged: int
    unparsed: int
    already_imported: int
    results: list[MessageResultOut]
    alerts: list[AlertOut]


class TxnOut(BaseModel):
    id: str
    date: dt.date
    amount: Decimal
    currency: str
    txn_type: str
    merchant: str | None
    category: str | None
    category_tier: int | None
    confidence: float
    upi_ref: str | None
    account_last4: str | None
    source_bank: str


class WeekAlertOut(BaseModel):
    category: str
    week_start: dt.date
    total: float
    trailing_mean: float


class AlertsOut(BaseModel):
    transactions: list[AlertOut]
    weekly: list[WeekAlertOut]


class MonthOut(BaseModel):
    month: str
    count: int
    debit_total: Decimal
    credit_total: Decimal
    debit_by_category: dict[str, Decimal]


class CategoryIn(BaseModel):
    category: str


class CategoryOut(BaseModel):
    txn_id: str
    merchant: str | None
    category: str
    category_tier: int
    lookup_added: bool


class DeletedOut(BaseModel):
    deleted: dict[str, int]


def txn_out(txn_id: str, t: Transaction) -> TxnOut:
    return TxnOut(id=txn_id, **t.model_dump(include=set(TxnOut.model_fields) - {"id"}))


def get_tracker(request: Request) -> Tracker:
    return request.app.state.tracker


def create_app(tracker: Tracker | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "tracker", None) is None:
            app.state.tracker = Tracker.from_env()
        yield

    app = FastAPI(title="SMS Expense Tracker", lifespan=lifespan)
    app.state.tracker = tracker

    @app.post("/messages", response_model=IngestOut)
    def post_messages(body: MessagesIn, tr: Tracker = Depends(get_tracker)) -> IngestOut:
        rep = tr.ingest(body.to_messages())
        count = lambda s: sum(r.status == s for r in rep.results)  # noqa: E731
        return IngestOut(
            received=len(rep.results), created=count("created"), merged=count("merged"), unparsed=count("unparsed"),
            already_imported=count("already_imported"),
            results=[MessageResultOut(id=r.id, status=r.status, reason=r.reason, txn_id=r.txn_id) for r in rep.results],
            alerts=[AlertOut(txn_id=a.txn_id, rule=a.rule, detail=a.detail) for a in rep.alerts],
        )

    @app.get("/transactions", response_model=list[TxnOut])
    def get_transactions(
        month: str | None = Query(default=None, pattern=MONTH, description="YYYY-MM"),
        category: str | None = Query(default=None),
        tr: Tracker = Depends(get_tracker),
    ) -> list[TxnOut]:
        if category is not None and category not in CATEGORIES:
            raise HTTPException(422, f"category must be one of: {', '.join(CATEGORIES)}")
        return [txn_out(i, t) for i, t in tr.transactions(month, category)]

    @app.post("/transactions/{txn_id}/category", response_model=CategoryOut)
    def set_category(txn_id: str, body: CategoryIn, tr: Tracker = Depends(get_tracker)) -> CategoryOut:
        try:
            res = tr.set_category(txn_id, body.category)
        except KeyError:
            raise HTTPException(404, "no such transaction") from None
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        return CategoryOut(
            txn_id=res.txn_id, merchant=res.merchant, category=res.category, category_tier=1, lookup_added=res.lookup_added
        )

    @app.get("/alerts", response_model=AlertsOut)
    def get_alerts(tr: Tracker = Depends(get_tracker)) -> AlertsOut:
        txn_alerts, weekly = tr.alerts()
        return AlertsOut(
            transactions=[AlertOut(txn_id=a.txn_id, rule=a.rule, detail=a.detail) for a in txn_alerts],
            weekly=[
                WeekAlertOut(category=w.category, week_start=w.week_start, total=w.total, trailing_mean=w.trailing_mean)
                for w in weekly
            ],
        )

    @app.get("/summary/monthly", response_model=list[MonthOut])
    def get_monthly(tr: Tracker = Depends(get_tracker)) -> list[MonthOut]:
        return [
            MonthOut(
                month=m.month, count=m.count, debit_total=m.debit_total, credit_total=m.credit_total,
                debit_by_category=m.debit_by_category,
            )
            for m in tr.monthly_summary()
        ]

    @app.delete("/data", response_model=DeletedOut)
    def delete_data(tr: Tracker = Depends(get_tracker)) -> DeletedOut:
        """Deletes every message, transaction and correction, and the LLM reply cache. Cannot be undone."""
        return DeletedOut(deleted=tr.delete_all())

    return app


app = create_app()
