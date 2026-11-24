"""Pydantic models and the labeled-data format shared by scripts and tests."""
import csv
import datetime as dt
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

LABELED_COLUMNS = [
    "id", "message", "bank", "amount", "txn_type", "date",
    "merchant", "upi_ref", "category", "source", "split",
]
SPLITS = ("train", "correction", "test")
SOURCES = ("synthetic", "real")
BANKS = ("hdfc", "sbi", "icici", "axis", "paytm", "phonepe", "gpay", "kotak", "pnb", "yes")
CATEGORIES = (
    "Food", "Transport", "Shopping", "Bills", "Groceries",
    "Entertainment", "Health", "Travel", "Income", "Other",
    "Transfers", "Uncategorized",
)


class RawMessage(BaseModel):
    id: str
    body: str


class Transaction(BaseModel):
    """One parsed transaction.

    category_tier: 1 lookup, 2 embedding similarity, 3 LLM, None if not categorized yet.
    merchant may be a mask token such as <UPI_PERSON>; see tracker.masking.
    account_last4 is None when the SMS shows fewer than four digits (ICICI shows three).
    """

    amount: Decimal = Field(gt=0, max_digits=12, decimal_places=2)
    currency: str = Field(default="INR", pattern=r"^[A-Z]{3}$")
    txn_type: Literal["debit", "credit"]
    date: dt.date
    merchant_raw: str | None = None
    merchant: str | None = None
    upi_ref: str | None = Field(default=None, pattern=r"^\d{6,18}$")
    account_last4: str | None = Field(default=None, pattern=r"^\d{4}$")
    source_bank: str
    category: str | None = None
    category_tier: Literal[1, 2, 3] | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    received_at: dt.datetime | None = None  # when the SMS or notification arrived, if known; used by dedup

    @field_validator("amount")
    @classmethod
    def two_places(cls, v: Decimal) -> Decimal:
        return v.quantize(Decimal("0.01"))


def read_labeled(path: str | Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != LABELED_COLUMNS:
            raise ValueError(f"{path}: columns are {reader.fieldnames}, expected {LABELED_COLUMNS}")
        return list(reader)


def write_labeled(path: str | Path, rows: list[dict[str, str]], append: bool = False) -> None:
    """Write rows in the labeled format. Same bytes for the same rows on every run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    need_header = not (append and path.exists() and path.stat().st_size > 0)
    with open(path, "a" if append else "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, LABELED_COLUMNS, lineterminator="\n")
        if need_header:
            writer.writeheader()
        writer.writerows(rows)
