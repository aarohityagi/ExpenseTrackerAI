"""Data shaping for the dashboard. No streamlit here, so it is tested without it."""
import re
from collections import Counter

import pandas as pd

from tracker.pipeline import Alert, IngestReport, MonthSummary
from tracker.anomaly import WeekFlag
from tracker.schema import Transaction

MAX_BODY = 2000  # same limit as the API
MAX_FILE_BYTES = 2_000_000
BLANK_LINE = re.compile(r"\n\s*\n")


def split_messages(text: str) -> tuple[list[str], int]:
    """Messages from pasted or uploaded text, and how many were skipped for being too long.

    Blank lines separate messages. If the text has no blank line, each line is one
    message. Whitespace inside a message is collapsed to single spaces.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    parts = BLANK_LINE.split(text) if BLANK_LINE.search(text) else text.split("\n")
    cleaned = [" ".join(p.split()) for p in parts]
    cleaned = [p for p in cleaned if p]
    kept = [p for p in cleaned if len(p) <= MAX_BODY]
    return kept, len(cleaned) - len(kept)


def txn_frame(rows: list[tuple[str, Transaction]]) -> pd.DataFrame:
    """One row per transaction, indexed by transaction id. Amounts are floats for display only."""
    data = [
        {
            "id": tid, "date": t.date, "amount": float(t.amount), "type": t.txn_type, "merchant": t.merchant or "",
            "category": t.category or "Uncategorized", "tier": str(t.category_tier or "-"),
            "confidence": round(t.confidence, 2), "source": t.source_bank,
        }
        for tid, t in rows
    ]
    cols = ["id", "date", "amount", "type", "merchant", "category", "tier", "confidence", "source"]
    return pd.DataFrame(data, columns=cols).set_index("id")


def spend_frame(summaries: list[MonthSummary]) -> pd.DataFrame:
    """Debit totals: one row per month, one column per category, 0 where there was none."""
    cats = sorted({c for m in summaries for c in m.debit_by_category})
    data = [[float(m.debit_by_category.get(c, 0)) for c in cats] for m in summaries]
    return pd.DataFrame(data, index=[m.month for m in summaries], columns=cats, dtype=float)


def totals_frame(summaries: list[MonthSummary]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"month": m.month, "transactions": m.count, "spent": float(m.debit_total), "received": float(m.credit_total)} for m in summaries],
        columns=["month", "transactions", "spent", "received"],
    ).set_index("month")


def changed_categories(original: pd.DataFrame, edited: pd.DataFrame) -> dict[str, str]:
    """{transaction id: new category} for rows whose category differs. Other columns are ignored."""
    out = {}
    for tid in edited.index.intersection(original.index):
        new, old = edited.at[tid, "category"], original.at[tid, "category"]
        if isinstance(new, str) and new != old:
            out[str(tid)] = new
    return out


def alert_frame(alerts: list[Alert], txns: dict[str, Transaction]) -> pd.DataFrame:
    rows = []
    for a in alerts:
        t = txns.get(a.txn_id)
        rows.append({
            "date": t.date if t else None, "amount": float(t.amount) if t else None,
            "merchant": (t.merchant or "") if t else "", "category": (t.category or "") if t else "",
            "rule": a.rule, "why": a.detail,
        })
    return pd.DataFrame(rows, columns=["date", "amount", "merchant", "category", "rule", "why"])


def weekly_frame(weekly: list[WeekFlag]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"week starting": w.week_start, "category": w.category, "total": round(w.total, 2), "usual weekly": round(w.trailing_mean, 2)} for w in weekly],
        columns=["week starting", "category", "total", "usual weekly"],
    )


def import_summary(report: IngestReport) -> list[str]:
    """Lines describing an import. Reasons never contain message text."""
    counts = Counter(r.status for r in report.results)
    lines = [
        f"{len(report.results)} messages: {counts['created']} new transactions, {counts['merged']} merged into an "
        f"existing one, {counts['already_imported']} already imported, {counts['unparsed']} not understood."
    ]
    reasons = Counter(r.reason for r in report.results if r.status == "unparsed")
    lines += [f"not understood ({n}): {why}" for why, n in reasons.most_common()]
    if report.alerts:
        lines.append(f"{len(report.alerts)} new alert(s), see Alerts below.")
    return lines
