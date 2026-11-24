"""Flag unusual spending. Rules only, no model, nothing is learned.

Scope: debits in the spending categories. Income, Transfers (person to person
amounts are arbitrary), Uncategorized and rows with no category are never flagged.

History is strictly what came BEFORE a transaction (by date, then input order),
never the future and never the transaction itself. An earlier anomaly stays in
the history, so one big spend widens the later baseline.

Rules (defaults were fixed before the first evaluation run):
  category_outlier   amount > mean + Z * std AND amount > Q3 + K * IQR of the prior
                     amounts in the same category. Needs min_history prior
                     transactions in the category. A history with zero spread
                     flags nothing: any bigger amount would look infinitely odd.
  new_merchant_high  a merchant never seen before, with an amount above the
                     first_time_pct percentile of the prior amounts in the
                     category (same min_history). Masked or missing merchants are
                     skipped; "first time" means nothing for a person.
  weekly_total       a category's total for one week (Monday to Sunday) above
                     week_factor times the mean of the previous week_window weeks,
                     empty weeks counting as zero. Needs min_weeks of history
                     since the category's first week. Reported per week, not per
                     transaction.
"""
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from .masking import is_unknown_merchant
from .normalize import merchant_key
from .schema import CATEGORIES, Transaction

NOT_FLAGGED_CATEGORIES = ("Income", "Transfers", "Uncategorized")
SPENDING = tuple(c for c in CATEGORIES if c not in NOT_FLAGGED_CATEGORIES)
RULE_OUTLIER, RULE_NEW_MERCHANT = "category_outlier", "new_merchant_high"


@dataclass(frozen=True)
class Config:
    z: float = 3.0
    iqr_k: float = 1.5
    min_history: int = 10
    first_time_pct: float = 95.0
    week_factor: float = 3.0
    week_window: int = 4
    min_weeks: int = 4


@dataclass(frozen=True)
class Flag:
    index: int  # position in the list given to detect()
    rule: str
    detail: str


@dataclass(frozen=True)
class WeekFlag:
    category: str
    week_start: date
    total: float
    trailing_mean: float


def eligible(t: Transaction) -> bool:
    return t.txn_type == "debit" and t.category in SPENDING


def chronological(txns: list[Transaction]) -> list[int]:
    return sorted(range(len(txns)), key=lambda i: (txns[i].date, i))


def detect(txns: list[Transaction], cfg: Config = Config()) -> list[Flag]:
    """Per-transaction flags from the category outlier and new merchant rules."""
    flags: list[Flag] = []
    prior: dict[str, list[float]] = defaultdict(list)
    seen: set[str] = set()
    for i in chronological(txns):
        t = txns[i]
        key = merchant_key(t.merchant or "")
        if eligible(t):
            hist, amount = prior[t.category], float(t.amount)
            if len(hist) >= cfg.min_history:
                h = np.asarray(hist)
                mean, std = h.mean(), h.std(ddof=1)
                q1, q3 = np.percentile(h, [25, 75])
                if std > 0 and amount > mean + cfg.z * std and amount > q3 + cfg.iqr_k * (q3 - q1):
                    flags.append(Flag(i, RULE_OUTLIER, f"{amount:.2f} vs mean {mean:.2f}, std {std:.2f}, Q3 {q3:.2f}, IQR {q3 - q1:.2f}"))
                if key and not is_unknown_merchant(t.merchant) and key not in seen:
                    cut = np.percentile(h, cfg.first_time_pct)
                    if amount > cut:
                        flags.append(Flag(i, RULE_NEW_MERCHANT, f"first time {t.merchant}: {amount:.2f} above P{cfg.first_time_pct:g} {cut:.2f}"))
            hist.append(amount)
        if key and not is_unknown_merchant(t.merchant):
            seen.add(key)
    return sorted(flags, key=lambda f: f.index)


def week_start(d: date) -> date:
    return d - timedelta(days=d.weekday())


def weekly_flags(txns: list[Transaction], cfg: Config = Config()) -> list[WeekFlag]:
    totals: dict[str, dict[date, float]] = defaultdict(lambda: defaultdict(float))
    for t in txns:
        if eligible(t):
            totals[t.category][week_start(t.date)] += float(t.amount)
    out = []
    for cat, weeks in totals.items():
        first, last = min(weeks), max(weeks)
        n = (last - first).days // 7 + 1
        series = [weeks.get(first + timedelta(weeks=k), 0.0) for k in range(n)]
        for k in range(max(cfg.min_weeks, 1), n):
            trailing = float(np.mean(series[max(0, k - cfg.week_window) : k]))
            if trailing > 0 and series[k] > cfg.week_factor * trailing:
                out.append(WeekFlag(cat, first + timedelta(weeks=k), series[k], trailing))
    return sorted(out, key=lambda w: (w.week_start, w.category))
