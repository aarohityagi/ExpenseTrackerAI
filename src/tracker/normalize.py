"""Amount, date and merchant normalization, shared by the parsers.

Amounts accept Indian grouping (1,25,000.50 and 1,00,00,000), Western grouping
(100,000) and no grouping. Odd grouping such as 1,2,3 or 12,34 is rejected.

Dates are read day first (DD-MM-YY or DD-MM-YYYY) and never swapped: 11-13-26
is rejected, not read as 13 November. Month names are unambiguous and accepted
(11Nov26, 11-Nov-26, 11 Nov 2026). Two-digit years are 20YY.

Merchant names go through three steps:
  1. clean_merchant: drop gateway prefixes and order-number noise, legal
     suffixes (Pvt Ltd), a VPA down to its first word, then tidy the case.
  2. alias table (data/merchants.csv): an exact match on the cleaned name, or a
     prefix alias like "Amazon*" that matches any name starting with that word.
  3. optional fuzzy match with rapidfuzz for typos, only when it is installed.
Anything not found stays as the cleaned name. Aliases are written by hand.
"""
import csv
import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from pydantic import ValidationError

from .masking import PERSON_TOKEN
from .schema import Transaction

AMOUNT = r"(?:\b(?:Rs\.?|INR)|₹)\s?(?P<amount>\d[\d,]*(?:\.\d+)?)"
BARE_AMOUNT = r"(?P<amount>\d[\d,]*(?:\.\d+)?)"
DATE = r"(?P<date>\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{1,2}[- ]?[A-Za-z]{3}[- ]?\d{2,4})"

MONTHS = {m: i for i, m in enumerate(
    ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), start=1)}
_NUMERIC_DATE = re.compile(r"(\d{1,2})[-/](\d{1,2})[-/](\d{4}|\d{2})")
_NAMED_DATE = re.compile(r"(\d{1,2})[- ]?([A-Za-z]{3})[- ]?(\d{4}|\d{2})")
# no commas, Indian grouping (last group 3, earlier groups 2), or Western grouping (groups of 3)
_AMOUNT_TEXT = re.compile(r"(?:\d+|\d{1,2}(?:,\d{2})*,\d{3}|\d{1,3}(?:,\d{3})+)(?:\.\d+)?")

MERCHANTS_CSV = Path(__file__).resolve().parents[2] / "data" / "merchants.csv"
FUZZY_CUTOFF = 90  # rapidfuzz ratio, 0-100. A starting guess, not tuned on any data.
GATEWAYS = frozenset({"paytm", "pyu", "raz", "rzp", "payu", "billdesk", "ccav", "phonepe", "gpay"})
_CHANNEL_PREFIX = re.compile(r"^(?:upi|pos|ecom|imps|neft)[-/ ]+(?=\S)", re.I)
_LEGAL_SUFFIX = re.compile(r"(?:[\s,]+(?:pvt\.?|private|ltd\.?|limited|llp|inc\.?))+$", re.I)

Pattern = tuple[str, re.Pattern[str]]


def parse_amount(text: str) -> Decimal | None:
    """'1,25,000.50' -> Decimal('125000.50'). None if it is not a well-formed number."""
    text = text.strip().rstrip(",")
    if not _AMOUNT_TEXT.fullmatch(text):
        return None
    return Decimal(text.replace(",", ""))


def parse_date(text: str) -> date | None:
    text = text.strip()
    if m := _NUMERIC_DATE.fullmatch(text):
        day, month, year = int(m[1]), int(m[2]), int(m[3])
    elif (m := _NAMED_DATE.fullmatch(text)) and m[2].title() in MONTHS:
        day, month, year = int(m[1]), MONTHS[m[2].title()], int(m[3])
    else:
        return None
    if year < 100:
        year += 2000
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _title(name: str) -> str:
    return " ".join(w.capitalize() for w in name.lower().split())


def clean_merchant(raw: str | None) -> str | None:
    if not raw:
        return None
    if PERSON_TOKEN in raw:
        return PERSON_TOKEN
    if "@" in raw:
        local = raw.split("@")[0]
        word = re.sub(r"\d+$", "", re.split(r"[._-]", local)[0]) or local
        return word.capitalize()
    parts = raw.split("*")  # SWIGGY*ORD123 has noise after the star, PAYTM*SWIGGY has a gateway before it
    if len(parts) > 1 and parts[0].strip().lower() in GATEWAYS:
        parts = parts[1:]
    name = _CHANNEL_PREFIX.sub("", " ".join(parts[0].split()))
    name = _LEGAL_SUFFIX.sub("", name).strip(" .,-_/")
    if not name:
        return None
    return _title(name) if name.isupper() else name


def merchant_key(text: str) -> str:
    """Lowercase letters and digits only. Two names with the same key are the same merchant."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


@dataclass(frozen=True)
class MerchantTable:
    exact: dict[str, str]  # alias key -> canonical name
    prefix: dict[str, str]  # first-word key -> canonical name, from "Word*" aliases
    fuzzy_keys: tuple[str, ...]


@lru_cache(maxsize=4)
def load_merchants(path: Path = MERCHANTS_CSV) -> MerchantTable:
    """Read canonical,aliases rows. Aliases are separated by |, and Word* is a prefix alias.

    An alias that points at two different canonical names is an error.
    """
    exact: dict[str, str] = {}
    prefix: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            canon = row["canonical"].strip()
            for alias in [canon, *(a.strip() for a in row["aliases"].split("|") if a.strip())]:
                is_prefix = alias.endswith("*")
                name = clean_merchant(alias.rstrip("*"))
                key = merchant_key(name or "")
                if not key:
                    raise ValueError(f"{path.name}: alias {alias!r} is empty after cleaning")
                if is_prefix and (len(key) < 5 or " " in name):
                    raise ValueError(f"{path.name}: prefix alias {alias!r} must be one word of 5+ letters")
                target = prefix if is_prefix else exact
                if target.setdefault(key, canon) != canon:
                    raise ValueError(f"{path.name}: alias {alias!r} maps to both {target[key]!r} and {canon!r}")
    return MerchantTable(exact, prefix, tuple(sorted(k for k in exact if len(k) >= 5)))


def _fuzzy(key: str, candidates: tuple[str, ...]) -> str | None:
    if len(key) < 5:
        return None
    try:
        from rapidfuzz import fuzz, process
    except ImportError:
        return None
    hit = process.extractOne(key, candidates, scorer=fuzz.ratio, score_cutoff=FUZZY_CUTOFF)
    return hit[0] if hit else None


def normalize_merchant(raw: str | None, table: MerchantTable | None = None, fuzzy: bool = True) -> str | None:
    name = clean_merchant(raw)
    if name is None or name == PERSON_TOKEN:
        return name
    table = table or load_merchants()
    key = merchant_key(name)
    if key in table.exact:
        return table.exact[key]
    if (first := merchant_key(name.split()[0])) in table.prefix:
        return table.prefix[first]
    if fuzzy and (hit := _fuzzy(key, table.fuzzy_keys)):
        return table.exact[hit]
    return name


def rx(kind: str, template: str) -> Pattern:
    """Compile a parser pattern. <AMT>, <NOCUR> and <DATE> expand to the shared pieces."""
    body = template.replace("<AMT>", AMOUNT).replace("<NOCUR>", BARE_AMOUNT).replace("<DATE>", DATE)
    return kind, re.compile(body, re.I)


def build(bank: str, kind: str, g: dict[str, str | None]) -> Transaction | None:
    amount = parse_amount(g["amount"] or "")
    day = parse_date(g["date"] or "")
    if amount is None or day is None:
        return None
    raw = (g.get("merchant") or "").strip().rstrip(".,;") or None
    acct = g.get("acct")
    try:
        return Transaction(
            amount=amount,
            txn_type=kind,
            date=day,
            merchant_raw=raw,
            merchant=normalize_merchant(raw),
            upi_ref=g.get("ref"),
            account_last4=acct if acct and len(acct) == 4 else None,
            source_bank=bank,
        )
    except ValidationError:
        return None


def parse_with(bank: str, patterns: list[Pattern], text: str) -> Transaction | None:
    """First pattern that matches and builds a valid Transaction wins."""
    for kind, pat in patterns:
        if (m := pat.search(text)) and (txn := build(bank, kind, m.groupdict())):
            return txn
    return None


fuzzy_match = _fuzzy  # public name for the optional rapidfuzz lookup, shared with categorize.py
