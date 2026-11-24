"""Axis Bank. The text must say "Axis Bank" (with the space; a VPA like uber@axisbank does not count)."""
from ..normalize import parse_with, rx
from ..schema import Transaction

UPI_TAIL = r"UPI/P2[MAP]/(?P<ref>\d+)/(?P<merchant>.+?)(?=\s+SMS BLOCKUPI|\s*-\s*Axis Bank|$)"

PATTERNS = [
    rx("debit", r"<AMT> debited A/c no\. [X*]*(?P<acct>\d+) <DATE>,?\s+(?:\d\d:\d\d:\d\d\s+)?" + UPI_TAIL),
    rx("debit", r"Spent <AMT> Axis Bank Card no\. [X*]*(?P<acct>\d+) <DATE>\s+\d\d:\d\d:\d\d IST at (?P<merchant>.+?)\. Avl Limit"),
    rx("credit", r"<AMT> credited to A/c no\. [X*]*(?P<acct>\d+) on <DATE> " + UPI_TAIL),
    rx("credit", r"<AMT> credited A/c no\. [X*]*(?P<acct>\d+) <DATE> NEFT/(?P<merchant>[^/]+)/"),
]


def parse(text: str) -> Transaction | None:
    if "axis bank" not in text.lower():
        return None
    return parse_with("axis", PATTERNS, text)
