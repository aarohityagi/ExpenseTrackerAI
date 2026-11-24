"""HDFC Bank. The text must say "HDFC Bank"; the formats follow data/samples/."""
from ..normalize import parse_with, rx
from ..schema import Transaction

VPA = r"(?P<merchant>[^\s()]+)(?:\s*\(UPI Ref (?P<ref>\d+)\))?"

PATTERNS = [
    rx("debit", r"<AMT> debited from A/c [X*]*(?P<acct>\d+) on <DATE> to VPA " + VPA),
    rx("debit", r"Sent <AMT> From HDFC Bank A/C [X*]*(?P<acct>\d+) To (?P<merchant>.+?) On <DATE> Ref (?P<ref>\d+)"),
    rx("debit", r"<AMT> debited from HDFC Bank A/c [X*]*(?P<acct>\d+) on <DATE> at (?P<merchant>.+?)\. Avl bal"),
    rx("credit", r"Received <AMT> in your HDFC Bank A/c [X*]*(?P<acct>\d+) on <DATE> from VPA " + VPA),
    rx("credit", r"<AMT> credited to A/c [X*]*(?P<acct>\d+) on <DATE> by VPA " + VPA),
    rx("credit", r"<AMT> credited to A/c [X*]*(?P<acct>\d+) on <DATE> by NEFT from (?P<merchant>.+?)\. Avl bal"),
]


def parse(text: str) -> Transaction | None:
    if "hdfc bank" not in text.lower():
        return None
    return parse_with("hdfc", PATTERNS, text)
