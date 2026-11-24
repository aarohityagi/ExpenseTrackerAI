"""State Bank of India. Some SBI messages carry no bank name, so the patterns carry the shape."""
from ..normalize import parse_with, rx
from ..schema import Transaction

REF = r"(?:\s+Ref(?:no| No)? (?P<ref>\d+))?"

PATTERNS = [
    rx("debit", r"A/C [X*]*(?P<acct>\d+) debited by <NOCUR> on date <DATE> trf to (?P<merchant>.+?)" + REF + r"\.?\s*-SBI"),
    rx("debit", r"A/c no\. [X*]*(?P<acct>\d+) is debited by <AMT> on <DATE> -Transferred to (?P<merchant>.+?)\.?" + REF + r"\s*$"),
    rx("debit", r"<AMT> debited from A/c [X*]*(?P<acct>\d+) on <DATE> trf to (?P<merchant>.+?)" + REF + r"\s*-SBI"),
    rx("credit", r"A/C [X*]*(?P<acct>\d+) credited by <AMT> on <DATE> transfer from (?P<merchant>.+?)" + REF + r"\s*-SBI"),
    rx("credit", r"A/c [X*]*(?P<acct>\d+) has been credited with <AMT> on <DATE> received via UPI from (?P<merchant>[^\s()]+)" + REF),
]


def parse(text: str) -> Transaction | None:
    return parse_with("sbi", PATTERNS, text)
