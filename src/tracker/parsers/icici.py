"""ICICI Bank. The account is shown with three digits (XX123), so account_last4 stays None there."""
from ..normalize import parse_with, rx
from ..schema import Transaction

UPI = r"(?:\s*UPI:(?P<ref>\d+)\.?)?"

PATTERNS = [
    rx("debit", r"ICICI Bank Acct [X*]*(?P<acct>\d+) debited for <AMT> on <DATE>; (?P<merchant>.+?) credited\." + UPI),
    rx("debit", r"<AMT> debited from ICICI Bank Acct [X*]*(?P<acct>\d+) on <DATE>; (?P<merchant>.+?) credited\." + UPI),
    rx("debit", r"<AMT> spent using ICICI Bank Card [X*]*(?P<acct>\d+) on <DATE> on (?P<merchant>.+?)\. Avl Limit"),
    rx("credit", r"ICICI Bank Account [X*]*(?P<acct>\d+) credited:\s*<AMT> on <DATE>\. Info NEFT-(?P<merchant>[^-]+)-"),
    rx("credit", r"<AMT> has been received in your ICICI Bank Acct [X*]*(?P<acct>\d+) on <DATE> from (?P<merchant>.+?)\. UPI Ref (?P<ref>\d+)"),
]


def parse(text: str) -> Transaction | None:
    if "icici bank" not in text.lower():
        return None
    return parse_with("icici", PATTERNS, text)
