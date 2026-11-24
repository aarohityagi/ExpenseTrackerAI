"""PII masking. Runs before storage and before any external call.

What gets masked:
  - mobile numbers (10 digits, optional +91 / 91- / 0 prefix)        -> <PHONE>
  - account and card numbers after a/c, a.c., ac, acc, acct, account or card,
    keeping the last four digits                                     -> XX1234
  - UPI IDs of private individuals                                   -> <UPI_PERSON>

Merchant handles such as swiggy@icici are kept. Telling a person from a
merchant is a heuristic: a handle is a merchant if its first word is in
MERCHANT_WORDS, or it has a QR/business shape (paytmqr..., gpay-<digits>,
an okbiz* handle). Everything else is treated as a person. When unsure the
handle is masked, so a rare unknown merchant loses its name instead of a
person's ID leaking.

What the LLM sees: only the masked message body. It sees the amount, date,
bank, merchant handles, the last four account digits and UPI reference
numbers. It never sees phone numbers, full account numbers or personal UPI
IDs. When the counterparty is a masked person, the merchant it extracts may
legitimately be <UPI_PERSON>. That is not an error: the categorizer treats it
as an unknown merchant (see is_unknown_merchant) and does not guess a category.

Known gaps:
  - Personal names in free text ("Sent Rs.500 To RAHUL SHARMA") are not masked.
  - A phone number written as 91XXXXXXXXXX with no plus or separator is not
    masked, because it cannot be told apart from a 12-digit UPI reference.
  - A 10-digit number right after a ref/utr/txn/id label is kept, as it is a
    reference and not a phone.
"""
import re

PERSON_TOKEN = "<UPI_PERSON>"
PHONE_TOKEN = "<PHONE>"

MERCHANT_WORDS = frozenset(
    """
    swiggy zomato dominos mcdonalds starbucks bluetokai
    uber ola rapido irctc makemytrip redbus indigo airindia
    amazon flipkart myntra ajio nykaa meesho croma lenskart
    bigbasket zepto blinkit dmart grofers
    airtel jio tatapower mahanagargas bses bescom tatasky
    cred bajajfinance hdfclife lic paytm phonepe googleplay
    netflix spotify hotstar bookmyshow pvrcinemas
    apollopharmacy practo 1mg pharmeasy
    """.split()
)

_UPI_ID = re.compile(
    r"(?<![\w.@-])([A-Za-z0-9][A-Za-z0-9._-]{1,63})@([A-Za-z][A-Za-z0-9]{1,31})(?![\w@]|\.[A-Za-z])"
)
_MERCHANT_SHAPE = re.compile(r"(?:paytmqr|q\d{6,}|gpay-\d|bharatpe|razorpay|payu|merchant)", re.I)
_ACCOUNT = re.compile(
    r"(?P<kw>\b(?:account|a/c|a\.c\.?|acct|acc|ac|card)(?:\s*(?:no\.?|number|#))?[\s:.\-]*)(?P<num>\d{5,19})(?!\d)",
    re.I,
)
_PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?|91[ -]|0)?[6-9]\d{4}[ -]?\d{5}(?!\d|[.,]\d)")
_REF_LABEL = re.compile(r"\b(?:ref|rrn|utr|txn|id)\w*[\s:.#-]*$", re.I)


def _is_merchant(local: str, handle: str) -> bool:
    low = local.lower()
    if handle.lower().startswith("okbiz") or _MERCHANT_SHAPE.match(low):
        return True
    if sum(c.isdigit() for c in low) >= 8:
        return False
    first = re.sub(r"\d+$", "", re.split(r"[._-]", low)[0])
    return first in MERCHANT_WORDS


def _upi(m: re.Match[str]) -> str:
    return m.group(0) if _is_merchant(m.group(1), m.group(2)) else PERSON_TOKEN


def _account(m: re.Match[str]) -> str:
    return m.group("kw") + "XX" + m.group("num")[-4:]


def _phone(m: re.Match[str]) -> str:
    before = m.string[max(0, m.start() - 16) : m.start()]
    return m.group(0) if _REF_LABEL.search(before) else PHONE_TOKEN


def mask(text: str) -> str:
    """Mask personal data in one message. Safe to apply twice."""
    text = _UPI_ID.sub(_upi, text)
    text = _ACCOUNT.sub(_account, text)
    return _PHONE.sub(_phone, text)


def is_unknown_merchant(merchant: str | None) -> bool:
    """True when there is no usable merchant: empty, or a masked person."""
    return not merchant or PERSON_TOKEN in merchant
