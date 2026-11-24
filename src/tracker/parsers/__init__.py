"""Tries each parser in order and records which one matched."""
from typing import NamedTuple

from ..masking import mask
from ..schema import Transaction
from . import axis, generic_upi, hdfc, icici, sbi

PARSERS = (
    ("hdfc", hdfc.parse),
    ("sbi", sbi.parse),
    ("icici", icici.parse),
    ("axis", axis.parse),
    ("generic_upi", generic_upi.parse),
)


class ParseResult(NamedTuple):
    txn: Transaction | None
    parser: str | None


def parse_message(text: str) -> ParseResult:
    """Mask the text, then return the first parser's Transaction and that parser's name.

    (None, None) means no parser handled the message; the LLM fallback is for those.
    """
    text = mask(text)
    for name, parse in PARSERS:
        if txn := parse(text):
            return ParseResult(txn, name)
    return ParseResult(None, None)
