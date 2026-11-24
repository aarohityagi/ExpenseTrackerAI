"""Paytm, PhonePe and Google Pay style messages. source_bank is the app, not a bank."""
from ..normalize import parse_with, rx
from ..schema import Transaction

NAME = r"(?P<merchant>.+?)"
WHO = r"(?P<merchant>[^\s()]+)"

APPS = [
    ("paytm", [
        rx("debit", r"Paid <AMT> to " + NAME + r" from Paytm Balance on <DATE>\. UPI Ref No: (?P<ref>\d+)"),
        rx("debit", r"<AMT> sent to " + WHO + r" via Paytm UPI on <DATE>\. Ref (?P<ref>\d+)"),
        rx("debit", r"<AMT> paid to " + NAME + r" using Paytm on <DATE>(?: UPI Ref (?P<ref>\d+))?"),
        rx("debit", r"You have paid <AMT> to " + NAME + r" via Paytm on <DATE>\. Txn ID (?P<ref>\d+)"),
        rx("credit", r"Received <AMT> in your Paytm Wallet from " + WHO + r" on <DATE>"),
    ]),
    ("phonepe", [
        rx("debit", r"Paid <AMT> to " + NAME + r" on <DATE>\.(?: Txn ID T\d+\.)? UPI Ref (?P<ref>\d+)"),
        rx("debit", r"<AMT> paid to " + NAME + r" on <DATE>\. UPI Ref (?P<ref>\d+)"),
        rx("debit", r"Paid <AMT> to " + NAME + r" via PhonePe on <DATE>"),
        rx("credit", r"Received <AMT> from " + WHO + r" on <DATE>\. UPI Ref (?P<ref>\d+)"),
    ]),
    ("gpay", [
        rx("debit", r"You paid <AMT> to " + NAME + r" on <DATE>\.(?: UPI transaction ID: (?P<ref>\d+))?"),
        rx("credit", r"You received <AMT> from " + WHO + r" on <DATE>\.(?: UPI transaction ID: (?P<ref>\d+))?"),
    ]),
]


def parse(text: str) -> Transaction | None:
    for app, patterns in APPS:
        if txn := parse_with(app, patterns, text):
            return txn
    return None
