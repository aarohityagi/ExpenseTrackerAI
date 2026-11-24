"""Generate the SYNTHETIC labeled dataset at data/labeled/synthetic.csv.

Every row comes from templates in this file, not from real bank messages
(the source column says synthetic). The templates follow the formats in
data/samples/, which were themselves written from memory, so parsers written
against the samples will score better here than on real SMS.

The three splits are defined here and nowhere else: train 50%, correction 25%,
test 25%. Synthetic rows are split per (bank, covered) group so every split
sees every bank. Real rows get a split from split_for_id.

Some templates are marked covered=False on purpose: other banks, Hinglish
wording, auto-debits and a foreign-currency card message. The regex parsers
are not supposed to handle them, so the LLM fallback has work to do. How many
messages the parsers actually miss is measured by a script in Phase 2.
"""
import argparse
import hashlib
import random
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tracker.masking import PERSON_TOKEN, mask  # noqa: E402
from tracker.schema import SPLITS, write_labeled  # noqa: E402

SEED = 42
N_MESSAGES = 300
SPLIT_EDGES = (("train", 0.50), ("correction", 0.75), ("test", 1.00))
FIRST_DAY = date(2026, 1, 1)
N_DAYS = 304  # 1 Jan to 31 Oct 2026

MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
DATE_STYLES = ("dmy2", "dmy4", "slash2", "mon2", "mon_compact", "mon4_space")
CENTS = (0, 0, 0, 0, 50, 50, 25, 75, 99, 10, 5)

# name shown in labels, vpa local part, category, low and high rupee amount
MERCHANTS = [
    ("Swiggy", "swiggy", "Food", 80, 900),
    ("Zomato", "zomato", "Food", 100, 1200),
    ("Blue Tokai Coffee", "bluetokai", "Food", 150, 700),
    ("Dominos", "dominos", "Food", 200, 1100),
    ("Uber", "uber", "Transport", 90, 900),
    ("Ola", "ola", "Transport", 60, 700),
    ("Rapido", "rapido", "Transport", 30, 300),
    ("IRCTC", "irctc", "Travel", 150, 4500),
    ("MakeMyTrip", "makemytrip", "Travel", 2000, 25000),
    ("Amazon", "amazon", "Shopping", 150, 12000),
    ("Flipkart", "flipkart", "Shopping", 200, 9000),
    ("Myntra", "myntra", "Shopping", 300, 6000),
    ("Croma", "croma", "Shopping", 1500, 60000),
    ("BigBasket", "bigbasket", "Groceries", 300, 4000),
    ("Zepto", "zepto", "Groceries", 100, 1500),
    ("Blinkit", "blinkit", "Groceries", 80, 1800),
    ("DMart", "dmart", "Groceries", 400, 5000),
    ("Airtel", "airtel", "Bills", 199, 1999),
    ("Jio", "jio", "Bills", 149, 999),
    ("Tata Power", "tatapower", "Bills", 300, 6000),
    ("Mahanagar Gas", "mahanagargas", "Bills", 300, 2500),
    ("Cred", "cred", "Bills", 1000, 60000),
    ("Bajaj Finance", "bajajfinance", "Bills", 2000, 20000),
    ("Netflix", "netflix", "Entertainment", 149, 649),
    ("Spotify", "spotify", "Entertainment", 59, 199),
    ("BookMyShow", "bookmyshow", "Entertainment", 250, 2500),
    ("PVR Cinemas", "pvrcinemas", "Entertainment", 200, 1800),
    ("Apollo Pharmacy", "apollopharmacy", "Health", 100, 3000),
    ("Practo", "practo", "Health", 300, 1500),
    ("1mg", "1mg", "Health", 100, 2500),
]
EMPLOYERS = [
    ("Infosys", "INFOSYS LTD"),
    ("TCS", "TATA CONSULTANCY SERVICES"),
    ("Wipro", "WIPRO LIMITED"),
    ("Zoho", "ZOHO CORPORATION PVT LTD"),
    ("Acme Tech", "ACME TECHNOLOGIES PVT LTD"),
]
FIRST = ("rahul", "priya", "amit", "neha", "karan", "anjali", "vikram", "sneha", "rohan", "divya", "arjun", "meera")
LAST = ("sharma", "verma", "iyer", "nair", "gupta", "reddy", "singh", "patel")
MERCHANT_HANDLES = ("icici", "okhdfcbank", "okaxis", "axisbank", "hdfcbank", "paytm", "ybl")
PERSON_HANDLES = ("oksbi", "okhdfcbank", "okicici", "okaxis", "ybl", "paytm", "ibl")


@dataclass(frozen=True)
class T:
    """One message template.

    parties: who the counterparty can be (merchant, person, employer). A person
    needs a {vpa} slot, an employer a {name} slot.
    amt: amount styles to pick from (plain, indian, int, indian_int, d1).
    covered: False for formats the regex parsers should not handle.
    """

    bank: str
    kind: str
    text: str
    cur: tuple[str, ...] = ("Rs.",)
    amt: tuple[str, ...] = ("plain",)
    date: tuple[str, ...] = ("dmy2",)
    parties: tuple[str, ...] = ("merchant",)
    acct_digits: int = 4
    covered: bool = True
    cats: tuple[str, ...] | None = None


TEMPLATES = [
    # HDFC
    T("hdfc", "debit", "{cur}{amt} debited from A/c XX{acct} on {date} to VPA {vpa} (UPI Ref {ref}). -HDFC Bank",
      cur=("Rs.", "Rs "), amt=("plain", "indian"), date=("dmy2", "dmy4"), parties=("merchant", "person")),
    T("hdfc", "debit", "{cur}{amt} debited from A/c XX{acct} on {date} to VPA {vpa}. -HDFC Bank",
      cur=("Rs.", "Rs "), amt=("plain", "int")),
    T("hdfc", "debit", "Sent {cur}{amt} From HDFC Bank A/C *{acct} To {name} On {date} Ref {ref} Not You? SMS BLOCK UPI to {phone}",
      date=("slash2",)),
    T("hdfc", "credit", "Received {cur}{amt} in your HDFC Bank A/c XX{acct} on {date} from VPA {vpa} (UPI Ref {ref})",
      cur=("Rs.", "Rs "), amt=("plain", "indian"), date=("dmy2", "dmy4"), parties=("person",)),
    T("hdfc", "credit", "{cur}{amt} credited to A/c XX{acct} on {date} by VPA {vpa} (UPI Ref {ref}). -HDFC Bank",
      amt=("plain", "indian"), parties=("person",)),
    T("hdfc", "credit", "{cur}{amt} credited to A/c XX{acct} on {date} by NEFT from {name}. Avl bal {cur}{bal}. -HDFC Bank",
      amt=("indian",), parties=("employer",)),
    T("hdfc", "debit", "Update: INR {amt} debited from HDFC Bank A/c XX{acct} on {date} at {name}. Avl bal INR {bal}",
      amt=("indian",), date=("dmy4",)),
    # SBI
    T("sbi", "debit", "Dear UPI user A/C X{acct} debited by {amt} on date {date} trf to {name} Refno {ref}. -SBI",
      amt=("d1",), date=("mon_compact",)),
    T("sbi", "debit", "Dear UPI user A/C X{acct} debited by {amt} on date {date} trf to {name}. -SBI",
      amt=("d1",), date=("mon_compact",)),
    T("sbi", "debit", "Your A/c no. XXXXXXX{acct} is debited by {cur}{amt} on {date} -Transferred to {name}. Ref No {ref}",
      amt=("indian",)),
    T("sbi", "credit", "Dear Customer, A/C X{acct} credited by {cur}{amt} on {date} transfer from {name} Ref No {ref} -SBI",
      amt=("indian",), date=("mon_compact",), parties=("employer",)),
    T("sbi", "credit", "Dear Customer, your A/c X{acct} has been credited with {cur}{amt} on {date} received via UPI from {vpa} Ref {ref} -SBI",
      amt=("plain", "indian"), parties=("person",)),
    T("sbi", "debit", "{cur}{amt} debited from A/c X{acct} on {date} trf to {name} Refno {ref} -SBI",
      cur=("Rs ",), amt=("int",)),
    # ICICI (account shown with three digits)
    T("icici", "debit", "ICICI Bank Acct XX{acct} debited for {cur}{amt} on {date}; {name} credited. UPI:{ref}. SMS BLOCK 123 to {phone}.",
      cur=("Rs ",), amt=("plain", "indian"), date=("mon2",), acct_digits=3),
    T("icici", "debit", "{cur}{amt} debited from ICICI Bank Acct XX{acct} on {date}; {name} credited. UPI:{ref}.",
      cur=("Rs ", "Rs. "), amt=("plain", "int"), date=("mon2",), acct_digits=3),
    T("icici", "debit", "ICICI Bank Acct XX{acct} debited for {cur}{amt} on {date}; {name} credited.",
      cur=("Rs ",), amt=("plain", "int"), date=("mon2",), acct_digits=3),
    T("icici", "credit", "ICICI Bank Account XX{acct} credited:{cur}{amt} on {date}. Info NEFT-{name}-SALARY. Available Bal {cur}{bal}.",
      cur=("Rs. ",), amt=("indian",), date=("mon2",), parties=("employer",), acct_digits=3),
    T("icici", "debit", "{cur}{amt} spent using ICICI Bank Card XX{acct} on {date} on {name}. Avl Limit: {cur}{bal}.",
      cur=("INR ",), amt=("indian",), date=("mon2",)),
    T("icici", "credit", "Dear Customer, {cur}{amt} has been received in your ICICI Bank Acct XX{acct} on {date} from {vpa}. UPI Ref {ref}",
      cur=("Rs ",), parties=("person",), acct_digits=3),
    # Axis
    T("axis", "debit", "{cur}{amt} debited A/c no. XX{acct} {date}, {time} UPI/P2M/{ref}/{name} SMS BLOCKUPI Cust ID to {phone}, if not you - Axis Bank",
      cur=("INR ",), amt=("plain", "indian"), date=("dmy2", "dmy4")),
    T("axis", "debit", "{cur}{amt} debited A/c no. XX{acct} {date}, {time} UPI/P2M/{ref}/{name} - Axis Bank",
      cur=("INR ",), amt=("plain", "indian")),
    T("axis", "credit", "{cur}{amt} credited to A/c no. XX{acct} on {date} UPI/P2A/{ref}/{vpa} -Axis Bank",
      cur=("INR ",), amt=("plain", "indian"), parties=("person",)),
    T("axis", "debit", "Spent {cur}{amt} Axis Bank Card no. XX{acct} {date} {time} IST at {name}. Avl Limit {cur}{bal}. -Axis Bank",
      cur=("Rs ",), amt=("int",)),
    T("axis", "credit", "{cur}{amt} credited A/c no. XX{acct} {date} NEFT/{name}/SALARY -Axis Bank",
      cur=("INR ",), amt=("indian",), parties=("employer",)),
    # Paytm
    T("paytm", "debit", "Paid {cur}{amt} to {name} from Paytm Balance on {date}. UPI Ref No: {ref}. Check balance on Paytm app.",
      cur=("Rs.", "Rs "), amt=("int", "plain"), date=("dmy4",)),
    T("paytm", "debit", "{cur}{amt} sent to {vpa} via Paytm UPI on {date}. Ref {ref}.",
      cur=("Rs ",), amt=("indian", "int"), date=("dmy4",), parties=("merchant", "person")),
    T("paytm", "credit", "Received {cur}{amt} in your Paytm Wallet from {vpa} on {date}.",
      cur=("Rs ",), amt=("plain", "int"), date=("dmy4",), parties=("person",)),
    T("paytm", "debit", "You have paid {cur}{amt} to {name} via Paytm on {date}. Txn ID {ref}",
      cur=("Rs. ",), amt=("indian",), date=("dmy4",)),
    # PhonePe
    T("phonepe", "debit", "Paid {cur}{amt} to {name} on {date}. Txn ID {txn}. UPI Ref {ref}. -PhonePe",
      cur=("₹",), amt=("plain", "indian"), date=("dmy4",)),
    T("phonepe", "credit", "Received {cur}{amt} from {vpa} on {date}. UPI Ref {ref}. -PhonePe",
      cur=("₹",), amt=("indian", "int"), date=("dmy4",), parties=("person",)),
    T("phonepe", "debit", "{cur}{amt} paid to {name} on {date}. UPI Ref {ref}",
      cur=("₹",), amt=("int", "indian"), date=("dmy4",)),
    T("phonepe", "debit", "Paid {cur}{amt} to {name} via PhonePe on {date}",
      cur=("₹",), amt=("indian",), date=("dmy4",)),
    # Google Pay
    T("gpay", "debit", "You paid {cur}{amt} to {name} on {date}. UPI transaction ID: {ref}. -Google Pay",
      cur=("₹",), amt=("plain", "indian", "int"), date=("mon4_space",)),
    T("gpay", "credit", "You received {cur}{amt} from {vpa} on {date}. UPI transaction ID: {ref}",
      cur=("₹",), amt=("indian", "int"), date=("mon4_space",), parties=("person",)),
    T("gpay", "debit", "You paid {cur}{amt} to {name} on {date}.",
      cur=("Rs.", "INR "), amt=("int", "plain"), date=("mon4_space",)),
    # Not covered by the regex parsers on purpose
    T("hdfc", "debit", "Aapke A/c XX{acct} se {cur}{amt} kate gaye on {date} {name} ko. Ref {ref} -HDFC Bank",
      amt=("plain", "int"), covered=False),
    T("hdfc", "debit", "Auto-debit of {cur}{amt} for {name} processed on {date} from A/c ending {acct}. Ensure sufficient balance.",
      amt=("indian",), cats=("Bills",), covered=False),
    T("hdfc", "debit", "USD {usd} spent on Card XX{acct} at {name} on {date}. Equivalent INR {amt}. -HDFC Bank",
      amt=("indian",), cats=("Entertainment", "Shopping"), covered=False),
    T("kotak", "debit", "Sent {cur}{amt} from Kotak Bank AC X{acct} to {vpa} on {date}.UPI Ref {ref}.",
      amt=("plain", "indian"), parties=("merchant", "person"), covered=False),
    T("pnb", "debit", "A/c {acct} debited INR {amt} on {date} {time} by UPI/{ref}/{name} Bal INR {bal} -PNB",
      amt=("indian",), date=("dmy4",), covered=False),
    T("yes", "debit", "Txn of {cur}{amt} done on Yes Bank card ending {acct} at {name} on {date}.",
      cur=("INR ", "Rs "), amt=("indian",), covered=False),
]


def split_for_fraction(frac: float) -> str:
    for name, edge in SPLIT_EDGES:
        if frac < edge:
            return name
    return SPLIT_EDGES[-1][0]


def split_for_id(msg_id: str) -> str:
    """Split for a real message: a seeded hash of its id, so it never moves."""
    h = int(hashlib.sha256(f"{SEED}:{msg_id}".encode()).hexdigest(), 16) % 10_000
    return split_for_fraction(h / 10_000)


def group_indian(n: int) -> str:
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join([*parts, tail])


def fmt_amount(paise: int, style: str) -> str:
    rupees, cents = divmod(paise, 100)
    if style == "plain":
        return f"{rupees}.{cents:02d}"
    if style == "indian":
        return f"{group_indian(rupees)}.{cents:02d}"
    if style == "int":
        return str(rupees)
    if style == "indian_int":
        return group_indian(rupees)
    if style == "d1":
        return f"{rupees}.{cents // 10}"
    raise ValueError(style)


def fmt_date(d: date, style: str) -> str:
    mon = MONTHS[d.month - 1]
    return {
        "dmy2": f"{d.day:02d}-{d.month:02d}-{d:%y}",
        "dmy4": f"{d.day:02d}-{d.month:02d}-{d.year}",
        "slash2": f"{d.day:02d}/{d.month:02d}/{d:%y}",
        "mon2": f"{d.day:02d}-{mon}-{d:%y}",
        "mon_compact": f"{d.day:02d}{mon}{d:%y}",
        "mon4_space": f"{d.day:02d} {mon} {d.year}",
    }[style]


def name_text(rng: random.Random, name: str) -> str:
    style = rng.choice(("upper", "upper", "title", "noisy"))
    if style == "title":
        return name
    if style == "noisy":
        return f"{name.upper()}*{rng.randint(1000, 99999)}"
    return name.upper()


def person_vpa(rng: random.Random) -> str:
    first, last = rng.choice(FIRST), rng.choice(LAST)
    form = rng.choice(("dot", "digits", "phone"))
    if form == "dot":
        local = f"{first}.{last}"
    elif form == "digits":
        local = f"{first}{rng.randint(10, 99)}"
    else:
        local = f"{rng.choice('6789')}{rng.randint(0, 999_999_999):09d}"
    return f"{local}@{rng.choice(PERSON_HANDLES)}"


def make_row(rng: random.Random, t: T, n: int) -> dict[str, str]:
    party = rng.choice(t.parties)
    if party == "merchant":
        pool = [m for m in MERCHANTS if t.cats is None or m[2] in t.cats]
        name, local, category, lo, hi = rng.choice(pool)
        label, shown = name, name_text(rng, name)
        vpa = f"{local}@{rng.choice(MERCHANT_HANDLES)}"
    elif party == "person":
        lo, hi, category = 50, 25_000, ""
        label, shown, vpa = PERSON_TOKEN, "", person_vpa(rng)
    else:
        label, shown = rng.choice(EMPLOYERS)
        lo, hi, category, vpa = 25_000, 250_000, "Income", ""

    style = rng.choice(t.amt)
    rupees = max(1, int(rng.triangular(lo, hi, lo + (hi - lo) * 0.2)))
    cents = 0 if style in ("int", "indian_int") else rng.choice(CENTS)
    if style == "d1":
        cents = cents // 10 * 10
    paise = rupees * 100 + cents
    bal_paise = rng.randint(2_000, 300_000) * 100 + rng.choice(CENTS)

    day = FIRST_DAY + timedelta(days=rng.randrange(N_DAYS))
    ref = str(rng.randint(10**11, 10**12 - 1))
    fields = {
        "cur": rng.choice(t.cur),
        "amt": fmt_amount(paise, style),
        "bal": fmt_amount(bal_paise, "indian_int" if style == "int" else "indian"),
        "date": fmt_date(day, rng.choice(t.date)),
        "time": f"{rng.randrange(24):02d}:{rng.randrange(60):02d}:{rng.randrange(60):02d}",
        "acct": str(rng.randint(10 ** (t.acct_digits - 1), 10**t.acct_digits - 1)),
        "ref": ref,
        "txn": f"T{day:%y%m%d}{rng.randrange(2400):04d}{rng.randrange(10**12):012d}",
        "usd": f"{rng.uniform(2, 40):.2f}",
        "phone": "+919999999999",
        "name": shown,
        "vpa": vpa,
    }
    return {
        "id": f"syn-{n:04d}",
        "message": mask(t.text.format(**fields)),
        "bank": t.bank,
        "amount": f"{paise // 100}.{paise % 100:02d}",
        "txn_type": t.kind,
        "date": day.isoformat(),
        "merchant": label,
        "upi_ref": ref if "{ref}" in t.text else "",
        "category": category,
        "source": "synthetic",
        "split": "",
    }


def assign_splits(rng: random.Random, rows: list[dict[str, str]], templates: list[T]) -> None:
    groups: dict[tuple[str, bool], list[int]] = {}
    for i, t in enumerate(templates):
        groups.setdefault((t.bank, t.covered), []).append(i)
    for key in sorted(groups):
        idxs = groups[key]
        rng.shuffle(idxs)
        for pos, i in enumerate(idxs):
            rows[i]["split"] = split_for_fraction((pos + 0.5) / len(idxs))


def generate(seed: int = SEED, n: int = N_MESSAGES) -> tuple[list[dict[str, str]], int]:
    """Return the rows and how many came from templates the parsers should not cover."""
    rng = random.Random(seed)
    picks = rng.choices(TEMPLATES, weights=[2 if t.covered else 1 for t in TEMPLATES], k=n)
    rows = [make_row(rng, t, i + 1) for i, t in enumerate(picks)]
    assign_splits(rng, rows, picks)
    return rows, sum(not t.covered for t in picks)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the synthetic labeled dataset.")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "labeled" / "synthetic.csv")
    args = ap.parse_args()

    rows, uncovered = generate()
    write_labeled(args.out, rows)

    by_split = Counter(r["split"] for r in rows)
    print(f"wrote {args.out}: {len(rows)} rows, source=synthetic (not real messages)")
    print("split counts: " + ", ".join(f"{s}={by_split[s]}" for s in SPLITS))
    by_bank = Counter((r["bank"], r["split"]) for r in rows)
    for bank in sorted({r["bank"] for r in rows}):
        print(f"  {bank:8s}" + "".join(f"{s}={by_bank[(bank, s)]:<4d}" for s in SPLITS))
    print(f"rows from templates the regex parsers should not cover: {uncovered}")


if __name__ == "__main__":
    main()
