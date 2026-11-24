import datetime as dt
import sys
from decimal import Decimal

import make_synthetic as ms
import pytest

from tracker.masking import PERSON_TOKEN
from tracker.normalize import (
    clean_merchant, load_merchants, normalize_merchant, parse_amount, parse_date,
)

# amounts

@pytest.mark.parametrize(
    "text, want",
    [
        ("1,25,000.50", "125000.50"),  # lakh
        ("12,50,000.00", "1250000.00"),
        ("1,00,00,000", "10000000"),  # crore
        ("12,345", "12345"),
        ("1,000", "1000"),
    ],
)
def test_indian_grouping(text, want):
    assert parse_amount(text) == Decimal(want)


@pytest.mark.parametrize("text, want", [("100,000", "100000"), ("1,234,567.89", "1234567.89")])
def test_western_grouping_is_accepted_too(text, want):
    assert parse_amount(text) == Decimal(want)


@pytest.mark.parametrize("text, want", [("450", "450"), ("450.00", "450.00"), ("75.0", "75.0"), ("0.50", "0.50")])
def test_amounts_without_grouping(text, want):
    assert parse_amount(text) == Decimal(want)


def test_trailing_comma_and_spaces_are_tolerated():
    assert parse_amount(" 450, ") == Decimal("450")


@pytest.mark.parametrize("text", ["1,2,3", "12,34", "1,2345", ",500", "1,25,00", "12,345,67", "1.5.5", "abc", "", "Rs 450"])
def test_malformed_amounts_are_rejected(text):
    assert parse_amount(text) is None


# dates

def test_ambiguous_date_is_5_november_not_11_may():
    assert parse_date("05-11-26") == dt.date(2026, 11, 5)


@pytest.mark.parametrize(
    "text",
    ["05-11-26", "05-11-2026", "05/11/26", "5-11-2026", "05Nov26", "05-Nov-26", "05 Nov 2026", "05NOV26"],
)
def test_same_day_in_every_supported_format(text):
    assert parse_date(text) == dt.date(2026, 11, 5)


def test_day_first_is_never_swapped():
    assert parse_date("13-11-26") == dt.date(2026, 11, 13)
    assert parse_date("11-13-26") is None  # month 13 does not exist, so no MM-DD fallback


def test_two_digit_years_are_20yy():
    assert parse_date("01-01-00") == dt.date(2000, 1, 1)
    assert parse_date("31-12-99") == dt.date(2099, 12, 31)


@pytest.mark.parametrize("text", ["31-02-26", "00-11-26", "05-Foo-26", "2026-11-05", "", "05-11"])
def test_bad_dates_are_rejected(text):
    assert parse_date(text) is None


# merchant cleaning

@pytest.mark.parametrize(
    "raw, want",
    [
        ("SWIGGY*ORD123", "Swiggy"),  # noise after the star
        ("FOO*BAR", "Foo"),
        ("PAYTM*SWIGGY", "Swiggy"),  # gateway before the star
        ("PYU*Zomato", "Zomato"),
        ("PAYTM*SWIGGY*ORD123", "Swiggy"),  # both
        ("UPI-SWIGGY", "Swiggy"),  # channel prefix
        ("POS AMAZON", "Amazon"),
        ("ACME TECHNOLOGIES PVT LTD", "Acme Technologies"),  # legal suffixes
        ("Acme Technologies Private Limited", "Acme Technologies"),
        ("Acme Technologies Pvt. Ltd.", "Acme Technologies"),
        ("INFOSYS LTD", "Infosys"),
        ("swiggy@icici", "Swiggy"),  # a VPA becomes its first word
        ("swiggy.order@icici", "Swiggy"),
        ("zomato12@okaxis", "Zomato"),
        ("  BLUE   TOKAI  COFFEE ", "Blue Tokai Coffee"),  # spaces collapsed
        ("-- Zepto --", "Zepto"),  # edge punctuation trimmed
        ("BLUE TOKAI COFFEE", "Blue Tokai Coffee"),  # all caps becomes title case
        ("PhonePe Store", "PhonePe Store"),  # mixed case is left alone
        ("1MG", "1mg"),
    ],
)
def test_clean_merchant_rules(raw, want):
    assert clean_merchant(raw) == want


def test_masked_person_passes_through_unchanged():
    assert clean_merchant(PERSON_TOKEN) == PERSON_TOKEN
    assert normalize_merchant(PERSON_TOKEN) == PERSON_TOKEN


@pytest.mark.parametrize("raw", ["", None, "   ", "PAYTM*", "*"])
def test_nothing_left_after_cleaning_is_none(raw):
    assert clean_merchant(raw) is None
    assert normalize_merchant(raw) is None


# canonical names

@pytest.mark.parametrize(
    "raw, want",
    [
        ("AMAZON PAY INDIA", "Amazon"),  # prefix alias
        ("Amazon Prime Video", "Amazon"),
        ("DOMINO'S PIZZA", "Dominos"),  # punctuation ignored in the key
        ("Ola Cabs", "Ola"),  # exact alias
        ("TATA CONSULTANCY SERVICES LIMITED", "TCS"),  # legal suffix, then exact alias
        ("ACME TECHNOLOGIES PVT LTD", "Acme Tech"),
        ("tatapower@paytm", "Tata Power"),  # VPA, then canonical
        ("cred.club@axisb", "Cred"),
        ("PAYTM*ZOMATO", "Zomato"),
        ("BHARTI AIRTEL LIMITED", "Airtel"),
        ("irctc", "IRCTC"),  # acronym restored
    ],
)
def test_canonical_names(raw, want):
    assert normalize_merchant(raw) == want


@pytest.mark.parametrize("raw, want", [("OLA ELECTRIC", "Ola Electric"), ("JioMart", "JioMart"), ("Uber Eats", "Uber Eats")])
def test_short_names_match_exactly_only(raw, want):
    # Ola, Jio and Uber are too short to be prefix aliases: Ola Electric is not Ola
    assert normalize_merchant(raw) == want


def test_a_brand_word_shared_by_two_merchants_is_not_guessed():
    assert normalize_merchant("Apollo Pharmacy") == "Apollo Pharmacy"
    assert normalize_merchant("Apollo Hospitals") == "Apollo Hospitals"
    assert normalize_merchant("Apollo Clinic") == "Apollo Clinic"


def test_unknown_merchant_keeps_its_cleaned_name():
    assert normalize_merchant("ABC REALTY") == "Abc Realty"


@pytest.mark.parametrize("shape", ["{name}", "{upper}", "{upper}*4821", "{local}@icici", "PAYTM*{upper}"])
@pytest.mark.parametrize("name, local", [(m[0], m[1]) for m in ms.MERCHANTS], ids=[m[0] for m in ms.MERCHANTS])
def test_every_generator_merchant_normalizes_to_its_label_from_every_shape(name, local, shape):
    raw = shape.format(name=name, upper=name.upper(), local=local)
    assert normalize_merchant(raw) == name


@pytest.mark.parametrize("label, shown", ms.EMPLOYERS)
def test_every_employer_normalizes_to_its_label(label, shown):
    assert normalize_merchant(shown) == label


# the alias table

def test_shipped_table_loads_and_each_canonical_name_maps_to_itself():
    table = load_merchants()
    canon = set(table.exact.values())
    assert len(canon) >= 30
    for name in canon:
        assert normalize_merchant(name, fuzzy=False) == name


def write_table(tmp_path, body):
    path = tmp_path / "merchants.csv"
    path.write_text("canonical,aliases\n" + body)
    return path


def test_alias_pointing_at_two_merchants_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="maps to both"):
        load_merchants(write_table(tmp_path, "Alpha,Shared Name\nBeta,Shared Name\n"))


@pytest.mark.parametrize("alias", ["Ola*", "Two Words*"])
def test_prefix_alias_must_be_one_word_of_five_letters(tmp_path, alias):
    with pytest.raises(ValueError, match="prefix alias"):
        load_merchants(write_table(tmp_path, f"Alpha,{alias}\n"))


def test_custom_table_is_used(tmp_path):
    table = load_merchants(write_table(tmp_path, "Chai Point,Chaipoint*|Chai Pt\n"))
    assert normalize_merchant("CHAIPOINT KORAMANGALA", table) == "Chai Point"
    assert normalize_merchant("Chai Pt", table) == "Chai Point"
    assert normalize_merchant("Swiggy", table) == "Swiggy"  # not in this table, so just cleaned


# fuzzy tier (rapidfuzz is optional)

def test_without_rapidfuzz_a_typo_is_left_alone(monkeypatch):
    monkeypatch.setitem(sys.modules, "rapidfuzz", None)
    assert normalize_merchant("SWIGY") == "Swigy"


@pytest.fixture
def rapidfuzz():
    return pytest.importorskip("rapidfuzz")


def test_fuzzy_fixes_a_typo(rapidfuzz):
    assert normalize_merchant("SWIGY") == "Swiggy"
    assert normalize_merchant("ZOMATTO") == "Zomato"


def test_fuzzy_can_be_turned_off(rapidfuzz):
    assert normalize_merchant("SWIGY", fuzzy=False) == "Swigy"


def test_fuzzy_leaves_short_and_unrelated_names_alone(rapidfuzz):
    assert normalize_merchant("OLX") == "Olx"
    assert normalize_merchant("KROGER FOODS") == "Kroger Foods"
