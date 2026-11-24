import pytest

from tracker.masking import PERSON_TOKEN, PHONE_TOKEN, is_unknown_merchant, mask


@pytest.mark.parametrize(
    "raw",
    ["9876543210", "+91 9876543210", "+91-9876543210", "+919876543210", "09876543210", "98765 43210", "91-9876543210"],
)
def test_phone_formats_are_masked(raw):
    assert mask(f"Call {raw} now") == f"Call {PHONE_TOKEN} now"


def test_phone_after_paid_is_masked():
    assert mask("paid 9876543210") == f"paid {PHONE_TOKEN}"


@pytest.mark.parametrize(
    "text",
    [
        "UPI Ref 631234567890",  # 12-digit reference is not a phone
        "Refno 9876543210",  # 10-digit number behind a ref label is a reference
        "Call 5876543210",  # mobile numbers start with 6-9
        "toll free 1800111109",
    ],
)
def test_non_phones_are_kept(text):
    assert mask(text) == text


@pytest.mark.parametrize(
    "raw, masked",
    [
        ("A/c 12345678901234", "A/c XX1234"),
        ("a/c no. 50100123456789", "a/c no. XX6789"),
        ("Account Number: 123456789", "Account Number: XX6789"),
        ("Card no. 4111111111111111", "Card no. XX1111"),
        ("Kotak Bank AC 5010012345678", "Kotak Bank AC XX5678"),  # Kotak writes AC, not A/c
        ("A.C. 5010012345678", "A.C. XX5678"),
        ("Acc No 5010012345678", "Acc No XX5678"),
    ],
)
def test_long_account_numbers_keep_last_four(raw, masked):
    assert mask(raw) == masked


@pytest.mark.parametrize("text", ["A/c XX1234", "A/c *1234", "A/C X1234", "A/c no. XXXXXXX1234", "Acct 1234"])
def test_already_masked_or_short_accounts_are_kept(text):
    assert mask(text) == text


@pytest.mark.parametrize(
    "vpa",
    ["rahul.sharma@oksbi", "9876543210@ybl", "amit92@okhdfcbank", "olamide@oksbi"],
)
def test_personal_upi_ids_are_masked(vpa):
    assert mask(f"to VPA {vpa} (UPI Ref 631234567890)") == f"to VPA {PERSON_TOKEN} (UPI Ref 631234567890)"


@pytest.mark.parametrize(
    "vpa",
    ["swiggy@icici", "cred.club@axisb", "1mg@icici", "paytmqr281005050101@paytm", "gpay-11234567890@okbizaxis"],
)
def test_merchant_handles_stay(vpa):
    assert mask(f"to VPA {vpa}") == f"to VPA {vpa}"


def test_handle_before_sentence_end_stays():
    assert mask("paid to swiggy@icici.") == "paid to swiggy@icici."


def test_email_is_not_treated_as_upi_id():
    assert mask("mail a.b@gmail.com") == "mail a.b@gmail.com"


def test_message_from_the_brief_is_unchanged():
    msg = "Rs.450.00 debited from A/c XX1234 on 11-11-26 to VPA swiggy@icici (UPI Ref 631234567890). -HDFC Bank"
    assert mask(msg) == msg


def test_mixed_message():
    raw = "Rs.500.00 credited to A/c 5010012345678 on 05-11-26 by VPA 9876543210@ybl (UPI Ref 631234567890)"
    assert mask(raw) == f"Rs.500.00 credited to A/c XX5678 on 05-11-26 by VPA {PERSON_TOKEN} (UPI Ref 631234567890)"


def test_mask_is_idempotent():
    raw = "A/c 12345678901234 to rahul@oksbi, call +91 9876543210, swiggy@icici"
    once = mask(raw)
    assert mask(once) == once


def test_unknown_merchant():
    assert is_unknown_merchant(PERSON_TOKEN)
    assert is_unknown_merchant("")
    assert is_unknown_merchant(None)
    assert not is_unknown_merchant("Swiggy")
