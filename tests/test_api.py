"""Integration tests through the HTTP API. They need fastapi and httpx (skipped without them).

Each test runs on a fresh store: an in-memory one and, when sqlalchemy is installed,
a SQLite file in a temporary directory.
"""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tracker.api import MAX_BATCH, create_app
from tracker.categorize import Categorizer, load_seed
from tracker.pipeline import Tracker
from tracker.store import MemoryStore

SWIGGY = "Rs.450.00 debited from A/c XX1234 on 11-11-26 to VPA swiggy@icici (UPI Ref 631234567890). -HDFC Bank"
SWIGGY_APP = "Paid ₹450.00 to SWIGGY on 11-11-2026. Txn ID T2611111945123456789012. UPI Ref 631234567890. -PhonePe"
PERSON = "Rs.500.00 debited from A/c XX1234 on 12-11-26 to VPA rahul.sharma@oksbi (UPI Ref 631234567001). -HDFC Bank"
NYKAA = "Rs.900.00 debited from A/c XX1234 on 05-11-26 to VPA nykaa@icici (UPI Ref 631234567301). -HDFC Bank"
OTP = "Your OTP is 482913. Do not share it with anyone."
SALARY = "Rs.50000.00 credited to A/c XX1234 on 01-11-26 by NEFT from INFOSYS LTD. Avl bal Rs.60000.00. -HDFC Bank"


@pytest.fixture(params=["memory", "sql"])
def store(request, tmp_path):
    if request.param == "memory":
        return MemoryStore()
    pytest.importorskip("sqlalchemy")
    from tracker.db import SqlStore

    return SqlStore(f"sqlite:///{tmp_path / 'api.db'}")


@pytest.fixture
def client(store):
    return TestClient(create_app(Tracker(store, lambda corr: Categorizer(load_seed(), corr))))


def post(client, *bodies, **extra):
    return client.post("/messages", json={"messages": [{"body": b} for b in bodies], **extra})


# the whole flow

def test_a_batch_through_every_endpoint_and_then_delete_everything(client, store):
    r = post(client, SWIGGY, SWIGGY_APP, PERSON, NYKAA, OTP, SALARY, SWIGGY)
    assert r.status_code == 200
    body = r.json()
    assert (body["received"], body["created"], body["merged"], body["unparsed"], body["already_imported"]) == (7, 4, 1, 1, 1)
    assert [x["status"] for x in body["results"]] == ["created", "merged", "created", "created", "unparsed", "created", "already_imported"]
    assert body["results"][1]["txn_id"] == body["results"][0]["txn_id"]

    txns = client.get("/transactions").json()
    assert [t["merchant"] for t in txns] == ["Infosys", "Nykaa", "Swiggy", "<UPI_PERSON>"]  # by date
    by = {t["merchant"]: t for t in txns}
    assert (by["Swiggy"]["category"], by["Swiggy"]["category_tier"], by["Swiggy"]["amount"]) == ("Food", 1, "450.00")
    assert (by["<UPI_PERSON>"]["category"], by["Infosys"]["category"]) == ("Transfers", "Income")
    assert by["Nykaa"]["category"] == "Uncategorized" and by["Nykaa"]["category_tier"] is None
    assert by["Swiggy"]["account_last4"] == "1234" and by["Swiggy"]["upi_ref"] == "631234567890"

    assert [t["merchant"] for t in client.get("/transactions", params={"category": "Food"}).json()] == ["Swiggy"]
    assert len(client.get("/transactions", params={"month": "2026-11"}).json()) == 4
    assert client.get("/transactions", params={"month": "2026-10"}).json() == []

    c = client.post(f"/transactions/{by['Nykaa']['id']}/category", json={"category": "Shopping"})
    assert c.status_code == 200 and c.json() == {
        "txn_id": by["Nykaa"]["id"], "merchant": "Nykaa", "category": "Shopping", "category_tier": 1, "lookup_added": True,
    }
    again = post(client, NYKAA.replace("900.00", "950.00").replace("631234567301", "631234567302")).json()
    nxt = [t for t in client.get("/transactions").json() if t["id"] == again["results"][0]["id"]][0]
    assert (nxt["category"], nxt["category_tier"]) == ("Shopping", 1)

    s = client.get("/summary/monthly").json()
    assert [m["month"] for m in s] == ["2026-11"]
    assert (s[0]["count"], s[0]["debit_total"], s[0]["credit_total"]) == (5, "2800.00", "50000.00")
    assert s[0]["debit_by_category"] == {"Food": "450.00", "Shopping": "1850.00", "Transfers": "500.00"}

    alerts = client.get("/alerts").json()
    assert set(alerts) == {"transactions", "weekly"}

    d = client.delete("/data")
    assert d.status_code == 200
    assert d.json()["deleted"] == {"messages": 7, "transactions": 5, "corrections": 1, "llm_cache_files": 0}
    assert store.counts() == {"messages": 0, "transactions": 0, "corrections": 0}
    assert client.get("/transactions").json() == [] and client.get("/summary/monthly").json() == []
    assert client.get("/alerts").json() == {"transactions": [], "weekly": []}
    after = post(client, NYKAA).json()  # the correction is gone: Nykaa is unplaced again
    assert client.get("/transactions").json()[0]["category"] == "Uncategorized" and after["created"] == 1


def test_delete_data_leaves_no_rows_in_any_table(client, store):
    post(client, SWIGGY, PERSON, OTP)
    client.post(f"/transactions/{client.get('/transactions').json()[0]['id']}/category", json={"category": "Food"})
    assert all(n > 0 for n in store.counts().values())
    assert client.delete("/data").status_code == 200
    assert store.counts() == {"messages": 0, "transactions": 0, "corrections": 0}
    assert store.list_messages() == [] and store.list_transactions(None, None) == [] and store.corrections() == {}


def test_delete_data_on_an_empty_database_is_fine(client):
    assert client.delete("/data").status_code == 200


def test_a_single_message(client):
    r = client.post("/messages", json={"body": SWIGGY, "id": "sms-1", "received_at": "2026-11-11T10:00:00+05:30"})
    assert r.status_code == 200 and r.json()["results"][0]["id"] == "sms-1"
    assert client.post("/messages", json={"body": SWIGGY, "id": "sms-1"}).json()["already_imported"] == 1


def test_an_unusual_amount_shows_up_in_the_batch_response_and_in_alerts(client):
    amounts = ["60.00", "70.00", "80.00", "90.00", "100.00", "110.00", "120.00", "130.00", "140.00", "100.00", "95.00", "105.00"]
    msgs = [
        f"Rs.{a} debited from A/c XX1234 on {i + 1:02d}-10-26 to VPA swiggy@icici (UPI Ref 6312345675{i:02d}). -HDFC Bank"
        for i, a in enumerate(amounts)
    ]
    assert post(client, *msgs).json()["alerts"] == []
    big = post(client, msgs[0].replace("60.00", "1500.00").replace("01-10-26", "20-10-26").replace("631234567500", "631234567600")).json()
    assert [a["rule"] for a in big["alerts"]] == ["category_outlier"]
    assert [a["txn_id"] for a in client.get("/alerts").json()["transactions"]] == [big["alerts"][0]["txn_id"]]


def test_responses_never_repeat_a_message_body(client):
    body = post(client, PERSON, OTP).text + client.get("/transactions").text + client.get("/alerts").text
    assert "rahul" not in body.lower() and "482913" not in body


# validation

@pytest.mark.parametrize(
    "payload",
    [
        {}, {"body": "x", "messages": [{"body": "y"}]}, {"messages": []}, {"body": ""}, {"body": "x" * 2001},
        {"body": "x", "id": "has space"}, {"messages": [{"body": "x", "id": "bad id"}]}, {"messages": [{"body": ""}]},
        {"messages": [{"body": "x"}], "id": "a"}, {"body": "x", "received_at": "yesterday"}, {"messages": "x"},
    ],
)
def test_bad_message_payloads_are_422_and_store_nothing(client, store, payload):
    assert client.post("/messages", json=payload).status_code == 422
    assert store.counts()["messages"] == 0


def test_a_batch_over_the_limit_is_422(client):
    assert post(client, *["x"] * (MAX_BATCH + 1)).status_code == 422


@pytest.mark.parametrize("params", [{"month": "2026-13"}, {"month": "11-2026"}, {"month": "2026-1"}, {"category": "Crypto"}, {"category": "food"}])
def test_bad_filters_are_422(client, params):
    assert client.get("/transactions", params=params).status_code == 422


def test_category_endpoint_errors(client, store):
    tid = post(client, SWIGGY).json()["results"][0]["id"]
    assert client.post("/transactions/zzz/category", json={"category": "Food"}).status_code == 404
    for body in ({"category": "Crypto"}, {"category": "Uncategorized"}, {}, {"category": 5}):
        assert client.post(f"/transactions/{tid}/category", json=body).status_code == 422
    assert store.counts()["corrections"] == 0


def test_correcting_a_masked_person_changes_only_that_transaction(client):
    post(client, PERSON)
    tid = client.get("/transactions").json()[0]["id"]
    r = client.post(f"/transactions/{tid}/category", json={"category": "Food"})
    assert r.json()["lookup_added"] is False
    post(client, PERSON.replace("631234567001", "631234567002"))
    assert sorted(t["category"] for t in client.get("/transactions").json()) == ["Food", "Transfers"]


# app wiring

def test_the_module_level_app_exists_and_importing_it_touches_no_database(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import importlib

    import tracker.api as api

    importlib.reload(api)
    assert isinstance(api.app, FastAPI) and list(tmp_path.iterdir()) == []


def test_the_app_builds_its_tracker_from_the_environment_at_startup(tmp_path, monkeypatch):
    pytest.importorskip("sqlalchemy")
    monkeypatch.setenv("TRACKER_DB_URL", f"sqlite:///{tmp_path / 'env.db'}")
    with TestClient(create_app()) as c:
        assert c.get("/transactions").json() == []
        assert post(c, SWIGGY).json()["created"] == 1
    assert (tmp_path / "env.db").exists()


def test_the_docs_page_and_schema_load(client):
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert set(paths) == {"/messages", "/transactions", "/transactions/{txn_id}/category", "/alerts", "/summary/monthly", "/data"}
