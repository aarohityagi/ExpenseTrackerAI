"""Checks on dashboard/app.py that do not need streamlit.

The import checks (no side effects) are real: they read the file's syntax tree and import it.
The main() runs use a FakeStreamlit that records calls and returns what the test sets. They prove
the app's own logic is wired right (imports, names, which Tracker calls happen); they do NOT prove
that real Streamlit accepts these calls. That is only shown by `streamlit run dashboard/app.py`.
"""
import ast
import datetime as dt
import importlib.util
import sys
from pathlib import Path

import pytest

from tracker.categorize import Categorizer, load_seed
from tracker.pipeline import Tracker
from tracker.store import MemoryStore

APP = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
SWIGGY = "Rs.450.00 debited from A/c XX1234 on 11-11-26 to VPA swiggy@icici (UPI Ref 631234567890). -HDFC Bank"
NYKAA = "Rs.900.00 debited from A/c XX1234 on 05-11-26 to VPA nykaa@icici (UPI Ref 631234567301). -HDFC Bank"


class Rerun(Exception):
    pass


class Stop(Exception):
    pass


class Upload:
    def __init__(self, data: bytes):
        self._data = data
        self.size = len(data)

    def getvalue(self):
        return self._data


class FakeStreamlit:
    def __init__(self):
        self.calls: list[tuple[str, tuple]] = []
        self.session_state: dict = {}
        self.pasted = ""
        self.upload = None
        self.pressed: set[str] = set()
        self.checked = False
        self.choose: dict[str, str] = {}
        self.edit = lambda df: df
        self.column_config = type("CC", (), {"SelectboxColumn": staticmethod(lambda *a, **k: ("select", a, k))})()

    def __getattr__(self, name):  # any other widget just records the call
        def record(*args, **kwargs):
            self.calls.append((name, args))

        return record

    def log(self, kind):
        return [a for n, a in self.calls if n == kind]

    def cache_resource(self, *a, **k):
        return lambda f: f

    def text_area(self, *a, **k):
        return self.pasted

    def file_uploader(self, *a, **k):
        return self.upload

    def button(self, label, disabled=False, **k):
        return not disabled and any(label.startswith(p) for p in self.pressed)

    def checkbox(self, *a, **k):
        return self.checked

    def selectbox(self, label, options, **k):
        return self.choose.get(label, options[0])

    def columns(self, n):
        return [self] * n

    def data_editor(self, df, **k):
        self.calls.append(("data_editor", (k,)))
        return self.edit(df)

    def rerun(self):
        raise Rerun

    def stop(self):
        raise Stop


@pytest.fixture
def st(monkeypatch):
    fake = FakeStreamlit()
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    return fake


def load_app(name="dashboard_app_under_test"):
    spec = importlib.util.spec_from_file_location(name, APP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def tracker():
    return Tracker(MemoryStore(), lambda corr: Categorizer(load_seed(), corr))


@pytest.fixture
def app(st, tracker, monkeypatch):
    mod = load_app()
    monkeypatch.setattr(mod, "build_tracker", lambda: tracker)
    return mod


# importing has no side effects

def test_the_module_level_code_only_defines_things():
    allowed = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.Assign, ast.Try)
    for node in ast.parse(APP.read_text()).body:
        is_doc = isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        is_main_guard = isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'"
        assert isinstance(node, allowed) or is_doc or is_main_guard, ast.dump(node)[:80]
    guard = [n for n in ast.parse(APP.read_text()).body if isinstance(n, ast.If)]
    assert len(guard) == 1 and [ast.unparse(s) for s in guard[0].body] == ["main()"]


def test_importing_draws_nothing_builds_nothing_and_leaves_the_path_alone(st, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path_before, env_before = list(sys.path), dict(__import__("os").environ)
    built = []
    monkeypatch.setattr(Tracker, "from_env", classmethod(lambda cls, *a, **k: built.append(1)))
    load_app()
    assert st.calls == [] and built == []
    assert list(tmp_path.iterdir()) == [] and sys.path == path_before and dict(__import__("os").environ) == env_before


# running main() against the fake

def run(app):
    app.main()


def test_an_empty_database_renders_every_section_without_error(app, st):
    run(app)
    assert [c[0] for c in st.calls if c[0] in ("set_page_config", "title")] == ["set_page_config", "title"]
    assert st.calls[0][0] == "set_page_config"  # streamlit requires this to come first
    infos = st.log("info")
    assert ("Nothing to show yet.",) in infos and ("No transactions match.",) in infos and ("No alerts.",) in infos
    assert st.log("bar_chart") == []


def test_pasting_and_importing_stores_the_messages_and_reports(app, st, tracker):
    st.pasted, st.pressed = f"{SWIGGY}\n{NYKAA}\nhello not a transaction", {"Import"}
    run(app)
    assert len(tracker.transactions()) == 2
    said = [a[0] for a in st.log("write")]
    assert said[0].startswith("3 messages: 2 new transactions") and any("not understood (1)" in s for s in said)
    assert len(st.log("bar_chart")) == 1 and len(st.log("dataframe")) >= 1  # the chart reflects the import in the same run


def test_an_uploaded_text_file_is_read(app, st, tracker):
    st.upload, st.pressed = Upload(f"{SWIGGY}\n\n{NYKAA}\n".encode()), {"Import"}
    run(app)
    assert len(tracker.transactions()) == 2


def test_pasted_text_and_a_file_are_both_used(app, st, tracker):
    st.pasted, st.upload, st.pressed = SWIGGY, Upload(NYKAA.encode()), {"Import"}
    run(app)
    assert len(tracker.transactions()) == 2


def test_an_oversized_upload_is_refused(app, st, tracker):
    st.upload, st.pressed = Upload(b"x" * 2_000_001), {"Import"}
    run(app)
    assert tracker.transactions() == [] and len(st.log("error")) == 1


def test_import_with_nothing_to_import_warns(app, st, tracker):
    st.pressed = {"Import"}
    run(app)
    assert ("No messages found.",) in st.log("warning")


def test_importing_is_not_triggered_without_the_button(app, st, tracker):
    st.pasted = SWIGGY
    run(app)
    assert tracker.transactions() == []


def seed(tracker):
    tracker.ingest([__import__("tracker.pipeline", fromlist=["MessageIn"]).MessageIn(t) for t in (SWIGGY, NYKAA)])


def test_the_table_shows_the_transactions_with_only_category_editable(app, st, tracker):
    seed(tracker)
    run(app)
    ((kw,),) = st.log("data_editor")
    assert "category" not in kw["disabled"] and {"amount", "merchant", "date"} <= set(kw["disabled"])
    assert kw["column_config"]["category"][0] == "select"


def test_an_edited_category_is_saved_as_a_correction_and_the_page_reruns(app, st, tracker):
    seed(tracker)

    def edit(df):
        df = df.copy()
        df.loc[df["merchant"] == "Nykaa", "category"] = "Shopping"
        return df

    st.edit, st.pressed = edit, {"Save"}
    with pytest.raises(Rerun):
        run(app)
    nykaa = [t for _, t in tracker.transactions() if t.merchant == "Nykaa"][0]
    assert (nykaa.category, nykaa.category_tier) == ("Shopping", 1)
    assert tracker.store.corrections() == {"Nykaa": "Shopping"}
    assert st.session_state["flash"] == ["Saved 1 correction(s); 1 merchant(s) will now resolve at tier 1."]
    st.pressed = set()
    run(app)  # the next run shows the message once
    assert "flash" not in st.session_state and len(st.log("success")) == 1


def test_save_is_disabled_when_nothing_changed(app, st, tracker):
    seed(tracker)
    st.pressed = {"Save"}
    run(app)  # does not raise Rerun, because the button is disabled
    assert tracker.store.counts()["corrections"] == 0


def test_setting_uncategorized_is_reported_not_crashed(app, st, tracker):
    seed(tracker)

    def edit(df):
        df = df.copy()
        df["category"] = "Uncategorized"
        return df

    st.edit, st.pressed = edit, {"Save"}
    with pytest.raises(Rerun):
        run(app)
    assert len(st.log("error")) == 1 and tracker.store.counts()["corrections"] == 0  # only Swiggy changed


def test_the_filters_narrow_the_table(app, st, tracker):
    seed(tracker)
    st.choose = {"Category": "Food"}
    seen = []
    st.edit = lambda df: seen.append(list(df["merchant"])) or df
    run(app)
    assert seen == [["Swiggy"]]


def test_alerts_are_listed(app, st, tracker):
    from tracker.pipeline import MessageIn

    amounts = ["60.00", "70.00", "80.00", "90.00", "100.00", "110.00", "120.00", "130.00", "140.00", "100.00", "95.00", "105.00", "1500.00"]
    tracker.ingest([
        MessageIn(f"Rs.{a} debited from A/c XX1234 on {i + 1:02d}-10-26 to VPA swiggy@icici (UPI Ref 6312345{i:05d}). -HDFC Bank")
        for i, a in enumerate(amounts)
    ])
    run(app)
    assert ("Transactions",) in st.log("write")
    assert "No alerts." not in [a[0] for a in st.log("info")]


def test_delete_needs_the_checkbox_then_empties_everything(app, st, tracker):
    seed(tracker)
    st.pressed = {"Delete everything"}
    run(app)  # checkbox unticked: the button is disabled
    assert len(tracker.transactions()) == 2
    st.checked = True
    with pytest.raises(Rerun):
        run(app)
    assert tracker.store.counts() == {"messages": 0, "transactions": 0, "corrections": 0}
    assert st.session_state["flash"][0].startswith("Deleted 2 messages, 2 transactions")


def test_a_missing_package_shows_a_message_and_stops(st, monkeypatch):
    mod = load_app()

    def boom():
        raise ImportError("no sqlalchemy", name="sqlalchemy")

    monkeypatch.setattr(mod, "build_tracker", boom)
    with pytest.raises(Stop):
        mod.main()
    assert "sqlalchemy" in st.log("error")[0][0]
