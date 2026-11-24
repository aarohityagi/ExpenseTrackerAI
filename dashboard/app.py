"""Streamlit dashboard. Run from the repo root:  streamlit run dashboard/app.py

It uses the same Tracker as the API, in this process, on the database named by
TRACKER_DB_URL (default sqlite:///expenses.db). Importing this module does nothing:
the Tracker is built when the page runs, and the page is drawn by main().

Privacy: messages are masked before they are stored. If LLM_BASE_URL and LLM_MODEL
are set, the masked text of messages no regex parser understood is sent to that
endpoint. Names written in free text are not masked.
"""
import sys
from pathlib import Path

try:
    import tracker  # noqa: F401  (installed with pip install -e .)
except ImportError:  # running from a checkout without installing
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import streamlit as st
from frames import (
    MAX_FILE_BYTES, alert_frame, changed_categories, import_summary, split_messages, spend_frame, totals_frame,
    txn_frame, weekly_frame,
)

from tracker.pipeline import MessageIn, Tracker
from tracker.schema import CATEGORIES

BATCH = 1000
EDITABLE = "category"


@st.cache_resource(show_spinner=False)
def build_tracker() -> Tracker:
    return Tracker.from_env()


def load_tracker() -> Tracker:
    try:
        return build_tracker()
    except ImportError as e:
        st.error(f"A package is missing ({e.name}). Run: pip install -r requirements.txt")
        st.stop()


def flash(message: str) -> None:
    """A message that survives the rerun that follows a change."""
    st.session_state.setdefault("flash", []).append(message)


def show_flash() -> None:
    for message in st.session_state.pop("flash", []):
        st.success(message)


def import_section(tracker: Tracker) -> None:
    st.subheader("Add messages")
    llm = "on" if tracker.fallback.enabled else "off (set LLM_BASE_URL and LLM_MODEL to turn it on)"
    st.caption(
        "Paste SMS text, one message per line or separated by blank lines, or upload a .txt file. "
        f"Messages are masked before they are stored. LLM fallback: {llm}. "
        "Identical text with no timestamp counts as the same message, so a repeated payment can be skipped as already imported."
    )
    pasted = st.text_area("Messages", height=160, key="pasted")
    upload = st.file_uploader("or a text file", type=["txt"])
    if not st.button("Import"):
        return
    text = pasted or ""
    if upload is not None:
        if upload.size > MAX_FILE_BYTES:
            st.error(f"That file is larger than {MAX_FILE_BYTES // 1_000_000} MB.")
            return
        text += "\n\n" + upload.getvalue().decode("utf-8", errors="replace")
    bodies, too_long = split_messages(text)
    if not bodies:
        st.warning("No messages found.")
        return
    for start in range(0, len(bodies), BATCH):
        report = tracker.ingest([MessageIn(b) for b in bodies[start : start + BATCH]])
        for line in import_summary(report):
            st.write(line)
    if too_long:
        st.warning(f"{too_long} message(s) skipped for being longer than 2000 characters.")


def spend_section(tracker: Tracker) -> None:
    st.subheader("Monthly spending by category")
    summaries = tracker.monthly_summary()
    if not summaries:
        st.info("Nothing to show yet.")
        return
    st.bar_chart(spend_frame(summaries))
    st.dataframe(totals_frame(summaries))


def transactions_section(tracker: Tracker) -> None:
    st.subheader("Transactions")
    months = ["All"] + sorted({m.month for m in tracker.monthly_summary()}, reverse=True)
    left, right = st.columns(2)
    month = left.selectbox("Month", months)
    category = right.selectbox("Category", ["All", *CATEGORIES])
    rows = tracker.transactions(None if month == "All" else month, None if category == "All" else category)
    if not rows:
        st.info("No transactions match.")
        return
    original = txn_frame(rows)
    st.caption("Change a category in the table, then press Save. The merchant is remembered for next time.")
    edited = st.data_editor(
        original, key="table", hide_index=True,
        disabled=[c for c in original.columns if c != EDITABLE],
        column_config={EDITABLE: st.column_config.SelectboxColumn("category", options=list(CATEGORIES), required=True)},
    )
    changes = changed_categories(original, edited)
    if st.button(f"Save {len(changes)} correction(s)", disabled=not changes):
        saved = learned = 0
        for txn_id, new in changes.items():
            try:
                res = tracker.set_category(txn_id, new)
            except (KeyError, ValueError) as e:
                st.error(f"Could not set {new}: {e}")
                continue
            saved += 1
            learned += res.lookup_added
        flash(f"Saved {saved} correction(s); {learned} merchant(s) will now resolve at tier 1.")
        st.rerun()


def alerts_section(tracker: Tracker) -> None:
    st.subheader("Alerts")
    st.caption(
        "A flag is a prompt to look, not a verdict. Amounts above the usual range for their category, "
        "first-time merchants with a large amount, and weeks far above the recent average."
    )
    txn_alerts, weekly = tracker.alerts()
    if not txn_alerts and not weekly:
        st.info("No alerts.")
        return
    if txn_alerts:
        by_id = {tid: t for tid, t in tracker.transactions()}
        st.write("Transactions")
        st.dataframe(alert_frame(txn_alerts, by_id), hide_index=True)
    if weekly:
        st.write("Weeks")
        st.dataframe(weekly_frame(weekly), hide_index=True)


def data_section(tracker: Tracker) -> None:
    st.subheader("Delete data")
    sure = st.checkbox("I understand this deletes every message, transaction and correction, and cannot be undone")
    if st.button("Delete everything", disabled=not sure):
        deleted = tracker.delete_all()
        flash("Deleted " + ", ".join(f"{n} {name}" for name, n in deleted.items()) + ".")
        st.rerun()


def main() -> None:
    st.set_page_config(page_title="SMS Expense Tracker", layout="wide")
    st.title("SMS Expense Tracker")
    tracker = load_tracker()
    show_flash()
    import_section(tracker)
    spend_section(tracker)
    transactions_section(tracker)
    alerts_section(tracker)
    data_section(tracker)


if __name__ == "__main__":
    main()
