"""Activity log (Module 1, Admin only): who did what, when. Passwords, tokens and hashes are never recorded."""
import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.database.session import SessionLocal
from app.services import auth_service as svc

st.set_page_config(page_title="Activity Log", layout="wide")
from dashboard.components.ui_helpers import load_custom_css
load_custom_css()
from dashboard.components.auth_ui import require_login  # noqa: E402
require_login("audit.view")

st.title("Activity Log")
st.caption("Sign-ins (including failed attempts), user management, alert status changes, data changes and refused actions, newest first. "
           "Passwords, tokens and password hashes are never stored here.")

with SessionLocal() as db:
    recent = svc.list_activity(db, limit=1000)
frame = pd.DataFrame(recent)
if frame.empty:
    st.info("No activity has been recorded yet.")
    st.stop()

f = st.columns(4)
actions = f[0].multiselect("Action", sorted(frame["action"].unique()))
users = f[1].multiselect("User", sorted(frame["username"].dropna().unique()))
outcome = f[2].selectbox("Outcome", ["All", "Succeeded", "Failed / refused"])
days = f[3].selectbox("Period", ["All loaded", "Last 24 hours", "Last 7 days", "Last 30 days"])
view = frame
if actions:
    view = view[view["action"].isin(actions)]
if users:
    view = view[view["username"].isin(users)]
if outcome != "All":
    view = view[view["success"] == (outcome == "Succeeded")]
if days != "All loaded":
    cutoff = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) - dt.timedelta(hours={"Last 24 hours": 24, "Last 7 days": 168, "Last 30 days": 720}[days])
    view = view[pd.to_datetime(view["created_at"]) >= cutoff]

m = st.columns(3)
m[0].metric("Entries shown", len(view))
m[1].metric("Failed / refused", int((~view["success"]).sum()))
m[2].metric("Failed sign-ins", int((view["action"] == "LOGIN_FAILED").sum()))
st.dataframe(view[["log_id", "created_at", "username", "action", "entity_type", "entity_id", "success", "source", "details"]], hide_index=True)
st.download_button("Download CSV", view.to_csv(index=False).encode("utf-8-sig"), "activity_log.csv", "text/csv")
st.caption("Times are UTC. The most recent 1,000 entries are loaded; use the API (GET /api/v1/activity-log) for more.")
