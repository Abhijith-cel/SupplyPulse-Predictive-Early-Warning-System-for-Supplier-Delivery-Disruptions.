"""Early warnings (Module 14): active alerts, severity, risk scores, recommendations and alert history."""
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from app.database.session import SessionLocal, engine
from app.services import auth_service as auth_svc
from app.services.alert_service import (ACKNOWLEDGED, OPEN, RESOLVED, SEVERITIES, UNRESOLVED, AlertError,
                                        ensure_alert_schema, list_alerts, run_alert_cycle, update_alert_status)
from dashboard.components.labels import product_labels, supplier_labels
from ml.preprocessing import load_processed
from ml.recommendations.engine import recommendations_frame

log = logging.getLogger(__name__)
SEV_COLORS = {"INFO": "#4a90d9", "WARNING": "#e0a526", "HIGH": "#e8742a", "CRITICAL": "#c9302c"}

st.set_page_config(page_title="Early Warnings", layout="wide")
from dashboard.components.ui_helpers import load_custom_css
load_custom_css()
from dashboard.components.auth_ui import can, require_login  # noqa: E402
user = require_login()


@st.cache_data(ttl=300, show_spinner=False)
def name_maps():
    """{supplier_id: 'SUP-001 — Name (Region)'}, {product_id: 'PROD-001 — Name (Category)'}"""
    try:
        t = load_processed()
        return supplier_labels(t["suppliers"]), product_labels(t["products"])
    except Exception:
        log.exception("Could not load supplier / product names")
        return {}, {}


st.title("Early Warnings")
st.caption("Alerts come from the existing delay and stockout models and the Module 12 composite risk. Generation is manual for now; "
           "the same function (alert_service.run_alert_cycle) can be scheduled later.")

try:
    ensure_alert_schema(engine)
except Exception as e:
    log.exception("Alert schema check failed")
    st.error(f"Could not prepare the alerts table: {e}")
    st.stop()

with st.sidebar:
    st.subheader("Generate alerts")
    if not can(user, "alerts.generate"):
        st.caption("Generating alerts is limited to administrators and managers.")
    elif st.button("Run alert generation now", type="primary"):
        try:
            with st.spinner("Scoring, building recommendations and storing alerts..."):
                with SessionLocal() as db:
                    res = run_alert_cycle(db)
                    auth_svc.log_activity(db, "ALERTS_GENERATED", user, entity_type="alert", source="dashboard", details=res.summary.as_dict())
            st.session_state["last_run"] = {"summary": res.summary.as_dict(), "recs": recommendations_frame(res.recommendations),
                                            "notes": res.report.limitations}
            st.success("Alert generation finished")
        except FileNotFoundError as e:
            st.error(f"{e}")
        except Exception as e:
            log.exception("Alert generation failed")
            st.error(f"Alert generation failed: {e}")
    last = st.session_state.get("last_run")
    if last:
        st.json(last["summary"])

    st.divider()
    st.caption("Status changes are recorded in the activity log under your name.")

last = st.session_state.get("last_run")
if last:
    for n in last["notes"]:
        st.warning(n)

with SessionLocal() as db:
    all_alerts = list_alerts(db)
sup_map, prod_map = name_maps()
if not all_alerts.empty:
    all_alerts["product"] = all_alerts["product_id"].map(prod_map)
    all_alerts["supplier"] = all_alerts["supplier_id"].map(sup_map)

active = all_alerts[all_alerts["status"].isin(UNRESOLVED)] if not all_alerts.empty else all_alerts
m = st.columns(5)
m[0].metric("Active alerts", len(active))
for i, sev in enumerate(reversed(SEVERITIES), start=1):
    m[i].metric(sev.title(), int((active["severity"] == sev).sum()) if len(active) else 0)

t_active, t_recs, t_hist = st.tabs(["Active alerts", "Recommendations", "History"])

with t_active:
    if active.empty:
        st.info("No active alerts. Use 'Run alert generation now' in the sidebar.")
    else:
        f = st.columns(3)
        sev = f[0].multiselect("Severity", SEVERITIES, default=list(SEVERITIES))
        typ = f[1].multiselect("Type", sorted(active["alert_type"].unique()), default=sorted(active["alert_type"].unique()))
        sta = f[2].multiselect("Status", list(UNRESOLVED), default=list(UNRESOLVED))
        view = active[active["severity"].isin(sev) & active["alert_type"].isin(typ) & active["status"].isin(sta)]
        st.dataframe(view[["alert_id", "severity", "alert_type", "status", "risk_score", "product", "supplier", "message", "created_at", "updated_at"]],
                     hide_index=True, column_config={"risk_score": st.column_config.ProgressColumn(
                         "risk score", min_value=0, max_value=100, format="%.1f")})
        if not view.empty:
            st.subheader("Review an alert")
            chosen = st.selectbox("Alert", view["alert_id"].tolist(),
                                  format_func=lambda i: f"#{i} - {view.set_index('alert_id').loc[i, 'severity']} - "
                                                        f"{view.set_index('alert_id').loc[i, 'message'][:80]}")
            row = view.set_index("alert_id").loc[chosen]
            st.write(row["message"])
            st.markdown("**Recommendation**")
            st.text(row["recommendation"] if pd.notna(row["recommendation"]) and row["recommendation"]
                    else "No data-supported recommendation for this alert.")
            b = st.columns(3)
            if not can(user, "alerts.update"):
                st.caption("Viewers can read alerts but cannot change their status.")
            for col, label, target in ((b[0], "Acknowledge", ACKNOWLEDGED), (b[1], "Re-open", OPEN), (b[2], "Resolve", RESOLVED)):
                if col.button(label, key=f"{label}_{chosen}", disabled=(row["status"] == target) or not can(user, "alerts.update")):
                    try:
                        with SessionLocal() as db:
                            update_alert_status(db, int(chosen), target, actor=user, source="dashboard")
                        st.rerun()
                    except AlertError as e:
                        st.error(str(e))

with t_recs:
    if last and not last["recs"].empty:
        st.caption("From the most recent run in this browser session.")
        r = last["recs"].copy()
        r["product"] = r["product_id"].map(prod_map)
        r["supplier"] = r["supplier_id"].map(sup_map)
        st.dataframe(r.drop(columns=["evidence", "product_id", "supplier_id"]), hide_index=True)
        with st.expander("Evidence behind each recommendation"):
            for _, x in r.iterrows():
                st.markdown(f"**{x['kind']}** - {x['action']}")
                st.json(x["evidence"])
    elif not active.empty and active["recommendation"].notna().any():
        st.caption("Recommendations stored with the active alerts.")
        st.dataframe(active.loc[active["recommendation"].notna(), ["alert_id", "severity", "alert_type", "product", "supplier", "recommendation"]], hide_index=True)
    else:
        st.info("No recommendations yet. Recommendations appear only when the data supports them.")

with t_hist:
    if all_alerts.empty:
        st.info("No alerts have been raised yet.")
    else:
        h = all_alerts.assign(day=pd.to_datetime(all_alerts["created_at"]).dt.date)
        daily = h.groupby(["day", "severity"]).size().reset_index(name="alerts")
        st.plotly_chart(px.bar(daily, x="day", y="alerts", color="severity", color_discrete_map=SEV_COLORS,
                               title="Alerts raised per day", labels={"day": ""}))
        st.dataframe(all_alerts[["alert_id", "severity", "alert_type", "status", "risk_score", "product", "supplier", "message",
                                 "created_at", "updated_at", "resolved_at"]], hide_index=True)
        st.download_button("Download history CSV", all_alerts.to_csv(index=False).encode(), "alert_history.csv", "text/csv")