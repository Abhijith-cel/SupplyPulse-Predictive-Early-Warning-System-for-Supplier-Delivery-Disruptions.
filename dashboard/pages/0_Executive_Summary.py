"""Executive summary (Module 15): one page that answers "Is our supply chain at risk, and what should we do first?"

Everything is computed from the project's data and the outputs of the delay, stockout, anomaly, risk and alert modules
(see app/services/reporting.py). No filters on purpose: this is the management view; use the other pages to dig in."""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from app.core.config import get_business_config
from app.services import reporting as rp
from dashboard.components.labels import relabel_tables
from ml.preprocessing import eda, load_processed
from ml.risk_scoring.scorer import run_risk_scoring

log = logging.getLogger(__name__)

st.set_page_config(page_title="SupplyPulse - Executive summary", page_icon=":material/analytics:", layout="wide")
from dashboard.components.ui_helpers import load_custom_css, render_badge
load_custom_css()
from dashboard.components.auth_ui import require_login  # noqa: E402
require_login()


@st.cache_data(show_spinner="Loading data...", ttl=300)
def load_tables():
    return relabel_tables(load_processed())   # names shown as 'SUP-001 — Name (Region)'


@st.cache_data(show_spinner="Scoring supply-chain risk with the trained models...", ttl=300)
def load_risk(_tables):
    return run_risk_scoring(_tables)


def load_alerts():
    from app.database.session import SessionLocal, engine
    from app.services.alert_service import ensure_alert_schema, list_alerts
    ensure_alert_schema(engine)
    with SessionLocal() as db:
        return list_alerts(db)


def section(title: str, why: str) -> None:
    st.subheader(title)
    st.caption(why)


def num(v) -> int:
    return 0 if v is None or pd.isna(v) else int(v)


# ------------------------------------------------------------------ header
head, refresh = st.columns([6, 1])
head.title(":material/analytics: Executive summary")
if refresh.button("Refresh", icon=":material/refresh:", help="Reload data, scores and alerts"):
    st.cache_data.clear()
    st.rerun()
st.caption("Is our supply chain at risk right now, and what should we do first? "
           "SupplyPulse predicts late supplier deliveries and product stockouts so problems are handled before they happen.")

# ------------------------------------------------------------------ data
try:
    tables = load_tables()
except (FileNotFoundError, ModuleNotFoundError) as e:
    st.error(f"{e}\n\nRun: python -m scripts.run_preprocessing")
    st.stop()

problems = []
try:
    report, delay_scores, stockout_scores = load_risk(tables)
except Exception as e:
    log.exception("Risk scoring unavailable")
    report, delay_scores, stockout_scores = None, None, None
    problems.append(f"Risk scores unavailable ({e}). Train the models first: python -m scripts.train_delay_model "
                    "and python -m scripts.train_stockout_model.")
try:
    alerts_all = load_alerts()
except Exception as e:
    log.exception("Alerts unavailable")
    alerts_all = None
    problems.append(f"Alerts unavailable ({e}).")

filters = rp.Filters(start=None, end=None, supplier_ids=None, product_ids=None, warehouse_ids=None, risk_levels=None)
ft = rp.filter_tables(tables, filters)
rep_f = rp.filter_report(report, filters) if report is not None else None
stock_f = rp.filter_stockout(stockout_scores, filters) if stockout_scores is not None else None
alerts_f = rp.filter_alerts(alerts_all, filters) if alerts_all is not None else None
kpi = rp.compute_kpis(ft, rep_f, alerts_f)

if rep_f is None:
    st.warning("The risk models are not available, so only delivery performance can be shown. "
               "Train them with: python -m scripts.train_delay_model and python -m scripts.train_stockout_model")

# ------------------------------------------------------------------ 1. overall risk
section("Overall supply-chain risk",
        "One 0–100 score that combines predicted delivery delays, stockout risk and unusual activity.")
with st.container(border=True):
    left, right = st.columns([1, 3])
    score, level = kpi["overall_risk_score"], kpi["overall_risk_level"]
    left.metric("Risk score (0–100)", "n/a" if score is None else f"{score:.0f}")
    if level:
        left.html(render_badge(str(level)))
    right.markdown(
        f"**{num(kpi['critical_alerts'])} critical alerts** are open. "
        f"**{num(kpi['high_risk_suppliers'])} suppliers** and **{num(kpi['high_risk_products'])} products** are rated "
        f"high or critical risk.")
    right.caption(f"Based on {num(kpi['suppliers'])} suppliers, {num(kpi['products'])} products and "
                  f"{num(kpi['shipments']):,} shipments ({num(kpi['in_transit']):,} still in transit).")

# ------------------------------------------------------------------ 2. key numbers
section("Key numbers", "How deliveries have performed, and how much needs attention.")
k = st.columns(5)


def metric(col, label, value, fmt, help=None):
    col.metric(label, "n/a" if value is None or pd.isna(value) else fmt.format(value), help=help, border=True)


metric(k[0], "On-time delivery", kpi["on_time_pct"], "{:.1f}%", "Share of delivered orders that arrived on time.")
metric(k[1], "Average delay", kpi["avg_delay_days"], "{:.1f} days", "Average days late across delivered orders.")
metric(k[2], "High-risk suppliers", kpi["high_risk_suppliers"], "{:,}", "Suppliers rated High or Critical.")
metric(k[3], "High-risk products", kpi["high_risk_products"], "{:,}", "Products rated High or Critical.")
metric(k[4], "Critical alerts", kpi["critical_alerts"], "{:,}", "Open critical alerts that need action.")

# ------------------------------------------------------------------ 3. act first
section("Where to act first", "The orders, products and suppliers the models rate as most likely to cause a problem.")
if rep_f is None:
    st.info("Needs the trained models.")
else:
    t_ship, t_prod, t_sup = st.tabs(["Orders likely to be late", "Products likely to run out", "Suppliers to follow up"])
    bar = st.column_config.ProgressColumn("Overall risk", min_value=0, max_value=100, format="%.0f")
    with t_ship:
        crit = rp.critical_shipments(rep_f, ft, 10)
        if len(crit):
            c = crit.copy()
            if "delay_probability" in c:
                c["delay_probability"] = (c["delay_probability"] * 100).round(0)
            if "expected_delivery" in c:
                c["expected_delivery"] = pd.to_datetime(c["expected_delivery"], errors="coerce").dt.date
            cols = [x for x in ("po_id", "supplier_name", "product_name", "expected_delivery", "delay_probability",
                                "risk_level") if x in c]
            st.dataframe(c[cols].rename(columns={"po_id": "Order", "supplier_name": "Supplier", "product_name": "Product",
                                                 "expected_delivery": "Expected delivery",
                                                 "delay_probability": "Chance of delay %", "risk_level": "Level"}),
                         hide_index=True, width="stretch")
        else:
            st.success("No open orders are rated High or Critical.")
    with t_prod:
        p = rep_f.products.sort_values("risk_score", ascending=False).head(10)
        cols = [x for x in ("product_name", "delay_score", "stockout_score", "risk_score", "risk_level") if x in p]
        st.dataframe(p[cols].round(0).rename(columns={"product_name": "Product", "delay_score": "Delay risk",
                                                      "stockout_score": "Stockout risk", "risk_score": "Overall risk",
                                                      "risk_level": "Level"}),
                     hide_index=True, width="stretch", column_config={"Overall risk": bar})
    with t_sup:
        s = rep_f.suppliers.sort_values("risk_score", ascending=False).head(10)
        cols = [x for x in ("supplier_name", "open_orders", "delay_score", "risk_score", "risk_level") if x in s]
        st.dataframe(s[cols].round(0).rename(columns={"supplier_name": "Supplier", "open_orders": "Open orders",
                                                      "delay_score": "Delay risk", "risk_score": "Overall risk",
                                                      "risk_level": "Level"}),
                     hide_index=True, width="stretch", column_config={"Overall risk": bar})

# ------------------------------------------------------------------ 4. alerts
section("Alerts and recommended actions", "The most urgent open alerts and what to do about each.")
urgent = pd.DataFrame()
if alerts_f is not None and len(alerts_f):
    live = alerts_f[alerts_f["status"].isin(["OPEN", "ACKNOWLEDGED"]) & alerts_f["severity"].isin(["CRITICAL", "HIGH"])]
    urgent = live.assign(_s=live["severity"].map({"CRITICAL": 1, "HIGH": 0})).sort_values(
        ["_s", "risk_score"], ascending=False).head(5)
if urgent.empty:
    st.success("No critical or high alerts are open.")
else:
    for a in urgent.itertuples():
        with st.container(border=True):
            c1, c2 = st.columns([1, 8])
            c1.html(render_badge(a.severity))
            c2.markdown(a.message)
            rec = a.recommendation if isinstance(a.recommendation, str) and a.recommendation.strip() else None
            c2.caption("Recommended action:")
            c2.markdown(rec or "_No data-supported recommendation for this alert._")
try:
    st.page_link("pages/6_Early_Warnings.py", label="Open all alerts", icon=":material/notifications:")
except Exception:
    pass

# ------------------------------------------------------------------ 5. trend
section("Delivery performance", "Are deliveries getting later, and which suppliers are the main cause?")
cfg_all = get_business_config()
thr = cfg_all["delay"]["threshold_days"]
trend = eda.monthly_delay_trend(ft["shipments"], ft["purchase_orders"], thr)
ss = eda.supplier_summary(ft["suppliers"], ft["purchase_orders"], ft["shipments"], thr, cfg_all["supplier"])
if len(trend):
    a, b = st.columns(2)
    a.plotly_chart(eda.fig_delay_trend(trend), width="stretch")
    worst = ss.dropna(subset=["delay_rate"]).nlargest(8, "delay_rate")
    b.plotly_chart(eda.fig_supplier_delay_rate(worst).update_layout(title="Suppliers with the highest delay rate"),
                   width="stretch")
else:
    st.info("No delivered shipments yet.")

# ------------------------------------------------------------------ 6. reports
section("Management report", "Download the figures on this page to share.")
reports = {"kpi_summary": rp.kpi_frame(kpi),
           "supplier_risk": rp.supplier_risk_report(ft, rep_f),
           "shipment_delay": rp.shipment_delay_report(ft, rep_f),
           "stockout_risk": rp.stockout_risk_report(stock_f, ft["products"])}
alert_cols = ["severity", "alert_type", "status", "risk_score", "message", "recommendation", "created_at"]
active_alerts = (alerts_f[alerts_f["status"].isin(["OPEN", "ACKNOWLEDGED"])][alert_cols]
                 if alerts_f is not None and len(alerts_f) else pd.DataFrame(columns=alert_cols))
b1, b2 = st.columns(2)
b1.download_button("Download all data (ZIP of CSV files)", rp.build_zip({**reports, "active_alerts": active_alerts}),
                   "supplypulse_reports.zip", "application/zip", width="stretch")
if b2.button("Create PDF report", width="stretch"):
    try:
        pdf_reports = {"supplier_risk": reports["supplier_risk"], "critical_shipments": rp.critical_shipments(rep_f, ft, 15),
                       "product_risk": rep_f.products if rep_f is not None else pd.DataFrame(),
                       "stockout_risk": reports["stockout_risk"], "alerts": active_alerts}
        dist = {}
        if rep_f is not None:
            dist = {"Product risk distribution": rp.distribution(rep_f.products),
                    "Supplier risk distribution": rp.distribution(rep_f.suppliers)}
        st.session_state["pdf"] = rp.build_management_pdf(kpi, pdf_reports, filters.describe(),
                                                          rp.DEFAULT_NOTES + problems, dist)
    except Exception as e:
        log.exception("PDF export failed")
        st.error(f"The PDF could not be created: {e}")
if "pdf" in st.session_state:
    st.download_button("Download management report (PDF)", st.session_state["pdf"],
                       "supplypulse_management_report.pdf", "application/pdf", width="stretch")

# ------------------------------------------------------------------ notes
notes = list(problems) + (list(report.limitations) if report is not None else [])
if notes:
    with st.expander("Notes and limitations"):
        for n in notes:
            st.caption(f"• {n}")