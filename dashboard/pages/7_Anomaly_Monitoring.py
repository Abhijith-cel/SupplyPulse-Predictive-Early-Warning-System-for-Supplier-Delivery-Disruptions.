"""Anomaly monitoring (Module 11): unusual order quantities, transit times, inventory drops and shipment profiles."""
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.labels import product_labels, supplier_labels
from ml.anomaly_detection.detector import (INVENTORY_DROP, KIND_LABELS, KINDS, PO_QUANTITY, SEVERITIES, SHIPMENT_PROFILE,
                                           STOCK_INTEGRITY, TRANSIT_DURATION, AnomalyConfig, detect_all)
from ml.risk_scoring.scorer import load_processed_tables

log = logging.getLogger(__name__)
SEV_COLORS = {"Low": "#2e9e6b", "Medium": "#e0a526", "High": "#e8742a", "Critical": "#c9302c"}

st.set_page_config(page_title="Anomaly Monitoring", layout="wide")
from dashboard.components.ui_helpers import load_custom_css
load_custom_css()
from dashboard.components.auth_ui import require_login  # noqa: E402
require_login()
st.title("Anomaly Monitoring")
st.caption("Finds records that are unusual compared with their own history: order quantities per product, transit times per "
           "supplier, daily stock drops per warehouse, and unusual combinations of these (Isolation Forest). "
           "Settings are in config/settings.yaml (anomaly_detection).")


@st.cache_data(ttl=600, show_spinner="Loading cleaned data and detecting anomalies...")
def run():
    tables = load_processed_tables()
    return tables, detect_all(tables, AnomalyConfig.from_settings())


with st.sidebar:
    if st.button("Re-run detection"):
        run.clear()
        st.rerun()

try:
    tables, rep = run()
except FileNotFoundError as e:
    st.error(f"{e}\n\nRun preprocessing first (see README).")
    st.stop()
except Exception as e:
    log.exception("Anomaly detection failed")
    st.error(f"Anomaly detection failed: {e}")
    st.stop()

cfg = rep.config
sup_names = supplier_labels(tables["suppliers"])    # "SUP-001 — Name (Region)"
prod_names = product_labels(tables["products"])    # "PROD-001 — Name (Category)"

rec = rep.records.copy()
rec["supplier"] = rec["supplier_id"].map(sup_names)
rec["product"] = rec["product_id"].map(prod_names)
rec["event_date"] = pd.to_datetime(rec["event_date"], errors="coerce")
rec["type"] = rec["kind"].map(KIND_LABELS)

for note in rep.limitations:
    st.info(note)

# ------------------------------------------------------------------ filters
with st.sidebar:
    st.subheader("Filters")
    pick_kind = st.multiselect("Anomaly type", [KIND_LABELS[k] for k in KINDS], default=[])
    pick_sev = st.multiselect("Severity", list(SEVERITIES), default=[])
    pick_sup = st.multiselect("Supplier", sorted(rec["supplier"].dropna().unique()), default=[])
    pick_prod = st.multiselect("Product", sorted(rec["product"].dropna().unique()), default=[])
    dates = rec["event_date"].dropna()
    pick_dates = None
    if len(dates):
        pick_dates = st.date_input("Event date range", (dates.min().date(), dates.max().date()),
                                   min_value=dates.min().date(), max_value=dates.max().date())
    st.caption(f"Flag at |robust z| >= {cfg.z_flag}; score = 100 x |z| / {cfg.z_saturation:g}. Severity: Medium >= "
               f"{cfg.thresholds[1]:g}, High >= {cfg.thresholds[2]:g}, Critical >= {cfg.thresholds[3]:g} (same as the risk levels).")

view = rec
if pick_kind:
    view = view[view["type"].isin(pick_kind)]
if pick_sev:
    view = view[view["severity"].isin(pick_sev)]
if pick_sup:
    view = view[view["supplier"].isin(pick_sup)]
if pick_prod:
    view = view[view["product"].isin(pick_prod)]
if pick_dates is not None and isinstance(pick_dates, tuple) and len(pick_dates) == 2:
    lo, hi = pd.Timestamp(pick_dates[0]), pd.Timestamp(pick_dates[1]) + pd.Timedelta(days=1)
    view = view[view["event_date"].isna() | ((view["event_date"] >= lo) & (view["event_date"] < hi))]

# ------------------------------------------------------------------ KPIs
counts = rep.counts()
sev = view["severity"].value_counts()
k = st.columns(5)
k[0].metric("Anomalies shown", f"{len(view):,}", help=f"{len(rec):,} flagged in total")
k[1].metric("Critical", int(sev.get("Critical", 0)))
k[2].metric("High", int(sev.get("High", 0)))
k[3].metric("Medium", int(sev.get("Medium", 0)))
k[4].metric("Records checked", f"{int(counts['checked'].sum()):,}", help="Orders, shipments and stock-days examined")
st.caption(f"Data as of {rep.as_of:%Y-%m-%d}. A flag means 'unusual compared with history', not 'wrong'.")

if rec.empty:
    st.success("No anomalies were flagged with the current settings.")

t_over, t_list, t_detail, t_risk = st.tabs(["Overview", "Anomaly list", "Explain one anomaly", "Effect on risk score"])

# ------------------------------------------------------------------ overview
with t_over:
    c1, c2 = st.columns(2)
    if len(view):
        by = view.groupby(["type", "severity"]).size().reset_index(name="count")
        c1.plotly_chart(px.bar(by, x="type", y="count", color="severity", color_discrete_map=SEV_COLORS,
                               category_orders={"severity": list(SEVERITIES)}, title="Anomalies by type and severity")
                        .update_layout(xaxis_title=None), width="stretch")
        dated = view.dropna(subset=["event_date"]).copy()
        if len(dated):
            dated["month"] = dated["event_date"].dt.to_period("M").dt.to_timestamp()
            tl = dated.groupby(["month", "severity"]).size().reset_index(name="count")
            c2.plotly_chart(px.bar(tl, x="month", y="count", color="severity", color_discrete_map=SEV_COLORS,
                                   category_orders={"severity": list(SEVERITIES)}, title="Anomalies over time")
                            .update_layout(xaxis_title=None), width="stretch")
    st.subheader("What was checked")
    show = counts.rename(columns={"label": "Check", "checked": "Records checked", "flagged": "Flagged"})[["Check", "Records checked", "Flagged"]]
    show["Flag rate"] = (show["Flagged"] / show["Records checked"].where(show["Records checked"] > 0)).map(lambda v: "n/a" if pd.isna(v) else f"{v:.1%}")
    st.dataframe(show, hide_index=True, width="stretch")
    with st.expander("How the checks work"):
        st.markdown(
            "* **Order quantity** - robust z-score of log quantity against the same product's other orders.\n"
            "* **Transit time** - robust z-score against the same supplier's delivered shipments; open shipments are flagged "
            "when they have already been in transit longer than that supplier normally takes.\n"
            "* **Inventory drop** - robust z-score of a single day's stock fall against that warehouse's normal daily use, "
            "on days with no delivery. Negative stock is always reported.\n"
            "* **Unusual shipment profile** - Isolation Forest over quantity, transit time and lateness; reported only when "
            "at least two of these are individually unusual.\n"
            "* Robust z = (value - median) / (1.4826 x MAD); entities with too little history use all records as reference "
            "and the explanation says so.")

# ------------------------------------------------------------------ list
with t_list:
    cols = ["anomaly_id", "severity", "anomaly_score", "type", "supplier", "product", "warehouse_id", "po_id", "event_date",
            "observed", "expected", "unit", "z_score", "explanation"]
    st.dataframe(view[cols], hide_index=True, width="stretch", height=480,
                 column_config={"anomaly_score": st.column_config.ProgressColumn("score", min_value=0, max_value=100, format="%.0f"),
                                "event_date": st.column_config.DateColumn("date"),
                                "observed": st.column_config.NumberColumn(format="%.1f"),
                                "expected": st.column_config.NumberColumn(format="%.1f"),
                                "z_score": st.column_config.NumberColumn("robust z", format="%+.1f")})
    st.download_button("Download CSV", view[cols].to_csv(index=False).encode("utf-8-sig"), "anomalies.csv", "text/csv")

# ------------------------------------------------------------------ detail
with t_detail:
    if view.empty:
        st.info("No anomalies match the filters.")
    else:
        def who(r):
            return r.supplier if isinstance(r.supplier, str) else r.product if isinstance(r.product, str) else ""
        labels = [f"#{r.anomaly_id} - {r.severity} - {r.type} - {who(r)}" for r in view.itertuples()]
        i = st.selectbox("Anomaly", range(len(labels)), format_func=lambda j: labels[j])
        r = view.iloc[i]
        st.markdown(f"**{r['type']}** &nbsp; severity **{r['severity']}** &nbsp; score **{r['anomaly_score']:.0f}/100**")
        st.info(r["explanation"])
        st.caption(f"Reference used: {r['basis']}")
        kind = r["kind"]
        scored = rep.scored.get(kind)
        if kind == PO_QUANTITY and scored is not None:
            ref = scored[scored["product_id"] == r["product_id"]]
            fig = px.histogram(ref, x="observed", nbins=30, title="Order quantities for this product")
            fig.add_vline(x=r["observed"], line_color="#c9302c", annotation_text="this order")
            fig.add_vline(x=r["expected"], line_dash="dash", annotation_text="typical")
            st.plotly_chart(fig.update_layout(xaxis_title="Quantity"), width="stretch")
        elif kind in (TRANSIT_DURATION, SHIPMENT_PROFILE) and rep.scored.get(TRANSIT_DURATION) is not None:
            t = rep.scored[TRANSIT_DURATION]
            ref = t[t["supplier_id"] == r["supplier_id"]]
            fig = px.histogram(ref, x="observed", nbins=30, title="Transit days for this supplier (open shipments show days so far)")
            mine = t[t["po_id"] == r["po_id"]]
            if len(mine):
                fig.add_vline(x=float(mine["observed"].iloc[0]), line_color="#c9302c", annotation_text="this shipment")
            st.plotly_chart(fig.update_layout(xaxis_title="Days"), width="stretch")
        elif kind in (INVENTORY_DROP, STOCK_INTEGRITY):
            inv = tables["inventory"]
            inv = inv[(inv["product_id"] == r["product_id"]) & (inv["warehouse_id"] == r["warehouse_id"])].sort_values("date")
            fig = go.Figure(go.Scatter(x=pd.to_datetime(inv["date"]), y=inv["stock_level"], mode="lines", name="stock level"))
            if pd.notna(r["event_date"]):
                fig.add_vline(x=r["event_date"], line_color="#c9302c", annotation_text="flagged day")
            st.plotly_chart(fig.update_layout(title="Stock level of this product in this warehouse", template="plotly_white",
                                              xaxis_title=None, yaxis_title="Units"), width="stretch")

# ------------------------------------------------------------------ risk
with t_risk:
    st.write("These entity scores are what the composite risk score (Module 12) now uses for its 20% anomaly component: "
             "the highest score among an entity's flagged records "
             f"(last {cfg.lookback_days} days for products and suppliers; per order for shipments). 0 means checked and "
             "clean; entities that were never checked are left out and Module 12 re-normalises instead of counting zero.")
    sig = rep.signal()
    a, b = st.columns(2)
    sp = sig.supplier.assign(supplier=lambda d: d["supplier_id"].map(sup_names)).sort_values("anomaly_score", ascending=False)
    pp = sig.product.assign(product=lambda d: d["product_id"].map(prod_names)).sort_values("anomaly_score", ascending=False)
    a.subheader("Suppliers")
    a.dataframe(sp[["supplier", "anomaly_score"]].head(15), hide_index=True, width="stretch")
    b.subheader("Products")
    b.dataframe(pp[["product", "anomaly_score"]].head(15), hide_index=True, width="stretch")
    st.caption("See the Supply-Chain Risk page for the resulting composite scores.")