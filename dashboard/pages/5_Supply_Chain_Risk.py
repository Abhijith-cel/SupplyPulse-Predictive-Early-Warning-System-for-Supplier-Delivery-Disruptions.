"""Supply-chain risk scoring (Module 12): supplier, shipment and product risk rankings."""
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plotly.express as px
import streamlit as st

from dashboard.components.labels import relabel_tables
from ml.risk_scoring.scorer import LEVELS, UNKNOWN, RiskConfig, load_processed_tables, run_risk_scoring

log = logging.getLogger(__name__)
COLORS = {"Low": "#2e9e6b", "Medium": "#e0a526", "High": "#e8742a", "Critical": "#c9302c", UNKNOWN: "#8a8f98"}

st.set_page_config(page_title="Supply-Chain Risk", layout="wide")
from dashboard.components.ui_helpers import load_custom_css
load_custom_css()
from dashboard.components.auth_ui import require_login  # noqa: E402
require_login()
st.title("Supply-Chain Risk")
st.caption("Composite risk = Delay x 0.35 + Stockout x 0.45 + Anomaly x 0.20 (weights and thresholds come from config/settings.yaml). "
           "Inputs are the existing delay and stockout models; scores are 0-100.")


@st.cache_data(ttl=300, show_spinner="Scoring with the trained models...")
def load():
    return run_risk_scoring(relabel_tables(load_processed_tables()))   # names shown as labels


try:
    report, delay_scores, stockout_scores = load()
    cfg = RiskConfig.from_settings()
except FileNotFoundError as e:
    st.error(f"{e}\n\nTrain the models and run preprocessing first (see README).")
    st.stop()
except Exception as e:  # shown to the user, full trace goes to the log
    log.exception("Risk scoring failed")
    st.error(f"Risk scoring failed: {e}")
    st.stop()

for note in report.limitations:
    (st.warning if "PROVISIONAL" in note else st.info)(note)

with st.sidebar:
    st.subheader("Settings in use")
    st.write({k: f"{v:.0%}" for k, v in cfg.weights.items()})
    st.write({k: f">= {v:g}" for k, v in cfg.thresholds.items()})
    levels = st.multiselect("Show risk levels", [*LEVELS, UNKNOWN], default=[*LEVELS])
    top_n = st.slider("Rows in charts", 5, 50, 15)
    if st.button("Re-run scoring"):
        load.clear()
        st.rerun()

c = st.columns(5)
c[0].metric("Critical products", report.level_counts("products")["Critical"])
c[1].metric("High products", report.level_counts("products")["High"])
c[2].metric("High/Critical suppliers", report.level_counts("suppliers")["High"] + report.level_counts("suppliers")["Critical"])
c[3].metric("High/Critical shipments", report.level_counts("shipments")["High"] + report.level_counts("shipments")["Critical"])
c[4].metric("Entities with partial data", int(report.products["partial"].sum() + report.suppliers["partial"].sum()
                                                  + report.shipments["partial"].sum()))
st.caption("'Partial' = a component was unavailable (e.g. no open order, no outlier data). It is left out and the remaining "
           "weights are re-normalised; it is never counted as zero risk.")


NAME_FOR = {"supplier_id": "supplier_name", "product_id": "product_name"}


def entity_label(df, label_col):
    """Readable chart/table label: the supplier / product label, or 'PO 12 - product label' for shipments."""
    name_col = NAME_FOR.get(label_col)
    if name_col and name_col in df:
        return df[name_col].astype(str)
    if label_col == "po_id" and "product_name" in df:
        return "PO " + df["po_id"].astype(str) + " \u2014 " + df["product_name"].astype(str)
    return df[label_col].astype(str)


def show(df, label_col, title, hover):
    df = df[df["risk_level"].isin(levels)]
    if df.empty:
        st.info("Nothing to show for the selected levels.")
        return
    top = df.head(top_n).copy()
    top["label"] = entity_label(top, label_col)
    fig = px.bar(top.iloc[::-1], x="risk_score", y="label", color="risk_level", color_discrete_map=COLORS, orientation="h",
                 range_x=[0, 100], hover_data=[h for h in hover if h in top], title=title,
                 labels={"risk_score": "Composite risk (0-100)", "label": ""})
    st.plotly_chart(fig)
    cols = [c_ for c_ in ([] if label_col in NAME_FOR else [label_col]) + ["product_name", "supplier_name", "region", "risk_score", "risk_level", "delay_score",
                          "stockout_score", "anomaly_score", "missing_components", "open_orders", "worst_warehouse_id",
                          "expected_delivery", "stockout_reason"] if c_ in df]
    st.dataframe(df[cols], hide_index=True, column_config={
        "risk_score": st.column_config.ProgressColumn("risk score", min_value=0, max_value=100, format="%.1f"),
        "delay_score": st.column_config.NumberColumn(format="%.1f"),
        "stockout_score": st.column_config.NumberColumn(format="%.1f"),
        "anomaly_score": st.column_config.NumberColumn("anomaly score", format="%.1f")})
    st.download_button("Download CSV", df[cols].to_csv(index=False).encode(), f"{label_col}_risk.csv", "text/csv",
                       key=f"dl_{label_col}")


t_sup, t_ship, t_prod = st.tabs(["Suppliers", "Shipments", "Products"])
with t_sup:
    st.caption("Suppliers with open orders: mean delay risk of their open orders, worst stockout risk among the products "
               "they have on order, and their Module 11 anomaly score.")
    show(report.suppliers, "supplier_id", "Top supplier risks", ["delay_probability", "open_orders"])
with t_ship:
    st.caption("Open shipments: the shipment's own delay risk, the stockout risk of the product it feeds, and its own Module 11 anomaly score.")
    show(report.shipments, "po_id", "Top shipment risks", ["supplier_name", "product_name", "delay_probability"])
with t_prod:
    st.caption("Products: worst open-order delay risk, stockout risk in the riskiest warehouse, and the highest recent Module 11 anomaly score.")
    show(report.products, "product_id", "Top product risks", ["delay_probability", "stockout_probability", "worst_warehouse_id"])