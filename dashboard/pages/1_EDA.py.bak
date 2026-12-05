"""EDA page: supplier, shipment, inventory and sales analysis from the cleaned data."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from app.core.config import get_business_config
from ml.preprocessing import load_processed
from ml.preprocessing import eda

st.set_page_config(page_title="SupplyPulse - EDA", page_icon="📊", layout="wide")
st.title("📊 Exploratory Data Analysis")
st.caption("Source: cleaned files in data/processed/ (created by `python -m scripts.run_preprocessing`).")


@st.cache_data(show_spinner="Loading processed data...")
def load():
    return load_processed()


try:
    t = load()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

cfg = get_business_config()
thr = cfg["delay"]["threshold_days"]
sup_cfg = cfg["supplier"]
st.sidebar.markdown(f"**Delay threshold:** > {thr} day(s) vs expected delivery  \n*(change in config/settings.yaml)*")

tab_sup, tab_ship, tab_inv, tab_sales = st.tabs(["Suppliers", "Shipments", "Inventory", "Sales"])

with tab_sup:
    s = eda.supplier_summary(t["suppliers"], t["purchase_orders"], t["shipments"], thr, sup_cfg)
    c1, c2 = st.columns(2)
    regions = c1.multiselect("Region", sorted(s["region"].dropna().unique()), default=[])
    labels = c2.multiselect("Reliability label", ["High", "Moderate", "Low"], default=[])
    mask = pd.Series(True, index=s.index)
    if regions:
        mask &= s["region"].isin(regions)
    if labels:
        mask &= s["reliability_label"].isin(labels)
    v = s[mask]
    show = v[["supplier_name", "region", "total_orders", "delivered_orders", "delayed_orders", "delay_rate",
              "avg_delay_days", "max_delay_days", "avg_lead_time_actual", "reliability_score",
              "reliability_label", "trend"]].sort_values("delay_rate", ascending=False).copy()
    show["delay_rate"] = (show["delay_rate"] * 100).round(1)
    show = show.rename(columns={"delay_rate": "delay_rate_%"}).round(2)
    st.dataframe(show, width="stretch", hide_index=True)
    st.caption(f"Labels come from thresholds in config/settings.yaml: reliability High ≥ {sup_cfg['reliability_high']}, "
               f"Moderate ≥ {sup_cfg['reliability_moderate']}. Trend compares the last {sup_cfg['trend_window_days']} days "
               f"with earlier history (change of ≥ {sup_cfg['trend_change_pp']} percentage points).")
    st.plotly_chart(eda.fig_supplier_delay_rate(v), width="stretch")
    st.plotly_chart(eda.fig_reliability_vs_delay(v), width="stretch")

with tab_ship:
    k = eda.shipment_kpis(t["shipments"], t["purchase_orders"], thr)
    cols = st.columns(5)
    cols[0].metric("On-time deliveries", f"{k['on_time_pct']:.1f}%")
    cols[1].metric("Delayed deliveries", f"{k['delayed']:,}")
    cols[2].metric("Avg delay (days)", f"{k['avg_delay_days']:.2f}")
    cols[3].metric("Avg transit (days)", f"{k['avg_transit_days']:.1f}")
    cols[4].metric("In transit now", f"{k['in_transit']:,}")
    st.plotly_chart(eda.fig_delay_trend(eda.monthly_delay_trend(t["shipments"], t["purchase_orders"], thr)), width="stretch")
    st.plotly_chart(eda.fig_delay_distribution(t["shipments"], t["purchase_orders"]), width="stretch")

with tab_inv:
    snap, last = eda.inventory_snapshot(t["inventory"], t["products"])
    cols = st.columns(4)
    cols[0].metric("Snapshot date", str(last.date()))
    cols[1].metric("Units in stock", f"{int(snap['stock'].sum()):,}")
    cols[2].metric("Inventory value", f"{snap['stock_value'].sum():,.0f}")
    cols[3].metric("Products at/below reorder point", int(snap["below_reorder_point"].sum()))
    st.markdown("**Low-stock products** (stock ≤ reorder point)")
    st.dataframe(snap[snap["below_reorder_point"]][["product_name", "category", "stock", "reorder_point", "safety_stock"]]
                 .sort_values("stock"), width="stretch", hide_index=True)
    st.plotly_chart(eda.fig_inventory_health(eda.inventory_daily_health(t["inventory"])), width="stretch")

with tab_sales:
    freq = st.radio("Granularity", ["Daily", "Weekly", "Monthly"], index=1, horizontal=True)
    code = {"Daily": "D", "Weekly": "W", "Monthly": "M"}[freq]
    st.plotly_chart(eda.fig_sales_trend(eda.sales_by_period(t["sales_history"], code), freq.lower()), width="stretch")
    c1, c2 = st.columns(2)
    c1.plotly_chart(eda.fig_seasonality(eda.monthly_seasonality(t["sales_history"])), width="stretch")
    c2.plotly_chart(eda.fig_top_products(eda.top_products(t["sales_history"], t["products"])), width="stretch")
    p = eda.promotion_effect(t["sales_history"])
    st.info(f"Promotion effect: on promotion days, median product demand is {p['median_uplift_pct']:+.1f}% "
            f"versus non-promotion days (across {p['products']} products).")
