"""Demand forecasting page: pick a product and horizon, see history, forecast and interval."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from app.core.config import get_business_config
from ml.forecasting import MODEL_LABELS, load_outputs
from ml.forecasting.forecaster import build_series
from ml.forecasting.plots import fig_forecast
from ml.preprocessing import load_processed

st.set_page_config(page_title="SupplyPulse - Forecasting", page_icon="📈", layout="wide")
from dashboard.components.ui_helpers import load_custom_css
load_custom_css()
from dashboard.components.auth_ui import require_login  # noqa: E402
require_login()
st.title("📈 Demand Forecasting")
st.caption("Forecasts are produced by `python -m scripts.run_forecasting` and evaluated with a rolling backtest.")


@st.cache_data(show_spinner="Loading data...")
def load():
    t = load_processed()
    fc, metrics = load_outputs()
    return t["sales_history"], t["products"], fc, metrics


try:
    sales, products, fc_all, metrics = load()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

cfg = get_business_config()["forecasting"]
products = products[products["product_id"].isin(fc_all["product_id"].unique())].sort_values("product_id")
c1, c2, c3 = st.columns([3, 1, 2])
name = c1.selectbox("Product", products["product_name"])
horizon = c2.selectbox("Horizon (days)", [7, 30, 90], index=1)
pid = int(products.loc[products["product_name"] == name, "product_id"].iloc[0])
pm = metrics[metrics["product_id"] == pid]
best_model = pm[pm["is_best"]]["model"].iloc[0]
choice = c3.selectbox("Model", ["Best for this product"] + list(MODEL_LABELS.values()))
model = best_model if choice.startswith("Best") else {v: k for k, v in MODEL_LABELS.items()}[choice]

fc = fc_all[(fc_all["product_id"] == pid) & (fc_all["model"] == model) & (fc_all["day_ahead"] <= horizon)]
hist = build_series(sales, pid, cfg)
recent_avg = hist.iloc[-30:].mean()

k = st.columns(4)
k[0].metric("Forecast total (units)", f"{fc['yhat'].sum():,.0f}")
k[1].metric("Forecast daily average", f"{fc['yhat'].mean():.1f}", f"{fc['yhat'].mean() - recent_avg:+.1f} vs last 30 days")
k[2].metric("Last 30 days daily average", f"{recent_avg:.1f}")
k[3].metric("Model used", MODEL_LABELS[model])

st.plotly_chart(fig_forecast(hist, fc, f"{name}: {horizon}-day forecast", level=cfg["interval_level"]), width="stretch")

st.subheader("How accurate is each model for this product?")
tbl = pm[["model", "mae", "rmse", "mape", "wape", "interval_coverage"]].copy()
tbl["model"] = tbl["model"].map(MODEL_LABELS)
tbl.columns = ["Model", "MAE (units/day)", "RMSE", "MAPE %", "WAPE %", "Interval coverage %"]
st.dataframe(tbl.round(2), hide_index=True, width="stretch")
st.caption(f"Backtest: last {cfg['backtest_folds']} windows of {cfg['backtest_horizon_days']} days; each model is fitted only on data "
           "before the window it forecasts. MAPE ignores days with zero demand. Coverage should be close to "
           f"{int(cfg['interval_level'] * 100)}%.")

with st.expander("Overall results across all products"):
    g = metrics.groupby("model")[["mae", "rmse", "mape", "wape", "interval_coverage"]].mean().round(2)
    g.index = g.index.map(MODEL_LABELS)
    st.dataframe(g, width="stretch")
    wins = metrics[metrics["is_best"]].drop_duplicates("product_id")["model"].map(MODEL_LABELS).value_counts()
    st.write("Products where each model has the lowest RMSE:", wins.to_dict())

st.info("Limitations: models capture the recent level, trend and weekly pattern only. Yearly seasonality and future "
        "promotions are not modelled, and all accuracy figures come from synthetic data, so they do not predict real-world accuracy.")
