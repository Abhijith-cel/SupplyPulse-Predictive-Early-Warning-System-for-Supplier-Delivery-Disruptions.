"""
EDA / analytics functions. Each returns a DataFrame or dict (testable) and each chart is a separate
function returning a Plotly figure.

Definitions (used consistently across the app):
  delayed        : delivered shipment with delay_days > delay threshold (config/settings.yaml)
  delay_days     : actual_delivery_date - expected_delivery   (negative = early)
  avg_delay_days : mean of max(delay_days, 0) over delivered orders
  lead time      : actual_delivery_date - order_date (days)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# ------------------------------------------------------------------ supplier / shipment
def _delivered(shipments: pd.DataFrame, purchase_orders: pd.DataFrame) -> pd.DataFrame:
    cols = ["po_id", "supplier_id", "product_id", "order_date", "expected_delivery"]
    d = shipments.merge(purchase_orders[cols], on="po_id", how="inner")
    return d[d["status"] == "Delivered"].copy()


def _trend_label(recent_rate, prior_rate, recent_n, cfg) -> str:
    if recent_n < cfg["trend_min_orders"] or pd.isna(prior_rate) or pd.isna(recent_rate):
        return "Insufficient data"
    diff = recent_rate - prior_rate
    if diff >= cfg["trend_change_pp"] / 100:
        return "Declining"
    if diff <= -cfg["trend_change_pp"] / 100:
        return "Improving"
    return "Stable"


def _reliability_label(score: float, cfg: dict) -> str:
    if pd.isna(score):
        return "Unknown"
    if score >= cfg["reliability_high"]:
        return "High"
    return "Moderate" if score >= cfg["reliability_moderate"] else "Low"


def supplier_summary(suppliers, purchase_orders, shipments, delay_threshold: float, supplier_cfg: dict) -> pd.DataFrame:
    """One row per supplier: volumes, delay metrics, lead time, reliability and recent trend."""
    d = _delivered(shipments, purchase_orders)
    d["delayed"] = d["delay_days"] > delay_threshold
    d["delay_pos"] = d["delay_days"].clip(lower=0)
    d["lead_time"] = (d["actual_delivery_date"] - d["order_date"]).dt.days
    agg = d.groupby("supplier_id").agg(
        delivered_orders=("po_id", "size"), delayed_orders=("delayed", "sum"),
        avg_delay_days=("delay_pos", "mean"), max_delay_days=("delay_days", "max"),
        avg_lead_time_actual=("lead_time", "mean"))
    agg["delay_rate"] = agg["delayed_orders"] / agg["delivered_orders"]
    total = purchase_orders.groupby("supplier_id").size().rename("total_orders")
    out = (suppliers.set_index("supplier_id")[["supplier_name", "region", "avg_lead_time", "reliability_score"]]
           .join(total).join(agg).reset_index())
    out["total_orders"] = out["total_orders"].fillna(0).astype(int)

    # recent trend: delay rate in the last N days of data vs all earlier deliveries
    cutoff = d["actual_delivery_date"].max() - pd.Timedelta(days=supplier_cfg["trend_window_days"])
    recent = d[d["actual_delivery_date"] > cutoff].groupby("supplier_id")["delayed"].agg(
        recent_delay_rate="mean", recent_n="size")
    prior = d[d["actual_delivery_date"] <= cutoff].groupby("supplier_id")["delayed"].mean().rename("prior_delay_rate")
    out = out.merge(recent, on="supplier_id", how="left").merge(prior, on="supplier_id", how="left")
    out["recent_n"] = out["recent_n"].fillna(0).astype(int)
    out["trend"] = [_trend_label(r, p, n, supplier_cfg) for r, p, n in
                    zip(out["recent_delay_rate"], out["prior_delay_rate"], out["recent_n"])]
    out["reliability_label"] = out["reliability_score"].apply(lambda s: _reliability_label(s, supplier_cfg))
    return out


def shipment_kpis(shipments, purchase_orders, delay_threshold: float) -> dict:
    d = _delivered(shipments, purchase_orders)
    delayed = d["delay_days"] > delay_threshold
    return {
        "delivered": int(len(d)),
        "in_transit": int((shipments["status"] == "In Transit").sum()),
        "on_time_pct": float(100 * (1 - delayed.mean())) if len(d) else float("nan"),
        "delayed": int(delayed.sum()),
        "avg_delay_days": float(d["delay_days"].clip(lower=0).mean()) if len(d) else float("nan"),
        "avg_transit_days": float(d["transit_days"].mean()) if len(d) else float("nan"),
    }


def monthly_delay_trend(shipments, purchase_orders, delay_threshold: float) -> pd.DataFrame:
    d = _delivered(shipments, purchase_orders)
    d["month"] = d["actual_delivery_date"].dt.to_period("M").dt.to_timestamp()
    d["delayed"] = d["delay_days"] > delay_threshold
    return (d.groupby("month").agg(delay_rate=("delayed", "mean"), avg_delay_days=("delay_days", lambda s: s.clip(lower=0).mean()),
                                   deliveries=("po_id", "size")).reset_index())


# ------------------------------------------------------------------ inventory
def inventory_snapshot(inventory, products) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Latest stock per product (summed over warehouses) vs summed warehouse reorder points."""
    last = inventory["date"].max()
    snap = (inventory[inventory["date"] == last].groupby("product_id")
            .agg(stock=("stock_level", "sum"), reorder_point=("reorder_point", "sum")).reset_index())
    snap = snap.merge(products[["product_id", "product_name", "category", "unit_price", "safety_stock"]], on="product_id")
    snap["stock_value"] = snap["stock"] * snap["unit_price"]
    snap["below_reorder_point"] = snap["stock"] <= snap["reorder_point"]
    return snap, last


def inventory_daily_health(inventory) -> pd.DataFrame:
    """Per day: share of product-warehouse rows at/below reorder point, and share at zero stock."""
    g = inventory.assign(below=inventory["stock_level"] <= inventory["reorder_point"],
                         zero=inventory["stock_level"] == 0).groupby("date")
    return g.agg(below_reorder_share=("below", "mean"), stockout_share=("zero", "mean")).reset_index()


# ------------------------------------------------------------------ sales
def sales_by_period(sales, freq: str = "W") -> pd.DataFrame:
    """Total units sold per period. freq: D, W or M."""
    rule = {"D": "D", "W": "W", "M": "MS"}[freq]
    return sales.set_index("date")["units_sold"].resample(rule).sum().rename("units_sold").reset_index()


def monthly_seasonality(sales) -> pd.DataFrame:
    """Average total daily units by calendar month (across all years)."""
    daily = sales.groupby("date")["units_sold"].sum().reset_index()
    out = daily.groupby(daily["date"].dt.month)["units_sold"].mean().rename("avg_daily_units").reset_index()
    return out.rename(columns={"date": "month"})


def promotion_effect(sales) -> dict:
    """Per product: mean units on promo days / mean units on non-promo days. Returns the median uplift."""
    m = sales.groupby(["product_id", "promotions"])["units_sold"].mean().unstack()
    if 1 not in m.columns or 0 not in m.columns:
        return {"median_uplift_pct": float("nan"), "products": 0}
    ratio = (m[1] / m[0]).replace([np.inf, -np.inf], np.nan).dropna()
    return {"median_uplift_pct": float((ratio.median() - 1) * 100), "products": int(len(ratio))}


def top_products(sales, products, n: int = 10) -> pd.DataFrame:
    t = sales.groupby("product_id")["units_sold"].sum().nlargest(n).reset_index()
    return t.merge(products[["product_id", "product_name", "category"]], on="product_id")


# ------------------------------------------------------------------ charts
_PX = dict(template="plotly_white")


def fig_supplier_delay_rate(s: pd.DataFrame):
    d = s.dropna(subset=["delay_rate"]).sort_values("delay_rate", ascending=False)
    f = px.bar(d, x="delay_rate", y="supplier_name", color="region", orientation="h",
               title="Delay rate by supplier", **_PX)       # horizontal: long supplier labels stay readable
    f.update_xaxes(tickformat=".0%", title="Delay rate"); f.update_yaxes(title=None, autorange="reversed")
    f.update_layout(height=max(320, 30 * len(d) + 120))
    return f


def fig_reliability_vs_delay(s: pd.DataFrame):
    f = px.scatter(s.dropna(subset=["delay_rate"]), x="reliability_score", y="delay_rate", size="total_orders",
                   color="region", hover_name="supplier_name",
                   title="Stated reliability score vs observed delay rate", **_PX)
    f.update_yaxes(tickformat=".0%", title="Observed delay rate"); f.update_xaxes(title="Reliability score")
    return f


def fig_delay_distribution(shipments, purchase_orders):
    d = _delivered(shipments, purchase_orders)
    f = px.histogram(d, x="delay_days", nbins=40, title="Delay distribution (days vs expected delivery; negative = early)", **_PX)
    f.update_xaxes(title="Delay (days)"); f.update_yaxes(title="Shipments")
    return f


def fig_delay_trend(trend: pd.DataFrame):
    f = go.Figure()
    f.add_bar(x=trend["month"], y=trend["deliveries"], name="Deliveries", opacity=0.25, yaxis="y2")
    f.add_scatter(x=trend["month"], y=trend["delay_rate"], name="Delay rate", mode="lines+markers")
    f.update_layout(title="Monthly delay rate", template="plotly_white",
                    yaxis=dict(tickformat=".0%", title="Delay rate"),
                    yaxis2=dict(overlaying="y", side="right", title="Deliveries", showgrid=False))
    return f


def fig_inventory_health(h: pd.DataFrame):
    f = px.line(h, x="date", y=["below_reorder_share", "stockout_share"],
                title="Share of stock positions at/below reorder point and at zero stock", **_PX)
    f.update_yaxes(tickformat=".0%", title="Share"); f.update_xaxes(title=None)
    return f


def fig_sales_trend(p: pd.DataFrame, freq_name: str):
    return px.line(p, x="date", y="units_sold", title=f"Total demand ({freq_name})", **_PX)


def fig_seasonality(m: pd.DataFrame):
    f = px.bar(m, x="month", y="avg_daily_units", title="Average daily demand by calendar month", **_PX)
    f.update_xaxes(dtick=1, title="Month")
    return f


def fig_top_products(t: pd.DataFrame):
    return px.bar(t, x="units_sold", y="product_name", orientation="h", color="category",
                  title="Top products by units sold", **_PX).update_yaxes(autorange="reversed", title=None)