"""
Feature engineering for stockout prediction.

Question answered: "For a product in a warehouse that still has stock today, will its stock hit ZERO
at some point in the next `horizon_days` days?"

GOLDEN RULE (no leakage): every feature for day t uses information available at the END of day t:
stock up to t, sales up to t, purchase orders placed up to t, deliveries completed up to t.
The label looks at days t+1 ... t+horizon only.

Limitation (stated honestly): sales are recorded per product, not per warehouse, so warehouse demand is
estimated from the warehouse's own stock drawdown (days where stock fell and no delivery arrived).
Purchase orders carry no warehouse either, so "open orders" are counted per product.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.config import get_business_config
from ml.delay_prediction.features import _delivered, add_history_features

NUMERIC = ["stock_level", "reorder_point", "stock_to_reorder", "avg_use_7d", "avg_use_28d", "days_of_cover",
           "days_since_receipt", "sales_7d", "sales_trend", "seasonality_flag", "month",
           "open_po_count", "open_po_qty", "days_to_expected", "overdue_days", "oldest_open_age",
           "reliability_score", "avg_lead_time", "hist_delay_rate", "recent_delay_rate",
           "cover_minus_lead", "cover_minus_expected"]
CATEGORICAL = ["category"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "stockout_soon"
WARMUP_DAYS = 28            # first rows of every series lack a full history window

FEATURE_HELP = {
    "stock_level": "units in stock today",
    "reorder_point": "warehouse reorder point",
    "stock_to_reorder": "stock divided by reorder point (below 1 = under the reorder point)",
    "avg_use_7d": "average units used per day, last 7 days (estimated from stock drawdown)",
    "avg_use_28d": "average units used per day, last 28 days",
    "days_of_cover": "stock divided by recent daily use = days until empty at the current pace",
    "days_since_receipt": "days since the last delivery arrived",
    "sales_7d": "average product sales per day, last 7 days",
    "sales_trend": "sales last 7 days vs last 28 days (above 1 = demand rising)",
    "seasonality_flag": "peak-season month (Nov/Dec)",
    "month": "calendar month",
    "open_po_count": "purchase orders for this product still not delivered",
    "open_po_qty": "units on those open orders",
    "days_to_expected": "days until the soonest open order is due (negative = overdue)",
    "overdue_days": "days the soonest open order is already late",
    "oldest_open_age": "age in days of the oldest open order",
    "reliability_score": "supplier's stated reliability score",
    "avg_lead_time": "supplier's average lead time",
    "hist_delay_rate": "supplier's historical delay rate (before today)",
    "recent_delay_rate": "supplier's recent delay rate (before today)",
    "cover_minus_lead": "days of cover minus supplier lead time (negative = stock runs out before a new order could arrive)",
    "cover_minus_expected": "days of cover minus days until the open order is due (negative = stock runs out first)",
    "category": "product category",
}


def _series_features(inv: pd.DataFrame) -> pd.DataFrame:
    """Stock-based features, computed separately for every product-warehouse series."""
    inv = inv.sort_values(["product_id", "warehouse_id", "date"]).reset_index(drop=True)
    g = inv.groupby(["product_id", "warehouse_id"], sort=False)
    prev = g["stock_level"].shift(1)
    drop = prev - inv["stock_level"]
    receipt = inv["stock_level"] > prev                       # stock rose -> a delivery arrived that day
    inv["use"] = drop.where(~receipt & prev.notna())          # consumption is only observable on non-delivery days
    gu = inv.groupby(["product_id", "warehouse_id"], sort=False)["use"]
    inv["avg_use_7d"] = gu.transform(lambda s: s.rolling(7, min_periods=3).mean())
    inv["avg_use_28d"] = gu.transform(lambda s: s.rolling(28, min_periods=7).mean())
    inv["days_of_cover"] = inv["stock_level"] / inv["avg_use_7d"].clip(lower=0.5)
    inv["stock_to_reorder"] = inv["stock_level"] / inv["reorder_point"].clip(lower=1)

    # days since last delivery (counted from the series start when none yet)
    idx = np.arange(len(inv))
    last = pd.Series(np.where(receipt, idx, np.nan), index=inv.index)
    last = last.groupby([inv["product_id"], inv["warehouse_id"]], sort=False).ffill()
    start = inv.groupby(["product_id", "warehouse_id"], sort=False).cumcount()
    inv["days_since_receipt"] = np.where(last.notna(), idx - last, start)
    inv["row_in_series"] = start
    return inv


def _sales_features(sales: pd.DataFrame) -> pd.DataFrame:
    s = sales.sort_values(["product_id", "date"]).copy()
    g = s.groupby("product_id", sort=False)["units_sold"]
    s["sales_7d"] = g.transform(lambda x: x.rolling(7, min_periods=3).mean())
    s["sales_28d"] = g.transform(lambda x: x.rolling(28, min_periods=7).mean())
    s["sales_trend"] = s["sales_7d"] / s["sales_28d"].clip(lower=0.5)
    return s[["product_id", "date", "sales_7d", "sales_trend", "seasonality_flag"]]


def _open_po_features(inv_dates: pd.DatetimeIndex, products: list[int], po: pd.DataFrame,
                      ship: pd.DataFrame) -> pd.DataFrame:
    """Per product and day: purchase orders placed on/before the day and not delivered by the end of that day."""
    orders = po.merge(ship[["po_id", "actual_delivery_date"]], on="po_id", how="left")
    days = inv_dates.to_numpy("datetime64[ns]")
    out = []
    for pid in products:
        o = orders[orders["product_id"] == pid]
        od = o["order_date"].to_numpy("datetime64[ns]")
        ex = o["expected_delivery"].to_numpy("datetime64[ns]")
        ad = o["actual_delivery_date"].to_numpy("datetime64[ns]")      # NaT when still open
        qty = o["quantity"].to_numpy(float)
        placed = od[None, :] <= days[:, None]
        delivered = (~np.isnat(ad))[None, :] & (ad[None, :] <= days[:, None])
        is_open = placed & ~delivered                                   # (days x orders)
        to_exp = (ex[None, :] - days[:, None]).astype("timedelta64[D]").astype(float)
        age = (days[:, None] - od[None, :]).astype("timedelta64[D]").astype(float)
        min_exp = np.where(is_open, to_exp, np.inf).min(axis=1) if len(o) else np.full(len(days), np.inf)
        max_age = np.where(is_open, age, -np.inf).max(axis=1) if len(o) else np.full(len(days), -np.inf)
        has = is_open.any(axis=1) if len(o) else np.zeros(len(days), bool)
        out.append(pd.DataFrame({
            "product_id": pid, "date": inv_dates,
            "open_po_count": is_open.sum(axis=1), "open_po_qty": (is_open * qty[None, :]).sum(axis=1),
            "days_to_expected": np.where(has, min_exp, np.nan),
            "overdue_days": np.where(has, np.clip(-min_exp, 0, None), 0.0),
            "oldest_open_age": np.where(has, max_age, np.nan)}))
    return pd.concat(out, ignore_index=True)


def build_panel(tables: dict[str, pd.DataFrame], horizon: int | None = None) -> pd.DataFrame:
    """One row per product, warehouse and day with features (and the label where the future is known)."""
    cfg = get_business_config()
    horizon = horizon or cfg["stockout_model"]["horizon_days"]
    thr, window = cfg["delay"]["threshold_days"], cfg["delay_model"]["history_window"]

    df = _series_features(tables["inventory"].copy())
    df = df.merge(_sales_features(tables["sales_history"]), on=["product_id", "date"], how="left")
    dates = pd.DatetimeIndex(sorted(df["date"].unique()))
    df = df.merge(_open_po_features(dates, sorted(df["product_id"].unique()), tables["purchase_orders"],
                                    tables["shipments"]), on=["product_id", "date"], how="left")

    prod = tables["products"][["product_id", "category"]]
    main_sup = (tables["purchase_orders"].groupby("product_id")["supplier_id"]
                .agg(lambda s: s.value_counts().index[0]).rename("supplier_id").reset_index())
    sup = tables["suppliers"][["supplier_id", "reliability_score", "avg_lead_time"]]
    df = df.merge(prod, on="product_id", how="left").merge(main_sup, on="product_id", how="left") \
           .merge(sup, on="supplier_id", how="left")
    hist = add_history_features(df[["supplier_id", "date"]].rename(columns={"date": "order_date"}),
                                _delivered(tables), tables["purchase_orders"], thr, window)
    df["hist_delay_rate"] = hist["hist_delay_rate"].to_numpy()
    df["recent_delay_rate"] = hist["recent_delay_rate"].to_numpy()

    df["month"] = df["date"].dt.month
    df["cover_minus_lead"] = df["days_of_cover"] - df["avg_lead_time"]
    df["cover_minus_expected"] = df["days_of_cover"] - df["days_to_expected"]

    # label: does stock hit zero on any of the next `horizon` days?  (unknown near the end of the data)
    df = df.sort_values(["product_id", "warehouse_id", "date"]).reset_index(drop=True)
    zero = (df["stock_level"] == 0).astype(float)
    key = [df["product_id"], df["warehouse_id"]]
    csum = zero.groupby(key, sort=False).cumsum()
    ahead = csum.groupby(key, sort=False).shift(-horizon)
    df[TARGET] = np.where(ahead.notna(), (ahead - csum) > 0, np.nan)
    df["label_end_date"] = df["date"] + pd.Timedelta(days=horizon)
    return df.drop(columns=["use"])


def build_dataset(tables: dict[str, pd.DataFrame], horizon: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (labelled rows for training/testing, current rows = latest day of every series)."""
    panel = build_panel(tables, horizon)
    ok = (panel["row_in_series"] >= WARMUP_DAYS) & (panel["stock_level"] > 0) & panel[TARGET].notna()
    labelled = panel[ok].copy()
    labelled[TARGET] = labelled[TARGET].astype(int)
    current = panel[panel["date"] == panel["date"].max()].copy()
    return labelled.reset_index(drop=True), current.reset_index(drop=True)
