"""
Feature engineering for supplier delay prediction.

GOLDEN RULE (no leakage): a feature for an order may only use information that existed on the order
date. Supplier history is therefore computed from deliveries whose actual_delivery_date is STRICTLY
BEFORE the order date. The same function builds training rows and live predictions, so there is no
train/serve mismatch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.config import get_business_config

NUMERIC = ["reliability_score", "avg_lead_time", "expected_lead_days", "quantity", "order_value",
           "day_of_week", "month", "hist_orders", "hist_delay_rate", "hist_avg_delay", "hist_max_delay",
           "recent_delay_rate", "recent_avg_delay", "supplier_open_orders"]
CATEGORICAL = ["region", "category"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "is_delayed"

FEATURE_HELP = {
    "reliability_score": "supplier's stated reliability score",
    "avg_lead_time": "supplier's average lead time",
    "expected_lead_days": "promised lead time of this order",
    "quantity": "order quantity",
    "order_value": "order value (quantity x unit price)",
    "day_of_week": "day of week the order was placed",
    "month": "month the order was placed",
    "hist_orders": "number of earlier delivered orders from this supplier",
    "hist_delay_rate": "supplier's historical delay rate",
    "hist_avg_delay": "supplier's historical average delay (days)",
    "hist_max_delay": "supplier's worst historical delay (days)",
    "recent_delay_rate": "supplier's recent delay rate",
    "recent_avg_delay": "supplier's recent average delay (days)",
    "supplier_open_orders": "supplier's orders still open when this order was placed",
    "region": "supplier region",
    "category": "product category",
}


def add_history_features(orders: pd.DataFrame, delivered: pd.DataFrame, all_orders: pd.DataFrame,
                         delay_threshold: float, window: int) -> pd.DataFrame:
    """
    For every order, summarise the supplier's deliveries completed strictly before order_date.
      orders      : rows to featurise (needs supplier_id, order_date)
      delivered   : delivered shipments (supplier_id, actual_delivery_date, delay_days)
      all_orders  : every purchase order (supplier_id, order_date) - used to count orders still open
    """
    out = orders.reset_index(drop=True).copy()
    names = ["hist_orders", "hist_delay_rate", "hist_avg_delay", "hist_max_delay",
             "recent_delay_rate", "recent_avg_delay", "supplier_open_orders"]
    res = {c: np.full(len(out), np.nan) for c in names}
    order_dates = out["order_date"].to_numpy("datetime64[ns]")

    for sid, idx in out.groupby("supplier_id").indices.items():
        od = order_dates[idx]
        ao = np.sort(all_orders.loc[all_orders["supplier_id"] == sid, "order_date"].to_numpy("datetime64[ns]"))
        d = delivered[delivered["supplier_id"] == sid].sort_values("actual_delivery_date")
        if d.empty:
            res["hist_orders"][idx] = 0
            res["supplier_open_orders"][idx] = np.searchsorted(ao, od, side="left")
            continue
        dd = d["actual_delivery_date"].to_numpy("datetime64[ns]")
        delay = d["delay_days"].to_numpy(float)
        late = (delay > delay_threshold).astype(float)
        pos = np.clip(delay, 0, None)
        c_late = np.concatenate([[0.0], np.cumsum(late)])
        c_pos = np.concatenate([[0.0], np.cumsum(pos)])
        c_max = np.maximum.accumulate(pos)

        n = np.searchsorted(dd, od, side="left")          # deliveries strictly before the order date
        k = np.maximum(n - window, 0)
        m = n - k                                          # size of the "recent" window (<= window)
        has = n > 0
        safe_n, safe_m = np.maximum(n, 1), np.maximum(m, 1)
        res["hist_orders"][idx] = n
        res["hist_delay_rate"][idx] = np.where(has, c_late[n] / safe_n, np.nan)
        res["hist_avg_delay"][idx] = np.where(has, c_pos[n] / safe_n, np.nan)
        res["hist_max_delay"][idx] = np.where(has, c_max[np.maximum(n - 1, 0)], np.nan)
        res["recent_delay_rate"][idx] = np.where(has, (c_late[n] - c_late[k]) / safe_m, np.nan)
        res["recent_avg_delay"][idx] = np.where(has, (c_pos[n] - c_pos[k]) / safe_m, np.nan)
        res["supplier_open_orders"][idx] = np.clip(np.searchsorted(ao, od, side="left") - n, 0, None)

    for c, v in res.items():
        out[c] = v
    return out


def _delivered(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    s = tables["shipments"].merge(tables["purchase_orders"][["po_id", "supplier_id"]], on="po_id", how="inner")
    return s[(s["status"] == "Delivered") & s["actual_delivery_date"].notna() & s["delay_days"].notna()]


def build_features(tables: dict[str, pd.DataFrame], orders: pd.DataFrame | None = None) -> pd.DataFrame:
    """Feature table for `orders` (default: all purchase orders)."""
    cfg = get_business_config()
    thr, window = cfg["delay"]["threshold_days"], cfg["delay_model"]["history_window"]
    po = tables["purchase_orders"] if orders is None else orders
    sup = tables["suppliers"][["supplier_id", "region", "reliability_score", "avg_lead_time"]]
    prod = tables["products"][["product_id", "category", "unit_price"]]
    df = po.merge(sup, on="supplier_id", how="left").merge(prod, on="product_id", how="left")
    df["expected_lead_days"] = (df["expected_delivery"] - df["order_date"]).dt.days
    df["order_value"] = df["quantity"] * df["unit_price"]
    df["day_of_week"] = df["order_date"].dt.dayofweek
    df["month"] = df["order_date"].dt.month
    return add_history_features(df, _delivered(tables), tables["purchase_orders"], thr, window)


def build_dataset(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (labelled orders for training/testing, open orders still waiting for delivery)."""
    thr = get_business_config()["delay"]["threshold_days"]
    feats = build_features(tables)
    ship = (tables["shipments"][["po_id", "actual_delivery_date", "delay_days", "status"]]
            .rename(columns={"status": "ship_status"}))
    # purchase_orders also has a 'status' column, so drop it before joining the shipment status
    df = feats.drop(columns=["status"], errors="ignore").merge(ship, on="po_id", how="left")
    labelled = df[(df["ship_status"] == "Delivered") & df["delay_days"].notna()].copy()
    labelled[TARGET] = (labelled["delay_days"] > thr).astype(int)
    open_orders = df[df["ship_status"] != "Delivered"].copy()
    return labelled.reset_index(drop=True), open_orders.reset_index(drop=True)