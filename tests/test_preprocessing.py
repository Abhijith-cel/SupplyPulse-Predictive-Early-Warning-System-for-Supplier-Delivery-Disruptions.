import numpy as np
import pandas as pd
import pytest

from data.generate_data import generate, save_csv
from ml.preprocessing import (apply_scaler, clean_table, drop_orphans, fit_scaler, flag_outliers,
                              load_processed, run_pipeline, validate)
from ml.preprocessing import eda

SUP_CFG = {"reliability_high": 0.85, "reliability_moderate": 0.70, "trend_window_days": 30,
           "trend_change_pp": 5.0, "trend_min_orders": 1}


def test_clean_removes_duplicates_bad_values_and_normalises_text():
    df = pd.DataFrame({
        "po_id": [1, 1, 2, 3, 4, 5],
        "supplier_id": [1, 1, 1, 1, 1, 1],
        "product_id": [1] * 6,
        "order_date": ["2025-01-01", "2025-01-01", "not-a-date", "2025-01-03", "2025-01-04", "2025-01-05"],
        "expected_delivery": ["2025-01-10"] * 6,
        "quantity": [10, 10, 5, -4, "abc", 8],
        "status": ["open", "open", "Open", " OPEN ", "Open", "delivered"],
    })
    out, stats = clean_table("purchase_orders", df)
    assert stats["exact_duplicates"] == 1
    assert stats["invalid_dates"] == 1          # "not-a-date"
    assert stats["invalid_numbers"] == 1        # "abc"
    assert stats["negative_values"] == 1        # -4
    assert list(out["po_id"]) == [1, 5]
    assert set(out["status"]) == {"Open", "Delivered"}
    assert pd.api.types.is_datetime64_any_dtype(out["order_date"])


def test_in_transit_shipments_are_kept():
    df = pd.DataFrame({"shipment_id": [1, 2], "po_id": [1, 2], "dispatch_date": ["2025-01-02", "2025-01-03"],
                       "actual_delivery_date": ["2025-01-09", None], "status": ["Delivered", "In Transit"],
                       "delay_days": [1, None], "transit_days": [7, None]})
    out, stats = clean_table("shipments", df)
    assert len(out) == 2 and stats["negative_values"] == 0


def test_missing_median_fill():
    df = pd.DataFrame({"product_id": [1, 2, 3], "product_name": ["a", "b", "c"], "category": ["x", "x", "y"],
                       "unit_price": [10.0, None, 30.0], "reorder_point": [5, 5, 5], "safety_stock": [1, 1, 1]})
    out, stats = clean_table("products", df)
    assert out.loc[1, "unit_price"] == 20.0 and stats["imputed_values"] == 1


def test_foreign_key_validation_and_orphan_removal():
    t = {
        "suppliers": pd.DataFrame({"supplier_id": [1]}),
        "products": pd.DataFrame({"product_id": [1]}),
        "purchase_orders": pd.DataFrame({"po_id": [1, 2], "supplier_id": [1, 99], "product_id": [1, 1],
                                         "order_date": pd.to_datetime(["2025-01-01"] * 2),
                                         "expected_delivery": pd.to_datetime(["2025-01-05"] * 2)}),
        "shipments": pd.DataFrame({"shipment_id": [1, 2], "po_id": [1, 2],
                                   "dispatch_date": pd.to_datetime(["2025-01-02"] * 2),
                                   "actual_delivery_date": pd.to_datetime(["2025-01-06"] * 2)}),
        "inventory": pd.DataFrame({"product_id": [1, 7]}),
        "sales_history": pd.DataFrame({"product_id": [1]}),
    }
    issues = {i["check"]: i["violations"] for i in validate(t)}
    assert issues["purchase_orders.supplier_id exists in suppliers.supplier_id"] == 1
    assert issues["inventory.product_id exists in products.product_id"] == 1
    fixed = drop_orphans(t)
    assert list(fixed["purchase_orders"]["po_id"]) == [1]
    assert list(fixed["shipments"]["po_id"]) == [1]      # cascades from the removed PO
    assert list(fixed["inventory"]["product_id"]) == [1]


def test_flag_outliers_with_zero_iqr_does_not_flag_everything():
    df = pd.DataFrame({"x": [0] * 90 + [1, 1, 2, 3, 30]})
    flags = flag_outliers(df, "x", k=3.0)
    assert flags.sum() == 1 and flags.iloc[-1]


def test_scaler_uses_training_statistics_only():
    train = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    test = pd.DataFrame({"a": [100.0]})
    sc = fit_scaler(train, ["a"])
    assert sc["a"][0] == pytest.approx(2.0)
    assert apply_scaler(test, sc)["a"].iloc[0] == pytest.approx((100 - 2) / np.std([1, 2, 3]))


def _tiny_tables():
    sup = pd.DataFrame({"supplier_id": [1, 2], "supplier_name": ["A", "B"], "region": ["Asia", "Europe"],
                        "avg_lead_time": [5.0, 5.0], "reliability_score": [0.9, 0.6]})
    po = pd.DataFrame({"po_id": range(1, 9), "supplier_id": [1] * 4 + [2] * 4, "product_id": 1,
                       "order_date": pd.to_datetime(["2025-01-01"] * 8),
                       "expected_delivery": pd.to_datetime(["2025-01-06"] * 8), "quantity": 10, "status": "Delivered"})
    delay = [0, 0, 0, 3, 0, 4, 5, 2]       # supplier 1: 1/4 delayed, supplier 2: 3/4 delayed (threshold 1)
    ship = pd.DataFrame({"shipment_id": range(1, 9), "po_id": range(1, 9),
                         "dispatch_date": pd.to_datetime(["2025-01-02"] * 8),
                         "actual_delivery_date": pd.Timestamp("2025-01-06") + pd.to_timedelta(delay, "D"),
                         "status": "Delivered", "delay_days": delay, "transit_days": [4 + d for d in delay]})
    return sup, po, ship


def test_supplier_summary_numbers():
    sup, po, ship = _tiny_tables()
    s = eda.supplier_summary(sup, po, ship, delay_threshold=1, supplier_cfg=SUP_CFG).set_index("supplier_id")
    assert s.loc[1, "total_orders"] == 4 and s.loc[1, "delayed_orders"] == 1
    assert s.loc[1, "delay_rate"] == pytest.approx(0.25)
    assert s.loc[2, "delay_rate"] == pytest.approx(0.75)
    assert s.loc[2, "avg_delay_days"] == pytest.approx((0 + 4 + 5 + 2) / 4)
    assert s.loc[2, "max_delay_days"] == 5
    assert s.loc[1, "reliability_label"] == "High" and s.loc[2, "reliability_label"] == "Low"


def test_shipment_kpis():
    sup, po, ship = _tiny_tables()
    k = eda.shipment_kpis(ship, po, delay_threshold=1)
    assert k["delayed"] == 4 and k["on_time_pct"] == pytest.approx(50.0)


def test_full_pipeline_on_generated_data(tmp_path):
    tables = generate(n_suppliers=5, n_products=6, n_warehouses=2, start="2025-01-01", end="2025-06-30", seed=1)
    raw, proc = tmp_path / "raw", tmp_path / "processed"
    save_csv(tables, raw)
    report = run_pipeline(raw, proc)
    assert all(v["violations"] == 0 for v in report["validation"])
    t = load_processed(proc)
    assert len(t["shipments"]) == len(tables["shipments"])      # in-transit rows must survive cleaning
    assert "is_outlier" in t["sales_history"].columns
    assert (proc / "preprocessing_report.json").exists()
