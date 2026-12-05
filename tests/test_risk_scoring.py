"""Module 12 tests: weights, normalisation, classification, missing inputs, rankings (pure pandas, no models)."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from ml.risk_scoring.scorer import (RiskConfig, RiskConfigError, add_composite, build_risk_report, classify,
                                    composite_score, iqr_anomaly_signal, probability_to_score)

SETTINGS = Path(__file__).resolve().parents[1] / "config" / "settings.yaml"


@pytest.fixture(scope="module")
def cfg():
    return RiskConfig.from_settings(yaml.safe_load(SETTINGS.read_text(encoding="utf-8")))


# ---------------------------------------------------------------- config and weights
def test_settings_weights_and_thresholds_are_loaded(cfg):
    assert cfg.weights == {"delay": 0.35, "stockout": 0.45, "anomaly": 0.20}
    assert cfg.thresholds == {"low": 0, "medium": 30, "high": 60, "critical": 80}


def test_weights_must_sum_to_one():
    bad = {"risk_weights": {"delay_weight": 0.5, "stockout_weight": 0.5, "anomaly_weight": 0.5},
           "risk_levels": {"low": 0, "medium": 30, "high": 60, "critical": 80}}
    with pytest.raises(RiskConfigError):
        RiskConfig.from_settings(bad)


def test_thresholds_must_increase():
    bad = {"risk_weights": {"delay_weight": 0.35, "stockout_weight": 0.45, "anomaly_weight": 0.20},
           "risk_levels": {"low": 0, "medium": 60, "high": 30, "critical": 80}}
    with pytest.raises(RiskConfigError):
        RiskConfig.from_settings(bad)


def test_missing_config_key_is_reported():
    with pytest.raises(RiskConfigError):
        RiskConfig.from_settings({"risk_levels": {}})


# ---------------------------------------------------------------- the formula
def test_composite_matches_formula(cfg):
    r = composite_score(80, 60, 40, cfg)
    assert r["risk_score"] == pytest.approx(80 * .35 + 60 * .45 + 40 * .20)   # 63.0
    assert r["risk_level"] == "High" and not r["partial"]
    assert r["components_used"] == "delay+stockout+anomaly"


def test_all_zero_and_all_hundred(cfg):
    assert composite_score(0, 0, 0, cfg)["risk_score"] == 0 and composite_score(0, 0, 0, cfg)["risk_level"] == "Low"
    assert composite_score(100, 100, 100, cfg)["risk_score"] == 100


def test_probability_scaling_and_clipping():
    s = probability_to_score(pd.Series([0.0, 0.25, 1.0, np.nan, 1.5, -0.2]))
    assert s.iloc[:3].tolist() == [0.0, 25.0, 100.0]
    assert math.isnan(s.iloc[3]) and s.iloc[4] == 100.0 and s.iloc[5] == 0.0


def test_component_scores_are_clipped_to_0_100(cfg):
    assert composite_score(250, 250, 250, cfg)["risk_score"] == 100


# ---------------------------------------------------------------- classification
@pytest.mark.parametrize("score,level", [(0, "Low"), (29.99, "Low"), (30, "Medium"), (59.99, "Medium"),
                                          (60, "High"), (79.99, "High"), (80, "Critical"), (100, "Critical")])
def test_thresholds_are_inclusive_lower_bounds(cfg, score, level):
    assert classify([score], cfg).iloc[0] == level


def test_missing_score_is_unknown_not_low(cfg):
    assert classify([np.nan], cfg).iloc[0] == "Unknown"


def test_custom_thresholds_are_respected():
    c = RiskConfig(weights={"delay": .35, "stockout": .45, "anomaly": .2},
                   thresholds={"low": 0, "medium": 10, "high": 20, "critical": 30})
    assert classify([5, 10, 20, 30], c).tolist() == ["Low", "Medium", "High", "Critical"]


# ---------------------------------------------------------------- missing inputs
def test_missing_anomaly_renormalises_instead_of_zero(cfg):
    r = composite_score(80, 60, None, cfg)
    assert r["risk_score"] == pytest.approx((80 * .35 + 60 * .45) / .80)      # 69.375 -> 69.38
    assert r["risk_score"] > 80 * .35 + 60 * .45                              # NOT the zero-filled value (55)
    assert r["partial"] and r["missing_components"] == "anomaly"


def test_missing_delay_is_not_zero_risk(cfg):
    r = composite_score(None, 90, 0, cfg)
    assert r["risk_score"] == pytest.approx((90 * .45 + 0 * .20) / .65, abs=0.01)
    assert r["missing_components"] == "delay" and r["partial"]


def test_only_one_primary_signal_is_enough(cfg):
    assert composite_score(70, None, None, cfg)["risk_score"] == 70
    assert composite_score(None, 70, None, cfg)["risk_score"] == 70


def test_anomaly_alone_is_not_scored(cfg):
    r = composite_score(None, None, 100, cfg)
    assert math.isnan(r["risk_score"]) and r["risk_level"] == "Unknown"


def test_no_inputs_is_unknown(cfg):
    r = composite_score(None, None, None, cfg)
    assert math.isnan(r["risk_score"]) and r["risk_level"] == "Unknown"


# ---------------------------------------------------------------- anomaly signal (provisional IQR flags)
def test_iqr_signal_scales_by_saturation(cfg):
    flags = pd.DataFrame({"product_id": [1] * 10 + [2] * 10, "is_outlier": [True] + [False] * 9 + [False] * 10})
    out = iqr_anomaly_signal(flags, "product_id", cfg).set_index("product_id")
    assert out.loc[1, "anomaly_score"] == pytest.approx(100.0)     # 10% flagged == saturation (0.10)
    assert out.loc[2, "anomaly_score"] == 0.0


def test_iqr_signal_without_flags_is_empty_not_zero(cfg):
    assert iqr_anomaly_signal(None, "product_id", cfg).empty
    assert iqr_anomaly_signal(pd.DataFrame({"product_id": [1]}), "product_id", cfg).empty


# ---------------------------------------------------------------- rankings
@pytest.fixture
def scores():
    delay = pd.DataFrame({"po_id": [1, 2, 3], "supplier_id": [10, 10, 11], "product_id": [100, 101, 102],
                          "delay_probability": [0.9, 0.2, 0.5]})
    stock = pd.DataFrame({"product_id": [100, 100, 101, 103], "warehouse_id": [1, 2, 1, 1],
                          "stockout_probability": [0.5, 0.95, 0.1, 0.3],
                          "reason": ["a", "b", "c", "d"]})
    flags = pd.DataFrame({"po_id": [1, 2, 3], "supplier_id": [10, 10, 11], "product_id": [100, 101, 102],
                          "is_outlier": [True, False, False]})
    return delay, stock, flags


def test_report_ranks_descending_and_uses_worst_warehouse(cfg, scores):
    delay, stock, flags = scores
    rep = build_risk_report(delay, stock, flags, cfg)
    p = rep.products.set_index("product_id")
    assert p.loc[100, "stockout_score"] == pytest.approx(95.0) and p.loc[100, "worst_warehouse_id"] == 2
    assert rep.products["risk_score"].is_monotonic_decreasing
    assert rep.shipments["risk_score"].is_monotonic_decreasing and rep.suppliers["risk_score"].is_monotonic_decreasing
    top = rep.shipments.iloc[0]
    assert top["po_id"] == 1 and top["risk_level"] == "Critical"
    assert top["risk_score"] == pytest.approx(90 * .35 + 95 * .45 + 100 * .20)


def test_product_without_open_order_has_missing_delay_not_zero(cfg, scores):
    rep = build_risk_report(*scores, cfg)
    p103 = rep.products.set_index("product_id").loc[103]
    assert math.isnan(p103["delay_score"]) and p103["partial"]
    assert "delay" in p103["missing_components"]


def test_product_without_stockout_prediction_has_missing_stockout(cfg, scores):
    rep = build_risk_report(*scores, cfg)
    s = rep.shipments.set_index("po_id").loc[3]
    assert math.isnan(s["stockout_score"]) and "stockout" in s["missing_components"]
    assert s["risk_score"] == pytest.approx((50 * .35 + 0 * .20) / .55, abs=0.01)   # delay + clean anomaly flag


def test_supplier_aggregation(cfg, scores):
    rep = build_risk_report(*scores, cfg)
    s = rep.suppliers.set_index("supplier_id")
    assert s.loc[10, "delay_probability"] == pytest.approx(0.55)      # mean of 0.9 and 0.2
    assert s.loc[10, "stockout_score"] == pytest.approx(95.0)         # worst product exposure (100 -> 0.95)
    assert s.loc[10, "open_orders"] == 2


def test_missing_flags_make_anomaly_missing_and_are_reported(cfg, scores):
    delay, stock, _ = scores
    rep = build_risk_report(delay, stock, None, cfg)
    assert rep.shipments["anomaly_score"].isna().all() and rep.shipments["partial"].all()
    assert any("No IQR outlier flags" in n for n in rep.limitations)
    assert any("PROVISIONAL" in n for n in rep.limitations)           # Module 11 limitation always stated


def test_empty_predictions_do_not_crash(cfg):
    rep = build_risk_report(pd.DataFrame(), pd.DataFrame(), None, cfg)
    assert rep.shipments.empty and rep.products.empty and rep.suppliers.empty
    assert any("No open-order delay predictions" in n for n in rep.limitations)


def test_nan_probabilities_are_unscored_not_low(cfg):
    delay = pd.DataFrame({"po_id": [1], "supplier_id": [1], "product_id": [1], "delay_probability": [np.nan]})
    rep = build_risk_report(delay, pd.DataFrame(), None, cfg)
    assert rep.shipments.empty


def test_add_composite_vectorised_equals_scalar(cfg):
    df = pd.DataFrame({"delay_score": [10, 80, np.nan], "stockout_score": [20, np.nan, 50],
                       "anomaly_score": [30, 40, np.nan]})
    out = add_composite(df, cfg)
    for i, row in df.iterrows():
        ref = composite_score(row["delay_score"], row["stockout_score"], row["anomaly_score"], cfg)["risk_score"]
        assert out.loc[i, "risk_score"] == pytest.approx(ref)


# ---------------------------------------------------------------- adapters: file loading and outlier-flag collection
from ml.risk_scoring.scorer import REQUIRED_TABLES, collect_outlier_flags, load_processed_tables  # noqa: E402


def _write_tables(folder):
    pd.DataFrame({"supplier_id": [1], "supplier_name": ["A"], "region": ["N"], "avg_lead_time": [5.0], "reliability_score": [.9]}).to_csv(folder / "suppliers.csv", index=False)
    pd.DataFrame({"product_id": [1], "product_name": ["P"], "category": ["c"], "unit_price": [1.0], "reorder_point": [5], "safety_stock": [2]}).to_csv(folder / "products.csv", index=False)
    pd.DataFrame({"po_id": [1, 2], "supplier_id": [1, 1], "product_id": [1, 1], "order_date": ["2026-01-01"] * 2,
                  "expected_delivery": ["2026-01-10"] * 2, "quantity": [5, 6], "status": ["Open"] * 2}).to_csv(folder / "purchase_orders.csv", index=False)
    pd.DataFrame({"shipment_id": [1, 2], "po_id": [1, 2], "dispatch_date": ["2026-01-02"] * 2, "actual_delivery_date": [None, None],
                  "status": ["In Transit"] * 2, "delay_days": [None, None], "transit_days": [None, None],
                  "is_outlier": [True, False]}).to_csv(folder / "shipments.csv", index=False)
    pd.DataFrame({"inventory_id": [1], "product_id": [1], "warehouse_id": [1], "date": ["2026-01-01"], "stock_level": [5], "reorder_point": [5]}).to_csv(folder / "inventory.csv", index=False)
    pd.DataFrame({"sales_id": [1, 2], "product_id": [1, 1], "date": ["2026-01-01"] * 2, "units_sold": [1, 99],
                  "promotions": [0, 0], "seasonality_flag": [0, 0], "is_outlier": [False, True]}).to_csv(folder / "sales_history.csv", index=False)


def test_loader_reads_real_file_names_parses_dates_and_adds_aliases(tmp_path):
    _write_tables(tmp_path)
    t = load_processed_tables(tmp_path)
    assert set(REQUIRED_TABLES) <= set(t) and t["orders"] is t["purchase_orders"] and t["sales"] is t["sales_history"]
    assert pd.api.types.is_datetime64_any_dtype(t["purchase_orders"]["expected_delivery"])
    assert pd.api.types.is_datetime64_any_dtype(t["shipments"]["dispatch_date"])


def test_loader_reports_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="purchase_orders"):
        load_processed_tables(tmp_path)


def test_flags_link_shipments_to_supplier_and_product_and_include_sales(tmp_path, cfg):
    _write_tables(tmp_path)
    flags = collect_outlier_flags(load_processed_tables(tmp_path))
    ship_rows = flags[flags["po_id"].notna()]
    assert set(ship_rows["supplier_id"]) == {1} and set(ship_rows["product_id"]) == {1}
    assert flags["po_id"].isna().sum() == 2                              # the two sales rows are product-level only
    assert iqr_anomaly_signal(flags, "supplier_id", cfg).set_index("supplier_id").loc[1, "flagged_records"] == 1
    assert iqr_anomaly_signal(flags, "product_id", cfg).set_index("product_id").loc[1, "total_records"] == 4   # 2 shipments + 2 sales


def test_flags_none_when_no_flag_columns():
    t = {"shipments": pd.DataFrame({"po_id": [1]}), "purchase_orders": pd.DataFrame({"po_id": [1], "supplier_id": [1], "product_id": [1]})}
    assert collect_outlier_flags(t) is None
