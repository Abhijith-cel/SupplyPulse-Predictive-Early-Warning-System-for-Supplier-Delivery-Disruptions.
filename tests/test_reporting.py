"""Module 15 tests: KPI calculations, filters, report tables, CSV / ZIP / PDF export, integration with Modules 3-14 outputs."""
import datetime as dt
import io
import zipfile

import numpy as np
import pandas as pd
import pytest
import yaml
from pathlib import Path

from app.services.reporting import (DEFAULT_NOTES, Filters, build_management_pdf, build_zip, compute_kpis, critical_shipments,
                                    distribution, filter_alerts, filter_report, filter_stockout, filter_tables, kpi_frame,
                                    shipment_delay_report, stockout_risk_report, supplier_risk_report, to_csv_bytes)
from ml.preprocessing import eda
from ml.risk_scoring.scorer import RiskConfig, build_risk_report

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "settings.yaml").read_text(encoding="utf-8"))
D = pd.Timestamp


@pytest.fixture
def tables():
    sup = pd.DataFrame({"supplier_id": [1, 2, 3], "supplier_name": ["Acme", "Beta", "Cora"], "region": ["N", "S", "N"],
                        "avg_lead_time": [5.0, 8.0, 6.0], "reliability_score": [0.9, 0.7, 0.8]})
    prod = pd.DataFrame({"product_id": [10, 11], "product_name": ["Bolt", "Nut"], "category": ["c", "c"], "unit_price": [1.0, 2.0],
                         "reorder_point": [5, 5], "safety_stock": [2, 2]})
    po = pd.DataFrame({"po_id": [1, 2, 3, 4, 5, 6], "supplier_id": [1, 1, 2, 2, 3, 3], "product_id": [10, 11, 10, 11, 10, 11],
                       "order_date": pd.to_datetime(["2026-01-01", "2026-01-10", "2026-02-01", "2026-02-10", "2026-03-01", "2026-03-05"]),
                       "expected_delivery": pd.to_datetime(["2026-01-10", "2026-01-20", "2026-02-10", "2026-02-20", "2026-03-10", "2026-03-15"]),
                       "quantity": [10, 20, 30, 40, 50, 60], "status": ["Delivered"] * 4 + ["Open"] * 2})
    ship = pd.DataFrame({"shipment_id": range(1, 7), "po_id": [1, 2, 3, 4, 5, 6],
                         "dispatch_date": pd.to_datetime(["2026-01-02", "2026-01-11", "2026-02-02", "2026-02-11", "2026-03-02", "2026-03-06"]),
                         "actual_delivery_date": pd.to_datetime(["2026-01-10", "2026-01-25", "2026-02-10", "2026-02-27", None, None]),
                         "status": ["Delivered"] * 4 + ["In Transit"] * 2, "delay_days": [0, 5, 0, 7, np.nan, np.nan],
                         "transit_days": [8, 14, 9, 16, np.nan, np.nan], "is_outlier": [False] * 6})
    inv = pd.DataFrame({"inventory_id": range(1, 5), "product_id": [10, 10, 11, 11], "warehouse_id": [1, 2, 1, 2],
                        "date": pd.to_datetime(["2026-03-10"] * 4), "stock_level": [50, 3, 0, 20], "reorder_point": [5, 5, 5, 5]})
    sales = pd.DataFrame({"sales_id": range(1, 5), "product_id": [10, 10, 11, 11],
                          "date": pd.to_datetime(["2026-03-01", "2026-03-02", "2026-03-01", "2026-03-02"]), "units_sold": [5, 6, 2, 3],
                          "promotions": 0, "seasonality_flag": 0, "is_outlier": False})
    return {"suppliers": sup, "products": prod, "purchase_orders": po, "shipments": ship, "inventory": inv, "sales_history": sales}


@pytest.fixture
def scores():
    delay = pd.DataFrame({"po_id": [5, 6], "supplier_id": [3, 3], "product_id": [10, 11], "order_date": pd.to_datetime(["2026-03-01", "2026-03-05"]),
                          "expected_delivery": pd.to_datetime(["2026-03-10", "2026-03-15"]), "quantity": [50, 60], "delay_probability": [0.9, 0.3]})
    stock = pd.DataFrame({"product_id": [10, 10, 11, 11], "warehouse_id": [1, 2, 1, 2], "date": pd.to_datetime(["2026-03-10"] * 4),
                          "category": "c", "stock_level": [50, 3, 0, 20], "reorder_point": [5] * 4, "days_of_cover": [20.0, 1.0, 0.0, 10.0],
                          "open_po_count": [1, 1, 1, 1], "days_to_expected": [5.0] * 4, "overdue_days": [0] * 4,
                          "stockout_probability": [0.1, 0.95, 1.0, 0.2], "predicted_stockout": [0, 1, 1, 0],
                          "risk_level": ["LOW", "HIGH", "HIGH", "MEDIUM"], "reason": ["a", "b", "c", "d"]})
    return delay, stock


@pytest.fixture
def report(tables, scores):
    delay, stock = scores
    return build_risk_report(delay, stock, None, RiskConfig.from_settings(CFG), tables["products"], tables["suppliers"])


@pytest.fixture
def alerts():
    return pd.DataFrame({"alert_id": [1, 2, 3, 4], "alert_type": ["DELAY_PROBABILITY", "STOCKOUT_PROBABILITY", "COMPOSITE_RISK", "STOCKOUT_PROBABILITY"],
                         "severity": ["CRITICAL", "HIGH", "HIGH", "CRITICAL"], "status": ["OPEN", "ACKNOWLEDGED", "RESOLVED", "OPEN"],
                         "risk_score": [90.0, 75.0, 70.0, 99.0], "product_id": [10, 10, 11, 11], "supplier_id": [3, np.nan, np.nan, np.nan],
                         "message": ["m1", "m2", "m3", "m4"], "entity_key": ["po:5", "product:10:wh:2", "product:11", "product:11:wh:1"]})


# ---------------------------------------------------------------- KPI calculations
def test_kpis_match_hand_calculation(tables, report, alerts):
    k = compute_kpis(tables, report, alerts, CFG)
    assert (k["suppliers"], k["products"], k["shipments"]) == (3, 2, 6)
    assert k["delivered"] == 4 and k["in_transit"] == 2
    assert k["on_time_pct"] == pytest.approx(50.0)                  # delay_days 0,5,0,7 with threshold 1 -> 2 of 4 on time
    assert k["avg_delay_days"] == pytest.approx((0 + 5 + 0 + 7) / 4)
    assert k["active_alerts"] == 3 and k["critical_alerts"] == 2    # the RESOLVED alert is not active


def test_kpis_reuse_eda_definitions(tables, report, alerts):
    k = compute_kpis(tables, report, alerts, CFG)
    e = eda.shipment_kpis(tables["shipments"], tables["purchase_orders"], CFG["delay"]["threshold_days"])
    assert k["on_time_pct"] == e["on_time_pct"] and k["avg_delay_days"] == e["avg_delay_days"]


def test_overall_risk_and_high_risk_counts_come_from_the_report(tables, report, alerts):
    k = compute_kpis(tables, report, alerts, CFG)
    assert k["overall_risk_score"] == pytest.approx(report.products["risk_score"].mean())
    assert k["high_risk_products"] == int(report.products["risk_level"].isin(["High", "Critical"]).sum())
    assert k["high_risk_suppliers"] == int(report.suppliers["risk_level"].isin(["High", "Critical"]).sum())
    assert k["overall_risk_level"] in {"Low", "Medium", "High", "Critical"}


def test_kpis_are_not_hardcoded(tables, report, alerts):
    base = compute_kpis(tables, report, alerts, CFG)
    t2 = {**tables, "shipments": tables["shipments"].assign(delay_days=[0, 0, 0, 0, np.nan, np.nan])}
    changed = compute_kpis(t2, report, alerts, CFG)
    assert changed["on_time_pct"] == 100.0 != base["on_time_pct"] and changed["avg_delay_days"] == 0.0


def test_missing_sources_are_not_available_rather_than_zero(tables):
    k = compute_kpis(tables, None, None, CFG)
    assert k["active_alerts"] is None and k["overall_risk_score"] is None and k["high_risk_products"] is None
    assert "n/a" in kpi_frame(k).set_index("KPI").loc["Active alerts (open + acknowledged)", "Value"]


def test_no_active_alerts_is_zero_when_alert_table_exists(tables, report):
    empty = pd.DataFrame(columns=["status", "severity"])
    k = compute_kpis(tables, report, empty, CFG)
    assert k["active_alerts"] == 0 and k["critical_alerts"] == 0


def test_kpi_frame_has_the_ten_requested_kpis(tables, report, alerts):
    assert len(kpi_frame(compute_kpis(tables, report, alerts, CFG))) == 10


# ---------------------------------------------------------------- filters
def test_supplier_filter_applies_to_orders_shipments_and_masters(tables):
    ft = filter_tables(tables, Filters(supplier_ids=(1,)))
    assert set(ft["purchase_orders"]["supplier_id"]) == {1} and set(ft["shipments"]["po_id"]) == {1, 2}
    assert ft["suppliers"]["supplier_id"].tolist() == [1] and len(ft["products"]) == 2


def test_date_range_filters_orders_and_dependent_shipments(tables):
    ft = filter_tables(tables, Filters(start=dt.date(2026, 2, 1), end=dt.date(2026, 2, 28)))
    assert ft["purchase_orders"]["po_id"].tolist() == [3, 4] and ft["shipments"]["po_id"].tolist() == [3, 4]
    assert ft["sales_history"].empty and ft["inventory"].empty


def test_product_and_warehouse_filters(tables):
    ft = filter_tables(tables, Filters(product_ids=(10,), warehouse_ids=(2,)))
    assert set(ft["inventory"]["product_id"]) == {10} and ft["inventory"]["warehouse_id"].tolist() == [2]
    assert set(ft["sales_history"]["product_id"]) == {10}


def test_filtered_kpis_change_consistently(tables, report, alerts):
    f = Filters(supplier_ids=(2,))
    ft = filter_tables(tables, f)
    k = compute_kpis(ft, filter_report(report, f), filter_alerts(alerts, f), CFG)
    assert k["suppliers"] == 1 and k["shipments"] == 2 and k["on_time_pct"] == pytest.approx(50.0)
    assert k["avg_delay_days"] == pytest.approx(3.5) and k["active_alerts"] == 0   # none of the alerts belong to supplier 2


def test_risk_level_filter_on_composite_and_stockout(report, scores):
    f = Filters(risk_levels=("Critical", "High"))
    fr = filter_report(report, f)
    assert set(fr.products["risk_level"]) <= {"Critical", "High"} and len(fr.products) <= len(report.products)
    so = filter_stockout(scores[1], Filters(risk_levels=("High",)))
    assert set(so["risk_level"]) == {"HIGH"} and len(so) == 2
    assert len(filter_stockout(scores[1], Filters(risk_levels=("Low",)))) == 1


def test_stockout_warehouse_and_product_filters(scores):
    so = filter_stockout(scores[1], Filters(product_ids=(10,), warehouse_ids=(2,)))
    assert len(so) == 1 and so.iloc[0]["stockout_probability"] == 0.95


def test_alert_filters(alerts):
    assert filter_alerts(alerts, Filters(supplier_ids=(3,)))["alert_id"].tolist() == [1]
    assert filter_alerts(alerts, Filters(product_ids=(11,)))["alert_id"].tolist() == [3, 4]
    assert filter_alerts(alerts, Filters(warehouse_ids=(2,)))["alert_id"].tolist() == [2]
    assert len(filter_alerts(alerts, Filters())) == 4


def test_filters_describe():
    assert Filters().describe() == "none (all data)"
    assert "suppliers: 1" in Filters(supplier_ids=(1,)).describe()


# ---------------------------------------------------------------- report tables
def test_supplier_report_includes_unscored_suppliers_with_blank_risk(tables, report):
    r = supplier_risk_report(tables, report, CFG).set_index("supplier_id")
    assert set(r.index) == {1, 2, 3}
    assert r.loc[3, "risk_score"] == pytest.approx(report.suppliers.set_index("supplier_id").loc[3, "risk_score"])
    assert pd.isna(r.loc[1, "risk_score"]) and r.loc[1, "delay_rate"] == pytest.approx(0.5)   # delivered 2 orders, 1 late
    assert r.loc[2, "avg_delay_days"] == pytest.approx(3.5)


def test_shipment_report_combines_observed_and_predicted_delay(tables, report):
    r = shipment_delay_report(tables, report, CFG).set_index("po_id")
    assert len(r) == 6 and r.loc[4, "delay_days"] == 7 and bool(r.loc[4, "delayed"]) is True and bool(r.loc[1, "delayed"]) is False
    assert pd.isna(r.loc[5, "delayed"]) and r.loc[5, "predicted_delay_probability"] == pytest.approx(0.9)
    assert r.loc[5, "supplier_name"] == "Cora" and r.loc[5, "product_name"] == "Bolt"


def test_stockout_report_is_sorted_and_named(scores, tables):
    r = stockout_risk_report(scores[1], tables["products"])
    assert r["stockout_probability"].is_monotonic_decreasing and r.iloc[0]["product_name"] == "Nut"
    assert stockout_risk_report(None, None).empty


def test_critical_shipments_lists_only_high_and_critical(tables, report):
    c = critical_shipments(report, tables)
    assert set(report.shipments.loc[report.shipments["risk_level"].isin(["High", "Critical"]), "po_id"]) == set(c["po_id"])


def test_distribution_counts_all_levels(report):
    d = distribution(report.products)
    assert d["count"].sum() == len(report.products) and list(d["risk_level"][:4]) == ["Low", "Medium", "High", "Critical"]
    assert distribution(None)["count"].sum() == 0


def test_empty_filter_result_does_not_crash(tables, report):
    f = Filters(supplier_ids=(999,))
    ft = filter_tables(tables, f)
    k = compute_kpis(ft, filter_report(report, f), None, CFG)
    assert k["shipments"] == 0 and k["on_time_pct"] is None and k["avg_delay_days"] is None
    assert supplier_risk_report(ft, filter_report(report, f), CFG).empty and shipment_delay_report(ft, filter_report(report, f), CFG).empty


# ---------------------------------------------------------------- exports
def _reports(tables, report, scores, alerts):
    return {"supplier_risk": supplier_risk_report(tables, report, CFG), "critical_shipments": critical_shipments(report, tables),
            "product_risk": report.products, "stockout_risk": stockout_risk_report(scores[1], tables["products"]), "alerts": alerts}


def test_csv_roundtrip_preserves_data(tables, report):
    df = shipment_delay_report(tables, report, CFG)
    back = pd.read_csv(io.BytesIO(to_csv_bytes(df)))
    assert list(back.columns) == list(df.columns) and len(back) == len(df)
    assert back["po_id"].tolist() == df["po_id"].tolist()


def test_zip_contains_each_report_as_csv(tables, report):
    z = zipfile.ZipFile(io.BytesIO(build_zip({"a": tables["suppliers"], "b": tables["products"]})))
    assert sorted(z.namelist()) == ["a.csv", "b.csv"]
    assert len(pd.read_csv(z.open("a.csv"))) == 3


def test_pdf_is_valid_and_contains_real_figures(tables, report, scores, alerts):
    from pypdf import PdfReader
    k = compute_kpis(tables, report, alerts, CFG)
    pdf = build_management_pdf(k, _reports(tables, report, scores, alerts), "none (all data)", DEFAULT_NOTES,
                               {"Product risk distribution": distribution(report.products)}, dt.datetime(2026, 11, 8, 10, 0))
    assert pdf[:5] == b"%PDF-"
    text = "\n".join(p.extract_text() for p in PdfReader(io.BytesIO(pdf)).pages)
    assert "Management Report" in text and "Generated 2026-11-08 10:00" in text
    assert "50.0%" in text and "Total suppliers" in text and "Cora" in text and "Bolt" in text
    assert "synthetic" in text and "Module 11" in text and "Product risk distribution" in text


def test_pdf_with_empty_data_still_builds(tables):
    from pypdf import PdfReader
    empty = pd.DataFrame()
    pdf = build_management_pdf(compute_kpis(tables, None, None, CFG), {k: empty for k in ("supplier_risk", "critical_shipments", "product_risk", "stockout_risk", "alerts")},
                               "none", DEFAULT_NOTES)
    text = "\n".join(p.extract_text() for p in PdfReader(io.BytesIO(pdf)).pages)
    assert "No data for the selected filters" in text and "n/a" in text
