"""Module 11 tests: every detector is checked against anomalies planted in controlled data."""
import numpy as np
import pandas as pd
import pytest
import yaml
from pathlib import Path

from ml.anomaly_detection import detector as D
from ml.anomaly_detection.detector import (AnomalyConfig, AnomalyConfigError, anomaly_score, detect_all,
                                           detect_inventory_drops, detect_po_quantity, detect_shipment_profile,
                                           detect_stock_integrity, detect_transit, prepare_shipments, robust_z, severity_of)
from ml.risk_scoring import scorer as S

CFG = AnomalyConfig()
AS_OF = pd.Timestamp("2025-06-30")


# ------------------------------------------------------------------ builders (deterministic)
def make_orders(n_per=40, products=(1, 2, 3), base=100, spike=None):
    rows, po = [], 1
    for pr in products:
        for i in range(n_per):
            q = base + (i % 7) * 3 - 9                       # 91 ... 109, no randomness
            rows.append({"po_id": po, "supplier_id": 1 + (pr % 2), "product_id": pr,
                         "order_date": pd.Timestamp("2025-01-01") + pd.Timedelta(days=i), "quantity": q,
                         "expected_delivery": pd.Timestamp("2025-01-15") + pd.Timedelta(days=i)})
            po += 1
    df = pd.DataFrame(rows)
    if spike:
        for k, v in spike.items():
            df.loc[df["po_id"] == k, "quantity"] = v
    return df


def make_shipments(po, transit_overrides=None, open_pos=()):
    """Delivered shipments with transit 9..11 days; `open_pos` are still in transit (dispatched 5 days before AS_OF)."""
    rows = []
    for r in po.itertuples():
        t = 9 + (r.po_id % 3)
        disp = r.order_date + pd.Timedelta(days=1)
        if r.po_id in open_pos:
            rows.append({"po_id": r.po_id, "dispatch_date": AS_OF - pd.Timedelta(days=5), "actual_delivery_date": pd.NaT,
                         "delay_days": np.nan, "transit_days": np.nan})
        else:
            t = (transit_overrides or {}).get(r.po_id, t)
            rows.append({"po_id": r.po_id, "dispatch_date": disp, "actual_delivery_date": disp + pd.Timedelta(days=t),
                         "delay_days": 0, "transit_days": t})
    return pd.DataFrame(rows)


def make_inventory(days=120, drop_day=None, drop=400, negative_day=None, gap_after=None):
    rows, stock = [], 2000
    d0 = pd.Timestamp("2025-02-01")
    for i in range(days):
        if i and i % 25 == 0:
            stock += 1500                                    # delivery: stock rises, never counted as consumption
        else:
            stock -= 20 + (i % 5)                            # normal use 20..24
        if drop_day is not None and i == drop_day:
            stock -= drop
        if negative_day is not None and i == negative_day:
            stock = -5
        date = d0 + pd.Timedelta(days=i)
        if gap_after is not None and i == gap_after:
            date += pd.Timedelta(days=3)
        rows.append({"product_id": 1, "warehouse_id": 1, "date": date, "stock_level": stock, "reorder_point": 300})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ scoring helpers
def test_anomaly_score_saturates_and_is_symmetric():
    s = anomaly_score([0, 3.5, 5, -5, 10, 25], CFG)
    assert list(s) == [0.0, 35.0, 50.0, 50.0, 100.0, 100.0]


def test_severity_uses_module12_thresholds():
    assert list(severity_of([10, 35, 59.9, 60, 79.9, 80, 100], CFG)) == ["Low", "Medium", "Medium", "High", "High", "Critical", "Critical"]


def test_severity_follows_configured_thresholds():
    cfg = AnomalyConfig(thresholds=(0, 20, 50, 90))
    assert list(severity_of([19, 20, 50, 90], cfg)) == ["Low", "Medium", "High", "Critical"]


def test_config_validation():
    with pytest.raises(AnomalyConfigError):
        AnomalyConfig(z_flag=12.0, z_saturation=10.0)
    with pytest.raises(AnomalyConfigError):
        AnomalyConfig(thresholds=(0, 60, 30, 80))
    with pytest.raises(AnomalyConfigError):
        AnomalyConfig(min_history=1)
    with pytest.raises(AnomalyConfigError):
        AnomalyConfig(if_flag_score=0.3)


def test_config_reads_settings_yaml_and_risk_levels():
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "settings.yaml").read_text())
    a = AnomalyConfig.from_settings(cfg)
    assert a.z_flag == cfg["anomaly_detection"]["z_flag"] and a.lookback_days == 90 and a.if_enabled      # follows the calibrated setting
    assert a.thresholds == (0.0, 30.0, 60.0, 80.0)         # same as risk_levels in settings.yaml
    assert AnomalyConfig.from_settings({"risk_levels": {"low": 0, "medium": 25, "high": 50, "critical": 75}}).thresholds == (0, 25, 50, 75)


# ------------------------------------------------------------------ robust z-score
def test_robust_z_matches_hand_calculation():
    ref = pd.DataFrame({"g": [1] * 9, "x": [10, 10, 10, 11, 12, 12, 13, 14, 20.0]})
    out = robust_z(ref, ref, ["g"], "x", min_history=5, abs_floor=0.0)
    med = 12.0
    mad = np.median(np.abs(ref["x"] - med))               # = 1 -> scale 1.4826
    assert out["z"].iloc[-1] == pytest.approx((20 - med) / (1.4826 * mad))


def test_robust_z_floor_prevents_infinite_z_on_constant_history():
    ref = pd.DataFrame({"g": [1] * 12, "x": [5.0] * 12})
    z = robust_z(pd.DataFrame({"g": [1], "x": [7.0]}), ref, ["g"], "x", 8, abs_floor=1.0)["z"].iloc[0]
    assert np.isfinite(z) and z == pytest.approx(2 / 1.0)


def test_robust_z_uses_global_reference_for_short_histories():
    ref = pd.DataFrame({"g": [1] * 30 + [2] * 3, "x": [10.0] * 15 + [12.0] * 15 + [50.0] * 3})
    out = robust_z(ref, ref, ["g"], "x", min_history=8, abs_floor=1.0)
    assert out.loc[out["g"] == 1, "ref_own"].all() and not out.loc[out["g"] == 2, "ref_own"].any()
    assert (out.loc[out["g"] == 2, "ref_n"] == 3).all()


def test_robust_z_empty_reference():
    out = robust_z(pd.DataFrame({"g": [1], "x": [1.0]}), pd.DataFrame({"g": [], "x": []}), ["g"], "x", 8)
    assert out["z"].isna().all()


# ------------------------------------------------------------------ PO quantity
def test_po_quantity_flags_planted_spike_and_explains_it():
    po = make_orders(spike={5: 2000, 50: 3})
    res = detect_po_quantity(po, CFG, pd.DataFrame({"product_id": [1, 2, 3], "product_name": ["Alpha", "Beta", "Gamma"]}))
    hit = res[res["flagged"]]
    assert set(hit["po_id"]) == {5, 50}                    # nothing else flagged
    big = hit[hit["po_id"] == 5].iloc[0]
    assert big["severity"] in ("High", "Critical") and big["anomaly_score"] >= 60
    assert "Alpha" in big["explanation"] and "2,000" in big["explanation"] and "x the typical" in big["explanation"]
    small = hit[hit["po_id"] == 50].iloc[0]
    assert "only" in small["explanation"] and small["z_score"] < 0   # unusually small orders are caught too


def test_po_quantity_normal_orders_not_flagged():
    res = detect_po_quantity(make_orders(), CFG)
    assert not res["flagged"].any() and res["anomaly_score"].max() < 35


def test_po_quantity_short_history_falls_back_to_all_orders_and_says_so():
    po = pd.concat([make_orders(), pd.DataFrame([{"po_id": 9999, "supplier_id": 1, "product_id": 77, "order_date": pd.Timestamp("2025-03-01"),
                                                  "expected_delivery": pd.Timestamp("2025-03-15"), "quantity": 5000}])], ignore_index=True)
    row = detect_po_quantity(po, CFG).query("po_id == 9999").iloc[0]
    assert "only 1 records" in row["basis"] and bool(row["flagged"])


def test_po_quantity_ignores_invalid_rows():
    po = make_orders(n_per=12)
    po.loc[0, "quantity"] = 0
    po.loc[1, "quantity"] = np.nan
    res = detect_po_quantity(po, CFG)
    assert len(res) == len(po) - 2
    assert detect_po_quantity(po.iloc[0:0], CFG).empty


# ------------------------------------------------------------------ transit
def _tables(po, ship):
    return {"purchase_orders": po, "shipments": ship}


def test_transit_flags_long_delivered_shipment():
    po = make_orders()
    ship = make_shipments(po, transit_overrides={7: 45})
    res = detect_transit(prepare_shipments(_tables(po, ship), AS_OF), CFG, pd.DataFrame({"supplier_id": [1, 2], "supplier_name": ["Acme", "Zed"]}))
    hit = res[res["flagged"]]
    assert list(hit["po_id"]) == [7]
    assert "45 days" in hit.iloc[0]["explanation"] and "unusually longer" in hit.iloc[0]["explanation"]
    assert hit.iloc[0]["severity"] in ("High", "Critical")


def test_transit_flags_unusually_short_delivered_shipment_but_not_normal_ones():
    po = make_orders()
    ship = make_shipments(po, transit_overrides={7: 1})
    res = detect_transit(prepare_shipments(_tables(po, ship), AS_OF), CFG)
    assert list(res[res["flagged"]]["po_id"]) == [7]
    assert "shorter" in res[res["po_id"] == 7].iloc[0]["explanation"]


def test_transit_open_shipment_flagged_only_when_overdue_in_transit():
    po = make_orders()
    po.loc[po["po_id"] == 3, "order_date"] = AS_OF - pd.Timedelta(days=60)
    ship = make_shipments(po, open_pos=(2, 3))
    ship.loc[ship["po_id"] == 3, "dispatch_date"] = AS_OF - pd.Timedelta(days=60)
    res = detect_transit(prepare_shipments(_tables(po, ship), AS_OF), CFG)
    assert bool(res[res["po_id"] == 3]["flagged"].iloc[0])           # 60 days in transit vs about 10 normally
    assert not bool(res[res["po_id"] == 2]["flagged"].iloc[0])       # 5 days in transit is fine
    assert "has now been in transit 60 days" in res[res["po_id"] == 3].iloc[0]["explanation"]


def test_transit_open_short_elapsed_never_flagged_as_too_short():
    po = make_orders()
    ship = make_shipments(po, open_pos=(4,))
    ship.loc[ship["po_id"] == 4, "dispatch_date"] = AS_OF - pd.Timedelta(days=0)
    res = detect_transit(prepare_shipments(_tables(po, ship), AS_OF), CFG)
    assert not bool(res[res["po_id"] == 4]["flagged"].iloc[0])


def test_prepare_shipments_open_flag_and_late_days():
    po = make_orders(n_per=10)
    ship = make_shipments(po, open_pos=(1,))
    prep = prepare_shipments(_tables(po, ship), AS_OF)
    one = prep[prep["po_id"] == 1].iloc[0]
    assert bool(one["is_open"]) and one["transit"] == 5
    assert one["late_days"] == max((AS_OF - po.loc[0, "expected_delivery"]).days, 0)
    assert not prep[prep["po_id"] == 2].iloc[0]["is_open"]


# ------------------------------------------------------------------ inventory
def test_inventory_flags_unexpected_drop_and_ignores_deliveries():
    inv = make_inventory(drop_day=70, drop=400)
    res = detect_inventory_drops(inv, CFG, pd.DataFrame({"product_id": [1], "product_name": ["Widget"]}),
                                 pd.DataFrame({"product_id": [1], "date": [inv.loc[70, "date"]], "units_sold": [23]}))
    hit = res[res["flagged"]]
    assert len(hit) == 1
    row = hit.iloc[0]
    assert pd.Timestamp(row["event_date"]) == inv.loc[70, "date"]
    assert row["observed"] > 400 and row["severity"] == "Critical"
    assert "Widget" in row["explanation"] and "no delivery" in row["explanation"] and "sold 23 units" in row["explanation"]
    # rows where stock ROSE (deliveries) are never part of the consumption distribution
    assert (res["observed"] >= 0).all()


def test_inventory_normal_series_has_no_anomalies():
    assert not detect_inventory_drops(make_inventory(), CFG)["flagged"].any()


def test_inventory_gap_in_dates_is_not_treated_as_one_day_drop():
    res = detect_inventory_drops(make_inventory(gap_after=60), CFG)
    assert not res["flagged"].any()


def test_inventory_short_series_is_skipped():
    assert detect_inventory_drops(make_inventory(days=20), CFG).empty


def test_inventory_missing_columns_or_empty():
    assert detect_inventory_drops(pd.DataFrame({"a": [1]}), CFG).empty
    assert detect_inventory_drops(None, CFG).empty


def test_stock_integrity_flags_negative_stock_as_critical():
    inv = make_inventory(negative_day=30)
    res = detect_stock_integrity(inv, CFG)
    assert len(res) == (inv["stock_level"] < 0).sum() >= 1          # every day with impossible stock is reported
    assert pd.Timestamp(res["event_date"].min()) == inv.loc[30, "date"]
    assert (res["severity"] == "Critical").all() and (res["anomaly_score"] == 100).all()
    assert "negative" in res.iloc[0]["explanation"]
    assert detect_stock_integrity(make_inventory(), CFG).empty


# ------------------------------------------------------------------ isolation forest
def _profile_inputs(odd_po=11, big_qty=3000, long_transit=40):
    po = make_orders(spike={odd_po: big_qty})
    ship = make_shipments(po, transit_overrides={odd_po: long_transit})
    sh = prepare_shipments(_tables(po, ship), AS_OF)
    q = detect_po_quantity(po, CFG)
    t = detect_transit(sh, CFG)
    return sh, q, t


def test_isolation_forest_reports_unusual_combination_with_reasons():
    sh, q, t = _profile_inputs()
    res = detect_shipment_profile(sh, q, t, CFG)
    hit = res[res["flagged"]]
    assert 11 in set(hit["po_id"])
    row = hit[hit["po_id"] == 11].iloc[0]
    assert "order quantity" in row["explanation"] and "transit time" in row["explanation"]
    assert "Isolation Forest score" in row["explanation"]
    assert 0.5 < row["observed"] <= 1.0 and row["severity"] in ("Medium", "High", "Critical")


def test_isolation_forest_needs_two_unusual_inputs():
    po = make_orders(spike={11: 3000})                            # only the quantity is odd
    sh = prepare_shipments(_tables(po, make_shipments(po)), AS_OF)
    res = detect_shipment_profile(sh, detect_po_quantity(po, CFG), detect_transit(sh, CFG), CFG)
    assert 11 not in set(res[res["flagged"]]["po_id"])


def test_isolation_forest_is_repeatable_and_can_be_disabled():
    sh, q, t = _profile_inputs()
    a = detect_shipment_profile(sh, q, t, CFG)
    b = detect_shipment_profile(sh, q, t, CFG)
    assert np.allclose(a["observed"], b["observed"])
    assert detect_shipment_profile(sh, q, t, AnomalyConfig(if_enabled=False)).empty
    assert detect_shipment_profile(sh.head(10), q, t, CFG).empty     # too few rows for a forest


# ------------------------------------------------------------------ full run
def full_tables():
    po = make_orders(spike={5: 2500})
    ship = make_shipments(po, transit_overrides={9: 50})
    inv = make_inventory(drop_day=88, drop=500)
    inv["date"] = inv["date"] + pd.Timedelta(days=60)            # inside the 90-day lookback of AS_OF
    sales = pd.DataFrame({"product_id": [1], "date": [inv.loc[88, "date"]], "units_sold": [30]})
    return {"purchase_orders": po, "shipments": ship, "inventory": inv, "sales_history": sales,
            "products": pd.DataFrame({"product_id": [1, 2, 3], "product_name": ["P1", "P2", "P3"], "category": ["a"] * 3}),
            "suppliers": pd.DataFrame({"supplier_id": [1, 2], "supplier_name": ["S1", "S2"]})}


def test_detect_all_end_to_end():
    rep = detect_all(full_tables(), CFG, as_of=AS_OF)
    kinds = set(rep.records["kind"])
    assert {D.PO_QUANTITY, D.TRANSIT_DURATION, D.INVENTORY_DROP} <= kinds
    assert list(rep.records["anomaly_id"]) == list(range(1, len(rep.records) + 1))
    assert rep.records["anomaly_score"].is_monotonic_decreasing                 # most severe first
    assert (rep.records["explanation"].str.len() > 20).all()
    assert rep.records["severity"].isin(D.SEVERITIES).all()
    counts = rep.counts().set_index("kind")
    assert counts.loc[D.PO_QUANTITY, "checked"] == 120 and counts.loc[D.PO_QUANTITY, "flagged"] >= 1
    assert sum(rep.severity_counts().values()) == len(rep.records)


def test_detect_all_is_repeatable():
    a = detect_all(full_tables(), CFG, as_of=AS_OF).records
    b = detect_all(full_tables(), CFG, as_of=AS_OF).records
    pd.testing.assert_frame_equal(a, b)


def test_detect_all_handles_missing_tables_and_says_so():
    rep = detect_all({"purchase_orders": make_orders()}, CFG, as_of=AS_OF)
    assert set(rep.scored) == {D.PO_QUANTITY}
    text = " ".join(rep.limitations)
    assert "No shipments" in text and "No inventory data" in text
    empty = detect_all({}, CFG, as_of=AS_OF)
    assert empty.records.empty and sum(empty.severity_counts().values()) == 0


def test_detect_all_accepts_table_aliases():
    t = full_tables()
    t["orders"], t["sales"] = t.pop("purchase_orders"), t.pop("sales_history")
    assert len(detect_all(t, CFG, as_of=AS_OF).records) > 0


def test_limitations_are_always_stated():
    rep = detect_all(full_tables(), CFG, as_of=AS_OF)
    text = " ".join(rep.limitations)
    assert "retrospective" in text and "purchase orders carry no warehouse" in text and "not a confirmed error" in text


# ------------------------------------------------------------------ signal for Module 12
def test_signal_scores_orders_products_and_suppliers():
    rep = detect_all(full_tables(), CFG, as_of=AS_OF)
    sig = rep.signal()
    po = sig.po.set_index("po_id")["anomaly_score"]
    assert po[5] >= 60 and po[9] >= 60                       # flagged quantity spike / long transit
    assert po[1] == 0                                        # checked and clean -> 0, not missing
    prod = sig.product.set_index("product_id")["anomaly_score"]
    assert prod[1] >= 60                                     # product 1 had the inventory drop inside the lookback window
    assert set(sig.supplier["supplier_id"]) == {1, 2}


def test_signal_ignores_anomalies_older_than_lookback_but_keeps_entity_checked():
    t = full_tables()
    t["inventory"]["date"] = t["inventory"]["date"] - pd.Timedelta(days=400)           # drop now far in the past
    t["purchase_orders"]["order_date"] = t["purchase_orders"]["order_date"] - pd.Timedelta(days=400)
    rep = detect_all(t, CFG, as_of=AS_OF)
    prod = rep.signal().product.set_index("product_id")["anomaly_score"]
    assert prod[1] == 0.0                                    # checked, but nothing inside the last 90 days


def test_signal_entity_never_checked_is_missing_not_zero():
    sig = detect_all(full_tables(), CFG, as_of=AS_OF).signal()
    assert 99 not in set(sig.product["product_id"]) and 12345 not in set(sig.po["po_id"])


def test_signal_on_empty_report():
    sig = detect_all({}, CFG, as_of=AS_OF).signal()
    assert sig.po.empty and sig.product.empty and sig.supplier.empty


# ------------------------------------------------------------------ integration with Module 12
RC = S.RiskConfig(weights={"delay": 0.35, "stockout": 0.45, "anomaly": 0.20},
                  thresholds={"low": 0, "medium": 30, "high": 60, "critical": 80})


def _scores():
    delay = pd.DataFrame({"po_id": [1, 2], "supplier_id": [1, 2], "product_id": [10, 20], "delay_probability": [0.5, 0.2]})
    stock = pd.DataFrame({"product_id": [10, 20], "warehouse_id": [1, 1], "stockout_probability": [0.8, 0.1], "reason": ["a", "b"]})
    return delay, stock


def _signal(po_scores):
    return S.AnomalySignal(po=pd.DataFrame(po_scores, columns=["po_id", "anomaly_score"]),
                           product=pd.DataFrame({"product_id": [10], "anomaly_score": [100.0]}),
                           supplier=pd.DataFrame({"supplier_id": [1], "anomaly_score": [100.0]}))


def test_module12_uses_module11_scores_with_configured_weight():
    delay, stock = _scores()
    rep = S.build_risk_report(delay, stock, _signal([(1, 100.0), (2, 0.0)]), RC)
    ship = rep.shipments.set_index("po_id")
    assert ship.loc[1, "risk_score"] == pytest.approx(0.35 * 50 + 0.45 * 80 + 0.20 * 100)      # 73.5
    assert ship.loc[2, "anomaly_score"] == 0 and not ship.loc[2, "partial"]
    prod = rep.products.set_index("product_id")
    assert prod.loc[10, "anomaly_score"] == 100 and prod.loc[10, "risk_score"] == pytest.approx(73.5)


def test_module12_entity_missing_from_signal_is_renormalised_not_zero():
    delay, stock = _scores()
    rep = S.build_risk_report(delay, stock, _signal([(1, 100.0)]), RC)             # order 2 and product 20 not in the signal
    ship = rep.shipments.set_index("po_id")
    assert np.isnan(ship.loc[2, "anomaly_score"]) and bool(ship.loc[2, "partial"])
    assert ship.loc[2, "risk_score"] == pytest.approx((0.35 * 20 + 0.45 * 10) / 0.80, abs=0.01)   # rounded to 2 dp
    assert "anomaly" in ship.loc[2, "missing_components"]


def test_module12_report_no_longer_says_provisional_when_module11_is_used():
    delay, stock = _scores()
    notes = " ".join(S.build_risk_report(delay, stock, _signal([(1, 5.0)]), RC).limitations)
    assert "Module 11" in notes and "PROVISIONAL" not in notes
    old = " ".join(S.build_risk_report(delay, stock, None, RC).limitations)
    assert "PROVISIONAL" in old                                       # IQR fallback still reported honestly


def test_module12_iqr_fallback_still_works():
    delay, stock = _scores()
    flags = pd.DataFrame({"po_id": [1, 2], "supplier_id": [1, 2], "product_id": [10, 20], "is_outlier": [True, False]})
    rep = S.build_risk_report(delay, stock, flags, RC)
    assert rep.shipments.set_index("po_id").loc[1, "anomaly_score"] == 100


def test_anomaly_signal_for_falls_back_when_detection_fails(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no data")
    monkeypatch.setattr(D, "run_anomaly_detection", boom)
    assert S.anomaly_signal_for({}) is None


def test_anomaly_signal_for_returns_signal(monkeypatch):
    monkeypatch.setattr(AnomalyConfig, "from_settings", classmethod(lambda cls, cfg=None: CFG))   # no settings file needed
    assert isinstance(S.anomaly_signal_for(full_tables()), S.AnomalySignal)
