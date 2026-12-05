"""Module 14 recommendation tests: only data-supported actions, correct quantities, no unsupported advice."""
from pathlib import Path

import pandas as pd
import pytest
import yaml

from ml.recommendations.engine import (EMERGENCY_REORDER, STOCK_TRANSFER, SUPPLIER_FOLLOW_UP, delay_key,
                                       generate_recommendations, recommendations_frame, stockout_key)

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "settings.yaml").read_text(encoding="utf-8"))


def stock_row(pid, wid, stock, reorder, cover, p, open_po=0, to_exp=None, overdue=0, reason="r"):
    return {"product_id": pid, "warehouse_id": wid, "stock_level": stock, "reorder_point": reorder,
            "days_of_cover": cover, "open_po_count": open_po, "days_to_expected": to_exp, "overdue_days": overdue,
            "stockout_probability": p, "reason": reason}


PRODUCTS = pd.DataFrame({"product_id": [1, 2], "product_name": ["Bolt", "Nut"], "safety_stock": [20, 10]})
SUPPLIERS = pd.DataFrame({"supplier_id": [7, 8], "supplier_name": ["Acme", "Beta"], "avg_lead_time": [10.0, 4.0],
                          "reliability_score": [0.8, 0.9]})
HISTORY = pd.DataFrame({"po_id": [1, 2], "supplier_id": [8, 7], "product_id": [1, 1],
                        "order_date": pd.to_datetime(["2026-01-01", "2026-02-01"])})


def by_kind(recs, kind):
    return [r for r in recs if r.kind == kind]


# ---------------------------------------------------------------- emergency reorder
def test_reorder_quantity_formula_and_supplier_from_latest_order():
    s = pd.DataFrame([stock_row(1, 1, stock=50, reorder=60, cover=5, p=0.9)])   # demand 10/day, no open PO
    recs = generate_recommendations(s, None, PRODUCTS, SUPPLIERS, HISTORY, cfg=CFG)
    (r,) = by_kind(recs, EMERGENCY_REORDER)
    # latest PO supplier is 7 (lead 10): 10 * (10 + 7) + 20 - 50 = 140
    assert r.quantity == 140 and r.supplier_id == 7 and r.warehouse_id == 1
    assert r.evidence["daily_demand"] == 10.0 and r.evidence["lead_time_days"] == 10.0
    assert r.priority == "CRITICAL" and r.entity_key == stockout_key(1, 1)
    assert "Acme" in r.action and "140" in r.action


def test_no_recommendation_below_threshold():
    s = pd.DataFrame([stock_row(1, 1, 50, 60, 5, p=0.69)])
    assert generate_recommendations(s, None, PRODUCTS, SUPPLIERS, HISTORY, cfg=CFG) == []


def test_open_order_arriving_in_time_does_not_trigger_reorder():
    s = pd.DataFrame([stock_row(1, 1, 100, 60, cover=20, p=0.8, open_po=1, to_exp=5)])
    assert by_kind(generate_recommendations(s, None, PRODUCTS, SUPPLIERS, HISTORY, cfg=CFG), EMERGENCY_REORDER) == []


def test_reorder_when_stock_runs_out_before_open_order():
    s = pd.DataFrame([stock_row(1, 1, 50, 60, cover=3, p=0.8, open_po=1, to_exp=9)])
    (r,) = by_kind(generate_recommendations(s, None, PRODUCTS, SUPPLIERS, HISTORY, cfg=CFG), EMERGENCY_REORDER)
    assert r.evidence["trigger"] == "stock runs out before the open order arrives"
    assert r.priority == "HIGH"


def test_reorder_when_open_order_overdue():
    s = pd.DataFrame([stock_row(1, 1, 50, 60, cover=5, p=0.8, open_po=1, to_exp=2, overdue=4)])
    (r,) = by_kind(generate_recommendations(s, None, PRODUCTS, SUPPLIERS, HISTORY, cfg=CFG), EMERGENCY_REORDER)
    assert r.evidence["trigger"] == "the open order is overdue"


def test_quantity_is_none_when_supplier_unknown_and_reason_is_stated():
    s = pd.DataFrame([stock_row(2, 1, 50, 60, 5, 0.9)])                       # product 2 has no order history
    (r,) = by_kind(generate_recommendations(s, None, PRODUCTS, SUPPLIERS, HISTORY, cfg=CFG), EMERGENCY_REORDER)
    assert r.quantity is None and "no supplier" in r.evidence["quantity_note"]
    assert "quantity not computed" in r.action


def test_quantity_is_none_when_already_out_of_stock_demand_unknown():
    s = pd.DataFrame([stock_row(1, 1, 0, 60, 0, 1.0)])
    (r,) = by_kind(generate_recommendations(s, None, PRODUCTS, SUPPLIERS, HISTORY, cfg=CFG), EMERGENCY_REORDER)
    assert r.quantity is None and "daily demand" in r.evidence["quantity_note"]


def test_no_reorder_when_stock_already_covers_requirement():
    s = pd.DataFrame([stock_row(1, 1, stock=1000, reorder=60, cover=100, p=0.9)])     # demand 10 -> need 190 < 1000
    assert by_kind(generate_recommendations(s, None, PRODUCTS, SUPPLIERS, HISTORY, cfg=CFG), EMERGENCY_REORDER) == []


def test_missing_probability_never_triggers():
    s = pd.DataFrame([stock_row(1, 1, 5, 60, 1, p=None)])
    assert generate_recommendations(s, None, PRODUCTS, SUPPLIERS, HISTORY, cfg=CFG) == []


# ---------------------------------------------------------------- warehouse transfer
def test_transfer_uses_only_low_risk_surplus_warehouses():
    s = pd.DataFrame([stock_row(1, 1, 10, 60, 2, 0.9),                    # destination: deficit = max(60, 5*7=35)-10 = 50
                      stock_row(1, 2, 200, 100, 40, 0.05),                # donor: surplus 100, low risk
                      stock_row(1, 3, 500, 100, 80, 0.5)])                # not a donor: itself at 50% risk
    t = by_kind(generate_recommendations(s, None, PRODUCTS, SUPPLIERS, HISTORY, cfg=CFG), STOCK_TRANSFER)
    assert len(t) == 1 and t[0].source_warehouse_id == 2 and t[0].warehouse_id == 1 and t[0].quantity == 50


def test_transfer_limited_by_donor_surplus_and_split_across_donors():
    s = pd.DataFrame([stock_row(1, 1, 0, 100, 0, 1.0),
                      stock_row(1, 2, 130, 100, 30, 0.05),                # surplus 30
                      stock_row(1, 3, 150, 100, 30, 0.05)])               # surplus 50
    t = by_kind(generate_recommendations(s, None, PRODUCTS, SUPPLIERS, HISTORY, cfg=CFG), STOCK_TRANSFER)
    assert sorted((x.source_warehouse_id, x.quantity) for x in t) == [(2, 30), (3, 50)]


def test_donor_surplus_is_not_double_counted_across_destinations():
    s = pd.DataFrame([stock_row(1, 1, 0, 100, 0, 1.0), stock_row(1, 2, 0, 100, 0, 0.95),
                      stock_row(1, 3, 160, 100, 30, 0.05)])               # surplus 60 only
    t = by_kind(generate_recommendations(s, None, PRODUCTS, SUPPLIERS, HISTORY, cfg=CFG), STOCK_TRANSFER)
    assert sum(x.quantity for x in t) <= 60


def test_no_transfer_without_a_donor():
    s = pd.DataFrame([stock_row(1, 1, 10, 60, 2, 0.9), stock_row(1, 2, 50, 100, 10, 0.05)])   # donor below reorder point
    assert by_kind(generate_recommendations(s, None, PRODUCTS, SUPPLIERS, HISTORY, cfg=CFG), STOCK_TRANSFER) == []


# ---------------------------------------------------------------- supplier follow-up
def delay_df(rows):
    return pd.DataFrame(rows, columns=["po_id", "supplier_id", "product_id", "order_date", "expected_delivery",
                                       "quantity", "delay_probability"])


def test_supplier_follow_up_for_high_delay_probability_only():
    d = delay_df([(1, 7, 1, "2026-03-01", "2026-03-20", 100, 0.85), (2, 8, 2, "2026-03-01", "2026-03-20", 50, 0.40)])
    recs = generate_recommendations(None, d, PRODUCTS, SUPPLIERS, cfg=CFG)
    (r,) = by_kind(recs, SUPPLIER_FOLLOW_UP)
    assert r.po_id == 1 and r.entity_key == delay_key(1) and r.priority == "HIGH" and "Acme" in r.action
    assert r.evidence["supplier_reliability"] == 0.8


def test_follow_up_critical_at_high_probability():
    d = delay_df([(1, 7, 1, "2026-03-01", "2026-03-20", 100, 0.95)])
    assert generate_recommendations(None, d, PRODUCTS, SUPPLIERS, cfg=CFG)[0].priority == "CRITICAL"


def test_overdue_order_triggers_follow_up_even_at_low_probability():
    d = delay_df([(1, 7, 1, "2026-03-01", "2026-03-10", 100, 0.2)])
    (r,) = generate_recommendations(None, d, PRODUCTS, SUPPLIERS, as_of="2026-03-15", cfg=CFG)
    assert r.evidence["days_past_expected"] == 5 and "5 days past" in r.action


def test_no_overdue_logic_without_as_of_date():
    d = delay_df([(1, 7, 1, "2026-03-01", "2026-03-10", 100, 0.2)])
    assert generate_recommendations(None, d, PRODUCTS, SUPPLIERS, cfg=CFG) == []


# ---------------------------------------------------------------- general
def test_empty_inputs_give_no_recommendations():
    assert generate_recommendations(None, None, cfg=CFG) == []
    assert generate_recommendations(pd.DataFrame(), pd.DataFrame(), cfg=CFG) == []
    assert recommendations_frame([]).empty


def test_sorted_critical_first_and_frame_shape():
    s = pd.DataFrame([stock_row(1, 1, 50, 60, 5, 0.75), stock_row(1, 2, 50, 60, 5, 0.95)])
    recs = generate_recommendations(s, None, PRODUCTS, SUPPLIERS, HISTORY, cfg=CFG)
    assert [r.priority for r in recs][0] == "CRITICAL"
    f = recommendations_frame(recs)
    assert {"priority", "kind", "action", "entity_key", "evidence"} <= set(f.columns) and len(f) == len(recs)


def test_no_supplier_switch_or_freight_recommendations_exist():
    s = pd.DataFrame([stock_row(1, 1, 50, 60, 5, 0.9)])
    kinds = {r.kind for r in generate_recommendations(s, None, PRODUCTS, SUPPLIERS, HISTORY, cfg=CFG)}
    assert kinds <= {EMERGENCY_REORDER, STOCK_TRANSFER, SUPPLIER_FOLLOW_UP}
