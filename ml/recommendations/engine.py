"""
Module 14 - recommendation engine.

Turns the existing stockout / delay predictions into practical actions. Every recommendation is derived from
rows that exist in the data and carries its `evidence`; when a number cannot be computed from the data the
quantity is left as None and the reason is stated - nothing is guessed.

  EMERGENCY_REORDER   stockout probability >= threshold AND nothing on order will arrive in time
                      (no open order / cover shorter than days to arrival / open order overdue).
                      quantity = ceil(daily_demand x (supplier lead time + buffer days) + safety stock - stock on hand)
                      daily_demand = stock_level / days_of_cover (taken from the stockout feature row).
                      Quantity already on open orders is NOT subtracted, because the trigger means it will not
                      arrive in time.
  STOCK_TRANSFER      another warehouse holds stock above its own reorder point and is itself low-risk.
  SUPPLIER_FOLLOW_UP  an open order has delay probability >= threshold (or is past its expected date).

Not generated (no supporting data in the project): supplier switching, expedited-freight costing.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import pandas as pd

log = logging.getLogger(__name__)

EMERGENCY_REORDER = "EMERGENCY_REORDER"
STOCK_TRANSFER = "STOCK_TRANSFER"
SUPPLIER_FOLLOW_UP = "SUPPLIER_FOLLOW_UP"
_PRIORITY_RANK = {"CRITICAL": 0, "HIGH": 1}


def stockout_key(product_id, warehouse_id) -> str:
    return f"product:{int(product_id)}:wh:{int(warehouse_id)}"


def delay_key(po_id) -> str:
    return f"po:{int(po_id)}"


@dataclass(frozen=True)
class Recommendation:
    kind: str
    product_id: int
    action: str
    priority: str
    entity_key: str
    warehouse_id: int | None = None
    source_warehouse_id: int | None = None
    supplier_id: int | None = None
    po_id: int | None = None
    quantity: int | None = None
    evidence: dict = field(default_factory=dict)


def _cfg(cfg: dict | None) -> dict:
    if cfg is None:
        from app.core.config import get_business_config
        cfg = get_business_config()
    a, r = cfg["alerts"], cfg["recommendations"]
    return {"stock_p": float(a["stockout_probability"]), "delay_p": float(a["delay_probability"]),
            "crit_p": float(a["critical_probability"]), "buffer": float(r["buffer_days"]),
            "donor_p": float(r["transfer_source_max_probability"])}


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _priority(p: float, crit: float) -> str:
    return "CRITICAL" if p >= crit else "HIGH"


def _name(df: pd.DataFrame | None, key: str, ident, col: str) -> str | None:
    if df is None or df.empty or col not in df or key not in df:
        return None
    m = df.loc[df[key] == ident, col]
    return None if m.empty or pd.isna(m.iloc[0]) else str(m.iloc[0])


def _pick_supplier(product_id, po_history: pd.DataFrame | None, delay_scores: pd.DataFrame | None):
    """Supplier that most recently supplied this product (order history), else the supplier of its open order."""
    for df, date_col in ((po_history, "order_date"), (delay_scores, "order_date")):
        if df is None or df.empty or "supplier_id" not in df or "product_id" not in df:
            continue
        m = df[df["product_id"] == product_id].dropna(subset=["supplier_id"])
        if m.empty:
            continue
        if date_col in m:
            m = m.sort_values(date_col)
        return int(m.iloc[-1]["supplier_id"])
    return None


def _reorder(row, supplier_id, suppliers, products, c) -> tuple[int | None, dict]:
    stock, cover = _num(row["stock_level"]), _num(row.get("days_of_cover"))
    ev = {"stock_level": stock, "days_of_cover": cover, "buffer_days": c["buffer"]}
    if supplier_id is None:
        return None, {**ev, "quantity_note": "no supplier found in order history"}
    lead = _num(_name(suppliers, "supplier_id", supplier_id, "avg_lead_time"))
    if lead is None:
        return None, {**ev, "supplier_id": supplier_id, "quantity_note": "supplier lead time not available"}
    ev.update(supplier_id=supplier_id, lead_time_days=lead)
    if not stock or stock <= 0 or not cover or cover <= 0:
        return None, {**ev, "quantity_note": "daily demand cannot be derived (no stock/cover in the feature row)"}
    demand = stock / cover
    safety = _num(_name(products, "product_id", row["product_id"], "safety_stock"))
    need = demand * (lead + c["buffer"]) + (safety or 0.0) - stock
    ev.update(daily_demand=round(demand, 2), safety_stock=safety)
    if need <= 0:
        return None, {**ev, "quantity_note": "stock on hand already covers lead time plus buffer"}
    return int(math.ceil(need)), ev


def generate_recommendations(stockout_scores: pd.DataFrame | None, delay_scores: pd.DataFrame | None = None,
                             products: pd.DataFrame | None = None, suppliers: pd.DataFrame | None = None,
                             po_history: pd.DataFrame | None = None, as_of=None,
                             cfg: dict | None = None) -> list[Recommendation]:
    c = _cfg(cfg)
    recs: list[Recommendation] = []

    # ---- stockout driven: emergency reorder + warehouse transfer
    if stockout_scores is not None and not stockout_scores.empty:
        s = stockout_scores.dropna(subset=["stockout_probability"])
        remaining = {(int(r.product_id), int(r.warehouse_id)): max(float(r.stock_level) - float(r.reorder_point), 0.0)
                     for r in s.itertuples() if r.stockout_probability < c["donor_p"]}
        risky = s[s["stockout_probability"] >= c["stock_p"]].sort_values("stockout_probability", ascending=False)
        for _, r in risky.iterrows():
            pid, wid, p = int(r["product_id"]), int(r["warehouse_id"]), float(r["stockout_probability"])
            key, prio = stockout_key(pid, wid), _priority(p, c["crit_p"])
            pname = _name(products, "product_id", pid, "product_name") or f"product {pid}"
            base_ev = {"stockout_probability": round(p, 4), "open_po_count": _num(r.get("open_po_count")),
                       "days_to_expected": _num(r.get("days_to_expected")), "overdue_days": _num(r.get("overdue_days")),
                       "reason": r.get("reason")}
            cover, to_exp = _num(r.get("days_of_cover")), _num(r.get("days_to_expected"))
            no_open = (_num(r.get("open_po_count")) or 0) == 0
            late = to_exp is not None and cover is not None and cover < to_exp
            overdue = (_num(r.get("overdue_days")) or 0) > 0
            why = "no open purchase order" if no_open else "stock runs out before the open order arrives" if late \
                else "the open order is overdue" if overdue else None

            if why:
                sid = _pick_supplier(pid, po_history, delay_scores)
                qty, ev = _reorder(r, sid, suppliers, products, c)
                if not (qty is None and ev.get("quantity_note", "").startswith("stock on hand")):
                    sname = _name(suppliers, "supplier_id", sid, "supplier_name") if sid is not None else None
                    amount = f"{qty} units of {pname}" if qty else f"{pname} (quantity not computed: {ev['quantity_note']})"
                    action = (f"Place an emergency reorder of {amount} for warehouse {wid}"
                              f"{f' from supplier {sname}' if sname else ''} - {why}; stockout probability {p:.0%}.")
                    recs.append(Recommendation(EMERGENCY_REORDER, pid, action, prio, key, warehouse_id=wid,
                                               supplier_id=sid, quantity=qty, evidence={**base_ev, **ev, "trigger": why}))

            # transfer from warehouses that have surplus and are low risk themselves
            stock, reorder = _num(r["stock_level"]), _num(r.get("reorder_point"))
            if stock is None or reorder is None:
                continue
            demand = stock / cover if stock > 0 and cover and cover > 0 else None
            target = max(reorder, demand * c["buffer"]) if demand else reorder
            deficit = int(math.ceil(target - stock))
            if deficit <= 0:
                continue
            donors = sorted(((k, v) for k, v in remaining.items() if k[0] == pid and k[1] != wid and v >= 1),
                            key=lambda kv: -kv[1])
            for (dpid, dwid), surplus in donors:
                if deficit <= 0:
                    break
                qty_t = int(min(math.floor(surplus), deficit))
                if qty_t < 1:
                    continue
                remaining[(dpid, dwid)] = surplus - qty_t
                deficit -= qty_t
                recs.append(Recommendation(
                    STOCK_TRANSFER, pid, f"Transfer {qty_t} units of {pname} from warehouse {dwid} to warehouse {wid} "
                    f"(warehouse {dwid} is {surplus:.0f} units above its reorder point and low risk; "
                    f"warehouse {wid} stockout probability {p:.0%}).", prio, key, warehouse_id=wid,
                    source_warehouse_id=dwid, quantity=qty_t,
                    evidence={**base_ev, "destination_stock": stock, "destination_target": round(target, 1),
                              "source_surplus_before": round(surplus, 1)}))

    # ---- delay driven: supplier follow-up
    if delay_scores is not None and not delay_scores.empty:
        d = delay_scores.dropna(subset=["delay_probability"])
        stock_by_prod = {}
        if stockout_scores is not None and not stockout_scores.empty:
            stock_by_prod = stockout_scores.dropna(subset=["stockout_probability"]).groupby("product_id")["stockout_probability"].max().to_dict()
        for _, r in d.sort_values("delay_probability", ascending=False).iterrows():
            p, pid, sid, po = float(r["delay_probability"]), int(r["product_id"]), int(r["supplier_id"]), int(r["po_id"])
            exp = pd.Timestamp(r["expected_delivery"]) if "expected_delivery" in r and pd.notna(r["expected_delivery"]) else None
            days_over = (pd.Timestamp(as_of) - exp).days if as_of is not None and exp is not None else None
            overdue = days_over is not None and days_over > 0
            if p < c["delay_p"] and not overdue:
                continue
            sname = _name(suppliers, "supplier_id", sid, "supplier_name") or f"supplier {sid}"
            pname = _name(products, "product_id", pid, "product_name") or f"product {pid}"
            rel = _num(_name(suppliers, "supplier_id", sid, "reliability_score"))
            ev = {"delay_probability": round(p, 4), "expected_delivery": str(exp.date()) if exp is not None else None,
                  "days_past_expected": days_over if overdue else None, "supplier_reliability": rel,
                  "product_worst_stockout_probability": (round(float(stock_by_prod[pid]), 4) if pid in stock_by_prod else None)}
            extra = f"; {days_over} days past the expected date" if overdue else ""
            recs.append(Recommendation(
                SUPPLIER_FOLLOW_UP, pid, f"Contact {sname} about order {po} ({pname}): predicted delay probability "
                f"{p:.0%}{extra}. Ask for a confirmed dispatch date and updated ETA.",
                _priority(p, c["crit_p"]) if p >= c["delay_p"] else "HIGH", delay_key(po), supplier_id=sid, po_id=po,
                quantity=int(r["quantity"]) if "quantity" in r and pd.notna(r["quantity"]) else None, evidence=ev))

    recs.sort(key=lambda x: (_PRIORITY_RANK.get(x.priority, 9), x.kind))
    log.info("Generated %d recommendations", len(recs))
    return recs


def recommendations_frame(recs: list[Recommendation]) -> pd.DataFrame:
    cols = ["priority", "kind", "product_id", "warehouse_id", "source_warehouse_id", "supplier_id", "po_id",
            "quantity", "action", "entity_key", "evidence"]
    if not recs:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame([{c: getattr(r, c) for c in cols} for r in recs])[cols]
