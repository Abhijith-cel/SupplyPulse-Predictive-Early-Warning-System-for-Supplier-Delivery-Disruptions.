"""
Module 11 - Supply-chain anomaly detection.

Three questions are answered from the project's own cleaned tables (nothing is invented or simulated):

  PO_QUANTITY        Is this purchase order's quantity unusual for the product?      (robust z-score on log quantity)
  TRANSIT_DURATION   Did a delivered shipment take unusually long / short, or is an  (robust z-score vs the supplier's
                     open shipment already in transit longer than the supplier ever  delivered transit times)
                     normally takes?
  INVENTORY_DROP     Did a warehouse lose far more stock in one day than its own     (robust z-score on daily drawdown,
                     normal daily use, on a day with no delivery?                    non-delivery days only)
  STOCK_INTEGRITY    Is a recorded stock level impossible (negative)?                 (rule)
  SHIPMENT_PROFILE   Is the COMBINATION of quantity, transit time and delay unusual?  (Isolation Forest, multivariate;
                                                                                      only reported when at least two
                                                                                      of the inputs are individually
                                                                                      off, so it is always explainable)

Method notes
  * Robust (modified) z-score: z = (x - median) / (1.4826 * MAD) against the entity's own history (product for
    quantities, supplier for transit times, product-warehouse series for stock drops). Median/MAD are not distorted by the
    outliers being searched for. A record is an anomaly when |z| >= `z_flag` (3.5, the usual modified-z cut-off).
  * Entities with fewer than `min_history` records use the whole data set as reference and the explanation says so.
  * Anomaly score (0-100) = 100 * min(|z| / z_saturation, 1). Severity uses the SAME level thresholds as Module 12
    (risk_levels in settings.yaml): Medium >= 30, High >= 60, Critical >= 80. Only flagged records get a severity.
  * Isolation Forest score is the original paper's a(x) = 2^(-E[h(x)]/c(n)) (= -score_samples); a >= `flag_score` and
    two or more individually unusual inputs are required. It is seeded, so results are repeatable.

Limitations (also returned in `AnomalyReport.limitations`)
  * Detection is retrospective against the history present in the data; it is not a streaming detector.
  * Inventory receipts cannot be reconciled to purchase-order deliveries: purchase orders carry no warehouse. Only
    drops and impossible values are checked, not "unexplained increases".
  * Sales are recorded per product, not per warehouse, so the sales figure in a drop explanation is context only.
  * Statistical thresholds mark unusual records, not proven errors or fraud. Synthetic data will contain few real anomalies.

Pure functions (DataFrames in, DataFrames out); only `run_anomaly_detection` loads the cleaned CSVs.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

PO_QUANTITY = "PO_QUANTITY"
TRANSIT_DURATION = "TRANSIT_DURATION"
INVENTORY_DROP = "INVENTORY_DROP"
STOCK_INTEGRITY = "STOCK_INTEGRITY"
SHIPMENT_PROFILE = "SHIPMENT_PROFILE"
KINDS = (PO_QUANTITY, TRANSIT_DURATION, INVENTORY_DROP, STOCK_INTEGRITY, SHIPMENT_PROFILE)
KIND_LABELS = {PO_QUANTITY: "Unusual order quantity", TRANSIT_DURATION: "Abnormal transit time",
               INVENTORY_DROP: "Unexpected inventory drop", STOCK_INTEGRITY: "Impossible stock level",
               SHIPMENT_PROFILE: "Unusual shipment profile"}
SEVERITIES = ("Low", "Medium", "High", "Critical")
PO_KINDS = (PO_QUANTITY, TRANSIT_DURATION, SHIPMENT_PROFILE)      # kinds that belong to one purchase order
MAD_TO_SIGMA = 1.4826

RECORD_COLUMNS = ["record_key", "kind", "severity", "anomaly_score", "z_score", "observed", "expected", "unit",
                  "po_id", "supplier_id", "product_id", "warehouse_id", "event_date", "explanation", "basis"]

STANDING_LIMITATIONS = [
    "Detection is retrospective against the history present in the data; it is not a real-time stream monitor.",
    "Inventory receipts cannot be matched to purchase-order deliveries (purchase orders carry no warehouse), so only "
    "unexpected drops and impossible stock levels are checked, not unexplained increases.",
    "Sales are recorded per product, not per warehouse: the sales figure shown with an inventory drop is context only.",
    "A flagged record is statistically unusual, not a confirmed error or fraud; review it before acting.",
]


class AnomalyConfigError(ValueError):
    """Anomaly settings are invalid."""


@dataclass(frozen=True)
class AnomalyConfig:
    z_flag: float = 3.5
    z_saturation: float = 10.0
    min_history: int = 8                  # records an entity needs before its own history is used
    min_series_days: int = 28             # stock drawdown days a product-warehouse series needs
    lookback_days: int = 90               # window used when a product / supplier anomaly score is derived
    if_enabled: bool = True
    if_flag_score: float = 0.60
    if_estimators: int = 200
    if_combo_z: float = 2.0               # an input counts as "individually unusual" at this |z|
    if_min_rows: int = 30
    seed: int = 42
    thresholds: tuple = (0.0, 30.0, 60.0, 80.0)   # Low / Medium / High / Critical lower bounds (risk_levels)

    def __post_init__(self):
        if not 0 < self.z_flag < self.z_saturation:
            raise AnomalyConfigError("need 0 < z_flag < z_saturation")
        if self.min_history < 3 or self.min_series_days < 5:
            raise AnomalyConfigError("min_history must be >= 3 and min_series_days >= 5")
        if list(self.thresholds) != sorted(set(self.thresholds)):
            raise AnomalyConfigError("severity thresholds must be strictly increasing")
        if not 0.5 < self.if_flag_score < 1.0:
            raise AnomalyConfigError("isolation forest flag score must be between 0.5 and 1.0")

    @classmethod
    def from_settings(cls, cfg: dict | None = None) -> "AnomalyConfig":
        if cfg is None:
            from app.core.config import get_business_config
            cfg = get_business_config()
        a = cfg.get("anomaly_detection", {}) or {}
        f = a.get("isolation_forest", {}) or {}
        lv = cfg.get("risk_levels", {}) or {}
        d = cls()
        return cls(z_flag=float(a.get("z_flag", d.z_flag)), z_saturation=float(a.get("z_saturation", d.z_saturation)),
                   min_history=int(a.get("min_history", d.min_history)),
                   min_series_days=int(a.get("min_series_days", d.min_series_days)),
                   lookback_days=int(a.get("lookback_days", d.lookback_days)),
                   if_enabled=bool(f.get("enabled", d.if_enabled)), if_flag_score=float(f.get("flag_score", d.if_flag_score)),
                   if_estimators=int(f.get("n_estimators", d.if_estimators)), if_combo_z=float(f.get("combo_z", d.if_combo_z)),
                   if_min_rows=int(f.get("min_rows", d.if_min_rows)), seed=int(f.get("seed", a.get("seed", d.seed))),
                   thresholds=(float(lv.get("low", 0)), float(lv.get("medium", 30)), float(lv.get("high", 60)),
                               float(lv.get("critical", 80))))


# ------------------------------------------------------------------ scoring helpers
def anomaly_score(z, cfg: AnomalyConfig) -> np.ndarray:
    """0-100 from |z|; saturates at z_saturation."""
    return np.round(100.0 * np.clip(np.abs(np.asarray(z, dtype=float)) / cfg.z_saturation, 0, 1), 2)


def severity_of(score, cfg: AnomalyConfig) -> np.ndarray:
    """Severity for a FLAGGED record, using Module 12's thresholds (Low < medium bound <= Medium < high <= High < critical <= Critical)."""
    s = np.asarray(score, dtype=float)
    _, m, h, c = cfg.thresholds
    return np.where(s >= c, "Critical", np.where(s >= h, "High", np.where(s >= m, "Medium", "Low")))


def _group_stats(ref: pd.DataFrame, by: list[str], col: str, rel_floor: float, abs_floor: float) -> pd.DataFrame:
    """Median, robust scale and count of `col` per group in the reference rows."""
    r = ref.dropna(subset=[col])
    if r.empty:
        return pd.DataFrame(columns=[*by, "n", "med", "scale"])
    med = r.groupby(by)[col].transform("median")
    mad = (r[col] - med).abs().groupby([r[b] for b in by]).transform("median")
    st = pd.DataFrame({**{b: r[b] for b in by}, "n": r.groupby(by)[col].transform("count"), "med": med, "mad": mad})
    st = st.drop_duplicates(subset=by).reset_index(drop=True)
    st["scale"] = np.maximum(MAD_TO_SIGMA * st["mad"], np.maximum(rel_floor * st["med"].abs(), abs_floor))
    return st[[*by, "n", "med", "scale"]]


def robust_z(target: pd.DataFrame, reference: pd.DataFrame, by: list[str], col: str, min_history: int,
             rel_floor: float = 0.0, abs_floor: float = 1e-6) -> pd.DataFrame:
    """Add `ref_med`, `ref_scale`, `ref_n`, `ref_own` (entity history used?) and `z` to `target`.

    The statistics come from `reference` rows of the same group when the group has >= min_history of them, otherwise
    from all reference rows. A floor on the scale stops a perfectly regular history from producing infinite z-scores."""
    out = target.copy()
    ref = reference.dropna(subset=[col])
    if ref.empty:
        out["ref_med"], out["ref_scale"], out["ref_n"], out["ref_own"], out["z"] = np.nan, np.nan, 0, False, np.nan
        return out
    gmed = float(np.median(ref[col]))
    gmad = float(np.median(np.abs(ref[col] - gmed)))
    gscale = max(MAD_TO_SIGMA * gmad, rel_floor * abs(gmed), abs_floor)
    st = _group_stats(ref, by, col, rel_floor, abs_floor).rename(columns={"n": "ref_n", "med": "g_med", "scale": "g_scale"})
    out = out.merge(st, on=by, how="left")
    own = out["ref_n"].fillna(0) >= min_history
    out["ref_own"] = own
    out["ref_med"] = np.where(own, out["g_med"], gmed)
    out["ref_scale"] = np.where(own, out["g_scale"], gscale)
    out["ref_n"] = out["ref_n"].fillna(0).astype(int)
    out["z"] = (out[col] - out["ref_med"]) / out["ref_scale"]
    return out.drop(columns=["g_med", "g_scale"])


def _basis(own: bool, n: int, noun: str, scope: str) -> str:
    return f"{noun} history, {n} records" if own else f"all {scope} (this {noun.lower()} has only {n} records)"


def _names(df: pd.DataFrame | None, id_col: str, name_col: str) -> dict:
    if df is None or id_col not in df or name_col not in df:
        return {}
    return dict(zip(df[id_col], df[name_col]))


def _label(names: dict, key, fallback: str) -> str:
    v = names.get(key)
    return str(v) if v is not None and v == v else f"{fallback} {int(key)}" if key == key else fallback


def _ts(v) -> str:
    return "" if pd.isna(v) else pd.Timestamp(v).strftime("%Y-%m-%d")


def _empty_records() -> pd.DataFrame:
    return pd.DataFrame(columns=RECORD_COLUMNS)


def _finish(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    for c in RECORD_COLUMNS:
        if c not in df:
            df[c] = np.nan
    df["kind"] = kind
    return df[RECORD_COLUMNS].reset_index(drop=True)


# ------------------------------------------------------------------ detectors
def prepare_shipments(tables: dict, as_of: pd.Timestamp) -> pd.DataFrame:
    """One row per shipment with its purchase order: quantity, supplier, product, transit days (elapsed days for an
    open shipment), overdue/delay days and an `is_open` flag."""
    po = tables["purchase_orders"][["po_id", "supplier_id", "product_id", "order_date", "expected_delivery", "quantity"]]
    sh = tables["shipments"].copy()
    keep = [c for c in ("po_id", "dispatch_date", "actual_delivery_date", "delay_days", "transit_days") if c in sh]
    sh = sh[keep].merge(po.drop_duplicates("po_id"), on="po_id", how="inner")
    for c in ("dispatch_date", "actual_delivery_date", "expected_delivery", "order_date"):
        if c in sh:
            sh[c] = pd.to_datetime(sh[c], errors="coerce")
    sh["is_open"] = sh["actual_delivery_date"].isna()
    elapsed = (as_of - sh["dispatch_date"]).dt.days
    done = (sh["actual_delivery_date"] - sh["dispatch_date"]).dt.days
    sh["transit"] = np.where(sh["is_open"], elapsed, done).astype(float)
    late_done = (sh["actual_delivery_date"] - sh["expected_delivery"]).dt.days.clip(lower=0)
    late_open = (as_of - sh["expected_delivery"]).dt.days.clip(lower=0)
    sh["late_days"] = np.where(sh["is_open"], late_open, late_done).astype(float)
    sh.loc[sh["transit"] < 0, "transit"] = np.nan
    return sh


def detect_po_quantity(po: pd.DataFrame, cfg: AnomalyConfig, products: pd.DataFrame | None = None) -> pd.DataFrame:
    """Order quantities that are unusual for their product. Returns ALL scored orders (flag column `flagged`)."""
    cols = ["po_id", "supplier_id", "product_id", "order_date", "quantity"]
    d = po[[c for c in cols if c in po]].dropna(subset=["product_id", "quantity"]).copy()
    d = d[d["quantity"] > 0]
    if d.empty:
        return _empty_records().assign(flagged=pd.Series(dtype=bool))
    d["order_date"] = pd.to_datetime(d["order_date"], errors="coerce")
    d["x_log"] = np.log(d["quantity"].astype(float))
    d = robust_z(d, d, ["product_id"], "x_log", cfg.min_history, rel_floor=0.0, abs_floor=0.05)
    names = _names(products, "product_id", "product_name")
    d["observed"] = d["quantity"].astype(float)
    d["expected"] = np.exp(d["ref_med"])
    d["anomaly_score"] = anomaly_score(d["z"], cfg)
    d["flagged"] = d["z"].abs() >= cfg.z_flag
    d["z_score"] = d["z"].round(2)
    d["event_date"] = d["order_date"]
    d["unit"] = "units"
    d["basis"] = [_basis(o, n, "Product", "orders") for o, n in zip(d["ref_own"], d["ref_n"])]
    ratio = d["observed"] / d["expected"]
    d["explanation"] = [
        f"Order #{int(p)} for {_label(names, pr, 'product')} has quantity {q:,.0f}, which is {r:.1f}x the typical "
        f"{e:,.0f} for this product ({b}); robust z = {z:+.1f}." if r >= 1 else
        f"Order #{int(p)} for {_label(names, pr, 'product')} has quantity {q:,.0f}, only {r:.2f}x the typical "
        f"{e:,.0f} for this product ({b}); robust z = {z:+.1f}."
        for p, pr, q, r, e, b, z in zip(d["po_id"], d["product_id"], d["observed"], ratio, d["expected"], d["basis"], d["z_score"])]
    d["record_key"] = [f"{PO_QUANTITY}:po:{int(p)}" for p in d["po_id"]]
    d["severity"] = severity_of(d["anomaly_score"], cfg)
    return _finish(d, PO_QUANTITY).assign(flagged=d["flagged"].to_numpy())


def detect_transit(ship: pd.DataFrame, cfg: AnomalyConfig, suppliers: pd.DataFrame | None = None) -> pd.DataFrame:
    """Transit time vs the supplier's delivered shipments. Delivered shipments are checked both ways (too long or
    too short); open shipments only for being in transit LONGER than the supplier's normal."""
    d = ship.dropna(subset=["transit", "supplier_id"]).copy()
    if d.empty:
        return _empty_records().assign(flagged=pd.Series(dtype=bool))
    ref = d[~d["is_open"]]
    d = robust_z(d, ref, ["supplier_id"], "transit", cfg.min_history, rel_floor=0.10, abs_floor=1.0)
    names = _names(suppliers, "supplier_id", "supplier_name")
    d["anomaly_score"] = anomaly_score(d["z"], cfg)
    flagged_closed = (~d["is_open"]) & (d["z"].abs() >= cfg.z_flag)
    flagged_open = d["is_open"] & (d["z"] >= cfg.z_flag)
    d["flagged"] = flagged_closed | flagged_open
    d["z_score"] = d["z"].round(2)
    d["observed"], d["expected"], d["unit"] = d["transit"], d["ref_med"], "days"
    d["event_date"] = np.where(d["is_open"], d["dispatch_date"], d["actual_delivery_date"])
    d["event_date"] = pd.to_datetime(d["event_date"])
    d["basis"] = [_basis(o, n, "Supplier", "suppliers' delivered shipments") for o, n in zip(d["ref_own"], d["ref_n"])]
    out = []
    for r in d.itertuples():
        sup = _label(names, r.supplier_id, "supplier")
        if r.is_open:
            out.append(f"Order #{int(r.po_id)} from {sup} left on {_ts(r.dispatch_date)} and has now been in transit "
                       f"{r.transit:.0f} days; {sup}'s delivered shipments typically take {r.ref_med:.0f} days ({r.basis}); "
                       f"robust z = {r.z_score:+.1f}.")
        else:
            word = "longer" if r.z >= 0 else "shorter"
            out.append(f"Order #{int(r.po_id)} from {sup} took {r.transit:.0f} days in transit versus a typical "
                       f"{r.ref_med:.0f} days for this supplier ({r.basis}) - unusually {word}; robust z = {r.z_score:+.1f}.")
    d["explanation"] = out
    d["record_key"] = [f"{TRANSIT_DURATION}:po:{int(p)}" for p in d["po_id"]]
    d["severity"] = severity_of(d["anomaly_score"], cfg)
    return _finish(d, TRANSIT_DURATION).assign(flagged=d["flagged"].to_numpy())


def detect_inventory_drops(inv: pd.DataFrame, cfg: AnomalyConfig, products: pd.DataFrame | None = None,
                           sales: pd.DataFrame | None = None) -> pd.DataFrame:
    """Single-day stock falls far above the series' own normal daily use (days with no delivery only)."""
    need = {"product_id", "warehouse_id", "date", "stock_level"}
    if inv is None or inv.empty or not need <= set(inv):
        return _empty_records().assign(flagged=pd.Series(dtype=bool))
    d = inv[["product_id", "warehouse_id", "date", "stock_level"]].copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d = d.dropna(subset=["date", "stock_level"]).sort_values(["product_id", "warehouse_id", "date"]).reset_index(drop=True)
    g = d.groupby(["product_id", "warehouse_id"], sort=False)["stock_level"]
    d["prev"] = g.shift(1)
    d["gap"] = d.groupby(["product_id", "warehouse_id"], sort=False)["date"].diff().dt.days
    receipt = d["stock_level"] > d["prev"]
    consecutive = d["gap"] == 1                                   # drawdown only counts between consecutive days
    d["drop"] = (d["prev"] - d["stock_level"]).where(~receipt & consecutive & d["prev"].notna())
    use = d.dropna(subset=["drop"])
    counts = use.groupby(["product_id", "warehouse_id"])["drop"].transform("count")
    use = use[counts >= cfg.min_series_days]
    if use.empty:
        return _empty_records().assign(flagged=pd.Series(dtype=bool))
    use = robust_z(use, use, ["product_id", "warehouse_id"], "drop", cfg.min_series_days, rel_floor=0.25, abs_floor=1.0)
    use["anomaly_score"] = anomaly_score(use["z"], cfg)
    use["flagged"] = use["z"] >= cfg.z_flag                       # only unexpected FALLS
    use["z_score"] = use["z"].round(2)
    names = _names(products, "product_id", "product_name")
    sold = {}
    if sales is not None and {"product_id", "date", "units_sold"} <= set(sales):
        s = sales.copy()
        s["date"] = pd.to_datetime(s["date"], errors="coerce")
        sold = {(p, t): u for p, t, u in zip(s["product_id"], s["date"], s["units_sold"])}
    ctx = []
    for r in use.itertuples():
        u = sold.get((r.product_id, r.date))
        ctx.append("" if u is None or u != u else f" The product sold {u:,.0f} units in total that day across all warehouses.")
    use["observed"], use["expected"], use["unit"] = use["drop"], use["ref_med"], "units/day"
    use["event_date"] = use["date"]
    use["basis"] = f"this product-warehouse's own non-delivery days (>= {cfg.min_series_days} days of history)"
    use["explanation"] = [
        f"{_label(names, r.product_id, 'Product')} in warehouse {int(r.warehouse_id)} lost {r.drop:,.0f} units on "
        f"{_ts(r.date)} (stock {r.prev:,.0f} -> {r.stock_level:,.0f}) with no delivery that day; its normal daily use is "
        f"about {r.ref_med:,.0f} units; robust z = {r.z_score:+.1f}.{c}" for r, c in zip(use.itertuples(), ctx)]
    use["record_key"] = [f"{INVENTORY_DROP}:p{int(p)}:w{int(w)}:{_ts(t)}" for p, w, t in
                         zip(use["product_id"], use["warehouse_id"], use["date"])]
    use["severity"] = severity_of(use["anomaly_score"], cfg)
    return _finish(use, INVENTORY_DROP).assign(flagged=use["flagged"].to_numpy())


def detect_stock_integrity(inv: pd.DataFrame, cfg: AnomalyConfig, products: pd.DataFrame | None = None) -> pd.DataFrame:
    """Negative stock levels are impossible: always Critical."""
    if inv is None or inv.empty or "stock_level" not in inv:
        return _empty_records().assign(flagged=pd.Series(dtype=bool))
    bad = inv[inv["stock_level"] < 0].copy()
    if bad.empty:
        return _empty_records().assign(flagged=pd.Series(dtype=bool))
    names = _names(products, "product_id", "product_name")
    bad["date"] = pd.to_datetime(bad["date"], errors="coerce")
    bad["z_score"], bad["anomaly_score"] = np.nan, 100.0
    bad["observed"], bad["expected"], bad["unit"] = bad["stock_level"].astype(float), 0.0, "units"
    bad["event_date"] = bad["date"]
    bad["basis"] = "rule: stock cannot be negative"
    bad["explanation"] = [f"{_label(names, r.product_id, 'Product')} in warehouse {int(r.warehouse_id)} shows a negative stock "
                          f"level ({r.stock_level:,.0f}) on {_ts(r.date)}, which is impossible and points to a data or "
                          "booking error." for r in bad.itertuples()]
    bad["record_key"] = [f"{STOCK_INTEGRITY}:p{int(p)}:w{int(w)}:{_ts(t)}" for p, w, t in
                         zip(bad["product_id"], bad["warehouse_id"], bad["date"])]
    bad["severity"] = "Critical"
    return _finish(bad, STOCK_INTEGRITY).assign(flagged=True)


def detect_shipment_profile(ship: pd.DataFrame, qty: pd.DataFrame, transit: pd.DataFrame, cfg: AnomalyConfig,
                            suppliers: pd.DataFrame | None = None, products: pd.DataFrame | None = None) -> pd.DataFrame:
    """Isolation Forest over (quantity z, transit z, delay z) per shipment.

    A shipment is reported only if the forest scores it >= if_flag_score AND at least two inputs are individually
    unusual (|z| >= if_combo_z), so every report can name the inputs that make it odd."""
    empty = _empty_records().assign(flagged=pd.Series(dtype=bool))
    if not cfg.if_enabled or ship is None or len(ship) < cfg.if_min_rows:
        return empty
    from sklearn.ensemble import IsolationForest
    d = ship[["po_id", "supplier_id", "product_id", "is_open", "late_days", "transit"]].copy()
    d["event_date"] = pd.to_datetime(np.where(ship["is_open"], ship["dispatch_date"], ship["actual_delivery_date"]))
    d = d.merge(qty[["po_id", "z_score"]].rename(columns={"z_score": "z_qty"}), on="po_id", how="left")
    d = d.merge(transit[["po_id", "z_score"]].rename(columns={"z_score": "z_transit"}), on="po_id", how="left")
    done = ship[~ship["is_open"]]
    dz = robust_z(d, done.assign(late_days=done["late_days"]), ["supplier_id"], "late_days", cfg.min_history,
                  rel_floor=0.0, abs_floor=1.0)
    d["z_late"] = dz["z"].to_numpy()
    feats = ["z_qty", "z_transit", "z_late"]
    X = d[feats].astype(float).clip(-10, 10).fillna(0.0).to_numpy()
    forest = IsolationForest(n_estimators=cfg.if_estimators, contamination="auto", random_state=cfg.seed).fit(X)
    a = -forest.score_samples(X)                                  # paper's anomaly score, ~0.5 = normal, towards 1 = anomalous
    d["if_score"] = a
    odd = (np.abs(np.nan_to_num(d[feats].astype(float).to_numpy())) >= cfg.if_combo_z)
    d["n_odd"] = odd.sum(axis=1)
    d["flagged"] = (a >= cfg.if_flag_score) & (d["n_odd"] >= 2)
    d["anomaly_score"] = np.round(100.0 * np.clip((a - 0.5) / 0.25, 0, 1), 2)
    d["z_score"] = np.nan
    sn, pn = _names(suppliers, "supplier_id", "supplier_name"), _names(products, "product_id", "product_name")
    label = {"z_qty": "order quantity", "z_transit": "transit time", "z_late": "lateness"}
    expl = []
    for i, r in enumerate(d.itertuples()):
        parts = [f"{label[f]} (z = {getattr(r, f):+.1f})" for f, o in zip(feats, odd[i]) if o]
        expl.append(f"Order #{int(r.po_id)} from {_label(sn, r.supplier_id, 'supplier')} for {_label(pn, r.product_id, 'product')} "
                    f"is an unusual combination: {', '.join(parts) if parts else 'no single input stands out'}. "
                    f"Isolation Forest score {r.if_score:.2f} (0.5 = typical, 1 = most isolated).")
    d["explanation"] = expl
    d["observed"], d["expected"], d["unit"] = d["if_score"], 0.5, "IF score"
    d["basis"] = "Isolation Forest on quantity, transit time and lateness z-scores"
    d["record_key"] = [f"{SHIPMENT_PROFILE}:po:{int(p)}" for p in d["po_id"]]
    d["severity"] = severity_of(d["anomaly_score"], cfg)
    return _finish(d, SHIPMENT_PROFILE).assign(flagged=d["flagged"].to_numpy())


# ------------------------------------------------------------------ report
@dataclass
class AnomalyReport:
    records: pd.DataFrame                 # flagged anomalies only
    scored: dict                          # kind -> every scored record (flagged and normal), for entity-level signals
    as_of: pd.Timestamp | None = None
    config: AnomalyConfig | None = None
    limitations: list = field(default_factory=lambda: list(STANDING_LIMITATIONS))

    def counts(self) -> pd.DataFrame:
        """Records checked / flagged per kind."""
        rows = []
        for k in KINDS:
            s = self.scored.get(k)
            rows.append({"kind": k, "label": KIND_LABELS[k], "checked": 0 if s is None else len(s),
                         "flagged": 0 if s is None else int(s["flagged"].sum())})
        return pd.DataFrame(rows)

    def severity_counts(self) -> dict:
        s = self.records["severity"].value_counts() if len(self.records) else pd.Series(dtype=int)
        return {lvl: int(s.get(lvl, 0)) for lvl in SEVERITIES}

    def signal(self):
        """Entity-level 0-100 anomaly scores for Module 12 (see `build_signal`)."""
        return build_signal(self)


def build_signal(rep: AnomalyReport):
    """Convert an AnomalyReport into the per-order / per-product / per-supplier scores the composite risk scorer uses.

    * order:    highest score among that order's quantity, transit and shipment-profile anomalies; 0 if it was checked
                and nothing was flagged.
    * product / supplier: highest score of any flagged record from the last `lookback_days` (relative to the latest date in
                the data); 0 when the entity was checked and nothing was flagged in the window; missing (NaN) when it
                was never checked, so Module 12 re-normalises instead of treating it as zero risk."""
    from ml.risk_scoring.scorer import AnomalySignal
    cfg = rep.config or AnomalyConfig()
    since = (rep.as_of - pd.Timedelta(days=cfg.lookback_days)) if rep.as_of is not None else None

    def score_of(df: pd.DataFrame) -> pd.Series:
        return df["anomaly_score"].where(df["flagged"], 0.0)

    po_parts, prod_parts, sup_parts = [], [], []
    for kind, s in rep.scored.items():
        if s is None or s.empty:
            continue
        s = s.assign(_s=score_of(s))
        if kind in PO_KINDS:
            po_parts.append(s[["po_id", "_s"]].dropna(subset=["po_id"]))
        windowed = s if since is None else s[(s["event_date"].isna()) | (pd.to_datetime(s["event_date"]) >= since)]
        # entities that were checked at all appear (score 0 when nothing in the window is flagged)
        if "product_id" in s:
            base = s[["product_id"]].dropna().drop_duplicates().assign(_s=0.0)
            prod_parts += [base, windowed[["product_id", "_s"]].dropna(subset=["product_id"])]
        if kind in PO_KINDS:
            base = s[["supplier_id"]].dropna().drop_duplicates().assign(_s=0.0)
            sup_parts += [base, windowed[["supplier_id", "_s"]].dropna(subset=["supplier_id"])]

    def agg(parts: list, by: str) -> pd.DataFrame:
        if not parts:
            return pd.DataFrame(columns=[by, "anomaly_score"])
        x = pd.concat(parts, ignore_index=True).groupby(by)["_s"].max().reset_index()
        return x.rename(columns={"_s": "anomaly_score"})

    return AnomalySignal(po=agg(po_parts, "po_id"), product=agg(prod_parts, "product_id"),
                         supplier=agg(sup_parts, "supplier_id"), source="Module 11 anomaly detection")


def detect_all(tables: dict, cfg: AnomalyConfig | None = None, as_of=None) -> AnomalyReport:
    """Run every detector on the cleaned tables. Missing tables skip only the detectors that need them."""
    cfg = cfg or AnomalyConfig.from_settings()
    po = tables.get("purchase_orders", tables.get("orders"))
    sh, inv = tables.get("shipments"), tables.get("inventory")
    sales = tables.get("sales_history", tables.get("sales"))
    products, suppliers = tables.get("products"), tables.get("suppliers")
    if as_of is None:
        cands = []
        if inv is not None and "date" in inv and len(inv):
            cands.append(pd.to_datetime(inv["date"]).max())
        if sh is not None:
            for c in ("dispatch_date", "actual_delivery_date"):
                if c in sh and len(sh):
                    cands.append(pd.to_datetime(sh[c]).max())
        as_of = max(cands) if cands else pd.Timestamp.today().normalize()
    as_of = pd.Timestamp(as_of)
    notes = list(STANDING_LIMITATIONS)
    scored: dict = {}

    if po is not None and len(po):
        scored[PO_QUANTITY] = detect_po_quantity(po, cfg, products)
    else:
        notes.append("No purchase orders: order quantity checks were skipped.")
    ship = None
    if po is not None and sh is not None and len(sh):
        ship = prepare_shipments({"purchase_orders": po, "shipments": sh}, as_of)
        scored[TRANSIT_DURATION] = detect_transit(ship, cfg, suppliers)
        if PO_QUANTITY in scored and not scored[TRANSIT_DURATION].empty:
            scored[SHIPMENT_PROFILE] = detect_shipment_profile(ship, scored[PO_QUANTITY], scored[TRANSIT_DURATION], cfg,
                                                               suppliers, products)
    else:
        notes.append("No shipments: transit-time and shipment-profile checks were skipped.")
    if inv is not None and len(inv):
        scored[INVENTORY_DROP] = detect_inventory_drops(inv, cfg, products, sales)
        scored[STOCK_INTEGRITY] = detect_stock_integrity(inv, cfg, products)
    else:
        notes.append("No inventory data: stock drop checks were skipped.")

    flagged = [s[s["flagged"]].drop(columns="flagged") for s in scored.values() if s is not None and len(s)]
    records = pd.concat(flagged, ignore_index=True) if flagged else _empty_records()
    if len(records):
        records = records.sort_values(["anomaly_score", "event_date"], ascending=[False, False], na_position="last").reset_index(drop=True)
        records.insert(0, "anomaly_id", range(1, len(records) + 1))
    else:
        records.insert(0, "anomaly_id", pd.Series(dtype=int))
    rep = AnomalyReport(records=records, scored=scored, as_of=as_of, config=cfg, limitations=notes)
    log.info("Anomaly detection: %d flagged of %s checked", len(records),
             {k: len(v) for k, v in scored.items() if v is not None})
    return rep


def run_anomaly_detection(tables: dict | None = None, cfg: AnomalyConfig | None = None, as_of=None) -> AnomalyReport:
    """Load the cleaned CSVs (unless tables are given) and detect anomalies."""
    if tables is None:
        from ml.risk_scoring.scorer import load_processed_tables
        tables = load_processed_tables()
    return detect_all(tables, cfg, as_of)
