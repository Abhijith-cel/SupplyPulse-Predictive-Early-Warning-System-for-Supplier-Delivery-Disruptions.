"""
Module 12 - Supply-chain risk scoring.

Composite Risk = Delay x 0.35 + Stockout x 0.45 + Anomaly x 0.20   (weights from config/settings.yaml)

Design rules
  * Delay and stockout components are the probabilities of the EXISTING trained models, scaled to 0-100.
    Nothing is re-trained or re-implemented here.
  * A component that is missing (no open order, no prediction, no outlier data) is NOT treated as zero risk.
    The weights of the components that ARE available are re-normalised to sum to 1 and the row is marked
    `partial`. An entity with neither a delay nor a stockout score is left unscored ("Unknown").
  * The anomaly component comes from Module 11 (ml/anomaly_detection) as an `AnomalySignal`. If Module 11 cannot
    run, it falls back to the static IQR `is_outlier` flags created during preprocessing and the report says that
    this input is PROVISIONAL (historical ETL rules, not a live anomaly detector).

The scoring functions are pure (DataFrames in, DataFrames out). Only `load_processed_tables`, `score_models`
and `run_risk_scoring` touch files / trained models.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

LEVELS = ("Low", "Medium", "High", "Critical")
UNKNOWN = "Unknown"
COMPONENTS = ("delay", "stockout", "anomaly")
REQUIRED_TABLES = ("suppliers", "products", "purchase_orders", "shipments", "inventory", "sales_history")
TABLE_ALIASES = {"orders": "purchase_orders", "sales": "sales_history"}   # extra dict keys pointing at the same frames

SIGNAL_NOTE = ("Anomaly risk comes from Module 11 (robust z-score and Isolation Forest checks of order quantities, transit "
               "times and inventory drops against the history in the data). It is retrospective, not a live stream monitor.")
ANOMALY_LIMITATION = ("Anomaly risk is PROVISIONAL: it uses the static IQR outlier flags from preprocessing because "
                      "Module 11 (anomaly detection) is not implemented. It is not a live anomaly detector.")


class RiskConfigError(ValueError):
    """Weights or thresholds in settings.yaml are invalid."""


# ------------------------------------------------------------------ configuration
@dataclass(frozen=True)
class RiskConfig:
    weights: dict            # {"delay": .35, "stockout": .45, "anomaly": .20}
    thresholds: dict         # lower bound of each level: {"low": 0, "medium": 30, "high": 60, "critical": 80}
    anomaly_saturation_rate: float = 0.10

    def __post_init__(self):
        if set(self.weights) != set(COMPONENTS):
            raise RiskConfigError(f"weights must define exactly {COMPONENTS}, got {sorted(self.weights)}")
        if any(w < 0 for w in self.weights.values()):
            raise RiskConfigError("weights must not be negative")
        if abs(sum(self.weights.values()) - 1.0) > 1e-6:
            raise RiskConfigError(f"weights must sum to 1.0, got {sum(self.weights.values()):.4f}")
        t = [self.thresholds.get(k) for k in ("low", "medium", "high", "critical")]
        if any(v is None for v in t):
            raise RiskConfigError("thresholds must define low, medium, high and critical")
        if not all(a < b for a, b in zip(t, t[1:])) or t[0] < 0 or t[-1] > 100:
            raise RiskConfigError(f"thresholds must be strictly increasing within 0-100, got {t}")
        if not 0 < self.anomaly_saturation_rate <= 1:
            raise RiskConfigError("anomaly_saturation_rate must be in (0, 1]")

    @classmethod
    def from_settings(cls, cfg: dict | None = None) -> "RiskConfig":
        if cfg is None:
            from app.core.config import get_business_config
            cfg = get_business_config()
        try:
            w = cfg["risk_weights"]
            weights = {"delay": float(w["delay_weight"]), "stockout": float(w["stockout_weight"]),
                       "anomaly": float(w["anomaly_weight"])}
            thresholds = {k: float(v) for k, v in cfg["risk_levels"].items()}
        except KeyError as e:
            raise RiskConfigError(f"Missing key {e} in config/settings.yaml") from e
        sat = float(cfg.get("risk_scoring", {}).get("anomaly_saturation_rate", 0.10))
        return cls(weights=weights, thresholds=thresholds, anomaly_saturation_rate=sat)


# ------------------------------------------------------------------ core maths
def probability_to_score(p) -> pd.Series:
    """Model probability (0-1) -> score (0-100). Missing stays missing. Out-of-range values are clipped and logged."""
    s = pd.to_numeric(pd.Series(p, dtype="float64") if not isinstance(p, pd.Series) else p, errors="coerce")
    bad = s.notna() & ((s < 0) | (s > 1))
    if bad.any():
        log.warning("%d probabilities outside [0, 1] were clipped", int(bad.sum()))
    return (s.clip(0, 1) * 100.0).astype("float64")


def classify(score, cfg: RiskConfig) -> pd.Series:
    """Score -> Low / Medium / High / Critical (lower bound inclusive). Missing score -> 'Unknown'."""
    s = pd.to_numeric(pd.Series(score), errors="coerce")
    t = cfg.thresholds
    levels = np.select([s >= t["critical"], s >= t["high"], s >= t["medium"], s.notna()],
                       ["Critical", "High", "Medium", "Low"], default=UNKNOWN)
    return pd.Series(levels, index=s.index, dtype="object")


def add_composite(df: pd.DataFrame, cfg: RiskConfig) -> pd.DataFrame:
    """Add risk_score / risk_level from `delay_score`, `stockout_score`, `anomaly_score` (each 0-100 or NaN)."""
    out = df.copy()
    cols = [f"{c}_score" for c in COMPONENTS]
    for c in cols:
        if c not in out:
            out[c] = np.nan
    vals = out[cols].apply(pd.to_numeric, errors="coerce").clip(0, 100)
    w = np.array([cfg.weights[c] for c in COMPONENTS])
    present = vals.notna().to_numpy()
    wsum = (present * w).sum(axis=1)
    num = (np.nan_to_num(vals.to_numpy()) * w * present).sum(axis=1)
    scoreable = (present[:, 0] | present[:, 1]) & (wsum > 0)   # need a delay or a stockout signal
    score = np.where(scoreable, num / np.where(wsum > 0, wsum, 1.0), np.nan)
    out["risk_score"] = np.round(score, 2)
    out["risk_level"] = classify(out["risk_score"], cfg).to_numpy()
    out["weight_coverage"] = np.round(wsum, 4)
    out["partial"] = scoreable & (wsum < 1 - 1e-9)
    names = np.array(COMPONENTS)
    out["components_used"] = ["+".join(names[r]) if s else "" for r, s in zip(present, scoreable)]
    out["missing_components"] = [",".join(names[~r]) for r in present]
    return out


def composite_score(delay: float | None, stockout: float | None, anomaly: float | None,
                    cfg: RiskConfig | None = None) -> dict:
    """Convenience wrapper for one entity. Inputs are 0-100 scores (None / NaN = not available)."""
    cfg = cfg or RiskConfig.from_settings()
    row = add_composite(pd.DataFrame({"delay_score": [delay], "stockout_score": [stockout],
                                      "anomaly_score": [anomaly]}, dtype="float64"), cfg).iloc[0]
    return {"risk_score": row["risk_score"], "risk_level": row["risk_level"], "partial": bool(row["partial"]),
            "components_used": row["components_used"], "missing_components": row["missing_components"]}


# ------------------------------------------------------------------ anomaly signal
@dataclass
class AnomalySignal:
    """Entity-level anomaly scores (0-100) produced by Module 11 (ml/anomaly_detection). Each frame has the entity id
    and `anomaly_score`; an entity that is absent from a frame was not checked, so its anomaly component is MISSING
    (weights are re-normalised), never zero."""
    po: pd.DataFrame
    product: pd.DataFrame
    supplier: pd.DataFrame
    source: str = "Module 11 anomaly detection"


def _signal_frame(signal: "AnomalySignal", by: str) -> pd.DataFrame:
    return {"po_id": signal.po, "product_id": signal.product, "supplier_id": signal.supplier}[by][[by, "anomaly_score"]]


def iqr_anomaly_signal(flags, by: str, cfg: RiskConfig) -> pd.DataFrame:
    """Anomaly score per `by` (product_id / supplier_id).

    `flags` is either the Module 11 AnomalySignal (used as is) or, as a fallback, the preprocessing IQR flags:
    share of IQR-flagged records scaled so `anomaly_saturation_rate` -> 100."""
    if isinstance(flags, AnomalySignal):
        out = _signal_frame(flags, by).copy()
        out["flagged_records"], out["total_records"] = np.nan, np.nan
        return out[[by, "anomaly_score", "flagged_records", "total_records"]]
    cols = [by, "anomaly_score", "flagged_records", "total_records"]
    if flags is None or flags.empty or by not in flags or "is_outlier" not in flags:
        return pd.DataFrame(columns=cols)
    f = flags[[by, "is_outlier"]].dropna(subset=[by]).copy()
    f["is_outlier"] = f["is_outlier"].fillna(False).astype(bool)
    g = f.groupby(by)["is_outlier"].agg(flagged_records="sum", total_records="size").reset_index()
    g["anomaly_score"] = (100.0 * (g["flagged_records"] / g["total_records"]) / cfg.anomaly_saturation_rate).clip(0, 100)
    return g[cols]


def _po_anomaly(flags) -> pd.DataFrame:
    """Per purchase order: the Module 11 order score, or (fallback) 100 if the order carries an IQR flag, 0 if clean."""
    if isinstance(flags, AnomalySignal):
        return _signal_frame(flags, "po_id").copy()
    if flags is None or flags.empty or "po_id" not in flags or "is_outlier" not in flags:
        return pd.DataFrame(columns=["po_id", "anomaly_score"])
    g = flags.dropna(subset=["po_id"]).groupby("po_id")["is_outlier"].apply(lambda s: bool(s.fillna(False).any()))
    return pd.DataFrame({"po_id": g.index, "anomaly_score": np.where(g.to_numpy(), 100.0, 0.0)})


def _product_stockout(stockout_scores: pd.DataFrame) -> pd.DataFrame:
    """Worst warehouse per product (same convention as save_scores_to_db in the stockout module)."""
    cols = ["product_id", "stockout_score", "worst_warehouse_id", "stockout_probability", "stockout_reason"]
    if stockout_scores is None or stockout_scores.empty:
        return pd.DataFrame(columns=cols)
    s = stockout_scores.dropna(subset=["stockout_probability"])
    if s.empty:
        return pd.DataFrame(columns=cols)
    top = s.sort_values("stockout_probability", ascending=False).drop_duplicates("product_id")
    out = pd.DataFrame({"product_id": top["product_id"].to_numpy(),
                        "stockout_score": probability_to_score(top["stockout_probability"]).to_numpy(),
                        "worst_warehouse_id": top["warehouse_id"].to_numpy(),
                        "stockout_probability": top["stockout_probability"].to_numpy(),
                        "stockout_reason": top["reason"].to_numpy() if "reason" in top else ""})
    return out[cols]


def _valid_delay(delay_scores: pd.DataFrame | None) -> pd.DataFrame:
    if delay_scores is None or delay_scores.empty:
        return pd.DataFrame(columns=["po_id", "supplier_id", "product_id", "delay_probability"])
    return delay_scores.dropna(subset=["delay_probability"]).copy()


# ------------------------------------------------------------------ entity rankings
def score_shipments(delay_scores, stockout_scores, flags, cfg: RiskConfig) -> pd.DataFrame:
    """One row per open shipment: its own delay risk + stockout risk of the product it feeds + its own IQR flag."""
    d = _valid_delay(delay_scores)
    d["delay_score"] = probability_to_score(d["delay_probability"]).to_numpy() if len(d) else []
    d = d.merge(_product_stockout(stockout_scores), on="product_id", how="left")
    d = d.merge(_po_anomaly(flags), on="po_id", how="left")
    d = add_composite(d, cfg)
    return d.sort_values("risk_score", ascending=False, na_position="last").reset_index(drop=True)


def score_products(delay_scores, stockout_scores, flags, cfg: RiskConfig, products: pd.DataFrame | None = None):
    """One row per product: worst open-order delay risk, worst-warehouse stockout risk, product IQR-flag rate."""
    d = _valid_delay(delay_scores)
    if len(d):
        dp = d.groupby("product_id").agg(delay_probability=("delay_probability", "max"),
                                         open_orders=("po_id", "nunique")).reset_index()
        dp["delay_score"] = probability_to_score(dp["delay_probability"]).to_numpy()
    else:
        dp = pd.DataFrame(columns=["product_id", "delay_probability", "open_orders", "delay_score"])
    sp = _product_stockout(stockout_scores)
    ids = pd.DataFrame({"product_id": pd.concat([dp["product_id"], sp["product_id"]]).dropna().unique()})
    out = (ids.merge(dp, on="product_id", how="left").merge(sp, on="product_id", how="left")
           .merge(iqr_anomaly_signal(flags, "product_id", cfg)[["product_id", "anomaly_score"]],
                  on="product_id", how="left"))
    if products is not None and "product_name" in products:
        out = out.merge(products[["product_id", "product_name"] + (["category"] if "category" in products else [])],
                        on="product_id", how="left")
    out = add_composite(out, cfg)
    return out.sort_values("risk_score", ascending=False, na_position="last").reset_index(drop=True)


def score_suppliers(delay_scores, stockout_scores, flags, cfg: RiskConfig, suppliers: pd.DataFrame | None = None):
    """One row per supplier with open orders: mean delay risk of those orders, worst stockout risk among the
    products they have on order, supplier IQR-flag rate. Suppliers without open orders are not scored."""
    d = _valid_delay(delay_scores)
    cols = ["supplier_id", "delay_probability", "open_orders", "delay_score", "stockout_score", "anomaly_score"]
    if d.empty:
        return add_composite(pd.DataFrame(columns=cols), cfg)
    ds = d.groupby("supplier_id").agg(delay_probability=("delay_probability", "mean"),
                                      open_orders=("po_id", "nunique")).reset_index()
    ds["delay_score"] = probability_to_score(ds["delay_probability"]).to_numpy()
    sp = _product_stockout(stockout_scores)[["product_id", "stockout_score"]]
    exposure = (d[["supplier_id", "product_id"]].drop_duplicates().merge(sp, on="product_id", how="left")
                .groupby("supplier_id")["stockout_score"].max().reset_index())
    out = (ds.merge(exposure, on="supplier_id", how="left")
           .merge(iqr_anomaly_signal(flags, "supplier_id", cfg)[["supplier_id", "anomaly_score"]],
                  on="supplier_id", how="left"))
    if suppliers is not None:
        keep = [c for c in ("supplier_id", "supplier_name", "region", "reliability_score") if c in suppliers]
        out = out.merge(suppliers[keep], on="supplier_id", how="left")
    out = add_composite(out, cfg)
    return out.sort_values("risk_score", ascending=False, na_position="last").reset_index(drop=True)


# ------------------------------------------------------------------ report
@dataclass
class RiskReport:
    shipments: pd.DataFrame
    products: pd.DataFrame
    suppliers: pd.DataFrame
    limitations: list[str] = field(default_factory=list)
    config: RiskConfig | None = None

    def level_counts(self, which: str = "products") -> dict:
        s = getattr(self, which)["risk_level"].value_counts()
        return {lvl: int(s.get(lvl, 0)) for lvl in (*LEVELS, UNKNOWN)}


def build_risk_report(delay_scores, stockout_scores, outlier_flags=None, cfg: RiskConfig | None = None,
                      products: pd.DataFrame | None = None, suppliers: pd.DataFrame | None = None) -> RiskReport:
    cfg = cfg or RiskConfig.from_settings()
    if isinstance(outlier_flags, AnomalySignal):
        notes = [SIGNAL_NOTE]
        if all(len(f) == 0 for f in (outlier_flags.po, outlier_flags.product, outlier_flags.supplier)):
            notes.append("Module 11 produced no entity scores: anomaly risk is missing (not zero) for every entity.")
    else:
        notes = [ANOMALY_LIMITATION]
    if not isinstance(outlier_flags, AnomalySignal) and (outlier_flags is None or len(outlier_flags) == 0):
        notes.append("No IQR outlier flags were available: anomaly risk is missing (not zero) for every entity, so "
                     "scores use re-normalised delay and stockout weights only.")
    if delay_scores is None or len(delay_scores) == 0:
        notes.append("No open-order delay predictions: delay risk is missing for every entity.")
    if stockout_scores is None or len(stockout_scores) == 0:
        notes.append("No stockout predictions: stockout risk is missing for every entity.")
    rep = RiskReport(shipments=score_shipments(delay_scores, stockout_scores, outlier_flags, cfg),
                     products=score_products(delay_scores, stockout_scores, outlier_flags, cfg, products),
                     suppliers=score_suppliers(delay_scores, stockout_scores, outlier_flags, cfg, suppliers),
                     limitations=notes, config=cfg)
    log.info("Risk report: %d shipments, %d products, %d suppliers scored", len(rep.shipments), len(rep.products),
             len(rep.suppliers))
    return rep


# ------------------------------------------------------------------ adapters (files + trained models)
def load_processed_tables(processed_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """Read the cleaned CSVs written by scripts/run_preprocessing.py (data/processed/<name>.csv).

    Keys are the file names; 'orders' and 'sales' are also provided as aliases of purchase_orders / sales_history
    so the existing model code finds the tables under either name."""
    if processed_dir is None:
        from app.core.config import BASE_DIR
        processed_dir = BASE_DIR / "data" / "processed"
    folder = Path(processed_dir)
    missing = [n for n in REQUIRED_TABLES if not (folder / f"{n}.csv").exists()]
    if missing:
        raise FileNotFoundError(f"Missing cleaned tables in {folder}: {missing}. Run: python -m scripts.run_preprocessing")
    tables = {}
    for n in REQUIRED_TABLES:
        df = pd.read_csv(folder / f"{n}.csv")
        for c in df.columns:
            if c == "date" or c.endswith("_date") or c == "expected_delivery":
                df[c] = pd.to_datetime(df[c], errors="coerce")
        tables[n] = df
    for alias, target in TABLE_ALIASES.items():
        tables[alias] = tables[target]
    return tables


def collect_outlier_flags(tables: dict[str, pd.DataFrame]) -> pd.DataFrame | None:
    """IQR flags from preprocessing as rows of (po_id, supplier_id, product_id, is_outlier).

    shipments.is_outlier is linked to supplier / product through purchase_orders (rows carry a po_id);
    sales_history.is_outlier adds product-level rows without po_id / supplier_id. Returns None when neither table has flags."""
    parts = []
    ship, po = tables.get("shipments"), tables.get("purchase_orders", tables.get("orders"))
    if ship is not None and po is not None and {"po_id", "is_outlier"} <= set(ship) and {"po_id", "supplier_id", "product_id"} <= set(po):
        f = ship[["po_id", "is_outlier"]].merge(po[["po_id", "supplier_id", "product_id"]].drop_duplicates("po_id"),
                                                on="po_id", how="left")
        parts.append(f)
    sales = tables.get("sales_history", tables.get("sales"))
    if sales is not None and {"product_id", "is_outlier"} <= set(sales):
        parts.append(sales[["product_id", "is_outlier"]])
    if not parts:
        return None
    flags = pd.concat(parts, ignore_index=True)
    flags["is_outlier"] = flags["is_outlier"].fillna(False).astype(bool)
    return flags


def score_models(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the EXISTING trained models: open-order delay scores and current stockout scores."""
    from ml.delay_prediction.model import score_open_orders
    from ml.stockout_prediction.model import score_current
    return score_open_orders(tables), score_current(tables)


def anomaly_signal_for(tables: dict[str, pd.DataFrame]):
    """Module 11 signal for the composite score; None (-> IQR fallback) if detection cannot run."""
    try:
        from ml.anomaly_detection.detector import run_anomaly_detection
        return run_anomaly_detection(tables).signal()
    except Exception as e:                                   # never let the anomaly step break risk scoring
        log.warning("Module 11 anomaly detection unavailable (%s); falling back to IQR flags", e)
        return None


def run_risk_scoring(tables: dict[str, pd.DataFrame] | None = None, cfg: RiskConfig | None = None,
                     use_anomaly_detection: bool = True):
    """End to end: load tables -> existing models -> composite report. Returns (report, delay_scores, stockout_scores).

    The anomaly component comes from Module 11; if it cannot run, the preprocessing IQR flags are used and the report
    says so."""
    tables = tables if tables is not None else load_processed_tables()
    delay_scores, stockout_scores = score_models(tables)
    signal = anomaly_signal_for(tables) if use_anomaly_detection else None
    report = build_risk_report(delay_scores, stockout_scores, signal if signal is not None else collect_outlier_flags(tables),
                               cfg, products=tables.get("products"), suppliers=tables.get("suppliers"))
    return report, delay_scores, stockout_scores
