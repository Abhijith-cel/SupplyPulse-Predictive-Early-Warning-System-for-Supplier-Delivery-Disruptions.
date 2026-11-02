"""
Preprocessing pipeline: raw CSV -> cleaned CSV, with validation.

Principles
  * data/raw/ is never modified; cleaned output goes to data/processed/.
  * Rows are removed only for clear errors (duplicates, missing keys, negative quantities,
    broken foreign keys). Outliers are FLAGGED, not removed, because spikes/delays are real signal.
  * Scaling/encoding helpers follow fit-on-train / apply-to-any so ML code can avoid leakage.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from app.core.config import BASE_DIR, get_business_config

log = logging.getLogger(__name__)
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

SCHEMA: dict[str, dict] = {
    "suppliers": dict(pk="supplier_id", dates=[], categorical=["region"],
                      numeric=["supplier_id", "avg_lead_time", "reliability_score"],
                      required=["supplier_id", "supplier_name"], non_negative=["avg_lead_time"],
                      median_fill=["avg_lead_time", "reliability_score"], zero_fill=[]),
    "products": dict(pk="product_id", dates=[], categorical=["category"],
                     numeric=["product_id", "unit_price", "reorder_point", "safety_stock"],
                     required=["product_id"], non_negative=["unit_price", "reorder_point", "safety_stock"],
                     median_fill=["unit_price"], zero_fill=["reorder_point", "safety_stock"]),
    "purchase_orders": dict(pk="po_id", dates=["order_date", "expected_delivery"], categorical=["status"],
                            numeric=["po_id", "supplier_id", "product_id", "quantity"],
                            required=["po_id", "supplier_id", "product_id", "order_date", "expected_delivery", "quantity"],
                            non_negative=["quantity"], median_fill=[], zero_fill=[]),
    "shipments": dict(pk="shipment_id", dates=["dispatch_date", "actual_delivery_date"], categorical=["status"],
                      numeric=["shipment_id", "po_id", "delay_days", "transit_days"],
                      required=["shipment_id", "po_id", "dispatch_date"], non_negative=["transit_days"],
                      median_fill=[], zero_fill=[]),   # delay/transit are legitimately empty while In Transit
    "inventory": dict(pk="inventory_id", dates=["date"], categorical=[],
                      numeric=["inventory_id", "product_id", "warehouse_id", "stock_level", "reorder_point"],
                      required=["inventory_id", "product_id", "warehouse_id", "date", "stock_level"],
                      non_negative=["stock_level", "reorder_point"], median_fill=[], zero_fill=["reorder_point"]),
    "sales_history": dict(pk="sales_id", dates=["date"], categorical=[],
                          numeric=["sales_id", "product_id", "units_sold", "promotions", "seasonality_flag"],
                          required=["sales_id", "product_id", "date", "units_sold"],
                          non_negative=["units_sold"], median_fill=[], zero_fill=["promotions", "seasonality_flag"]),
}

# (child table, child column, parent table, parent column) - order matters when dropping orphans
FK_CHECKS = [
    ("purchase_orders", "supplier_id", "suppliers", "supplier_id"),
    ("purchase_orders", "product_id", "products", "product_id"),
    ("shipments", "po_id", "purchase_orders", "po_id"),
    ("inventory", "product_id", "products", "product_id"),
    ("sales_history", "product_id", "products", "product_id"),
]


# ------------------------------------------------------------------ loading
def load_raw(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    tables = {}
    for name in SCHEMA:
        path = Path(raw_dir) / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: python -m data.generate_data")
        tables[name] = pd.read_csv(path)
    return tables


def load_processed(processed_dir: Path = PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    tables = {}
    for name, spec in SCHEMA.items():
        path = Path(processed_dir) / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: python -m scripts.run_preprocessing")
        tables[name] = pd.read_csv(path, parse_dates=spec["dates"])
    return tables


# ------------------------------------------------------------------ cleaning
def _best_numeric(s: pd.Series) -> pd.Series:
    """Use int when possible (nullable Int64 if gaps), else float."""
    vals = s.dropna()
    if len(vals) and (vals % 1 == 0).all():
        return s.astype("Int64") if s.isna().any() else s.astype(int)
    return s


def clean_table(name: str, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean one table. Returns (clean_df, stats of everything that was fixed or removed)."""
    spec = SCHEMA[name]
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    stats = {"rows_in": len(df)}

    # 1. inconsistent categorical text -> stripped, single spaces, Title Case ("in transit " -> "In Transit")
    for col in spec["categorical"]:
        df[col] = df[col].astype("string").str.strip().str.replace(r"\s+", " ", regex=True).str.title()
    for col in ("supplier_name", "product_name"):
        if col in df:
            df[col] = df[col].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)

    # 2. types: invalid dates / numbers become NaT / NaN (and are counted)
    bad_dates = bad_nums = 0
    for col in spec["dates"]:
        parsed = pd.to_datetime(df[col], errors="coerce")
        bad_dates += int((df[col].notna() & parsed.isna()).sum())
        df[col] = parsed
    for col in spec["numeric"]:
        parsed = pd.to_numeric(df[col], errors="coerce")
        bad_nums += int((df[col].notna() & parsed.isna()).sum())
        df[col] = parsed
    stats["invalid_dates"], stats["invalid_numbers"] = bad_dates, bad_nums

    # 3. duplicates
    n = len(df); df = df.drop_duplicates()
    stats["exact_duplicates"] = n - len(df)
    n = len(df); df = df.drop_duplicates(subset=spec["pk"], keep="first")
    stats["duplicate_keys"] = n - len(df)

    # 4. rows missing a required value (including those whose date/number was invalid)
    n = len(df); df = df.dropna(subset=spec["required"])
    stats["missing_required"] = n - len(df)

    # 5. negative values where impossible
    n = len(df)
    for col in spec["non_negative"]:
        df = df[df[col].isna() | (df[col] >= 0)]   # empty values are handled by the required-check
    stats["negative_values"] = n - len(df)

    # 6. impute remaining gaps: medians for descriptive numbers, 0 for flags/counts
    imputed = 0
    for col in spec["median_fill"]:
        miss = int(df[col].isna().sum()); imputed += miss
        df[col] = df[col].fillna(df[col].median())
    for col in spec["zero_fill"]:
        miss = int(df[col].isna().sum()); imputed += miss
        df[col] = df[col].fillna(0)
    stats["imputed_values"] = imputed

    for col in spec["numeric"]:
        df[col] = _best_numeric(df[col])
    df = df.reset_index(drop=True)
    stats["rows_out"] = len(df)
    return df, stats


def derive_shipment_fields(shipments: pd.DataFrame, purchase_orders: pd.DataFrame) -> pd.DataFrame:
    """Fill transit_days / delay_days for delivered shipments when they are missing."""
    s = shipments.merge(purchase_orders[["po_id", "expected_delivery"]], on="po_id", how="left")
    done = s["actual_delivery_date"].notna()
    transit = (s["actual_delivery_date"] - s["dispatch_date"]).dt.days
    delay = (s["actual_delivery_date"] - s["expected_delivery"]).dt.days
    s["transit_days"] = s["transit_days"].astype("float").where(s["transit_days"].notna() | ~done, transit)
    s["delay_days"] = s["delay_days"].astype("float").where(s["delay_days"].notna() | ~done, delay)
    for col in ("transit_days", "delay_days"):
        s[col] = _best_numeric(s[col])
    return s.drop(columns="expected_delivery")


def flag_outliers(df: pd.DataFrame, col: str, group: str | None = None, k: float = 3.0) -> pd.Series:
    """IQR rule: True where value is beyond Q1-k*IQR or Q3+k*IQR (optionally per group).
    The IQR is given a minimum of 1 unit: counts such as delay_days are mostly 0, which would make
    the IQR 0 and flag every non-zero value."""
    vals = df[col].astype("float")
    if group is None:
        q1, q3 = vals.quantile([0.25, 0.75])
        iqr = max(q3 - q1, 1.0)
        return (vals < q1 - k * iqr) | (vals > q3 + k * iqr)
    by = vals.groupby(df[group])
    q1 = by.transform(lambda s: s.quantile(0.25))
    q3 = by.transform(lambda s: s.quantile(0.75))
    iqr = (q3 - q1).clip(lower=1.0)
    return (vals < q1 - k * iqr) | (vals > q3 + k * iqr)


# ------------------------------------------------------------------ validation
def validate(tables: dict[str, pd.DataFrame]) -> list[dict]:
    """Check foreign keys and logical date order. Returns one record per check."""
    issues = []
    for child, ccol, parent, pcol in FK_CHECKS:
        bad = ~tables[child][ccol].isin(tables[parent][pcol])
        issues.append({"check": f"{child}.{ccol} exists in {parent}.{pcol}",
                       "violations": int(bad.sum()), "action": "rows removed"})
    po, sh = tables["purchase_orders"], tables["shipments"]
    issues.append({"check": "expected_delivery >= order_date",
                   "violations": int((po["expected_delivery"] < po["order_date"]).sum()), "action": "reported"})
    m = sh.merge(po[["po_id", "order_date"]], on="po_id", how="inner")
    issues.append({"check": "dispatch_date >= order_date",
                   "violations": int((m["dispatch_date"] < m["order_date"]).sum()), "action": "reported"})
    issues.append({"check": "actual_delivery_date >= dispatch_date",
                   "violations": int((sh["actual_delivery_date"] < sh["dispatch_date"]).sum()), "action": "reported"})
    return issues


def drop_orphans(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Remove child rows whose parent does not exist (applied in FK_CHECKS order, so it cascades)."""
    tables = dict(tables)
    for child, ccol, parent, pcol in FK_CHECKS:
        tables[child] = tables[child][tables[child][ccol].isin(tables[parent][pcol])].reset_index(drop=True)
    return tables


# ------------------------------------------------------------------ encoding / scaling helpers
def encode_categorical(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """One-hot encode. (For ML, align columns of test data to the training columns.)"""
    return pd.get_dummies(df, columns=cols, dtype=int)


def fit_scaler(df: pd.DataFrame, cols: list[str]) -> dict[str, tuple[float, float]]:
    """Learn mean/std from TRAINING data only (prevents leakage)."""
    return {c: (float(df[c].mean()), float(df[c].std(ddof=0)) or 1.0) for c in cols}


def apply_scaler(df: pd.DataFrame, scaler: dict[str, tuple[float, float]]) -> pd.DataFrame:
    out = df.copy()
    for c, (mean, std) in scaler.items():
        out[c] = (out[c] - mean) / std
    return out


# ------------------------------------------------------------------ pipeline
def run_pipeline(raw_dir: Path = RAW_DIR, processed_dir: Path = PROCESSED_DIR) -> dict:
    """raw CSV -> clean -> derive -> validate -> drop orphans -> flag outliers -> processed CSV + report."""
    k = float(get_business_config()["preprocessing"]["outlier_iqr_k"])
    raw = load_raw(raw_dir)
    tables, cleaning = {}, {}
    for name, df in raw.items():
        tables[name], cleaning[name] = clean_table(name, df)
    tables["shipments"] = derive_shipment_fields(tables["shipments"], tables["purchase_orders"])

    validation = validate(tables)
    tables = drop_orphans(tables)

    tables["sales_history"]["is_outlier"] = flag_outliers(tables["sales_history"], "units_sold", "product_id", k).astype(int)
    tables["shipments"]["is_outlier"] = flag_outliers(tables["shipments"], "delay_days", None, k).astype(int)
    outliers = {"sales_history": int(tables["sales_history"]["is_outlier"].sum()),
                "shipments": int(tables["shipments"]["is_outlier"].sum())}

    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(processed_dir / f"{name}.csv", index=False)
    report = {"cleaning": cleaning, "validation": validation, "outliers_flagged": outliers,
              "rows_final": {n: len(d) for n, d in tables.items()}}
    (processed_dir / "preprocessing_report.json").write_text(json.dumps(report, indent=2))
    log.info("Preprocessing complete: %s", report["rows_final"])
    return report
