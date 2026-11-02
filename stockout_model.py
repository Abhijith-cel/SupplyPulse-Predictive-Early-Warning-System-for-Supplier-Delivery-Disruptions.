"""
Stockout risk prediction: Logistic Regression (baseline) vs XGBoost (primary).

Question: for a product in a warehouse that has stock today, will its stock hit ZERO within the next
`horizon_days` days?

How the evaluation avoids leakage
  * Chronological split by DATE: the newest `test_fraction` of days is the final test set.
  * Embargo: a training row at day t looks `horizon_days` into the future for its label, so a row is only
    used for training when t + horizon is still before the test period (no label overlaps the test period).
  * Model settings and the decision threshold are chosen ONLY with expanding-window cross-validation
    inside the training period; the test set is evaluated once, at the end.
  * Features for day t use only information available at the end of day t (see features.py).
  * Rows of one product-warehouse on neighbouring days are strongly related, so the confidence interval
    resamples whole product-warehouse series, not single rows.

All numbers come from synthetic data and do not predict real-world accuracy.
"""
from __future__ import annotations

import itertools
import json
import logging
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from app.core.config import BASE_DIR, get_business_config
from ml.delay_prediction.model import best_f1_threshold, evaluate, risk_level, risk_level_table
from ml.stockout_prediction.features import CATEGORICAL, FEATURES, NUMERIC, TARGET, build_dataset

log = logging.getLogger(__name__)
MODEL_PATH = BASE_DIR / "models" / "stockout_prediction_model.joblib"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PRIMARY = "xgboost"
BASELINE = "logistic_regression"
SERIES = ["product_id", "warehouse_id"]

# Small, conservative search space (each fit uses tens of thousands of rows, so keep the grid short).
PARAM_GRID = {"max_depth": [2, 3, 4], "n_estimators": [150, 300], "learning_rate": [0.05],
              "min_child_weight": [20, 60], "reg_lambda": [10]}


class ModelNotAvailableError(FileNotFoundError):
    """The trained stockout model file does not exist yet."""


def get_cfg() -> dict:
    return get_business_config()["stockout_model"]


# ------------------------------------------------------------------ models
def make_logistic(seed: int) -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])
    return Pipeline([("prep", pre), ("clf", LogisticRegression(max_iter=3000, random_state=seed))])


def make_xgboost(seed: int, **params) -> Pipeline:
    """Trees accept missing values directly, so 'no open order' (NaN days_to_expected) stays visible."""
    pre = ColumnTransformer([("num", "passthrough", NUMERIC),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])
    settings = dict(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                    min_child_weight=20, reg_lambda=10, eval_metric="logloss", random_state=seed, n_jobs=2)
    settings.update(params)
    return Pipeline([("prep", pre), ("clf", XGBClassifier(**settings))])


# ------------------------------------------------------------------ splitting
def time_split(df: pd.DataFrame, test_fraction: float, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Chronological split by date with an embargo of `horizon` days (training labels end before the test period)."""
    cutoff = df["date"].drop_duplicates().sort_values().quantile(1 - test_fraction)
    cutoff = pd.Timestamp(cutoff)
    train = df[(df["date"] < cutoff) & (df["label_end_date"] < cutoff)]
    test = df[df["date"] >= cutoff]
    info = {"test_cutoff": str(cutoff.date()), "train_rows": int(len(train)), "test_rows": int(len(test)),
            "train_stockout_rate": float(train[TARGET].mean()), "test_stockout_rate": float(test[TARGET].mean()),
            "embargo_days": int(horizon),
            "test_series": int(test[SERIES].drop_duplicates().shape[0])}
    return train, test, info


def cv_splits(train: pd.DataFrame, k: int, first_fraction: float = 0.4):
    """Expanding-window folds: fit on days whose labels end before the fold starts, validate on the next block of days."""
    days = train["date"].drop_duplicates().sort_values()
    cuts = [days.quantile(q) for q in np.linspace(first_fraction, 1.0, k + 1)]
    cuts[-1] = days.max() + pd.Timedelta(days=1)
    for i in range(k):
        lo, hi = cuts[i], cuts[i + 1]
        fit = train[(train["date"] < lo) & (train["label_end_date"] < lo)]
        val = train[(train["date"] >= lo) & (train["date"] < hi)]
        if len(fit) >= 200 and val[TARGET].nunique() == 2 and fit[TARGET].nunique() == 2:
            yield fit, val


def bootstrap_auc_ci_by_series(df: pd.DataFrame, proba, rounds: int, seed: int) -> tuple[float, float]:
    """95% interval of ROC-AUC, resampling whole product-warehouse series (rows of one series are not independent)."""
    y = df[TARGET].to_numpy()
    p = np.asarray(proba)
    gid = df.groupby(SERIES, sort=False).ngroup().to_numpy()
    members = [np.flatnonzero(gid == g) for g in range(gid.max() + 1)]
    rng, vals = np.random.default_rng(seed), []
    for _ in range(rounds):
        pick = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[g] for g in pick])
        if len(np.unique(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


# ------------------------------------------------------------------ cross-validation on the training period
def _cv_scores(template: Pipeline, train: pd.DataFrame, k: int) -> tuple[float, float, np.ndarray, np.ndarray]:
    ll, auc, ys, ps = [], [], [], []
    for fit, val in cv_splits(train, k):
        m = clone(template).fit(fit[FEATURES], fit[TARGET])
        p = m.predict_proba(val[FEATURES])[:, 1]
        ll.append(log_loss(val[TARGET], p, labels=[0, 1])); auc.append(roc_auc_score(val[TARGET], p))
        ys.append(val[TARGET].to_numpy()); ps.append(p)
    if not ll:
        raise ValueError("Not enough data for chronological cross-validation")
    return float(np.mean(ll)), float(np.mean(auc)), np.concatenate(ys), np.concatenate(ps)


def select_xgb_params(train: pd.DataFrame, k: int, seed: int, grid: dict) -> tuple[dict, pd.DataFrame]:
    """Pick the XGBoost settings with the lowest cross-validated log loss (probabilities feed the risk score later)."""
    keys, rows = list(grid), []
    for values in itertools.product(*grid.values()):
        params = dict(zip(keys, values))
        ll, auc, _, _ = _cv_scores(make_xgboost(seed, **params), train, k)
        rows.append({**params, "cv_log_loss": ll, "cv_auc": auc})
    res = pd.DataFrame(rows).sort_values("cv_log_loss").reset_index(drop=True)
    best = {k_: (int(res.loc[0, k_]) if k_ in ("max_depth", "n_estimators", "min_child_weight") else float(res.loc[0, k_]))
            for k_ in keys}
    return best, res


# ------------------------------------------------------------------ training
def train(tables: dict[str, pd.DataFrame], model_path: Path = MODEL_PATH, save: bool = True,
          param_grid: dict | None = None) -> dict:
    cfg = get_cfg()
    seed, k, horizon = cfg["seed"], cfg["cv_folds"], cfg["horizon_days"]
    labelled, _ = build_dataset(tables)
    train_df, test_df, split = time_split(labelled, cfg["test_fraction"], horizon)
    if len(train_df) < 500 or train_df[TARGET].nunique() < 2 or test_df[TARGET].nunique() < 2:
        raise ValueError("Not enough labelled rows (with both stockout and no-stockout examples) to train the model")

    best_params, grid_results = select_xgb_params(train_df, k, seed, param_grid or PARAM_GRID)
    templates = {BASELINE: make_logistic(seed), PRIMARY: make_xgboost(seed, **best_params)}

    models, thresholds, cv, metrics, test_proba = {}, {}, {}, {}, {}
    levels = {"medium": cfg["risk_medium"], "high": cfg["risk_high"]}
    for name, template in templates.items():
        ll, auc, oof_y, oof_p = _cv_scores(template, train_df, k)
        cv[name] = {"cv_log_loss": ll, "cv_auc": auc}
        thresholds[name] = best_f1_threshold(oof_y, oof_p)           # threshold chosen on out-of-fold predictions only
        models[name] = clone(template).fit(train_df[FEATURES], train_df[TARGET])
        test_proba[name] = models[name].predict_proba(test_df[FEATURES])[:, 1]
        m = evaluate(test_df[TARGET], test_proba[name], thresholds[name])
        m["stockout_rate"] = m.pop("delay_rate")
        m["roc_auc_ci95"] = bootstrap_auc_ci_by_series(test_df, test_proba[name], cfg["bootstrap_rounds"], seed)
        m["risk_levels"] = [{"level": r["level"], "rows": r["orders"], "actual_stockout_rate": r["actual_delay_rate"],
                             "avg_predicted": r["avg_predicted"]}
                            for r in risk_level_table(test_df[TARGET], test_proba[name], levels)]
        metrics[name] = m
        log.info("%s: test ROC-AUC %.3f", name, m["roc_auc"])

    # context: how well do trivial one-feature rules do on the same test rows?
    y = test_df[TARGET]
    rules = {}
    for col, sign, label in (("days_of_cover", -1, "rank by days of cover (fewest first)"),
                             ("stock_to_reorder", -1, "rank by stock vs reorder point (lowest first)"),
                             ("cover_minus_expected", -1, "rank by cover minus days until the open order arrives")):
        v = sign * test_df[col]
        rules[label] = float(roc_auc_score(y, v.fillna(v.median())))

    prep = models[PRIMARY].named_steps["prep"]
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    imp = pd.Series(models[PRIMARY].named_steps["clf"].feature_importances_, index=names)
    importance = imp.sort_values(ascending=False).head(15).round(4).to_dict()

    bundle = {"version": f"stockout-v1-{datetime.now():%Y%m%d}", "trained_at": datetime.now().isoformat(timespec="seconds"),
              "primary": PRIMARY, "features": FEATURES, "horizon_days": horizon, "models": models,
              "thresholds": thresholds, "metrics": metrics, "cv": cv, "best_params": best_params,
              "rule_baselines_auc": rules, "split": split, "importance": importance, "risk_levels": levels,
              "grid_top": grid_results.head(5).round(4).to_dict("records")}
    test_out = test_df[["product_id", "warehouse_id", "date", TARGET]].copy()
    for name, p in test_proba.items():
        test_out[f"proba_{name}"] = p
    bundle["test_predictions"] = test_out
    if save:
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, model_path)
        keep = ("version", "trained_at", "horizon_days", "split", "thresholds", "metrics", "cv", "best_params",
                "rule_baselines_auc", "importance", "risk_levels", "grid_top")
        (model_path.parent / "stockout_metrics.json").write_text(json.dumps({k_: bundle[k_] for k_ in keep}, indent=2))
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        test_out.to_csv(PROCESSED_DIR / "stockout_test_predictions.csv", index=False)
    return bundle


def load_bundle(model_path: Path = MODEL_PATH) -> dict:
    if not Path(model_path).exists():
        raise ModelNotAvailableError(f"Stockout model not found at {model_path}. Run: python -m scripts.train_stockout_model")
    return joblib.load(model_path)   # only load model files created by this project (joblib files are pickles)


# ------------------------------------------------------------------ inference
def explain_row(r: pd.Series) -> str:
    """Plain-language reasons from simple rules on the features (per-row SHAP explanations come in a later module)."""
    if r["stock_level"] <= 0:
        return "Already out of stock"
    reasons = []
    if r["open_po_count"] == 0:
        reasons.append("no open purchase order")
    elif pd.notna(r.get("cover_minus_expected")) and r["cover_minus_expected"] < 0:
        reasons.append("stock runs out before the open order is due")
    if r["overdue_days"] > 0:
        reasons.append(f"open order is {int(r['overdue_days'])} days overdue")
    if pd.notna(r.get("cover_minus_lead")) and r["cover_minus_lead"] < 0:
        reasons.append("cover is shorter than the supplier lead time")
    if r["stock_to_reorder"] < 1:
        reasons.append("stock is below the reorder point")
    return "; ".join(reasons) if reasons else "no warning sign"


def _score(bundle: dict, rows: pd.DataFrame) -> pd.DataFrame:
    p = bundle["models"][bundle["primary"]].predict_proba(rows[bundle["features"]])[:, 1]
    p = np.where(rows["stock_level"].to_numpy() <= 0, 1.0, p)            # already empty: certain
    thr = bundle["thresholds"][bundle["primary"]]
    return pd.DataFrame({"stockout_probability": p, "predicted_stockout": (p >= thr).astype(int),
                         "risk_level": [risk_level(x, bundle["risk_levels"]) for x in p]}, index=rows.index)


def score_current(tables: dict[str, pd.DataFrame], bundle: dict | None = None) -> pd.DataFrame:
    """Stockout probability for every product-warehouse on the latest day of the data."""
    bundle = bundle or load_bundle()
    _, current = build_dataset(tables, bundle.get("horizon_days"))
    out = pd.concat([current, _score(bundle, current)], axis=1)
    out["reason"] = out.apply(explain_row, axis=1)
    cols = ["product_id", "warehouse_id", "date", "category", "stock_level", "reorder_point", "days_of_cover",
            "open_po_count", "days_to_expected", "overdue_days", "stockout_probability", "predicted_stockout",
            "risk_level", "reason"]
    return out[cols].sort_values("stockout_probability", ascending=False).reset_index(drop=True)


def predict_stockout(product_id: int, warehouse_id: int, tables: dict[str, pd.DataFrame],
                     bundle: dict | None = None) -> dict:
    """Stockout probability for one product in one warehouse on the latest day of the data."""
    bundle = bundle or load_bundle()
    scores = score_current(tables, bundle)
    row = scores[(scores["product_id"] == product_id) & (scores["warehouse_id"] == warehouse_id)]
    if row.empty:
        raise ValueError(f"No inventory record for product {product_id} in warehouse {warehouse_id}")
    r = row.iloc[0]
    return {"stockout_probability": float(r["stockout_probability"]), "risk_level": r["risk_level"],
            "predicted_stockout": int(r["predicted_stockout"]), "threshold": bundle["thresholds"][bundle["primary"]],
            "horizon_days": bundle["horizon_days"], "model_version": bundle["version"], "as_of": str(pd.Timestamp(r["date"]).date()),
            "reason": r["reason"],
            "key_features": {k_: (None if pd.isna(r[k_]) else float(r[k_]))
                             for k_ in ("stock_level", "reorder_point", "days_of_cover", "open_po_count",
                                        "days_to_expected", "overdue_days")}}


def save_scores_to_db(scores: pd.DataFrame, version: str) -> int:
    """Store one row per product (the riskiest warehouse) in the predictions table."""
    from sqlalchemy import delete, insert
    from app.database.init_db import init_db
    from app.database.session import SessionLocal
    from app.models import Prediction

    init_db()
    top = scores.sort_values("stockout_probability", ascending=False).drop_duplicates("product_id")
    rows = [{"product_id": int(r.product_id), "prediction_type": "stockout",
             "prediction_value": float(r.stockout_probability), "risk_score": float(r.stockout_probability * 100),
             "model_version": version} for r in top.itertuples()]
    with SessionLocal() as db:
        db.execute(delete(Prediction).where(Prediction.prediction_type == "stockout"))
        if rows:
            db.execute(insert(Prediction), rows)
        db.commit()
    return len(rows)
