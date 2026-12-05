"""
Supplier delay prediction: Logistic Regression (baseline) vs XGBoost (primary).

How the evaluation avoids leakage
  * Chronological split: the newest `test_fraction` of orders (by order date) is the final test set.
  * Training set = orders placed before the test period AND already delivered before it, so no training
    label depends on information from the test period.
  * Model settings (XGBoost parameters) and the decision threshold are chosen ONLY with chronological
    cross-validation inside the training period - the test set is touched once, at the end.
  * Features for each order use only deliveries completed before that order's date (see features.py).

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
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from app.core.config import BASE_DIR, get_business_config
from ml.delay_prediction.features import CATEGORICAL, FEATURES, NUMERIC, TARGET, build_dataset, build_features

log = logging.getLogger(__name__)
MODEL_PATH = BASE_DIR / "models" / "delay_prediction_model.joblib"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PRIMARY = "xgboost"
BASELINE = "logistic_regression"

# Small, deliberately conservative search space: with only ~2,000 training orders, deep trees memorise noise.
PARAM_GRID = {"max_depth": [1, 2, 3], "n_estimators": [100, 250], "learning_rate": [0.03, 0.06],
              "min_child_weight": [5, 15], "reg_lambda": [1, 10]}


class ModelNotAvailableError(FileNotFoundError):
    """The trained model file does not exist yet."""


def get_cfg() -> dict:
    return get_business_config()["delay_model"]


# ------------------------------------------------------------------ models
def make_logistic(seed: int) -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])
    return Pipeline([("prep", pre), ("clf", LogisticRegression(max_iter=3000, random_state=seed))])


def make_xgboost(seed: int, **params) -> Pipeline:
    """Trees accept missing values directly, so 'no history yet' stays visible to the model."""
    pre = ColumnTransformer([("num", "passthrough", NUMERIC),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])
    settings = dict(n_estimators=250, max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                    min_child_weight=10, reg_lambda=10, eval_metric="logloss", random_state=seed, n_jobs=1)
    settings.update(params)
    return Pipeline([("prep", pre), ("clf", XGBClassifier(**settings))])


# ------------------------------------------------------------------ splitting
def time_split(df: pd.DataFrame, test_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Chronological train/test split with an embargo (training labels must be known before the test period)."""
    df = df.sort_values("order_date").reset_index(drop=True)
    cutoff = df["order_date"].quantile(1 - test_fraction).normalize()
    train = df[(df["order_date"] < cutoff) & (df["actual_delivery_date"] < cutoff)]
    test = df[df["order_date"] >= cutoff]
    info = {"test_cutoff": str(cutoff.date()), "train_rows": int(len(train)), "test_rows": int(len(test)),
            "train_delay_rate": float(train[TARGET].mean()), "test_delay_rate": float(test[TARGET].mean())}
    return train, test, info


def cv_splits(train: pd.DataFrame, k: int, first_fraction: float = 0.4):
    """Expanding-window folds inside the training period: always train on the past, validate on the next block."""
    dates = train["order_date"]
    cuts = [dates.quantile(q) for q in np.linspace(first_fraction, 1.0, k + 1)]
    cuts[-1] = dates.max() + pd.Timedelta(days=1)
    for i in range(k):
        lo, hi = cuts[i], cuts[i + 1]
        fit = train[(train["order_date"] < lo) & (train["actual_delivery_date"] < lo)]
        val = train[(train["order_date"] >= lo) & (train["order_date"] < hi)]
        if len(fit) >= 50 and val[TARGET].nunique() == 2 and fit[TARGET].nunique() == 2:
            yield fit, val


# ------------------------------------------------------------------ evaluation helpers
def evaluate(y_true, proba, threshold: float) -> dict:
    y, p = np.asarray(y_true), np.asarray(proba)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {"threshold": float(threshold), "accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, p)) if both else float("nan"),
            "pr_auc": float(average_precision_score(y, p)) if both else float("nan"),
            "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "test_rows": int(len(y)), "delay_rate": float(y.mean()), "majority_class_accuracy": float(1 - y.mean())}


def best_f1_threshold(y_true, proba) -> float:
    """Decision threshold with the best F1 (falls back to 0.5 when there are no delayed examples)."""
    y, p = np.asarray(y_true), np.asarray(proba)
    if y.sum() == 0:
        return 0.5
    grid = np.arange(0.05, 0.95, 0.01)
    return float(grid[int(np.argmax([f1_score(y, p >= t, zero_division=0) for t in grid]))])


def bootstrap_auc_ci(y_true, proba, rounds: int, seed: int) -> tuple[float, float]:
    """95% confidence interval of ROC-AUC (resampling the test orders). Shows how uncertain a small test set is."""
    y, p = np.asarray(y_true), np.asarray(proba)
    rng, vals = np.random.default_rng(seed), []
    for _ in range(rounds):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def risk_level(p: float, levels: dict) -> str:
    return "HIGH" if p >= levels["high"] else "MEDIUM" if p >= levels["medium"] else "LOW"


def risk_level_table(y_true, proba, levels: dict) -> list[dict]:
    """Do the risk levels mean something? For each level: how many orders and how many were really delayed."""
    y, p = np.asarray(y_true), np.asarray(proba)
    lv = np.array([risk_level(x, levels) for x in p])
    rows = []
    for name in ("LOW", "MEDIUM", "HIGH"):
        m = lv == name
        rows.append({"level": name, "orders": int(m.sum()),
                     "actual_delay_rate": float(y[m].mean()) if m.any() else None,
                     "avg_predicted": float(p[m].mean()) if m.any() else None})
    return rows


# ------------------------------------------------------------------ cross-validation on the training period
def _cv_scores(template: Pipeline, train: pd.DataFrame, k: int) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Mean log loss and ROC-AUC over folds, plus the out-of-fold predictions."""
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
    """Pick XGBoost settings with the lowest cross-validated log loss (probabilities feed later modules, so calibration matters)."""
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
    seed, k = cfg["seed"], cfg["cv_folds"]
    labelled, _ = build_dataset(tables)
    train_df, test_df, split = time_split(labelled, cfg["test_fraction"])
    if len(train_df) < 100 or train_df[TARGET].nunique() < 2 or test_df[TARGET].nunique() < 2:
        raise ValueError("Not enough labelled orders (with both on-time and delayed examples) to train the model")

    best_params, grid_results = select_xgb_params(train_df, k, seed, param_grid or PARAM_GRID)
    templates = {BASELINE: make_logistic(seed), PRIMARY: make_xgboost(seed, **best_params)}

    models, thresholds, cv, metrics, test_proba = {}, {}, {}, {}, {}
    levels = {"medium": cfg["risk_medium"], "high": cfg["risk_high"]}
    for name, template in templates.items():
        ll, auc, oof_y, oof_p = _cv_scores(template, train_df, k)
        cv[name] = {"cv_log_loss": ll, "cv_auc": auc}
        thresholds[name] = best_f1_threshold(oof_y, oof_p)          # threshold chosen on out-of-fold predictions only
        models[name] = clone(template).fit(train_df[FEATURES], train_df[TARGET])   # final fit on the whole training period
        test_proba[name] = models[name].predict_proba(test_df[FEATURES])[:, 1]
        m = evaluate(test_df[TARGET], test_proba[name], thresholds[name])
        m["roc_auc_ci95"] = bootstrap_auc_ci(test_df[TARGET], test_proba[name], cfg["bootstrap_rounds"], seed)
        m["risk_levels"] = risk_level_table(test_df[TARGET], test_proba[name], levels)
        metrics[name] = m
        log.info("%s: test ROC-AUC %.3f", name, m["roc_auc"])

    # context: how well do trivial one-feature rules do on the same test orders?
    y = test_df[TARGET]
    rules = {}
    for col, sign, label in (("reliability_score", -1, "rank by supplier reliability score"),
                             ("hist_delay_rate", 1, "rank by supplier's historical delay rate")):
        v = (sign * test_df[col]).fillna((sign * test_df[col]).median())
        rules[label] = float(roc_auc_score(y, v))

    prep = models[PRIMARY].named_steps["prep"]
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    imp = pd.Series(models[PRIMARY].named_steps["clf"].feature_importances_, index=names)
    importance = imp.sort_values(ascending=False).head(15).round(4).to_dict()

    bundle = {"version": f"delay-v2-{datetime.now():%Y%m%d}", "trained_at": datetime.now().isoformat(timespec="seconds"),
              "primary": PRIMARY, "features": FEATURES, "models": models, "thresholds": thresholds,
              "metrics": metrics, "cv": cv, "best_params": best_params, "rule_baselines_auc": rules,
              "split": split, "importance": importance, "risk_levels": levels,
              "grid_top": grid_results.head(5).round(4).to_dict("records")}
    test_out = test_df[["po_id", "supplier_id", "product_id", "order_date", TARGET]].copy()
    for name, p in test_proba.items():
        test_out[f"proba_{name}"] = p
    bundle["test_predictions"] = test_out
    if save:
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, model_path)
        keep = ("version", "trained_at", "split", "thresholds", "metrics", "cv", "best_params",
                "rule_baselines_auc", "importance", "risk_levels", "grid_top")
        (model_path.parent / "delay_metrics.json").write_text(json.dumps({k_: bundle[k_] for k_ in keep}, indent=2))
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        test_out.to_csv(PROCESSED_DIR / "delay_test_predictions.csv", index=False)
    return bundle


def load_bundle(model_path: Path = MODEL_PATH) -> dict:
    if not Path(model_path).exists():
        raise ModelNotAvailableError(f"Delay model not found at {model_path}. Run: python -m scripts.train_delay_model")
    return joblib.load(model_path)   # only load model files created by this project (joblib files are pickles)


# ------------------------------------------------------------------ inference
def _predict(bundle: dict, feats: pd.DataFrame) -> pd.DataFrame:
    p = bundle["models"][bundle["primary"]].predict_proba(feats[bundle["features"]])[:, 1]
    thr = bundle["thresholds"][bundle["primary"]]
    return pd.DataFrame({"delay_probability": p, "predicted_delayed": (p >= thr).astype(int),
                         "risk_level": [risk_level(x, bundle["risk_levels"]) for x in p]})


def predict_delay(supplier_id: int, product_id: int, quantity: int, tables: dict[str, pd.DataFrame],
                  order_date: str | pd.Timestamp | None = None, expected_lead_days: int | None = None,
                  bundle: dict | None = None) -> dict:
    """Probability that a (new) order will be delayed, using only data available on order_date."""
    bundle = bundle or load_bundle()
    sup = tables["suppliers"]
    if supplier_id not in set(sup["supplier_id"]):
        raise ValueError(f"Unknown supplier_id {supplier_id}")
    if product_id not in set(tables["products"]["product_id"]):
        raise ValueError(f"Unknown product_id {product_id}")
    if quantity is None or quantity <= 0:
        raise ValueError("quantity must be a positive number")
    try:
        od = pd.Timestamp(order_date) if order_date is not None else tables["shipments"]["dispatch_date"].max() + pd.Timedelta(days=1)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Invalid order_date: {order_date!r}") from e
    lead = int(expected_lead_days if expected_lead_days is not None
               else round(float(sup.loc[sup["supplier_id"] == supplier_id, "avg_lead_time"].iloc[0])))
    order = pd.DataFrame({"supplier_id": [supplier_id], "product_id": [product_id], "order_date": [od],
                          "expected_delivery": [od + pd.Timedelta(days=lead)], "quantity": [quantity]})
    feats = build_features(tables, orders=order)
    res = _predict(bundle, feats).iloc[0]
    return {"delay_probability": float(res["delay_probability"]), "predicted_class": int(res["predicted_delayed"]),
            "risk_level": res["risk_level"], "threshold": bundle["thresholds"][bundle["primary"]],
            "model_version": bundle["version"], "order_date": str(od.date()),
            "key_features": {k_: (None if pd.isna(feats.iloc[0][k_]) else float(feats.iloc[0][k_]))
                             for k_ in ("hist_orders", "hist_delay_rate", "recent_delay_rate", "hist_avg_delay",
                                        "reliability_score", "expected_lead_days")}}


def score_open_orders(tables: dict[str, pd.DataFrame], bundle: dict | None = None) -> pd.DataFrame:
    """Delay probability for every order still in transit (features as known on each order's date)."""
    bundle = bundle or load_bundle()
    _, open_df = build_dataset(tables)
    cols = ["po_id", "supplier_id", "product_id", "order_date", "expected_delivery", "quantity"]
    if open_df.empty:
        return pd.DataFrame(columns=cols + ["delay_probability", "predicted_delayed", "risk_level"])
    scores = _predict(bundle, open_df)
    return (pd.concat([open_df[cols].reset_index(drop=True), scores], axis=1)
            .sort_values("delay_probability", ascending=False).reset_index(drop=True))


def save_open_scores_to_db(scores: pd.DataFrame, version: str) -> int:
    from sqlalchemy import delete, insert
    from app.database.init_db import init_db
    from app.database.session import SessionLocal
    from app.models import Prediction

    init_db()
    rows = [{"product_id": int(r.product_id), "prediction_type": "delay", "prediction_value": float(r.delay_probability),
             "risk_score": float(r.delay_probability * 100), "model_version": version} for r in scores.itertuples()]
    with SessionLocal() as db:
        db.execute(delete(Prediction).where(Prediction.prediction_type == "delay"))
        if rows:
            db.execute(insert(Prediction), rows)
        db.commit()
    return len(rows)