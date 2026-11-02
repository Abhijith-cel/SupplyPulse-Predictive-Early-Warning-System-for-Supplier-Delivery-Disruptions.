"""
Demand forecasting (product level, daily).

Models
  moving_average : flat forecast = mean of the last N days (baseline). Interval from past residuals.
  holt_winters   : exponential smoothing with damped additive trend + weekly additive seasonality
                   (statsmodels). Interval from 500 simulated future paths.
Only weekly seasonality is modelled: ~2 years of data is too short for a reliable yearly cycle
in a daily model, so yearly seasonality is NOT captured (stated honestly in the dashboard).

Evaluation: rolling-origin backtest. For each of the last K windows the model is fitted ONLY on data
before the window and forecasts the window, so no future information is used.
"""
from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from app.core.config import BASE_DIR, get_business_config

log = logging.getLogger(__name__)
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_VERSION = "demand-v1"


class InsufficientHistoryError(ValueError):
    """Raised when a product has too little sales history to forecast."""


def get_cfg() -> dict:
    return get_business_config()["forecasting"]


# ------------------------------------------------------------------ data
def build_series(sales: pd.DataFrame, product_id: int, cfg: dict | None = None,
                 last_date: pd.Timestamp | None = None) -> pd.Series:
    """Daily units sold for one product. Missing days are filled with 0 (no sales recorded)."""
    cfg = cfg or get_cfg()
    s = sales[sales["product_id"] == product_id]
    if s.empty:
        raise ValueError(f"Unknown product_id {product_id}: no sales records found")
    last_date = last_date or sales["date"].max()
    y = s.groupby("date")["units_sold"].sum().astype(float)
    y = y.reindex(pd.date_range(y.index.min(), last_date, freq="D"), fill_value=0.0)
    y.name = "units_sold"
    if len(y) < cfg["min_history_days"]:
        raise InsufficientHistoryError(
            f"Product {product_id} has {len(y)} days of history; at least {cfg['min_history_days']} are required")
    return y


# ------------------------------------------------------------------ models
def _quantiles(level: float) -> tuple[float, float]:
    a = (1 - level) / 2
    return a, 1 - a


def _future_index(y: pd.Series, horizon: int) -> pd.DatetimeIndex:
    return pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")


def forecast_moving_average(y: pd.Series, horizon: int, cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or get_cfg()
    w = cfg["ma_window"]
    level = float(y.iloc[-w:].mean())
    # residuals of the same rule applied in the past (prediction for day t uses days before t)
    resid = (y - y.rolling(w).mean().shift(1)).dropna()
    lo_q, hi_q = np.quantile(resid, _quantiles(cfg["interval_level"]))
    yhat = np.full(horizon, level)
    return pd.DataFrame({"date": _future_index(y, horizon), "yhat": yhat,
                         "lower": np.clip(yhat + lo_q, 0, None), "upper": np.clip(yhat + hi_q, 0, None)})


def forecast_holt_winters(y: pd.Series, horizon: int, cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or get_cfg()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add",
                                   seasonal_periods=cfg["seasonal_period"],
                                   initialization_method="estimated").fit(optimized=True)
        yhat = np.asarray(res.forecast(horizon))
        sims = np.asarray(res.simulate(horizon, repetitions=cfg["simulations"], anchor="end",
                                       error="add", random_state=cfg["seed"]))
    lo, hi = np.quantile(sims, _quantiles(cfg["interval_level"]), axis=1)
    return pd.DataFrame({"date": _future_index(y, horizon), "yhat": np.clip(yhat, 0, None),
                         "lower": np.clip(lo, 0, None), "upper": np.clip(hi, 0, None)})


MODELS = {"moving_average": forecast_moving_average, "holt_winters": forecast_holt_winters}
MODEL_LABELS = {"moving_average": "Moving average (baseline)", "holt_winters": "Holt-Winters"}


# ------------------------------------------------------------------ evaluation
def compute_metrics(actual, pred, lower=None, upper=None) -> dict:
    """MAE, RMSE, MAPE (days with zero actual demand excluded), WAPE and interval coverage."""
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    err = a - p
    nz = a > 0
    out = {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
           "mape": float(np.mean(np.abs(err[nz] / a[nz])) * 100) if nz.any() else float("nan"),
           "wape": float(np.abs(err).sum() / a.sum() * 100) if a.sum() > 0 else float("nan")}
    if lower is not None and upper is not None:
        out["interval_coverage"] = float(np.mean((a >= np.asarray(lower)) & (a <= np.asarray(upper))) * 100)
    return out


def backtest(y: pd.Series, model_fn, cfg: dict | None = None) -> dict:
    """Rolling-origin backtest; each fold trains only on data BEFORE its test window."""
    cfg = cfg or get_cfg()
    h, folds = cfg["backtest_horizon_days"], cfg["backtest_folds"]
    act, pred, lo, up = [], [], [], []
    for k in range(folds, 0, -1):
        cut = len(y) - k * h
        if cut < cfg["min_history_days"]:
            continue
        train, test = y.iloc[:cut], y.iloc[cut:cut + h]
        f = model_fn(train, len(test), cfg)
        act += list(test.values); pred += list(f["yhat"]); lo += list(f["lower"]); up += list(f["upper"])
    if not act:
        raise InsufficientHistoryError("Not enough history for a backtest")
    return compute_metrics(act, pred, lo, up) | {"backtest_days": len(act)}


# ------------------------------------------------------------------ public API
def forecast_product(sales: pd.DataFrame, product_id: int, horizon: int = 30,
                     model: str = "holt_winters", cfg: dict | None = None) -> pd.DataFrame:
    """Forecast one product on demand (used by the API / ad-hoc calls)."""
    cfg = cfg or get_cfg()
    if model not in MODELS:
        raise ValueError(f"Unknown model '{model}'. Choose from {list(MODELS)}")
    if horizon < 1 or horizon > cfg["max_horizon_days"]:
        raise ValueError(f"horizon must be between 1 and {cfg['max_horizon_days']} days")
    y = build_series(sales, product_id, cfg)
    return MODELS[model](y, horizon, cfg)


def run_all(sales: pd.DataFrame, product_ids, cfg: dict | None = None, progress=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest and forecast every product with every model. Returns (forecasts, metrics)."""
    cfg = cfg or get_cfg()
    forecasts, rows = [], []
    last_date = sales["date"].max()
    ids = sorted(set(product_ids) & set(sales["product_id"].unique()))
    for i, pid in enumerate(ids, 1):
        try:
            y = build_series(sales, pid, cfg, last_date)
        except InsufficientHistoryError as e:
            log.warning("Skipping product %s: %s", pid, e)
            continue
        for name, fn in MODELS.items():
            try:
                m = backtest(y, fn, cfg)
                f = fn(y, cfg["max_horizon_days"], cfg)
            except Exception as e:  # one failing model must not stop the batch
                log.warning("Model %s failed for product %s: %s", name, pid, e)
                continue
            rows.append({"product_id": pid, "model": name, **m})
            forecasts.append(f.assign(product_id=pid, model=name, day_ahead=np.arange(1, len(f) + 1)))
        if progress:
            progress(i, len(ids))
    if not rows:
        raise InsufficientHistoryError("No product could be forecast")
    metrics = pd.DataFrame(rows)
    metrics["is_best"] = metrics.groupby("product_id")["rmse"].transform("min") == metrics["rmse"]
    fc = pd.concat(forecasts, ignore_index=True)[["product_id", "model", "day_ahead", "date", "yhat", "lower", "upper"]]
    return fc, metrics


# ------------------------------------------------------------------ storage
def save_outputs(forecasts: pd.DataFrame, metrics: pd.DataFrame, out_dir: Path = PROCESSED_DIR) -> None:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(out_dir / "forecasts.csv", index=False)
    metrics.to_csv(out_dir / "forecast_metrics.csv", index=False)


def load_outputs(out_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    f, m = Path(out_dir) / "forecasts.csv", Path(out_dir) / "forecast_metrics.csv"
    if not f.exists() or not m.exists():
        raise FileNotFoundError("Forecasts not found. Run: python -m scripts.run_forecasting")
    return pd.read_csv(f, parse_dates=["date"]), pd.read_csv(m)


def save_summary_to_db(forecasts: pd.DataFrame, metrics: pd.DataFrame, days: int = 30) -> int:
    """Store one row per product in the `predictions` table: total forecast units over `days` (best model)."""
    from sqlalchemy import delete, insert
    from app.database.init_db import init_db
    from app.database.session import SessionLocal
    from app.models import Prediction

    init_db()  # creates any missing tables (safe to call repeatedly)

    best = metrics[metrics["is_best"]].drop_duplicates("product_id")[["product_id", "model"]]
    rows = []
    for pid, model in best.itertuples(index=False):
        f = forecasts[(forecasts["product_id"] == pid) & (forecasts["model"] == model) & (forecasts["day_ahead"] <= days)]
        rows.append({"product_id": int(pid), "prediction_type": f"demand_forecast_{days}d",
                     "prediction_value": float(f["yhat"].sum()), "risk_score": None,
                     "model_version": f"{model}-{MODEL_VERSION}"})
    with SessionLocal() as db:
        db.execute(delete(Prediction).where(Prediction.prediction_type == f"demand_forecast_{days}d"))
        db.execute(insert(Prediction), rows)
        db.commit()
    return len(rows)
