import numpy as np
import pandas as pd
import pytest

from data.generate_data import generate
from ml.forecasting import (InsufficientHistoryError, backtest, build_series, compute_metrics,
                            forecast_product, run_all)
from ml.forecasting.forecaster import forecast_holt_winters, forecast_moving_average, get_cfg

CFG = get_cfg()


def _weekly_series(n=140, seed=0):
    rng = np.random.default_rng(seed)
    pattern = np.array([10, 12, 14, 13, 11, 25, 22], float)           # clear weekly cycle
    idx = pd.date_range("2025-01-01", periods=n, freq="D")
    return pd.Series(pattern[np.arange(n) % 7] + rng.normal(0, 0.5, n), index=idx, name="units_sold")


def _sales_df(y: pd.Series, pid=1):
    return pd.DataFrame({"product_id": pid, "date": y.index, "units_sold": y.values})


def test_build_series_fills_missing_days_with_zero():
    idx = pd.date_range("2025-01-01", periods=100, freq="D").delete([10, 11])
    df = pd.DataFrame({"product_id": 1, "date": idx, "units_sold": 5})
    y = build_series(df, 1, CFG)
    assert len(y) == 100 and y.iloc[10] == 0 and y.iloc[11] == 0


def test_build_series_errors_are_helpful():
    df = _sales_df(_weekly_series(30))
    with pytest.raises(InsufficientHistoryError):
        build_series(df, 1, CFG)
    with pytest.raises(ValueError, match="Unknown product_id"):
        build_series(df, 999, CFG)


def test_moving_average_is_mean_of_last_window():
    y = pd.Series(np.arange(100, dtype=float), index=pd.date_range("2025-01-01", periods=100))
    f = forecast_moving_average(y, 7, CFG)
    assert f["yhat"].iloc[0] == pytest.approx(y.iloc[-CFG["ma_window"]:].mean())
    assert f["date"].iloc[0] == y.index[-1] + pd.Timedelta(days=1) and len(f) == 7


def test_holt_winters_learns_weekly_pattern_and_interval_is_valid():
    y = _weekly_series()
    train, test = y.iloc[:-14], y.iloc[-14:]
    f = forecast_holt_winters(train, 14, CFG)
    assert np.mean(np.abs(f["yhat"].values - test.values)) < 2.0       # a flat forecast would err by ~5
    assert (f["lower"] <= f["yhat"]).all() and (f["yhat"] <= f["upper"]).all() and (f["lower"] >= 0).all()


def test_compute_metrics_exact_values():
    m = compute_metrics([10, 0, 20], [8, 2, 25], lower=[5, 0, 10], upper=[12, 1, 15])
    assert m["mae"] == pytest.approx((2 + 2 + 5) / 3)
    assert m["rmse"] == pytest.approx(np.sqrt((4 + 4 + 25) / 3))
    assert m["mape"] == pytest.approx(np.mean([2 / 10, 5 / 20]) * 100)    # zero-demand day excluded
    assert m["wape"] == pytest.approx(9 / 30 * 100)
    assert m["interval_coverage"] == pytest.approx(2 / 3 * 100)   # 20 lies outside [10, 15]


def test_backtest_never_trains_on_test_window():
    y = _weekly_series(200)
    seen = []

    def spy(train, horizon, cfg):
        seen.append(train.index.max())
        return forecast_moving_average(train, horizon, cfg)

    backtest(y, spy, CFG)
    h, folds = CFG["backtest_horizon_days"], CFG["backtest_folds"]
    assert len(seen) == folds
    assert max(seen) == y.index[-h - 1]       # last fold trains on everything BEFORE the final 30 days
    assert all(s < y.index[-h] for s in seen)


def test_forecast_product_validates_input():
    df = _sales_df(_weekly_series())
    assert len(forecast_product(df, 1, horizon=7, model="moving_average")) == 7
    with pytest.raises(ValueError):
        forecast_product(df, 1, horizon=0)
    with pytest.raises(ValueError):
        forecast_product(df, 1, model="lstm")


def test_run_all_on_generated_data():
    t = generate(n_suppliers=4, n_products=3, n_warehouses=1, start="2024-01-01", end="2024-09-30", seed=3)
    fc, metrics = run_all(t["sales_history"], t["products"]["product_id"])
    assert set(metrics["model"]) == {"moving_average", "holt_winters"}
    assert metrics.groupby("product_id")["is_best"].any().all()
    assert len(fc) == 3 * 2 * CFG["max_horizon_days"] and (fc["yhat"] >= 0).all()
