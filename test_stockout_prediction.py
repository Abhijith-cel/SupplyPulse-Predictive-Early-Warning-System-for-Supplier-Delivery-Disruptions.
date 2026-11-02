import numpy as np
import pandas as pd
import pytest

from data.generate_data import generate, save_csv
from ml.preprocessing import load_processed, run_pipeline
from ml.stockout_prediction import model as sm
from ml.stockout_prediction.features import FEATURES, TARGET, WARMUP_DAYS, build_dataset, build_panel

SMALL_GRID = {"max_depth": [2], "n_estimators": [40], "learning_rate": [0.1], "min_child_weight": [20], "reg_lambda": [1]}
H = 14


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    d = tmp_path_factory.mktemp("stockout")
    t = generate(n_suppliers=25, n_products=15, n_warehouses=2, start="2024-01-01", end="2025-12-31", seed=5)
    save_csv(t, d / "raw")
    run_pipeline(d / "raw", d / "processed")
    return load_processed(d / "processed")


@pytest.fixture(scope="module")
def panel(tables):
    return build_panel(tables)


def test_label_matches_a_brute_force_check(tables, panel):
    inv = tables["inventory"].sort_values("date")
    for (pid, wid), g in list(inv.groupby(["product_id", "warehouse_id"]))[:4]:
        stock = g["stock_level"].to_numpy()
        p = panel[(panel["product_id"] == pid) & (panel["warehouse_id"] == wid)].sort_values("date")
        for i in (40, 200, 400):
            expected = float((stock[i + 1:i + 1 + H] == 0).any())
            assert p.iloc[i][TARGET] == expected
        assert p[TARGET].iloc[-H:].isna().all()            # the last days have no known future


def test_features_for_a_day_do_not_change_when_the_future_changes(tables, panel):
    cut = pd.Timestamp("2025-03-01")
    t2 = {k: v.copy() for k, v in tables.items()}
    inv = t2["inventory"]
    inv.loc[inv["date"] > cut, "stock_level"] = 0                    # destroy the future stock
    t2["sales_history"].loc[t2["sales_history"]["date"] > cut, "units_sold"] = 9999
    p2 = build_panel(t2)
    a = panel[panel["date"] <= cut].set_index(["product_id", "warehouse_id", "date"])[FEATURES]
    b = p2[p2["date"] <= cut].set_index(["product_id", "warehouse_id", "date"])[FEATURES]
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index(), check_dtype=False)


def test_dataset_only_keeps_rows_with_stock_warmup_and_known_label(tables):
    lab, current = build_dataset(tables)
    assert (lab["stock_level"] > 0).all() and (lab["row_in_series"] >= WARMUP_DAYS).all()
    assert set(lab[TARGET].unique()) <= {0, 1} and lab[TARGET].notna().all()
    assert (current["date"] == current["date"].max()).all() and len(current) == len(tables["inventory"][["product_id", "warehouse_id"]].drop_duplicates())


def test_time_split_has_no_overlap_and_embargo(tables):
    lab, _ = build_dataset(tables)
    train, test, info = sm.time_split(lab, 0.25, H)
    cutoff = pd.Timestamp(info["test_cutoff"])
    assert train["date"].max() < cutoff <= test["date"].min()
    assert train["label_end_date"].max() < cutoff                   # no training label reaches into the test period
    assert info["embargo_days"] == H


def test_cv_folds_train_only_on_the_past(tables):
    lab, _ = build_dataset(tables)
    train, _, _ = sm.time_split(lab, 0.25, H)
    n = 0
    for fit, val in sm.cv_splits(train, 3):
        n += 1
        assert fit["label_end_date"].max() < val["date"].min()
    assert n >= 1


def test_series_bootstrap_interval_contains_the_estimate():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"product_id": np.repeat(np.arange(30), 40), "warehouse_id": 1})
    df[TARGET] = rng.integers(0, 2, len(df))
    p = df[TARGET] * 0.4 + rng.random(len(df)) * 0.6
    lo, hi = sm.bootstrap_auc_ci_by_series(df, p, 100, 1)
    assert lo < sm.roc_auc_score(df[TARGET], p) < hi


def test_explain_row_rules():
    base = dict(stock_level=10, open_po_count=0, cover_minus_expected=np.nan, overdue_days=0, cover_minus_lead=5,
                stock_to_reorder=2.0)
    assert "no open purchase order" in sm.explain_row(pd.Series(base))
    assert sm.explain_row(pd.Series({**base, "stock_level": 0})) == "Already out of stock"
    quiet = {**base, "open_po_count": 1, "cover_minus_expected": 3}
    assert sm.explain_row(pd.Series(quiet)) == "no warning sign"
    late = {**quiet, "overdue_days": 4, "cover_minus_expected": -2, "stock_to_reorder": 0.5}
    out = sm.explain_row(pd.Series(late))
    assert "runs out before the open order" in out and "4 days overdue" in out and "below the reorder point" in out


@pytest.fixture(scope="module")
def bundle(tables, tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "m.joblib"
    return sm.train(tables, model_path=path, save=False, param_grid=SMALL_GRID)


def test_training_returns_complete_bundle(bundle):
    assert set(bundle["models"]) == {sm.BASELINE, sm.PRIMARY}
    for name in bundle["models"]:
        m = bundle["metrics"][name]
        assert 0.5 < m["roc_auc"] <= 1 and 0 <= m["brier"] <= 1
        lo, hi = m["roc_auc_ci95"]
        assert lo <= hi
        assert [r["level"] for r in m["risk_levels"]] == ["LOW", "MEDIUM", "HIGH"]
    p = bundle["test_predictions"]["proba_xgboost"]
    assert p.between(0, 1).all()
    assert bundle["split"]["train_rows"] > 0 and bundle["split"]["test_rows"] > 0


def test_scores_and_single_prediction(tables, bundle):
    scores = sm.score_current(tables, bundle)
    assert scores["stockout_probability"].between(0, 1).all()
    assert scores["stockout_probability"].is_monotonic_decreasing
    assert set(scores["risk_level"]) <= {"LOW", "MEDIUM", "HIGH"}
    out_now = scores[scores["stock_level"] <= 0]
    assert (out_now["stockout_probability"] == 1.0).all()
    r = scores.iloc[0]
    one = sm.predict_stockout(int(r["product_id"]), int(r["warehouse_id"]), tables, bundle)
    assert one["stockout_probability"] == pytest.approx(r["stockout_probability"])
    with pytest.raises(ValueError):
        sm.predict_stockout(999999, 1, tables, bundle)


def test_missing_model_file_gives_clear_error(tmp_path):
    with pytest.raises(sm.ModelNotAvailableError):
        sm.load_bundle(tmp_path / "nope.joblib")


def test_config_thresholds_are_sensible():
    cfg = sm.get_cfg()
    assert 0 < cfg["risk_medium"] < cfg["risk_high"] < 1 and cfg["horizon_days"] > 0
