import numpy as np
import pandas as pd
import pytest

from data.generate_data import generate, save_csv
from ml.delay_prediction import model as dm
from ml.delay_prediction.features import FEATURES, TARGET, add_history_features, build_dataset
from ml.preprocessing import load_processed, run_pipeline

SMALL_GRID = {"max_depth": [1, 2], "n_estimators": [50], "learning_rate": [0.1],
              "min_child_weight": [5], "reg_lambda": [1]}


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    d = tmp_path_factory.mktemp("delay")
    t = generate(n_suppliers=25, n_products=15, n_warehouses=2, start="2024-01-01", end="2025-12-31", seed=5)
    save_csv(t, d / "raw")
    run_pipeline(d / "raw", d / "processed")
    return load_processed(d / "processed")


def test_history_features_never_use_future_deliveries():
    orders = pd.DataFrame({"supplier_id": [1, 1], "order_date": pd.to_datetime(["2025-01-10", "2025-01-20"])})
    delivered = pd.DataFrame({"supplier_id": 1,
                              "actual_delivery_date": pd.to_datetime(["2025-01-05", "2025-01-10", "2025-01-15"]),
                              "delay_days": [0, 5, 0]})      # the 5-day delay lands exactly ON the first order date
    out = add_history_features(orders, delivered, orders, delay_threshold=1, window=10)
    # first order (Jan 10): only the Jan 5 delivery is strictly earlier -> 1 delivery, 0% delayed
    assert out.loc[0, "hist_orders"] == 1 and out.loc[0, "hist_delay_rate"] == 0
    # second order (Jan 20): all three are earlier -> 3 deliveries, 1 delayed
    assert out.loc[1, "hist_orders"] == 3 and out.loc[1, "hist_delay_rate"] == pytest.approx(1 / 3)
    assert out.loc[1, "hist_max_delay"] == 5


def test_first_order_of_a_supplier_has_no_history():
    orders = pd.DataFrame({"supplier_id": [2], "order_date": pd.to_datetime(["2025-01-10"])})
    delivered = pd.DataFrame({"supplier_id": [1], "actual_delivery_date": pd.to_datetime(["2025-01-01"]), "delay_days": [0]})
    out = add_history_features(orders, delivered, orders, 1, 10)
    assert out.loc[0, "hist_orders"] == 0 and np.isnan(out.loc[0, "hist_delay_rate"])


def test_dataset_target_matches_definition_and_excludes_open_orders(tables):
    lab, open_df = build_dataset(tables)
    assert set(lab[TARGET].unique()) <= {0, 1}
    assert ((lab["delay_days"] > 1).astype(int) == lab[TARGET]).all()
    assert (open_df["ship_status"] != "Delivered").all() and not set(lab["po_id"]) & set(open_df["po_id"])


def test_time_split_has_no_overlap_and_embargo(tables):
    lab, _ = build_dataset(tables)
    train, test, info = dm.time_split(lab, 0.25)
    cutoff = pd.Timestamp(info["test_cutoff"])
    assert train["order_date"].max() < cutoff <= test["order_date"].min()
    assert train["actual_delivery_date"].max() < cutoff       # no training label comes from the test period
    assert not set(train["po_id"]) & set(test["po_id"])


def test_cv_folds_train_only_on_the_past(tables):
    lab, _ = build_dataset(tables)
    train, _, _ = dm.time_split(lab, 0.25)
    n = 0
    for fit, val in dm.cv_splits(train, 3):
        n += 1
        assert fit["order_date"].max() < val["order_date"].min()
        assert fit["actual_delivery_date"].max() < val["order_date"].min()
    assert n >= 1


def test_evaluate_exact_values():
    m = dm.evaluate([1, 1, 0, 0, 0], [0.9, 0.2, 0.6, 0.1, 0.1], threshold=0.5)
    assert m["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 1}
    assert m["accuracy"] == pytest.approx(0.6) and m["precision"] == pytest.approx(0.5) and m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5) and 0 < m["roc_auc"] < 1


def test_best_threshold_and_risk_levels():
    y = [0] * 80 + [1] * 20
    p = [0.1] * 80 + [0.7] * 20
    assert 0.1 < dm.best_f1_threshold(y, p) <= 0.7
    assert dm.best_f1_threshold([0, 0, 0], [0.2, 0.3, 0.1]) == 0.5
    lv = {"medium": 0.2, "high": 0.35}
    assert [dm.risk_level(x, lv) for x in (0.05, 0.2, 0.34, 0.35, 0.9)] == ["LOW", "MEDIUM", "MEDIUM", "HIGH", "HIGH"]


def test_training_produces_valid_model_and_predictions(tables, tmp_path, monkeypatch):
    monkeypatch.setattr(dm, "PROCESSED_DIR", tmp_path)
    path = tmp_path / "model.joblib"
    b = dm.train(tables, model_path=path, save=True, param_grid=SMALL_GRID)
    assert path.exists() and (tmp_path / "delay_metrics.json").exists()
    for name in (dm.BASELINE, dm.PRIMARY):          # pipeline integrity, not a performance claim
        m = b["metrics"][name]
        assert 0 <= m["roc_auc"] <= 1 and 0 <= m["brier"] <= 1 and sum(m["confusion_matrix"].values()) == m["test_rows"]
        lo, hi = m["roc_auc_ci95"]
        assert lo <= hi
    assert b["features"] == FEATURES

    loaded = dm.load_bundle(path)
    sup = tables["suppliers"].sort_values("reliability_score")
    worst, best = int(sup.iloc[0]["supplier_id"]), int(sup.iloc[-1]["supplier_id"])
    pid = int(tables["products"]["product_id"].iloc[0])
    lo = dm.predict_delay(best, pid, 100, tables, bundle=loaded)
    hi = dm.predict_delay(worst, pid, 100, tables, bundle=loaded)
    assert 0 <= lo["delay_probability"] <= 1 and lo["risk_level"] in {"LOW", "MEDIUM", "HIGH"}
    assert hi["delay_probability"] > lo["delay_probability"]          # least reliable supplier is riskier
    scored = dm.score_open_orders(tables, loaded)
    assert scored["delay_probability"].between(0, 1).all()


def test_predict_delay_validates_input_and_missing_model(tables, tmp_path):
    with pytest.raises(dm.ModelNotAvailableError):
        dm.load_bundle(tmp_path / "missing.joblib")
    fake = {"models": {}, "primary": "xgboost", "features": FEATURES, "thresholds": {"xgboost": 0.3},
            "risk_levels": {"medium": 0.2, "high": 0.35}, "version": "x"}
    pid = int(tables["products"]["product_id"].iloc[0])
    with pytest.raises(ValueError, match="Unknown supplier_id"):
        dm.predict_delay(9999, pid, 10, tables, bundle=fake)
    with pytest.raises(ValueError, match="Unknown product_id"):
        dm.predict_delay(1, 9999, 10, tables, bundle=fake)
    with pytest.raises(ValueError, match="positive"):
        dm.predict_delay(1, pid, 0, tables, bundle=fake)
    with pytest.raises(ValueError, match="Invalid order_date"):
        dm.predict_delay(1, pid, 10, tables, order_date="not-a-date", bundle=fake)