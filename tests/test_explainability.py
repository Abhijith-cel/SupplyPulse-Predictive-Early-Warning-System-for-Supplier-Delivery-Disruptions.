"""Module 13 tests.
Part A  - logic that needs no XGBoost (fake pipelines): input validation, aggregation, wording.
Part B  - real XGBoost pipeline on synthetic data: additivity, feature names, dimensions, SHAP-library vs built-in values.
Part C  - the project's saved delay / stockout bundles (skipped when the model files or processed data are missing)."""
import numpy as np
import pandas as pd
import pytest

from ml.explainability.explainer import (METHOD_NATIVE, METHOD_SHAP, ExplainabilityError, ShapResult, aggregate_to_original,
                                         compute_shap, describe, explain_rows, factors_frame, get_pipeline,
                                         global_importance, original_feature, to_model_matrix)

FEATURES = ["a", "b", "c", "region"]


# ================================================================ part A
class _Prep:
    def get_feature_names_out(self):
        return np.array(["num__a", "num__b", "num__c", "cat__region_N", "cat__region_S"])

    def transform(self, df):
        return np.column_stack([df["a"], df["b"], df["c"], df["region"] == "N", df["region"] == "S"]).astype(float)


class _Clf:
    def get_booster(self):
        return None


class _Pipe:
    named_steps = {"prep": _Prep(), "clf": _Clf()}


BUNDLE = {"models": {"xgboost": _Pipe()}, "primary": "xgboost", "features": FEATURES}


def frame(n=3):
    return pd.DataFrame({"a": np.arange(n, dtype=float), "b": 1.0, "c": [np.nan] + [2.0] * (n - 1),
                         "region": ["N", "S", "N"][:n]})


def test_original_feature_maps_one_hot_columns_back():
    assert original_feature("region_N", FEATURES) == "region"
    assert original_feature("a", FEATURES) == "a"
    assert original_feature("unknown_col", FEATURES) == "unknown_col"
    assert original_feature("hist_delay_rate", ["hist_delay", "hist_delay_rate"]) == "hist_delay_rate"   # longest match wins


def test_model_matrix_has_one_named_column_per_model_input():
    X = to_model_matrix(BUNDLE, frame())
    assert list(X.columns) == ["a", "b", "c", "region_N", "region_S"] and X.shape == (3, 5)
    assert np.isnan(X.loc[0, "c"]) and X["region_N"].tolist() == [1.0, 0.0, 1.0]


def test_missing_input_columns_are_reported():
    with pytest.raises(ExplainabilityError, match="missing columns"):
        to_model_matrix(BUNDLE, frame().drop(columns=["b", "region"]))


def test_empty_input_is_rejected():
    with pytest.raises(ExplainabilityError, match="no rows"):
        to_model_matrix(BUNDLE, frame().iloc[0:0])


def test_incompatible_input_types_are_reported():
    bad = frame().assign(a=["x", "y", "z"])
    with pytest.raises(ExplainabilityError, match="could not be transformed"):
        to_model_matrix(BUNDLE, bad)


def test_non_xgboost_or_malformed_bundles_are_rejected():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    lr = Pipeline([("prep", "passthrough"), ("clf", LogisticRegression())])
    with pytest.raises(ExplainabilityError, match="XGBoost"):
        get_pipeline({"models": {"m": lr}, "primary": "m", "features": FEATURES})
    with pytest.raises(ExplainabilityError):
        get_pipeline({})
    with pytest.raises(ExplainabilityError):
        get_pipeline(None)


def _result(values, probs=(0.85,)):
    cols = ["a", "b", "c", "region_N", "region_S"]
    v = pd.DataFrame(values, columns=cols)
    base = -1.0
    margin = base + v.sum(axis=1).to_numpy()
    return ShapResult(v, base, to_model_matrix(BUNDLE, frame(len(v))), METHOD_SHAP, margin, 1 / (1 + np.exp(-margin)), 0.0)


def test_aggregation_sums_one_hot_contributions():
    res = _result([[0.5, 0.0, -0.2, 0.3, 0.1]])
    agg = aggregate_to_original(res.values, FEATURES)
    assert agg.loc[0, "region"] == pytest.approx(0.4) and set(agg.columns) == set(FEATURES)


def test_global_importance_shares_sum_to_100_and_are_sorted():
    res = _result([[0.5, 0.0, -0.2, 0.3, 0.1], [-0.7, 0.1, 0.2, 0.0, 0.0]])
    g = global_importance(res, FEATURES)
    assert g["share_pct"].sum() == pytest.approx(100) and g["mean_abs_shap"].is_monotonic_decreasing
    assert g.iloc[0]["feature"] == "a"


def test_explanation_wording_directions_and_values():
    res = _result([[1.2, 0.0, -0.4, 0.3, 0.0]])
    (e,) = explain_rows(BUNDLE, frame(1).assign(a=3.0, c=2.0), {"a": "supplier's historical delay rate", "c": "average lead time"},
                        kind="delay", shap_result=res)
    assert [f.feature for f in e.factors] == ["a", "c", "region"]            # sorted by absolute impact, zeros dropped
    assert e.factors[0].direction == "raises" and e.factors[1].direction == "lowers"
    assert sum(f.share_pct for f in e.factors) == pytest.approx(100)
    assert "Predicted delay probability" in e.text and "supplier's historical delay rate" in e.text
    assert "Main factors raising the risk" in e.text and "Factors lowering it" in e.text
    assert e.factors[0].value == 3.0 and e.method == METHOD_SHAP
    assert factors_frame(e).shape[0] == 3


def test_missing_value_is_described_as_not_available():
    res = _result([[0.0, 0.0, 0.9, 0.0, 0.0]])
    (e,) = explain_rows(BUNDLE, frame(1), {"c": "average lead time"}, shap_result=res)
    assert e.factors[0].value is None and "not available" in e.text


def test_no_factors_message():
    assert "No single factor stands out" in describe("stockout", 0.1, [])


# ================================================================ part B (needs xgboost)
@pytest.fixture(scope="module")
def trained():
    xgb = pytest.importorskip("xgboost")
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    rng = np.random.default_rng(0)
    n = 900
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.normal(size=n),
                       "region": rng.choice(["N", "S", "E"], n)})
    df.loc[rng.random(n) < 0.1, "c"] = np.nan
    y = ((2.0 * df["a"] + 0.5 * (df["region"] == "N") + rng.normal(scale=0.5, size=n)) > 0).astype(int)
    prep = ColumnTransformer([("num", "passthrough", ["a", "b", "c"]), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["region"])])
    pipe = Pipeline([("prep", prep), ("clf", xgb.XGBClassifier(n_estimators=60, max_depth=3, learning_rate=0.1, random_state=0, n_jobs=1))])
    pipe.fit(df[FEATURES], y)
    return {"models": {"xgboost": pipe}, "primary": "xgboost", "features": FEATURES}, df


def test_shap_values_add_up_to_the_model_output(trained):
    bundle, df = trained
    res = compute_shap(bundle, df.head(200))
    assert res.max_additivity_error < 1e-3
    proba = bundle["models"]["xgboost"].predict_proba(df.head(200)[FEATURES])[:, 1]
    assert np.allclose(res.probability, proba, atol=1e-4)


def test_feature_names_and_dimensions_match_the_model(trained):
    bundle, df = trained
    res = compute_shap(bundle, df.head(50))
    pipe = bundle["models"]["xgboost"]
    expected = [n.split("__", 1)[1] for n in pipe.named_steps["prep"].get_feature_names_out()]
    assert list(res.values.columns) == expected == list(res.X.columns)
    assert res.values.shape == (50, len(expected)) == res.X.shape
    assert pipe.named_steps["clf"].n_features_in_ == len(expected)
    assert res.method in (METHOD_SHAP, METHOD_NATIVE)


def test_global_importance_finds_the_driving_feature(trained):
    bundle, df = trained
    g = global_importance(compute_shap(bundle, df.head(400)), FEATURES)
    assert g.iloc[0]["feature"] == "a" and set(g["feature"]) == set(FEATURES)


def test_individual_explanation_matches_model_probability(trained):
    bundle, df = trained
    rows = df.head(5)
    exps = explain_rows(bundle, rows, {"a": "driver a"}, kind="delay")
    proba = bundle["models"]["xgboost"].predict_proba(rows[FEATURES])[:, 1]
    assert len(exps) == 5 and np.allclose([e.probability for e in exps], proba, atol=1e-4)
    for e, (_, r) in zip(exps, rows.iterrows()):
        fa = next(f for f in e.factors if f.feature == "a")
        if abs(r["a"]) > 0.7:                                  # clearly above / below average: effect must point the same way
            assert (fa.direction == "raises") == (r["a"] > 0)


def test_missing_values_are_handled(trained):
    bundle, df = trained
    row = df.head(1).assign(c=np.nan, b=np.nan)
    res = compute_shap(bundle, row)
    assert np.isfinite(res.values.to_numpy()).all() and res.max_additivity_error < 1e-3


def test_unseen_category_is_handled(trained):
    bundle, df = trained
    res = compute_shap(bundle, df.head(3).assign(region="UNSEEN"))
    assert np.isfinite(res.values.to_numpy()).all()


def test_shap_library_and_builtin_treeshap_agree(trained):
    pytest.importorskip("shap")
    bundle, df = trained
    lib = compute_shap(bundle, df.head(100), prefer_shap_library=True)
    nat = compute_shap(bundle, df.head(100), prefer_shap_library=False)
    assert nat.method == METHOD_NATIVE
    if lib.method == METHOD_SHAP:
        assert np.allclose(lib.values.to_numpy(), nat.values.to_numpy(), atol=1e-3)


def test_charts_build_when_plotly_available(trained):
    pytest.importorskip("plotly")
    from ml.explainability import plots
    bundle, df = trained
    res = compute_shap(bundle, df.head(100))
    (e,) = explain_rows(bundle, df.head(1), shap_result=compute_shap(bundle, df.head(1)))
    assert len(plots.fig_waterfall(e).data) == 1 and len(plots.fig_summary(res).data) >= 1 and len(plots.fig_importance(res, FEATURES).data) == 1


# ================================================================ part C: the project's real bundles
def _real(kind):
    pytest.importorskip("xgboost")
    from app.core.config import BASE_DIR
    path = BASE_DIR / ("models/delay_prediction_model.joblib" if kind == "delay" else "models/stockout_prediction_model.joblib")
    if not path.exists() or not (BASE_DIR / "data" / "processed").exists():
        pytest.skip("trained model or processed data not available")
    from ml.preprocessing import load_processed
    tables = load_processed()
    if kind == "delay":
        from ml.delay_prediction.model import load_bundle
        from ml.delay_prediction.features import build_dataset
        bundle = load_bundle()
        return bundle, build_dataset(tables)
    from ml.stockout_prediction.model import load_bundle
    from ml.stockout_prediction.features import build_dataset
    bundle = load_bundle()
    return bundle, build_dataset(tables, bundle.get("horizon_days"))


@pytest.mark.parametrize("kind", ["delay", "stockout"])
def test_real_bundle_explanations_are_consistent(kind):
    bundle, (labelled, current) = _real(kind)
    feats = bundle["features"]
    res = compute_shap(bundle, current)
    assert res.max_additivity_error < 1e-3 and res.values.shape[0] == len(current)
    proba = bundle["models"][bundle["primary"]].predict_proba(current[feats])[:, 1]
    assert np.allclose(res.probability, proba, atol=1e-4)
    g = global_importance(compute_shap(bundle, labelled.sample(min(500, len(labelled)), random_state=0)), feats)
    assert g["share_pct"].sum() == pytest.approx(100) and set(g["feature"]) <= set(feats)
    e = explain_rows(bundle, current.head(3), kind=kind)
    assert len(e) == 3 and all(x.text.startswith(f"Predicted {kind} probability") for x in e)
