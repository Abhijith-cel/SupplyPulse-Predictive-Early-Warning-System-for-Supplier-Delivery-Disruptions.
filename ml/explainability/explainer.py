"""
Module 13 - explainable AI for the EXISTING XGBoost models (delay and stockout).

How it works
  * The saved bundle's primary model is a scikit-learn Pipeline: `prep` (ColumnTransformer) -> `clf` (XGBClassifier).
    Rows are transformed with the model's own `prep`, so the SHAP feature names and columns are exactly the ones the
    classifier was trained on. Nothing is re-trained.
  * Contributions are TreeSHAP values from `shap.TreeExplainer(clf)`, in log-odds units. If the `shap` library is not
    installed (or fails on this XGBoost version) the same TreeSHAP values are taken from XGBoost's built-in
    `pred_contribs`; `ShapResult.method` always says which was used.
  * Additivity check: base value + sum of contributions must equal the model's raw margin; the largest error is
    reported in `ShapResult.max_additivity_error` (and tested).
  * One-hot columns (e.g. region_North) are summed back to their original feature (region) for explanations.

Explanations describe what drives the MODEL's prediction. They are not proof of real-world cause and effect, and
all data in this project is synthetic.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
METHOD_SHAP = "shap.TreeExplainer"
METHOD_NATIVE = "XGBoost built-in TreeSHAP (pred_contribs)"


class ExplainabilityError(ValueError):
    """The bundle or the input rows cannot be explained (missing columns, unsupported model, ...)."""


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


# ------------------------------------------------------------------ model access and input matching
def get_pipeline(bundle: dict):
    """(pipeline, input feature names) of the bundle's primary model; raises ExplainabilityError if unsupported."""
    try:
        pipe, features = bundle["models"][bundle["primary"]], list(bundle["features"])
    except (KeyError, TypeError) as e:
        raise ExplainabilityError("The model bundle has no primary model / feature list") from e
    steps = getattr(pipe, "named_steps", {})
    if "prep" not in steps or "clf" not in steps or not hasattr(steps["clf"], "get_booster"):
        raise ExplainabilityError("The primary model is not a 'prep' + XGBoost pipeline, so SHAP trees cannot be used")
    return pipe, features


def transformed_feature_names(pipe) -> list[str]:
    """Names of the columns the classifier sees (same convention as the training code)."""
    return [n.split("__", 1)[1] for n in pipe.named_steps["prep"].get_feature_names_out()]


def to_model_matrix(bundle: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """Rows -> the exact numeric matrix the classifier receives, with one named column per model input."""
    pipe, features = get_pipeline(bundle)
    if frame is None or len(frame) == 0:
        raise ExplainabilityError("There are no rows to explain")
    missing = [c for c in features if c not in frame.columns]
    if missing:
        raise ExplainabilityError(f"The input is missing columns the model needs: {missing}")
    try:
        X = np.asarray(pipe.named_steps["prep"].transform(frame[features]), dtype=float)
    except Exception as e:                                   # incompatible dtypes / unseen structure
        raise ExplainabilityError(f"The input could not be transformed by the model's preprocessing: {e}") from e
    names = transformed_feature_names(pipe)
    if X.ndim != 2 or X.shape[1] != len(names):
        raise ExplainabilityError(f"Transformed input has {X.shape[1] if X.ndim == 2 else '?'} columns but the model has {len(names)}")
    return pd.DataFrame(X, columns=names, index=frame.index)


def original_feature(name: str, features: list[str]) -> str:
    """Map a transformed column (e.g. 'region_North') back to its input feature ('region')."""
    best = None
    for f in features:
        if (name == f or name.startswith(f + "_")) and (best is None or len(f) > len(best)):
            best = f
    return best or name


# ------------------------------------------------------------------ SHAP values
@dataclass
class ShapResult:
    values: pd.DataFrame                 # rows x transformed features, log-odds contributions
    base_value: float                    # expected margin (log-odds)
    X: pd.DataFrame                      # transformed inputs (same shape / columns as values)
    method: str
    margin: np.ndarray                   # model raw output per row
    probability: np.ndarray              # model probability per row
    max_additivity_error: float


def _shap_library_values(clf, X: np.ndarray):
    import shap
    ex = shap.TreeExplainer(clf)
    sv = ex.shap_values(X)
    if isinstance(sv, list):                                  # old multi-output layout: take the positive class
        sv = sv[-1]
    sv = np.asarray(sv, dtype=float)
    if sv.ndim == 3:
        sv = sv[:, :, -1]
    return sv, float(np.ravel(ex.expected_value)[-1])


def _native_values(clf, X: np.ndarray):
    import xgboost as xgb
    booster = clf.get_booster()
    contrib = booster.predict(xgb.DMatrix(X, feature_names=booster.feature_names), pred_contribs=True)
    return np.asarray(contrib[:, :-1], dtype=float), float(contrib[0, -1])


def compute_shap(bundle: dict, frame: pd.DataFrame, prefer_shap_library: bool = True) -> ShapResult:
    pipe, _ = get_pipeline(bundle)
    X = to_model_matrix(bundle, frame)
    clf, arr = pipe.named_steps["clf"], X.to_numpy()
    values = base = None
    method = METHOD_NATIVE
    if prefer_shap_library:
        try:
            values, base = _shap_library_values(clf, arr)
            method = METHOD_SHAP
        except ImportError:
            log.warning("shap is not installed; using XGBoost's built-in TreeSHAP (pip install shap to use shap.TreeExplainer)")
        except Exception as e:
            log.warning("shap.TreeExplainer failed (%s); using XGBoost's built-in TreeSHAP", e)
    if values is None:
        try:
            values, base = _native_values(clf, arr)
        except Exception as e:
            raise ExplainabilityError(f"SHAP values could not be computed for this model: {e}") from e
    if values.shape != arr.shape:
        raise ExplainabilityError(f"SHAP output {values.shape} does not match the input {arr.shape}")
    margin = np.asarray(clf.predict(arr, output_margin=True), dtype=float).ravel()
    err = float(np.max(np.abs(base + values.sum(axis=1) - margin)))
    if err > 1e-2:
        log.warning("SHAP additivity error %.4f is larger than expected", err)
    return ShapResult(pd.DataFrame(values, columns=X.columns, index=X.index), base, X, method, margin,
                      _sigmoid(margin), err)


# ------------------------------------------------------------------ global importance
def aggregate_to_original(values: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Sum contributions of one-hot columns back into their original input feature."""
    mapping = {c: original_feature(c, features) for c in values.columns}
    return values.T.groupby(mapping).sum().T


def global_importance(res: ShapResult, features: list[str], aggregate: bool = True) -> pd.DataFrame:
    """Mean absolute SHAP value per feature (log-odds) and its share of the total."""
    v = aggregate_to_original(res.values, features) if aggregate else res.values
    imp = v.abs().mean().sort_values(ascending=False)
    total = imp.sum()
    return pd.DataFrame({"feature": imp.index, "mean_abs_shap": imp.to_numpy(),
                         "share_pct": (100 * imp / total).to_numpy() if total > 0 else 0.0})


# ------------------------------------------------------------------ individual explanations
@dataclass
class Factor:
    feature: str
    value: object                        # the row's raw input value (None when missing)
    impact: float                        # log-odds contribution (positive raises the predicted risk)
    share_pct: float                     # share of this row's total absolute contribution
    direction: str                       # "raises" or "lowers"
    description: str


@dataclass
class RowExplanation:
    probability: float
    base_probability: float
    margin: float
    base_margin: float
    factors: list[Factor] = field(default_factory=list)      # sorted by absolute impact
    text: str = ""
    method: str = ""


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "not available"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.3g}"
    return str(v)


def describe(kind: str, probability: float, factors: list[Factor], top_k: int = 3) -> str:
    """Plain-language summary: biggest factors that raise and lower the predicted risk."""
    def phrase(f: Factor) -> str:
        return f"{f.description} ({_fmt(f.value)}, {f.share_pct:.0f}% of the model's reasoning)"
    up, down = [f for f in factors if f.direction == "raises"][:top_k], [f for f in factors if f.direction == "lowers"][:top_k]
    s = f"Predicted {kind} probability: {probability:.0%}."
    if not up and not down:
        return s + " No single factor stands out."
    if up:
        s += " Main factors raising the risk: " + "; ".join(phrase(f) for f in up) + "."
    if down:
        s += " Factors lowering it: " + "; ".join(phrase(f) for f in down) + "."
    return s


def explain_rows(bundle: dict, frame: pd.DataFrame, feature_help: dict | None = None, kind: str = "delay",
                 top_k: int = 3, shap_result: ShapResult | None = None) -> list[RowExplanation]:
    """One RowExplanation per row of `frame` (rows must carry the model's input columns)."""
    _, features = get_pipeline(bundle)
    res = shap_result or compute_shap(bundle, frame)
    contrib = aggregate_to_original(res.values, features)
    help_ = feature_help or {}
    out = []
    for i, idx in enumerate(res.values.index):
        c = contrib.iloc[i]
        total = float(c.abs().sum())
        factors = []
        for name in c.abs().sort_values(ascending=False).index:
            impact = float(c[name])
            if impact == 0:
                continue
            raw = frame.loc[idx, name] if name in frame.columns else None
            raw = raw.iloc[0] if isinstance(raw, pd.Series) else raw
            raw = None if raw is None or (not isinstance(raw, str) and pd.isna(raw)) else raw
            factors.append(Factor(name, raw, impact, 100 * abs(impact) / total if total else 0.0,
                                  "raises" if impact > 0 else "lowers", help_.get(name, name.replace("_", " "))))
        prob = float(res.probability[i])
        out.append(RowExplanation(prob, float(_sigmoid(res.base_value)), float(res.margin[i]), res.base_value, factors,
                                  describe(kind, prob, factors, top_k), res.method))
    return out


def factors_frame(exp: RowExplanation) -> pd.DataFrame:
    return pd.DataFrame([{"factor": f.description, "feature": f.feature, "value": _fmt(f.value),
                          "effect": f.direction, "impact (log-odds)": round(f.impact, 4),
                          "share of reasoning %": round(f.share_pct, 1)} for f in exp.factors])
