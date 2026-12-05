"""Streamlit blocks that show Module 13 explanations. Used by the Delay Risk and Stockout Risk pages."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ml.explainability import plots
from ml.explainability.explainer import (ExplainabilityError, compute_shap, explain_rows, factors_frame,
                                         global_importance)


@st.cache_data(show_spinner="Computing SHAP values...")
def _global(_bundle, reference: pd.DataFrame, version: str):
    res = compute_shap(_bundle, reference)
    return res, global_importance(res, list(_bundle["features"]))


def render_explanations(*, bundle: dict, kind: str, rows: pd.DataFrame, labels: list[str], reference: pd.DataFrame,
                        feature_help: dict, key: str, noun: str = "prediction", note: str | None = None) -> None:
    """kind: 'delay' / 'stockout'. rows: model-input rows that can be picked (one label each);
    reference: a sample of rows used for the global view."""
    if rows is None or rows.empty:
        st.info("There are no rows to explain.")
        return
    st.write("SHAP shows how much each input pushed this prediction above or below the model's average prediction. "
             "It explains the model, not real-world cause and effect (the data is synthetic).")
    if note:
        st.caption(note)

    pick = st.selectbox(f"Choose a {noun}", range(len(labels)), format_func=lambda i: labels[i], key=f"{key}_pick")
    try:
        one = rows.iloc[[pick]]
        res = compute_shap(bundle, one)
        exp = explain_rows(bundle, one, feature_help, kind, shap_result=res)[0]
    except ExplainabilityError as e:
        st.error(f"This {noun} cannot be explained: {e}")
        return
    c = st.columns(3)
    c[0].metric(f"Predicted {kind} probability", f"{exp.probability:.1%}")
    c[1].metric("Average prediction of the model", f"{exp.base_probability:.1%}")
    c[2].metric("Method", "SHAP TreeExplainer" if res.method.startswith("shap") else "XGBoost TreeSHAP",
                help=res.method)
    st.info(exp.text)
    st.plotly_chart(plots.fig_waterfall(exp, kind), width="stretch")
    st.dataframe(factors_frame(exp), hide_index=True, width="stretch")

    with st.expander("What drives the model overall (global importance and SHAP summary)"):
        try:
            gres, gimp = _global(bundle, reference, str(bundle.get("version")))
        except ExplainabilityError as e:
            st.error(str(e))
            return
        c1, c2 = st.columns(2)
        c1.plotly_chart(plots.fig_importance(gres, list(bundle["features"])), width="stretch")
        c2.dataframe(gimp.assign(mean_abs_shap=gimp["mean_abs_shap"].round(4), share_pct=gimp["share_pct"].round(1)),
                     hide_index=True, width="stretch")
        st.plotly_chart(plots.fig_summary(gres), width="stretch")
        st.caption(f"Computed on {len(reference):,} rows. Max additivity error {gres.max_additivity_error:.1e} "
                   "(SHAP values add up to the model output).")
