"""Stockout risk page: which products may run out, model quality, SHAP explanations, and a check for one product."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

from app.core.config import BASE_DIR
from dashboard.components.explain_ui import render_explanations
from dashboard.components.ui_helpers import format_product_label
from ml.preprocessing import load_processed
from dashboard.components.labels import relabel_tables
from ml.stockout_prediction.features import FEATURE_HELP, build_dataset
from ml.stockout_prediction.model import BASELINE, PRIMARY, ModelNotAvailableError, load_bundle, predict_stockout

st.set_page_config(page_title="SupplyPulse - Stockout Risk", page_icon="📦", layout="wide")
from dashboard.components.ui_helpers import load_custom_css
load_custom_css()
from dashboard.components.auth_ui import require_login  # noqa: E402
require_login()
st.title("📦 Stockout Risk Prediction")
st.caption("A machine-learning model estimates the probability that a product's stock will hit zero within the next "
           "few days. Created by `python -m scripts.train_stockout_model`.")

PROCESSED = BASE_DIR / "data" / "processed"


@st.cache_data(show_spinner="Loading data...")
def load():
    t = load_processed()
    metrics = json.loads((BASE_DIR / "models" / "stockout_metrics.json").read_text())
    test = pd.read_csv(PROCESSED / "stockout_test_predictions.csv", parse_dates=["date"])
    current = pd.read_csv(PROCESSED / "current_stockout_scores.csv", parse_dates=["date"])
    return t, metrics, test, current


@st.cache_resource
def bundle():
    return load_bundle()


@st.cache_data(show_spinner="Building stockout features...")
def explain_data(_tables, horizon: int):
    """Latest row of every product-warehouse (to pick from) and a sample of past rows (for the global view),
    with the model's input columns."""
    labelled, current_rows = build_dataset(_tables, horizon)
    return current_rows, labelled.sample(min(1500, len(labelled)), random_state=0)


try:
    tables, metrics, test, current = load()
except (FileNotFoundError, ModuleNotFoundError) as e:
    st.error(f"{e}\n\nRun: python -m scripts.train_stockout_model")
    st.stop()

H = metrics["horizon_days"]
levels = metrics["risk_levels"]
prod = relabel_tables(tables)["products"][["product_id", "product_name", "category"]]   # "PROD-001 — Name (Category)"
scores = current.merge(prod, on="product_id", how="left")
scores["stockout_probability_%"] = (scores["stockout_probability"] * 100).round(1)
as_of = scores["date"].max().date()

tab_now, tab_quality, tab_why, tab_check = st.tabs(["Current risk", "Model quality", "Why was it flagged?",
                                                    "Check a product"])

with tab_now:
    k = st.columns(4)
    k[0].metric("Product-warehouse pairs", f"{len(scores):,}")
    k[1].metric("HIGH stockout risk", int((scores["risk_level"] == "HIGH").sum()))
    k[2].metric("MEDIUM stockout risk", int((scores["risk_level"] == "MEDIUM").sum()))
    k[3].metric("LOW stockout risk", int((scores["risk_level"] == "LOW").sum()))
    c1, c2 = st.columns(2)
    pick_level = c1.multiselect("Risk level", ["HIGH", "MEDIUM", "LOW"], default=["HIGH", "MEDIUM"])
    pick_cat = c2.multiselect("Category", sorted(scores["category"].dropna().unique()))
    mask = pd.Series(True, index=scores.index)
    if pick_level:
        mask &= scores["risk_level"].isin(pick_level)
    if pick_cat:
        mask &= scores["category"].isin(pick_cat)
    view = scores[mask]
    st.dataframe(view[["product_name", "warehouse_id", "category", "stock_level", "reorder_point", "days_of_cover",
                       "open_po_count", "days_to_expected", "stockout_probability_%", "risk_level", "reason"]].round(1),
                 hide_index=True, width="stretch")
    st.caption(f"As of {as_of}. Probability that stock reaches zero within {H} days. MEDIUM when ≥ {levels['medium']:.0%}, "
               f"HIGH when ≥ {levels['high']:.0%} (config/settings.yaml). The 'reason' column uses simple rules; "
               "the 'Why was it flagged?' tab shows model-based SHAP explanations.")
    if len(view):
        top = view.iloc[0]
        st.info(f"Highest risk in this view: {top['product_name']} in warehouse {int(top['warehouse_id'])} → "
                f"{top['risk_level']} ({top['stockout_probability_%']:.1f}%). Reason: {top['reason']}.")

with tab_quality:
    s = metrics["split"]
    st.write(f"The data is split by time: the model learns from {s['train_rows']:,} older product-days and is tested once on "
             f"the newest {s['test_rows']:,} (from {s['test_cutoff']}). A {s['embargo_days']}-day gap separates them because "
             "each label looks that far ahead, so no training label overlaps the test period. Settings were chosen only "
             "with cross-validation inside the training period.")
    rows = []
    for name, label in ((BASELINE, "Logistic Regression (baseline)"), (PRIMARY, "XGBoost (primary)")):
        m = metrics["metrics"][name]
        lo, hi = m["roc_auc_ci95"]
        rows.append({"Model": label, "Accuracy": m["accuracy"], "Precision": m["precision"], "Recall": m["recall"],
                     "F1": m["f1"], "ROC-AUC": m["roc_auc"], "ROC-AUC 95% range": f"{lo:.3f} - {hi:.3f}",
                     "Brier score": m["brier"], "Threshold": m["threshold"]})
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    m = metrics["metrics"][PRIMARY]
    st.warning(f"Accuracy alone is misleading: always predicting 'no stockout' would already be "
               f"{m['majority_class_accuracy']:.1%} accurate. Look at recall, precision and ROC-AUC instead.")
    rb = metrics["rule_baselines_auc"]
    st.write("**Reference points on the same test days (ROC-AUC):** " + "; ".join(f"{k}: {v:.3f}" for k, v in rb.items()) +
             ". A simple 'days of cover' rule is already strong; the model adds supplier and open-order information on top.")

    c1, c2 = st.columns(2)
    cm = m["confusion_matrix"]
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig = go.Figure(go.Heatmap(z=z, x=["Predicted no stockout", "Predicted stockout"],
                               y=["Actually no stockout", "Actually stockout"], text=z, texttemplate="%{text}",
                               colorscale="Blues", showscale=False))
    fig.update_layout(title="Confusion matrix (XGBoost, test days)", template="plotly_white", yaxis_autorange="reversed")
    c1.plotly_chart(fig, width="stretch")
    roc = go.Figure()
    for col, label in (("proba_xgboost", "XGBoost"), ("proba_logistic_regression", "Logistic Regression")):
        fpr, tpr, _ = roc_curve(test["stockout_soon"], test[col])
        roc.add_scatter(x=fpr, y=tpr, mode="lines", name=label)
    roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guessing", line=dict(dash="dash", color="grey"))
    roc.update_layout(title="ROC curve (test days)", template="plotly_white",
                      xaxis_title="False positive rate", yaxis_title="True positive rate")
    c2.plotly_chart(roc, width="stretch")

    lv = pd.DataFrame(m["risk_levels"])
    lv["actual_stockout_rate"] = (lv["actual_stockout_rate"] * 100).round(1)
    lv["avg_predicted"] = (lv["avg_predicted"] * 100).round(1)
    lv.columns = ["Risk level", "Product-days", "Actually ran out %", "Average predicted %"]
    st.subheader("Do the risk levels mean something?")
    st.dataframe(lv, hide_index=True, width="stretch")
    st.caption("If the model works, the share that really ran out should rise from LOW to HIGH.")

    imp = pd.Series(metrics["importance"]).sort_values().reset_index()
    imp.columns = ["feature", "importance"]
    st.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h", template="plotly_white",
                           title="What the XGBoost model relies on most (feature importance)"), width="stretch")
    with st.expander("What do the features mean?"):
        st.table(pd.DataFrame({"feature": list(FEATURE_HELP), "meaning": list(FEATURE_HELP.values())}))
    st.info("All results come from synthetic data and do not predict real-world accuracy. "
            f"Model version: {metrics['version']}.")

with tab_why:
    try:
        cur_rows, reference = explain_data(tables, int(H))
        # Names only are merged in: every other column on cur_rows is a model input and must stay untouched.
        info = cur_rows.merge(prod, on="product_id", how="left")
        info = info.merge(current[["product_id", "warehouse_id", "stockout_probability"]],
                          on=["product_id", "warehouse_id"], how="left")
        in_stock = info["stock_level"] > 0
        n_out = int((~in_stock).sum())
        info = info[in_stock].sort_values("stockout_probability", ascending=False, na_position="last").reset_index(drop=True)
        labels = [f"{r.product_name} - warehouse {int(r.warehouse_id)} - stock {int(r.stock_level)}"
                  for r in info.itertuples()]
        note = (f"{n_out} product-warehouse pair(s) already have zero stock. The model is trained on in-stock days only, "
                "so those are shown as 100% risk on 'Current risk' and are not explained here." if n_out else None)
        render_explanations(bundle=bundle(), kind="stockout", rows=info, labels=labels, reference=reference,
                            feature_help=FEATURE_HELP, key="stockout", noun="product in a warehouse", note=note)
    except ModelNotAvailableError as e:
        st.error(str(e))
    except Exception as e:                     # keep the other tabs working if explanations fail
        st.error(f"Explanations are unavailable: {e}")
        st.caption("If this mentions 'shap', run: python -m pip install shap  (the app falls back to XGBoost's built-in TreeSHAP otherwise).")

with tab_check:
    st.write("Check one product in one warehouse using the saved model and the latest data.")
    c1, c2 = st.columns(2)
    pname = c1.selectbox("Product", prod["product_name"])
    pid = int(prod.loc[prod["product_name"] == pname, "product_id"].iloc[0])
    whs = sorted(tables["inventory"].loc[tables["inventory"]["product_id"] == pid, "warehouse_id"].unique())
    wid = c2.selectbox("Warehouse", whs)
    if st.button("Check stockout risk"):
        try:
            res = predict_stockout(pid, int(wid), tables, bundle())
        except ModelNotAvailableError as e:
            st.error(str(e))
        except ValueError as e:
            st.error(str(e))
        else:
            r = st.columns(3)
            r[0].metric(f"Chance of running out within {res['horizon_days']} days", f"{res['stockout_probability']:.1%}")
            r[1].metric("Risk level", res["risk_level"])
            r[2].metric("Predicted class", "Stockout" if res["predicted_stockout"] else "No stockout",
                        help=f"Class threshold {res['threshold']:.2f}, chosen on validation data")
            st.write(f"**Why:** {res['reason']}. (as of {res['as_of']})")
            st.write("**Current situation used by the model:**")
            st.json({k_: (round(v, 2) if v is not None else "none") for k_, v in res["key_features"].items()})