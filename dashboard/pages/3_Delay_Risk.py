"""Supplier delay prediction page: risk of open shipments, model quality, and a live predictor."""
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
from ml.delay_prediction.model import BASELINE, PRIMARY, ModelNotAvailableError, load_bundle, predict_delay
from ml.preprocessing import load_processed

st.set_page_config(page_title="SupplyPulse - Delay Risk", page_icon="🚚", layout="wide")
st.title("🚚 Supplier Delay Prediction")
st.caption("A machine-learning model estimates the probability that an order will arrive late. "
           "Created by `python -m scripts.train_delay_model`.")

PROCESSED = BASE_DIR / "data" / "processed"


@st.cache_data(show_spinner="Loading data...")
def load():
    t = load_processed()
    metrics = json.loads((BASE_DIR / "models" / "delay_metrics.json").read_text())
    test = pd.read_csv(PROCESSED / "delay_test_predictions.csv", parse_dates=["order_date"])
    open_scores = pd.read_csv(PROCESSED / "open_order_delay_scores.csv", parse_dates=["order_date", "expected_delivery"])
    return t, metrics, test, open_scores


@st.cache_resource
def bundle():
    return load_bundle()


try:
    tables, metrics, test, open_scores = load()
except (FileNotFoundError, ModuleNotFoundError) as e:
    st.error(f"{e}\n\nRun: python -m scripts.train_delay_model")
    st.stop()

sup = tables["suppliers"][["supplier_id", "supplier_name", "region"]]
prod = tables["products"][["product_id", "product_name"]]
scores = open_scores.merge(sup, on="supplier_id", how="left").merge(prod, on="product_id", how="left")
scores["delay_probability_%"] = (scores["delay_probability"] * 100).round(1)
levels = metrics["risk_levels"]

tab_open, tab_quality, tab_predict = st.tabs(["Open shipments", "Model quality", "Predict a new order"])

with tab_open:
    k = st.columns(4)
    k[0].metric("Open orders scored", f"{len(scores):,}")
    k[1].metric("HIGH delay risk", int((scores["risk_level"] == "HIGH").sum()))
    k[2].metric("MEDIUM delay risk", int((scores["risk_level"] == "MEDIUM").sum()))
    k[3].metric("LOW delay risk", int((scores["risk_level"] == "LOW").sum()))
    c1, c2 = st.columns(2)
    pick_level = c1.multiselect("Risk level", ["HIGH", "MEDIUM", "LOW"], default=["HIGH", "MEDIUM"])
    pick_sup = c2.multiselect("Supplier", sorted(scores["supplier_name"].dropna().unique()))
    mask = pd.Series(True, index=scores.index)
    if pick_level:
        mask &= scores["risk_level"].isin(pick_level)
    if pick_sup:
        mask &= scores["supplier_name"].isin(pick_sup)
    view = scores[mask]
    st.dataframe(view[["po_id", "supplier_name", "region", "product_name", "order_date", "expected_delivery",
                       "quantity", "delay_probability_%", "risk_level"]],
                 hide_index=True, width="stretch")
    st.caption(f"Risk levels come from config/settings.yaml: MEDIUM when probability ≥ {levels['medium']:.0%}, "
               f"HIGH when ≥ {levels['high']:.0%}. Probabilities use only information known on each order's date.")
    if len(view):
        top = view.iloc[0]
        st.info(f"Highest risk in this view: order #{int(top['po_id'])} from {top['supplier_name']} → "
                f"{top['risk_level']} delay risk ({top['delay_probability_%']:.1f}%).")

with tab_quality:
    s = metrics["split"]
    st.write(f"The data is split by time: the model learns from {s['train_rows']:,} older orders and is tested once on the "
             f"newest {s['test_rows']:,} orders (from {s['test_cutoff']}). Settings were chosen only with cross-validation "
             f"inside the training period, so the test result is not tuned.")
    rows = []
    for name, label in ((BASELINE, "Logistic Regression (baseline)"), (PRIMARY, "XGBoost (primary)")):
        m = metrics["metrics"][name]
        lo, hi = m["roc_auc_ci95"]
        rows.append({"Model": label, "Accuracy": m["accuracy"], "Precision": m["precision"], "Recall": m["recall"],
                     "F1": m["f1"], "ROC-AUC": m["roc_auc"], "ROC-AUC 95% range": f"{lo:.3f} - {hi:.3f}",
                     "Brier score": m["brier"], "Threshold": m["threshold"]})
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    m = metrics["metrics"][PRIMARY]
    st.warning(f"Accuracy alone is misleading: always predicting 'on time' would already be "
               f"{m['majority_class_accuracy']:.1%} accurate. Look at recall, precision and ROC-AUC instead.")
    rb = metrics["rule_baselines_auc"]
    st.write("**Reference points on the same test orders (ROC-AUC):** " +
             "; ".join(f"{k}: {v:.3f}" for k, v in rb.items()) +
             ". In this synthetic dataset a supplier's delay chance depends on its reliability, so a simple ranking by "
             "reliability is already close to the best possible result and extra features add little.")

    c1, c2 = st.columns(2)
    cm = m["confusion_matrix"]
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig = go.Figure(go.Heatmap(z=z, x=["Predicted on time", "Predicted delayed"], y=["Actually on time", "Actually delayed"],
                               text=z, texttemplate="%{text}", colorscale="Blues", showscale=False))
    fig.update_layout(title="Confusion matrix (XGBoost, test orders)", template="plotly_white", yaxis_autorange="reversed")
    c1.plotly_chart(fig, width="stretch")
    roc = go.Figure()
    for col, label in (("proba_xgboost", "XGBoost"), ("proba_logistic_regression", "Logistic Regression")):
        fpr, tpr, _ = roc_curve(test["is_delayed"], test[col])
        roc.add_scatter(x=fpr, y=tpr, mode="lines", name=label)
    roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guessing", line=dict(dash="dash", color="grey"))
    roc.update_layout(title="ROC curve (test orders)", template="plotly_white",
                      xaxis_title="False positive rate", yaxis_title="True positive rate")
    c2.plotly_chart(roc, width="stretch")

    lv = pd.DataFrame(m["risk_levels"])
    lv["actual_delay_rate"] = (lv["actual_delay_rate"] * 100).round(1)
    lv["avg_predicted"] = (lv["avg_predicted"] * 100).round(1)
    lv.columns = ["Risk level", "Orders", "Actually delayed %", "Average predicted %"]
    st.subheader("Do the risk levels mean something?")
    st.dataframe(lv, hide_index=True, width="stretch")
    st.caption("If the model works, the share of orders that were really delayed should rise from LOW to HIGH.")

    imp = pd.Series(metrics["importance"]).sort_values().reset_index()
    imp.columns = ["feature", "importance"]
    st.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h", template="plotly_white",
                           title="What the XGBoost model relies on most (feature importance)"), width="stretch")
    st.caption("Feature importance shows what the model uses, not why a single order was flagged. "
               "Per-order explanations with SHAP come in a later module.")
    st.info("All results come from synthetic data and do not predict real-world accuracy. "
            f"Model version: {metrics['version']}.")

with tab_predict:
    st.write("Estimate the delay risk of a new order using the saved model and the order history before the chosen date.")
    c1, c2, c3 = st.columns(3)
    sname = c1.selectbox("Supplier", sup["supplier_name"])
    pname = c2.selectbox("Product", prod["product_name"])
    qty = c3.number_input("Quantity", min_value=1, value=200, step=10)
    d1, d2 = st.columns(2)
    default_date = (tables["shipments"]["dispatch_date"].max() + pd.Timedelta(days=1)).date()
    odate = d1.date_input("Order date", value=default_date)
    lead = d2.number_input("Promised lead time (days, 0 = supplier's average)", min_value=0, value=0, step=1)
    if st.button("Predict delay risk"):
        try:
            res = predict_delay(int(sup.loc[sup["supplier_name"] == sname, "supplier_id"].iloc[0]),
                                int(prod.loc[prod["product_name"] == pname, "product_id"].iloc[0]),
                                int(qty), tables, order_date=str(odate),
                                expected_lead_days=int(lead) or None, bundle=bundle())
        except ModelNotAvailableError as e:
            st.error(str(e))
        except ValueError as e:
            st.error(str(e))
        else:
            r = st.columns(3)
            r[0].metric("Delay probability", f"{res['delay_probability']:.1%}")
            r[1].metric("Risk level", res["risk_level"])
            r[2].metric("Predicted class", "Delayed" if res["predicted_class"] else "On time",
                        help=f"Class threshold {res['threshold']:.2f}, chosen on validation data")
            kf = res["key_features"]
            st.write("**Supplier history used (before the order date):**")
            st.json({k: (round(v, 3) if v is not None else "no history yet") for k, v in kf.items()})