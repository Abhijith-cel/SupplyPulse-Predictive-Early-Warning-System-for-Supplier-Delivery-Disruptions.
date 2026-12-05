"""SupplyPulse landing page.  Run:  python -m streamlit run dashboard/Home.py

Sign-in is intentionally NOT handled here (a separate login page will do it).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

st.set_page_config(
    page_title="SupplyPulse",
    page_icon=":material/inventory_2:",
    layout="wide",
)

from dashboard.components.ui_helpers import (  # noqa: E402
    format_product_label,
    format_supplier_label,
    load_custom_css,
    render_badge,
    render_global_search,
    role_access_matrix,
)

load_custom_css()

from dashboard.components.auth_ui import require_login  # noqa: E402

_user = require_login()   # shows the sign-in screen (personas + role matrix) until signed in


# ── Data / model loaders ─────────────────────────────────────────────────────
@st.cache_data(show_spinner=False, ttl=300)
def _load_tables():
    from ml.preprocessing import load_processed
    return load_processed()


@st.cache_data(show_spinner=False)
def _load_metrics():
    from app.core.config import BASE_DIR
    out = {}
    for key, fname in (("delay", "delay_metrics.json"), ("stockout", "stockout_metrics.json")):
        p = Path(BASE_DIR) / "models" / fname
        out[key] = json.loads(p.read_text()) if p.exists() else None
    return out


@st.cache_resource(show_spinner=False)
def _delay_bundle():
    from ml.delay_prediction.model import load_bundle
    return load_bundle()


@st.cache_resource(show_spinner=False)
def _stockout_bundle():
    from ml.stockout_prediction.model import load_bundle
    return load_bundle()


try:
    tables = _load_tables()
    _tables_err = None
except Exception as exc:  # show the reason instead of failing silently
    tables, _tables_err = {}, exc


# ── Small helpers ────────────────────────────────────────────────────────────
def _card(label: str, value: str, sub: str = "", accent: str = "") -> str:
    sub_html = f'<div class="metric-delta">{sub}</div>' if sub else ""
    cls = f"metric-card {accent}".strip()
    return (
        f'<div class="{cls}"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>{sub_html}</div>'
    )


def _pick_metrics(blob):
    """Return the XGBoost metric dict from either file layout, or {}."""
    if not isinstance(blob, dict):
        return {}
    for path in (("metrics", "xgboost"), ("xgboost",), ("metrics",)):
        cur = blob
        for k in path:
            cur = cur.get(k) if isinstance(cur, dict) else None
        if isinstance(cur, dict):
            return cur
    return blob


def _fmt(v, pct=True):
    if v is None:
        return "n/a"
    try:
        return f"{float(v):.1%}" if pct else f"{float(v):.3f}"
    except (TypeError, ValueError):
        return "n/a"


def _metric_row(title: str, badge_text: str, m: dict) -> None:
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(f"**{title}**")
        st.badge(badge_text, icon=":material/check_circle:", color="green")
    items = [
        ("Accuracy", "accuracy", True, "accent-green"),
        ("ROC-AUC", "roc_auc", False, "accent-green"),
        ("F1-Score", "f1", True, ""),
        ("Precision", "precision", True, ""),
        ("Recall", "recall", True, ""),
    ]
    cols = st.columns(len(items))
    for col, (label, key, pct, accent) in zip(cols, items):
        col.html(_card(label, _fmt(m.get(key), pct), accent=accent))
    missing = [lbl for lbl, k, _, _ in items if m.get(k) is None]
    if missing:
        st.caption(f"Not in the metrics file: {', '.join(missing)} (shown as n/a, not 0).")


def _composite_level(score: float) -> str:
    """Level bands from config/settings.yaml `risk_levels` (defaults 30 / 60 / 80)."""
    t_med, t_high, t_crit = 30, 60, 80
    try:
        from app.core.config import get_business_config
        lv = get_business_config().get("risk_levels", {})
        t_med, t_high, t_crit = (
            lv.get("medium", t_med),
            lv.get("high", t_high),
            lv.get("critical", t_crit),
        )
    except Exception:
        pass
    return (
        "LOW" if score < t_med
        else "MEDIUM" if score < t_high
        else "HIGH" if score < t_crit
        else "CRITICAL"
    )



# ── Explanations (SHAP) and recommendations (engine) ─────────────────────────
@st.cache_resource(show_spinner=False)
def _relabelled_tables():
    """Copy of the tables whose supplier_name / product_name hold '<ID> — <Name> (<Region/Category>)'."""
    from dashboard.components.labels import relabel_tables
    return relabel_tables(_load_tables())


@st.cache_resource(show_spinner="Scoring stockout risk...")
def _stockout_state():
    """Current score, model-input row and SHAP explanation for every product-warehouse (computed once)."""
    from ml.explainability.explainer import compute_shap, explain_rows
    from ml.stockout_prediction.features import FEATURE_HELP, build_dataset
    from ml.stockout_prediction.model import score_current

    bundle = _stockout_bundle()
    t = _load_tables()
    _, current = build_dataset(t, bundle.get("horizon_days"))
    current = current.reset_index(drop=True)
    scores = score_current(t, bundle)
    try:
        exps = explain_rows(bundle, current, FEATURE_HELP, "stockout", 3, compute_shap(bundle, current))
        err = None
    except Exception as exc:  # explanation is optional; the prediction still works
        exps, err = None, exc
    return current, scores, exps, err


def _delay_row(supplier_id: int, product_id: int, qty: int, lead_days: int | None):
    """The exact model-input row that predict_delay builds for a new order (same code path)."""
    import pandas as pd
    from ml.delay_prediction.features import build_features

    sup = tables["suppliers"]
    od = tables["shipments"]["dispatch_date"].max() + pd.Timedelta(days=1)
    lead = int(lead_days) if lead_days else int(round(float(
        sup.loc[sup["supplier_id"] == supplier_id, "avg_lead_time"].iloc[0])))
    order = pd.DataFrame({"supplier_id": [supplier_id], "product_id": [product_id], "order_date": [od],
                          "expected_delivery": [od + pd.Timedelta(days=lead)], "quantity": [qty]})
    return build_features(tables, orders=order), od, lead


def _fmt_val(v) -> str:
    if v is None:
        return "not available"
    if isinstance(v, str):
        return v
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{int(f):,}" if f == int(f) else f"{f:.3g}"


def _render_reasons(exp, key: str) -> None:
    """Top reasons raising the risk (plain words) and the full SHAP chart under an expander."""
    if exp is None:
        st.caption("Explanation not available for this prediction.")
        return
    up = [f for f in exp.factors if f.direction == "raises"][:3]
    st.markdown("**Top reasons for this score**")
    if not up:
        st.caption("No single factor pushes the risk up; the model sees this as routine.")
    for f in up:
        st.markdown(
            f"- **{f.description.capitalize()}**: {_fmt_val(f.value)} "
            f"<span style='color:#64748b'>({f.share_pct:.0f}% of the model's reasoning)</span>",
            unsafe_allow_html=True,
        )
    with st.expander("See all factors (SHAP)", icon=":material/insights:"):
        import plotly.graph_objects as go
        top = exp.factors[:8][::-1]
        fig = go.Figure(go.Bar(
            x=[f.impact for f in top],
            y=[f"{f.description} = {_fmt_val(f.value)}" for f in top],
            orientation="h",
            marker_color=["#dc2626" if f.impact > 0 else "#16a34a" for f in top],
        ))
        fig.update_layout(height=320, margin=dict(l=0, r=10, t=10, b=0),
                          xaxis_title="Effect on risk (log-odds). Red raises it, green lowers it.",
                          yaxis_title=None)
        st.plotly_chart(fig, width="stretch", key=f"sim_shap_{key}")
        st.caption(f"Method: {exp.method}. Explains the model's prediction, not real-world cause. "
                   "Data is synthetic.")


def _render_actions(recs: list, none_msg: str, fix: tuple | None = None) -> None:
    """Recommended actions from the real recommendation engine."""
    if not recs:
        st.success(none_msg, title="Recommended action", icon=":material/check_circle:")
        return
    for r in recs[:3]:
        kind = r.kind.replace("_", " ").title()
        text = r.action.replace(*fix) if fix else r.action   # a what-if order has no PO number yet
        if r.quantity:
            text += f"  \n**Quantity:** {r.quantity:,} units"
        fn = st.error if r.priority == "CRITICAL" else st.warning
        fn(text, title=f"{kind} ({r.priority.title()} priority)",
           icon=":material/warning:" if r.priority == "CRITICAL" else ":material/schedule:")
    if len(recs) > 3:
        st.caption(f"{len(recs) - 3} more action(s) on the Early Warnings page.")


def _level_cards(prob: float, label: str, model_level: str) -> None:
    score = prob * 100
    band = _composite_level(score)
    accent = "accent-green" if model_level == "LOW" else "accent-amber" if model_level == "MEDIUM" else "accent-red"
    r1, r2, r3 = st.columns(3)
    r1.html(_card(label, f"{prob:.1%}", accent=accent))
    r2.html(_card("Risk score (0–100)", f"{score:.0f}", sub=f"Score band: {band.title()}", accent=accent))
    r3.html(_card("Model risk level", render_badge(model_level), accent=accent))
    st.progress(min(max(prob, 0.0), 1.0), text=f"Risk intensity: {score:.0f} / 100")


def _options(df, id_col, name_col, extra_col, fmt):
    if df is None or df.empty:
        return {}
    return {
        fmt(r[id_col], r.get(name_col, r[id_col]), r.get(extra_col, "")): r[id_col]
        for _, r in df.iterrows()
    }


def _as_wh(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return v


# ── 1. Hero Banner ───────────────────────────────────────────────────────────
_status_label = "Live Risk Engine Ready" if _tables_err is None else "Setup Required"
st.html(
    f"""
    <div class="hero-banner">
      <div class="hero-content">
        <div class="hero-eyebrow">Supply Chain Intelligence</div>
        <h1 class="hero-title">SupplyPulse</h1>
        <p class="hero-subtitle">
          Early-warning system for supplier delivery delays, inventory stockout risk,
          and end-to-end supply chain resilience.
        </p>
      </div>
      <div class="hero-status-pill">
        <span class="hero-dot"></span>
        <span>{_status_label}</span>
      </div>
    </div>
    """
)

if _tables_err is not None:
    st.warning(
        f"Processed data could not be loaded ({_tables_err}). Run: `python -m scripts.run_preprocessing`",
        title="Data not loaded",
        icon=":material/database:",
    )
elif tables:
    sup_df = tables.get("suppliers")
    prod_df = tables.get("products")
    po_df = tables.get("purchase_orders")
    inv_df = tables.get("inventory")
    wh_count = int(inv_df["warehouse_id"].nunique()) if inv_df is not None and not inv_df.empty else 0
    with st.container(horizontal=True):
        st.badge(f"{len(sup_df):,} Suppliers" if sup_df is not None else "0 Suppliers", icon=":material/local_shipping:", color="blue")
        st.badge(f"{len(prod_df):,} Products" if prod_df is not None else "0 Products", icon=":material/inventory_2:", color="blue")
        st.badge(f"{len(po_df):,} Purchase orders" if po_df is not None else "0 Orders", icon=":material/receipt_long:", color="green")
        st.badge(f"{wh_count:,} Warehouses", icon=":material/warehouse:", color="violet")


# ── 2. Instant Risk Simulator (above the fold) ───────────────────────────────
st.subheader(":material/bolt: Instant risk simulator")
st.caption("Pick a supplier or product, get the model's risk, the main reasons behind it, and what to do next.")
with st.container(border=True):
    tab_delay, tab_stock = st.tabs([
        ":material/local_shipping: Check order delay risk",
        ":material/inventory_2: Check product stockout risk",
    ])

    # --- Delay ---
    with tab_delay:
        sup_opts = _options(tables.get("suppliers"), "supplier_id", "supplier_name", "region", format_supplier_label)
        prod_opts = _options(tables.get("products"), "product_id", "product_name", "category", format_product_label)
        if not sup_opts or not prod_opts:
            st.info("No supplier or product data loaded.")
        else:
            c1, c2 = st.columns(2)
            sup_label = c1.selectbox("Supplier", list(sup_opts), key="sim_d_sup")
            prod_label = c1.selectbox("Product", list(prod_opts), key="sim_d_prod")
            qty = c2.number_input("Order quantity", min_value=1, value=100, step=10, key="sim_d_qty")
            lead = c2.number_input("Expected lead time (days, 0 = supplier average)",
                                   min_value=0, value=0, step=1, key="sim_d_lead")
            if st.button("Predict delay risk", type="primary", icon=":material/play_arrow:", width="stretch", key="sim_d_btn"):
                try:
                    from ml.delay_prediction.features import FEATURE_HELP
                    from ml.delay_prediction.model import predict_delay
                    from ml.explainability.explainer import explain_rows
                    from ml.recommendations.engine import generate_recommendations
                    import pandas as pd

                    sid, pid = int(sup_opts[sup_label]), int(prod_opts[prod_label])
                    bundle = _delay_bundle()
                    res = predict_delay(sid, pid, int(qty), tables,
                                        expected_lead_days=int(lead) if lead > 0 else None, bundle=bundle)
                    prob, level = float(res["delay_probability"]), res["risk_level"]
                    _level_cards(prob, "Delay probability", level)

                    # SHAP on the same row the model just scored
                    exp = None
                    try:
                        feats, od, lead_days = _delay_row(sid, pid, int(qty), int(lead) if lead > 0 else None)
                        exp = explain_rows(bundle, feats, FEATURE_HELP, "delay", 3)[0]
                        if abs(exp.probability - prob) > 0.01:   # safety: explain only what was predicted
                            exp = None
                    except Exception:
                        exp = None

                    left, right = st.columns([1, 1])
                    with left:
                        _render_reasons(exp, "delay")
                    with right:
                        rt = _relabelled_tables()
                        try:
                            order = pd.DataFrame([{
                                "po_id": 0, "supplier_id": sid, "product_id": pid, "delay_probability": prob,
                                "order_date": od, "expected_delivery": od + pd.Timedelta(days=lead_days),
                                "quantity": int(qty)}])
                            recs = generate_recommendations(None, order, products=rt["products"],
                                                            suppliers=rt["suppliers"], po_history=None)
                        except Exception:
                            recs = []
                        _render_actions(recs, "Below the alert threshold: no action needed. Monitor as normal.",
                                        fix=("about order 0 (", "about this order ("))
                    st.caption(f"Model level uses the delay model's own bands. Score band uses the 0–100 composite bands. "
                               f"Order date assumed: {res['order_date']}.")
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

    # --- Stockout ---
    with tab_stock:
        prod_opts2 = _options(tables.get("products"), "product_id", "product_name", "category", format_product_label)
        inv = tables.get("inventory")
        if not prod_opts2 or inv is None or inv.empty:
            st.info("No product or inventory data loaded.")
        else:
            c1, c2 = st.columns(2)
            p_label = c1.selectbox("Product", list(prod_opts2), key="sim_s_prod")
            pid = int(prod_opts2[p_label])
            whs = sorted(inv.loc[inv["product_id"] == pid, "warehouse_id"].unique())
            wh = c2.selectbox("Warehouse", whs or ["(none)"], key="sim_s_wh")
            if st.button("Check stockout risk", type="primary", icon=":material/play_arrow:", width="stretch", key="sim_s_btn"):
                try:
                    from ml.recommendations.engine import generate_recommendations
                    wid = int(_as_wh(wh))
                    current, scores, exps, exp_err = _stockout_state()
                    row = scores[(scores["product_id"] == pid) & (scores["warehouse_id"] == wid)]
                    if row.empty:
                        raise ValueError(f"No inventory record for this product in warehouse {wid}")
                    r = row.iloc[0]
                    prob, level = float(r["stockout_probability"]), r["risk_level"]
                    _level_cards(prob, "Stockout probability", level)

                    exp = None
                    if exps is not None and float(r["stock_level"]) > 0:
                        pos = current.index[(current["product_id"] == pid) & (current["warehouse_id"] == wid)]
                        if len(pos):
                            exp = exps[int(pos[0])]
                    left, right = st.columns([1, 1])
                    with left:
                        if float(r["stock_level"]) <= 0:
                            st.markdown("**Top reasons for this score**")
                            st.markdown("- **Already out of stock**: the product has no stock in this warehouse.")
                        else:
                            _render_reasons(exp, "stockout")
                            if exps is None:
                                st.caption(f"Explanation unavailable ({exp_err}). Rule-based reason: {r['reason']}.")
                    with right:
                        rt = _relabelled_tables()
                        try:
                            recs = generate_recommendations(
                                scores[scores["product_id"] == pid], None, products=rt["products"],
                                suppliers=rt["suppliers"], po_history=rt["purchase_orders"])
                            recs = [x for x in recs if x.warehouse_id == wid]
                        except Exception:
                            recs = []
                        _render_actions(recs, "Below the alert threshold: no action needed. Review at the next cycle.")
                    horizon = _stockout_bundle().get("horizon_days", "?")
                    st.caption(f"Horizon: next {horizon} days · as of {str(r['date'])[:10]}. "
                               "Model level uses the stockout model's own bands.")
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")


# ── 3. Quick search ──────────────────────────────────────────────────────────
st.subheader(":material/search: Quick search")
with st.container(border=True):
    render_global_search(tables)


# ── 4. Workspace ──────────────────────────────────────────────────────
st.subheader(":material/explore: Workspace")
nav_items = [
    ("pages/0_Executive_Summary.py", "Executive summary", ":material/analytics:", "KPIs, composite risk overview, and downloadable reports."),
    ("pages/3_Delay_Risk.py", "Delay risk", ":material/local_shipping:", "Supplier delivery delay probabilities and lead-time drivers."),
    ("pages/4_Stockout_Risk.py", "Stockout risk", ":material/inventory:", "Warehouse-level shortage forecasts and reorder urgency."),
    ("pages/6_Early_Warnings.py", "Early warnings", ":material/notifications_active:", "Active alerts, escalations, and resolution workflows."),
]
for col, (page_path, label, icon, desc) in zip(st.columns(4), nav_items):
    with col.container(border=True, height="stretch"):
        st.page_link(page_path, label=f"**{label}**", icon=icon, width="stretch")
        st.html(f'<div class="nav-card-desc">{desc}</div>')




# ── 5. Model Performance Banner ──────────────────────────────────────────────
st.subheader(":material/speed: Model performance")
with st.container(border=True):
    try:
        metrics = _load_metrics()
    except Exception as exc:
        metrics = {"delay": None, "stockout": None}
        st.warning(f"Could not read metrics ({exc}).")
    if metrics["delay"] is None and metrics["stockout"] is None:
        st.info(
            "Train the models first: `python -m scripts.train_delay_model && python -m scripts.train_stockout_model`",
            title="Models not trained",
            icon=":material/model_training:",
        )
    else:
        _metric_row("Delay prediction", "XGBoost", _pick_metrics(metrics["delay"]))
        st.space("small")
        _metric_row("Stockout prediction", "XGBoost", _pick_metrics(metrics["stockout"]))


# ── 6. Who uses SupplyPulse ──────────────────────────────────────────────────
st.subheader(":material/groups: Who uses SupplyPulse")
personas = [
    ("Operations", "Supply chain manager", "Tracks overall supply risk and signs off on alerts.", "role-manager"),
    ("Purchasing", "Procurement officer", "Follows up late suppliers and places purchase orders.", "role-viewer"),
    ("Logistics", "Inventory planner", "Watches stock levels and plans reorders and transfers.", "role-planner"),
    ("Platform", "System administrator", "Manages users, data uploads, and the activity log.", "role-admin"),
]
for col, (tag, title, desc, cls) in zip(st.columns(4), personas):
    col.html(
        f'<div class="role-card {cls}">'
        f'<div class="role-tag">{tag}</div>'
        f'<div class="role-title">{title}</div>'
        f'<div class="role-desc">{desc}</div></div>'
    )


# ── 7. System status ─────────────────────────────────────────────────────────
st.space("small")
with st.expander("System status", icon=":material/monitor_heart:"):
    import requests
    from app.core.config import get_settings
    api_url = get_settings().API_URL
    try:
        health = requests.get(f"{api_url}/health", timeout=5).json()
    except requests.RequestException:
        health = None
    if health is None:
        st.error(
            f"Cannot reach the API at `{api_url}`. Start it with: `python -m app.main`",
            title="API offline",
            icon=":material/cloud_off:",
        )
    elif health.get("status") != "ok":
        st.warning("API is running but the database is unavailable.", title="Database degraded")
    else:
        st.success("API and database are connected.", title="All systems operational", icon=":material/check_circle:")
        items = list(health.get("counts", {}).items())
        for chunk in (items[:4], items[4:]):
            if chunk:
                for col, (name, n) in zip(st.columns(4), chunk):
                    col.metric(name.replace("_", " ").title(), f"{n:,}", border=True)


# ── 8. Sidebar ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### :material/inventory_2: SupplyPulse")
    st.caption("Supply chain risk & early-warning platform")
    with st.expander("Role permissions", icon=":material/shield_person:"):
        role_access_matrix()