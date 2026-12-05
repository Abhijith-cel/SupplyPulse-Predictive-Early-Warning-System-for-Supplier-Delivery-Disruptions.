"""
ui_helpers.py – Shared UI utilities for the SupplyPulse dashboard.

Imports: streamlit, pandas, pathlib only.
"""

from __future__ import annotations

import pathlib

import pandas as pd
import streamlit as st
from dashboard.components.labels import format_product_label, format_supplier_label  # noqa: F401
# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE = pathlib.Path(__file__).resolve().parent          # dashboard/components/
_CSS_PATH = _HERE.parent / "assets" / "style.css"       # dashboard/assets/style.css


# ---------------------------------------------------------------------------
# CSS injection
# ---------------------------------------------------------------------------

def load_custom_css() -> None:
    """Call once per page (after st.set_page_config) to inject style.css."""
    css = _CSS_PATH.read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")


# ---------------------------------------------------------------------------
# Badge renderer
# ---------------------------------------------------------------------------

_BADGE_CLASSES: dict[str, str] = {
    "LOW":      "badge-low",
    "MEDIUM":   "badge-medium",
    "HIGH":     "badge-high",
    "CRITICAL": "badge-critical",
}


def render_badge(label: str) -> str:
    """Return an HTML string for a styled risk-severity badge.

    Parameters
    ----------
    label : str
        One of ``LOW``, ``MEDIUM``, ``HIGH``, ``CRITICAL`` (case-insensitive).

    Returns
    -------
    str
        HTML ``<span>`` element with the appropriate CSS class applied.
    """
    key = label.strip().upper()
    css_class = _BADGE_CLASSES.get(key, "badge-low")
    return f'<span class="{css_class}">{key}</span>'


# ---------------------------------------------------------------------------
# Global search
# ---------------------------------------------------------------------------

def render_global_search(tables: dict) -> None:
    """Render a prominent global search bar and display categorised results.

    Parameters
    ----------
    tables : dict
        Must contain DataFrames keyed as:
        - ``"products"``        – columns including ``product_id``, ``product_name``, ``category``
        - ``"suppliers"``       – columns including ``supplier_id``, ``supplier_name``, ``region``
        - ``"purchase_orders"`` – columns including ``order_id`` (and optionally ``supplier_id``,
                                   ``product_id``, ``status``, ``quantity``, ``order_date``)
        - ``"inventory"``       – columns including ``product_id``, ``quantity_in_stock``

        Optional keys:
        - ``"delay_scores"``    – DataFrame with ``supplier_id``, ``delay_risk_score``
        - ``"stockout_scores"`` – DataFrame with ``product_id``, ``stockout_risk_score``
    """
    query = st.text_input(
        "Global search",
        placeholder="Search by product, supplier, or order ID...",
        key="global_search",
        label_visibility="collapsed",
    )

    if not query or not query.strip():
        return

    q = query.strip().lower()

    # ── Pull DataFrames ──────────────────────────────────────────────────────
    products: pd.DataFrame        = tables.get("products", pd.DataFrame())
    suppliers: pd.DataFrame       = tables.get("suppliers", pd.DataFrame())
    purchase_orders: pd.DataFrame = tables.get("purchase_orders", pd.DataFrame())
    inventory: pd.DataFrame       = tables.get("inventory", pd.DataFrame())
    delay_scores: pd.DataFrame    = tables.get("delay_scores", pd.DataFrame())
    stockout_scores: pd.DataFrame = tables.get("stockout_scores", pd.DataFrame())

    # ── Helper: safe str-contains search ────────────────────────────────────
    def _icontains(series: pd.Series, term: str) -> pd.Series:
        return series.astype(str).str.lower().str.contains(term, regex=False, na=False)

    # ── Products search ──────────────────────────────────────────────────────
    prod_results = pd.DataFrame()
    if not products.empty:
        mask = (
            _icontains(products.get("product_id",   pd.Series(dtype=str)), q)
            | _icontains(products.get("product_name", pd.Series(dtype=str)), q)
            | _icontains(products.get("category",     pd.Series(dtype=str)), q)
        )
        prod_results = products[mask].copy()

        # Enrich with stock quantity
        if not inventory.empty and "product_id" in prod_results.columns:
            inv_map = (
                inventory.groupby("product_id")["quantity_in_stock"].sum()
                if "quantity_in_stock" in inventory.columns
                else pd.Series(dtype=float)
            )
            prod_results["stock_qty"] = prod_results["product_id"].map(inv_map)

        # Enrich with stockout risk
        if not stockout_scores.empty and "product_id" in prod_results.columns:
            risk_map = (
                stockout_scores.set_index("product_id")["stockout_risk_score"]
                if "stockout_risk_score" in stockout_scores.columns
                else pd.Series(dtype=float)
            )
            prod_results["stockout_risk"] = prod_results["product_id"].map(risk_map)

    # ── Suppliers search ─────────────────────────────────────────────────────
    sup_results = pd.DataFrame()
    if not suppliers.empty:
        mask = (
            _icontains(suppliers.get("supplier_id",   pd.Series(dtype=str)), q)
            | _icontains(suppliers.get("supplier_name", pd.Series(dtype=str)), q)
            | _icontains(suppliers.get("region",        pd.Series(dtype=str)), q)
        )
        sup_results = suppliers[mask].copy()

        # Count open orders
        if not purchase_orders.empty and "supplier_id" in sup_results.columns:
            open_orders = purchase_orders
            if "status" in purchase_orders.columns:
                open_orders = purchase_orders[
                    purchase_orders["status"].astype(str).str.lower().isin(["open", "pending", "in transit"])
                ]
            order_counts = open_orders.groupby("supplier_id").size() if "supplier_id" in open_orders.columns else pd.Series(dtype=int)
            sup_results["open_orders"] = sup_results["supplier_id"].map(order_counts).fillna(0).astype(int)

        # Enrich with delay risk
        if not delay_scores.empty and "supplier_id" in sup_results.columns:
            drisk_map = (
                delay_scores.set_index("supplier_id")["delay_risk_score"]
                if "delay_risk_score" in delay_scores.columns
                else pd.Series(dtype=float)
            )
            sup_results["delay_risk"] = sup_results["supplier_id"].map(drisk_map)

    # ── Purchase orders search ───────────────────────────────────────────────
    po_results = pd.DataFrame()
    if not purchase_orders.empty:
        id_col = "order_id" if "order_id" in purchase_orders.columns else purchase_orders.columns[0]
        mask = _icontains(purchase_orders[id_col], q)
        # Also search by supplier/product if columns present
        for extra_col in ("supplier_id", "product_id", "status"):
            if extra_col in purchase_orders.columns:
                mask = mask | _icontains(purchase_orders[extra_col], q)
        po_results = purchase_orders[mask].copy()

    # ── Render tabs ──────────────────────────────────────────────────────────
    total = len(prod_results) + len(sup_results) + len(po_results)
    if total == 0:
        st.info(f'No results found for **"{query}"**.')
        return

    st.caption(f"{total} result(s) found for **\"{query}\"**")

    tab_products, tab_suppliers, tab_orders = st.tabs([
        ":material/inventory_2: Products",
        ":material/local_shipping: Suppliers",
        ":material/receipt_long: Purchase orders",
    ])

    with tab_products:
        if prod_results.empty:
            st.caption("No matching products.")
        else:
            display_cols = [c for c in [
                "product_id", "product_name", "category",
                "stock_qty", "stockout_risk"
            ] if c in prod_results.columns]
            st.dataframe(
                prod_results[display_cols].reset_index(drop=True),
                width="stretch",
                hide_index=True,
                alt="Matching products search results",
            )

    with tab_suppliers:
        if sup_results.empty:
            st.caption("No matching suppliers.")
        else:
            display_cols = [c for c in [
                "supplier_id", "supplier_name", "region",
                "open_orders", "delay_risk"
            ] if c in sup_results.columns]
            st.dataframe(
                sup_results[display_cols].reset_index(drop=True),
                width="stretch",
                hide_index=True,
                alt="Matching suppliers search results",
            )

    with tab_orders:
        if po_results.empty:
            st.caption("No matching purchase orders.")
        else:
            st.dataframe(
                po_results.reset_index(drop=True),
                width="stretch",
                hide_index=True,
                alt="Matching purchase orders search results",
            )


# ---------------------------------------------------------------------------
# Role Access Matrix
# ---------------------------------------------------------------------------

_ROLE_PERMISSIONS: dict[str, dict[str, str]] = {
    "Admin": {
        "User Management":          "✅ Full",
        "Activity Log":             "✅ Full",
        "Data Upload/Edit":         "✅ Full",
        "Generate/Resolve Alerts":  "✅ Full",
        "Run Predictions":          "✅ Full",
        "View All Dashboards":      "✅ Full",
        "Download Reports":         "✅ Full",
    },
    "Manager": {
        "User Management":          "🚫 None",
        "Activity Log":             "👁 View",
        "Data Upload/Edit":         "✅ Full",
        "Generate/Resolve Alerts":  "✅ Full",
        "Run Predictions":          "✅ Full",
        "View All Dashboards":      "✅ Full",
        "Download Reports":         "✅ Full",
    },
    "Viewer": {
        "User Management":          "🚫 None",
        "Activity Log":             "🚫 None",
        "Data Upload/Edit":         "🚫 None",
        "Generate/Resolve Alerts":  "🚫 None",
        "Run Predictions":          "👁 View",
        "View All Dashboards":      "👁 View",
        "Download Reports":         "⬇ Limited",
    },
}

_COLUMN_ORDER = [
    "User Management",
    "Activity Log",
    "Data Upload/Edit",
    "Generate/Resolve Alerts",
    "Run Predictions",
    "View All Dashboards",
    "Download Reports",
]


def role_access_matrix() -> None:
    """Display a styled Role Access Matrix using st.dataframe."""
    df = pd.DataFrame(_ROLE_PERMISSIONS).T  # rows = roles, cols = permissions
    df.index.name = "Role"
    df = df[_COLUMN_ORDER].reset_index()

    st.subheader("Role access matrix")
    st.dataframe(
        df,
        width="stretch",
        hide_index=True,
        alt="Role permissions matrix",
    )


# ---------------------------------------------------------------------------
# Label formatters
# ---------------------------------------------------------------------------

def format_supplier_label(supplier_id, supplier_name, region) -> str:
    """Return a human-readable supplier label.

    Example
    -------
    
    → ``"SUP-001 — Acme Corp (Asia)"``
    """
    return f"{supplier_id} \u2014 {supplier_name} ({region})"


def format_product_label(product_id, product_name, category) -> str:
    """Return a human-readable product label.

    Example
    -------

    → ``"PROD-042 — Widget Pro (Electronics)"``
    """
    return f"{product_id} \u2014 {product_name} ({category})"
