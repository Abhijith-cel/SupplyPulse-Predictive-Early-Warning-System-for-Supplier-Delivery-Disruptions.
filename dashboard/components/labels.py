"""Readable labels for suppliers and products: ``SUP-001 — Name (Region)`` / ``PROD-001 — Name (Category)``.

The database keeps plain integer ids. The prefixed id is only a display format, so nothing in the
models, joins or foreign keys changes. ``relabel_tables`` returns a copy of the processed tables in
which supplier_name / product_name already hold the full label, so every table, chart and selectbox
built from that copy shows labels with no further changes. Use the ORIGINAL tables for prediction.
"""
from __future__ import annotations

import pandas as pd

SUP_PREFIX, PROD_PREFIX = "SUP", "PROD"


def fmt_id(prefix: str, value) -> str:
    """7 -> 'SUP-007'. Already-prefixed values ('SUP-007') are returned unchanged."""
    if isinstance(value, str) and value.upper().startswith(prefix + "-"):
        return value
    try:
        return f"{prefix}-{int(value):03d}"
    except (TypeError, ValueError):
        return str(value)


def _label(prefix: str, ident, name, extra) -> str:
    base = f"{fmt_id(prefix, ident)} — {name}" if name not in (None, "") and not pd.isna(name) \
        else fmt_id(prefix, ident)
    return f"{base} ({extra})" if extra not in (None, "") and not pd.isna(extra) else base


def format_supplier_label(supplier_id, supplier_name, region) -> str:
    return _label(SUP_PREFIX, supplier_id, supplier_name, region)


def format_product_label(product_id, product_name, category) -> str:
    return _label(PROD_PREFIX, product_id, product_name, category)


def supplier_labels(suppliers: pd.DataFrame | None) -> dict:
    """{supplier_id: label}"""
    if suppliers is None or suppliers.empty or "supplier_id" not in suppliers:
        return {}
    names = suppliers["supplier_name"] if "supplier_name" in suppliers else [None] * len(suppliers)
    regions = suppliers["region"] if "region" in suppliers else [None] * len(suppliers)
    return {int(i): format_supplier_label(i, n, r) for i, n, r in zip(suppliers["supplier_id"], names, regions)}


def product_labels(products: pd.DataFrame | None) -> dict:
    """{product_id: label}"""
    if products is None or products.empty or "product_id" not in products:
        return {}
    names = products["product_name"] if "product_name" in products else [None] * len(products)
    cats = products["category"] if "category" in products else [None] * len(products)
    return {int(i): format_product_label(i, n, c) for i, n, c in zip(products["product_id"], names, cats)}


def relabel_tables(tables: dict) -> dict:
    """Copy of `tables` whose supplier_name / product_name hold the full label (idempotent)."""
    out = dict(tables)
    s, p = tables.get("suppliers"), tables.get("products")
    if s is not None and not s.empty and "supplier_name" in s and not s["supplier_name"].astype(str).str.startswith("SUP-").all():
        m = supplier_labels(s)
        out["suppliers"] = s.assign(supplier_name=s["supplier_id"].map(lambda i: m.get(int(i))))
    if p is not None and not p.empty and "product_name" in p and not p["product_name"].astype(str).str.startswith("PROD-").all():
        m = product_labels(p)
        out["products"] = p.assign(product_name=p["product_id"].map(lambda i: m.get(int(i))))
    return out