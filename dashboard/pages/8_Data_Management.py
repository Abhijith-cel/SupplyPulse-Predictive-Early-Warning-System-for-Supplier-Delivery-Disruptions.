"""Data management (Module 2): browse, add, edit, delete and bulk-upload suppliers, products, orders, shipments and inventory.

Uses the same service layer (app/services/data_service.py) as the REST API, so both apply identical validation."""
import datetime as dt
import logging
import sys
from pathlib import Path
from typing import Literal, Union, get_args, get_origin

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.database.session import SessionLocal
from app.services import auth_service as auth_svc
from app.services import csv_import as ci
from app.services import data_service as ds
from dashboard.components.labels import format_product_label, format_supplier_label

log = logging.getLogger(__name__)
LABELS = {"suppliers": "Suppliers", "products": "Products", "orders": "Purchase orders", "shipments": "Shipments", "inventory": "Inventory"}
INT_FILTERS = {"supplier_id", "product_id", "po_id", "warehouse_id"}
NAME_COLUMN = {"supplier_id": ("suppliers", "supplier_name"), "product_id": ("products", "product_name")}

st.set_page_config(page_title="Data Management", layout="wide")
from dashboard.components.ui_helpers import load_custom_css
load_custom_css()
from dashboard.components.auth_ui import can, require_login  # noqa: E402
user = require_login("data.write")            # Admin or Manager; Viewers are refused
st.title("Data Management")
st.caption("Add, correct and bulk-load the supply-chain records stored in the database (suppliers, products, purchase orders, "
           "shipments, inventory). The same rules apply as in the REST API (/api/v1). Every change is recorded in the activity log.")
st.info("Changes are written to the database straight away. The dashboards, forecasts and models read the cleaned files in "
        "data/processed, so re-run preprocessing (and retraining if you want the models to learn from new data) before expecting "
        "other pages to show your changes.")


# ------------------------------------------------------------------ small helpers
def unwrap(annotation):
    """(base type, is_optional, literal choices)."""
    if get_origin(annotation) is Literal:
        return str, False, get_args(annotation)
    if get_origin(annotation) is Union or str(get_origin(annotation)) == "<class 'types.UnionType'>":
        args = [a for a in get_args(annotation) if a is not type(None)]
        return (args[0] if args else str), len(args) != len(get_args(annotation)), None
    return annotation, False, None


def reference_options(db, field: str) -> dict:
    """id -> label for a foreign-key selector."""
    spec = ds.get_spec({"supplier_id": "suppliers", "product_id": "products", "po_id": "orders"}[field])
    rows, _ = ds.list_rows(db, spec.key, 0, 5000)
    if field == "supplier_id":
        return {r.supplier_id: format_supplier_label(r.supplier_id, r.supplier_name, r.region) for r in rows}
    if field == "product_id":
        return {r.product_id: format_product_label(r.product_id, r.product_name, r.category) for r in rows}
    sup_map, prod_map = name_maps(db)
    return {r.po_id: f"PO {r.po_id} \u2014 {prod_map.get(r.product_id, r.product_id)} from "
                     f"{sup_map.get(r.supplier_id, r.supplier_id)} ({r.order_date})" for r in rows}


def name_maps(db):
    """({supplier_id: 'SUP-001 — Name (Region)'}, {product_id: 'PROD-001 — Name (Category)'})"""
    sups, _ = ds.list_rows(db, "suppliers", 0, 5000)
    prods, _ = ds.list_rows(db, "products", 0, 5000)
    return ({s.supplier_id: format_supplier_label(s.supplier_id, s.supplier_name, s.region) for s in sups},
            {p.product_id: format_product_label(p.product_id, p.product_name, p.category) for p in prods})


def render_form(db, spec: ds.EntitySpec, key: str, current: dict | None = None, submit_label: str = "Save"):
    """Build an input form from the entity's Create model. Returns the entered values on submit, otherwise None."""
    current = current or {}
    values = {}
    with st.form(key):
        for name, f in spec.create.model_fields.items():
            base, optional, choices = unwrap(f.annotation)
            cur = current.get(name, None if f.is_required() else f.default)
            if name in spec.refs:
                options = reference_options(db, name)
                if not options:
                    st.warning(f"No {spec.refs[name][2]} records exist yet; add one first.")
                    values[name] = None
                    continue
                ids = list(options)
                values[name] = st.selectbox(name, ids, index=ids.index(cur) if cur in ids else 0, format_func=lambda i, o=options: o[i])
            elif choices:
                ch = list(choices)
                values[name] = st.selectbox(name, ch, index=ch.index(cur) if cur in ch else 0)
            elif base is dt.date:
                if optional:
                    use = st.checkbox(f"Set {name}", value=cur is not None, key=f"{key}_{name}_use")
                    d = st.date_input(name, value=cur or dt.date.today(), min_value=dt.date(2000, 1, 1), max_value=dt.date(2100, 1, 1), key=f"{key}_{name}")
                    values[name] = d if use else None
                else:
                    values[name] = st.date_input(name, value=cur or dt.date.today(), min_value=dt.date(2000, 1, 1), max_value=dt.date(2100, 1, 1), key=f"{key}_{name}")
            elif base is int:
                values[name] = int(st.number_input(name, value=int(cur) if cur is not None else 0, step=1, key=f"{key}_{name}"))
            elif base is float:
                values[name] = float(st.number_input(name, value=float(cur) if cur is not None else 0.0, step=0.01, format="%.2f", key=f"{key}_{name}"))
            else:
                values[name] = st.text_input(name, value="" if cur is None else str(cur), key=f"{key}_{name}")
        submitted = st.form_submit_button(submit_label, type="primary")
    return values if submitted else None


def show_error(e: Exception):
    if isinstance(e, ds.DataError):
        st.error(e.message)
    else:
        log.exception("Data management action failed")
        st.error(f"Unexpected error: {e}")


# ------------------------------------------------------------------ overview
try:
    with SessionLocal() as db:
        counts = ds.counts(db)
except Exception as e:                       # tables missing or database unreachable
    log.exception("Database not available")
    st.error(f"The database could not be read: {e}")
    st.stop()

cols = st.columns(len(counts))
for c, (k, n) in zip(cols, counts.items()):
    c.metric(LABELS[k], f"{n:,}")

entity = st.radio("Data type", ds.ENTITIES, format_func=lambda k: LABELS[k], horizontal=True)
spec = ds.get_spec(entity)
t_browse, t_add, t_edit, t_upload = st.tabs(["Browse", "Add a record", "Edit or delete", "Bulk CSV upload"])

# ------------------------------------------------------------------ browse
with t_browse:
    fcols = st.columns(max(len(spec.filters), 1) + 2)
    filters = {}
    for c, name in zip(fcols, spec.filters):
        if name in INT_FILTERS:
            v = c.number_input(name, min_value=0, value=0, step=1, help="0 = any")
            filters[name] = int(v) if v else None
        else:
            v = c.text_input(name, help="exact match; empty = any")
            filters[name] = v.strip() or None
    size = fcols[-2].selectbox("Rows per page", [25, 50, 100, 250], index=1)
    with SessionLocal() as db:
        _, total = ds.list_rows(db, entity, 0, 1, **filters)
        pages = max(1, -(-total // size))
        page = int(fcols[-1].number_input("Page", min_value=1, max_value=pages, value=1, step=1))
        try:
            rows, _ = ds.list_rows(db, entity, (page - 1) * size, size, **filters)
            frame = pd.DataFrame([spec.read.model_validate(r).model_dump() for r in rows])
        except Exception as e:
            show_error(e)
            frame = pd.DataFrame()
    if len(frame):                                   # readable names next to the raw ids
        with SessionLocal() as db:
            sup_map, prod_map = name_maps(db)
        if "supplier_id" in frame and entity != "suppliers":
            frame.insert(frame.columns.get_loc("supplier_id") + 1, "supplier", frame["supplier_id"].map(sup_map))
        if "product_id" in frame and entity != "products":
            frame.insert(frame.columns.get_loc("product_id") + 1, "product", frame["product_id"].map(prod_map))
    st.caption(f"{total:,} record(s) match; page {page} of {pages}.")
    st.dataframe(frame, hide_index=True, width="stretch")
    if len(frame):
        st.download_button("Download this page (CSV)", frame.to_csv(index=False).encode("utf-8-sig"), f"{entity}_page{page}.csv", "text/csv")

# ------------------------------------------------------------------ add
with t_add:
    st.write(f"New {spec.label}. Shipment delay and transit days are calculated from the dates.")
    with SessionLocal() as db:
        entered = render_form(db, spec, f"add_{entity}", submit_label=f"Add {spec.label}")
        if entered is not None:
            try:
                obj = ds.create_row(db, entity, entered)
                auth_svc.log_activity(db, "DATA_CREATED", user, entity_type=entity, entity_id=getattr(obj, spec.pk), source="dashboard")
                st.success(f"Created {spec.label} {getattr(obj, spec.pk)}.")
            except Exception as e:
                db.rollback()
                show_error(e)

# ------------------------------------------------------------------ edit / delete
with t_edit:
    rid = int(st.number_input(f"{spec.pk}", min_value=0, value=0, step=1, key=f"edit_id_{entity}", help="Use the Browse tab to find the id"))
    if rid:
        with SessionLocal() as db:
            try:
                obj = ds.get_row(db, entity, rid)
            except ds.DataError as e:
                obj = None
                st.warning(e.message)
            if obj is not None:
                cur = {f: getattr(obj, f) for f in spec.create.model_fields}
                entered = render_form(db, spec, f"edit_{entity}_{rid}", current=cur, submit_label="Save changes")
                if entered is not None:
                    try:
                        ds.update_row(db, entity, rid, entered)
                        auth_svc.log_activity(db, "DATA_UPDATED", user, entity_type=entity, entity_id=rid,
                                              details={"mode": "form"}, source="dashboard")
                        st.success(f"Saved {spec.label} {rid}.")
                    except Exception as e:
                        db.rollback()
                        show_error(e)
                st.divider()
                if can(user, "data.delete"):
                    st.write(f"Delete {spec.label} {rid}. This cannot be undone; records that depend on it must be removed first.")
                    sure = st.checkbox("I understand", key=f"del_ok_{entity}_{rid}")
                    if st.button("Delete record", disabled=not sure, key=f"del_{entity}_{rid}"):
                        try:
                            ds.delete_row(db, entity, rid)
                            auth_svc.log_activity(db, "DATA_DELETED", user, entity_type=entity, entity_id=rid, source="dashboard")
                            st.success(f"Deleted {spec.label} {rid}. Reload the page to see the updated counts.")
                        except Exception as e:
                            db.rollback()
                            show_error(e)
                else:
                    st.caption("Deleting records is limited to administrators.")

# ------------------------------------------------------------------ bulk upload
with t_upload:
    st.write(f"Upload a CSV of {LABELS[entity].lower()}. Every row is validated first; existing records are never overwritten, and a row "
             "that already exists is reported as an error, so uploading the same file twice does not create duplicates.")
    st.download_button("Download CSV template (header only)", ci.template_csv(entity), f"{entity}_template.csv", "text/csv")
    st.caption(f"Columns: {', '.join(ci.template_columns(entity))}. The first column is optional; leave it out to let the database assign ids. "
               "Dates are YYYY-MM-DD. Files up to 10 MB and 50,000 rows, UTF-8 or Windows-1252, comma or semicolon separated.")
    up = st.file_uploader("CSV file", type=["csv"], key=f"up_{entity}")
    all_or_nothing = st.checkbox("All or nothing: write nothing if any row is rejected", value=True)
    c1, c2 = st.columns(2)
    validate = c1.button("Validate only", disabled=up is None)
    go = c2.button("Validate and import", type="primary", disabled=up is None or not can(user, "data.import"))
    if up is not None and (validate or go):
        try:
            with SessionLocal() as db:
                res = ds.import_csv(db, entity, up.getvalue(), dry_run=not go, all_or_nothing=all_or_nothing)
        except Exception as e:
            show_error(e)
            st.stop()
        if res.committed:
            with SessionLocal() as db:
                auth_svc.log_activity(db, "DATA_IMPORTED", user, entity_type=entity, source="dashboard",
                                      details={"inserted": res.inserted, "rejected": res.rejected, "all_or_nothing": all_or_nothing})
        m = st.columns(4)
        m[0].metric("Rows read", f"{res.total_rows:,}")
        m[1].metric("Valid rows", f"{res.valid_rows:,}")
        m[2].metric("Inserted", f"{res.inserted:,}")
        m[3].metric("Rejected", f"{res.rejected:,}")
        for w in res.warnings:
            st.warning(w)
        if res.committed:
            st.success(f"Imported {res.inserted:,} {LABELS[entity].lower()}." + (f" {res.rejected:,} row(s) were rejected." if res.rejected else ""))
        elif res.dry_run and not res.error_count:
            st.success("The file is valid. Press 'Validate and import' to write it.")
        elif res.dry_run:
            st.warning("Validation only: nothing was written.")
        elif res.error_count and res.total_rows == 0:
            st.error("The file could not be used.")
        else:
            st.error("Nothing was imported because some rows were rejected." if all_or_nothing else "Nothing valid to import.")
        if res.errors:
            err = pd.DataFrame([e.model_dump() for e in res.errors])
            st.dataframe(err, hide_index=True, width="stretch")
            if res.error_count > len(res.errors):
                st.caption(f"Showing the first {len(res.errors)} of {res.error_count:,} issues.")
            st.download_button("Download issue list (CSV)", err.to_csv(index=False).encode("utf-8-sig"), f"{entity}_import_issues.csv", "text/csv")