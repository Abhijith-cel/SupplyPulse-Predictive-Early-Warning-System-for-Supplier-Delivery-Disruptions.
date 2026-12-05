"""Module 2 - supply-chain data management: validated CRUD and bulk CSV import on the EXISTING SQLAlchemy models.

One service layer is shared by the FastAPI routes (app/api/routes.py) and the Streamlit data-management page, so both apply
exactly the same rules. Nothing here changes the schema or existing rows; every function works on a caller-supplied Session.

Rules enforced on top of the Pydantic schemas (app/api/schemas.py)
  * foreign keys must exist (supplier, product, purchase order);
  * natural-key duplicates are rejected (supplier name; product name + category; identical order; one shipment per order;
    one inventory row per product, warehouse and day), so uploading the same file twice never doubles the data;
  * an order or product cannot be deleted while records depend on it;
  * a shipment's dispatch date cannot precede its order date; `delay_days` (actual - expected delivery) and `transit_days`
    (actual - dispatch) are computed from the dates, never typed in;
  * creating / updating a shipment sets its purchase order to Delivered (shipment Delivered) or Open (In Transit).
"""
import logging
from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel, ValidationError
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api import schemas as sc
from app.models.entities import Inventory, Product, PurchaseOrder, SalesHistory, Shipment, Supplier
from app.services import csv_import as ci

log = logging.getLogger(__name__)


# ------------------------------------------------------------------ errors
class DataError(Exception):
    """Base class; `status` is the HTTP status the API maps it to."""
    status = 400

    def __init__(self, message: str, field: str | None = None):
        super().__init__(message)
        self.message, self.field = message, field


class NotFoundError(DataError):
    status = 404


class ConflictError(DataError):
    status = 409


class ValidationFailed(DataError):
    status = 422


# ------------------------------------------------------------------ entity registry
@dataclass(frozen=True)
class EntitySpec:
    key: str
    label: str                    # singular, used in messages
    model: type
    pk: str
    create: type
    update: type
    read: type
    refs: dict                    # field -> (model, model pk name, label)
    children: tuple               # (model, column, plural label) that block deletion
    filters: tuple                # query filters accepted by list_rows
    dup_where: Callable           # validated data -> SQLAlchemy conditions that find the same natural key
    key_columns: tuple            # columns forming the natural key (for bulk duplicate checks)


def _lc(col, value):
    return func.lower(col) == str(value).strip().lower()


SPECS: dict[str, EntitySpec] = {
    "suppliers": EntitySpec("suppliers", "supplier", Supplier, "supplier_id", sc.SupplierCreate, sc.SupplierUpdate, sc.SupplierRead,
                            refs={}, children=((PurchaseOrder, "supplier_id", "purchase order(s)"),), filters=("region",),
                            dup_where=lambda d: [_lc(Supplier.supplier_name, d["supplier_name"])], key_columns=("supplier_name",)),
    "products": EntitySpec("products", "product", Product, "product_id", sc.ProductCreate, sc.ProductUpdate, sc.ProductRead,
                           refs={}, children=((PurchaseOrder, "product_id", "purchase order(s)"),
                                              (Inventory, "product_id", "inventory record(s)"),
                                              (SalesHistory, "product_id", "sales record(s)")),
                           filters=("category",),
                           dup_where=lambda d: [_lc(Product.product_name, d["product_name"]), _lc(Product.category, d["category"])],
                           key_columns=("product_name", "category")),
    "orders": EntitySpec("orders", "purchase order", PurchaseOrder, "po_id", sc.OrderCreate, sc.OrderUpdate, sc.OrderRead,
                         refs={"supplier_id": (Supplier, "supplier_id", "supplier"), "product_id": (Product, "product_id", "product")},
                         children=((Shipment, "po_id", "shipment(s)"),), filters=("supplier_id", "product_id", "status"),
                         dup_where=lambda d: [PurchaseOrder.supplier_id == d["supplier_id"], PurchaseOrder.product_id == d["product_id"],
                                              PurchaseOrder.order_date == d["order_date"],
                                              PurchaseOrder.expected_delivery == d["expected_delivery"],
                                              PurchaseOrder.quantity == d["quantity"]],
                         key_columns=("supplier_id", "product_id", "order_date", "expected_delivery", "quantity")),
    "shipments": EntitySpec("shipments", "shipment", Shipment, "shipment_id", sc.ShipmentCreate, sc.ShipmentUpdate, sc.ShipmentRead,
                            refs={"po_id": (PurchaseOrder, "po_id", "purchase order")}, children=(), filters=("po_id", "status"),
                            dup_where=lambda d: [Shipment.po_id == d["po_id"]], key_columns=("po_id",)),
    "inventory": EntitySpec("inventory", "inventory record", Inventory, "inventory_id", sc.InventoryCreate, sc.InventoryUpdate,
                            sc.InventoryRead, refs={"product_id": (Product, "product_id", "product")}, children=(),
                            filters=("product_id", "warehouse_id"),
                            dup_where=lambda d: [Inventory.product_id == d["product_id"], Inventory.warehouse_id == d["warehouse_id"],
                                                 Inventory.date == d["date"]],
                            key_columns=("product_id", "warehouse_id", "date")),
}
ENTITIES = tuple(SPECS)


def get_spec(key: str) -> EntitySpec:
    if key not in SPECS:
        raise NotFoundError(f"Unknown data type '{key}'. Choose one of: {', '.join(SPECS)}.")
    return SPECS[key]


# ------------------------------------------------------------------ helpers
def format_validation_error(e: ValidationError) -> str:
    parts = []
    for err in e.errors():
        loc = ".".join(str(x) for x in err["loc"])
        msg = err["msg"].removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)


def _as_dict(spec: EntitySpec, payload) -> dict:
    """Validate a payload (Create model, Update dict or plain dict) with the entity's Create model."""
    if isinstance(payload, BaseModel) and isinstance(payload, spec.create):
        return payload.model_dump()
    raw = payload.model_dump() if isinstance(payload, BaseModel) else dict(payload)
    try:
        return spec.create.model_validate(raw).model_dump()
    except ValidationError as e:
        raise ValidationFailed(format_validation_error(e)) from e


def _commit(db: Session) -> None:
    try:
        db.commit()
    except IntegrityError as e:
        db.rollback()
        log.warning("Integrity error: %s", e.orig)
        raise ConflictError("The change conflicts with existing data (duplicate value or a record that still depends on this one).") from e
    except Exception:
        db.rollback()
        raise


def _sync_order_status(db: Session, po_id: int, shipment_status: str) -> None:
    po = db.get(PurchaseOrder, po_id)
    if po is not None:
        po.status = "Delivered" if shipment_status == "Delivered" else "Open"


def _derive_shipment(values: dict, order_date, expected_delivery) -> dict:
    """Fill delay_days / transit_days from the dates; check dispatch is not before the order."""
    if values["dispatch_date"] < order_date:
        raise ValidationFailed(f"dispatch_date {values['dispatch_date']} is before the order date {order_date}", "dispatch_date")
    out = dict(values)
    act = values.get("actual_delivery_date")
    out["delay_days"] = (act - expected_delivery).days if act else None
    out["transit_days"] = (act - values["dispatch_date"]).days if act else None
    return out


def _prepare(db: Session, spec: EntitySpec, data: dict, exclude_id) -> dict:
    """Reference, duplicate and derived-field checks; returns the column values to store."""
    for field, (model, _pk, label) in spec.refs.items():
        if db.get(model, data[field]) is None:
            raise ValidationFailed(f"{label.capitalize()} {data[field]} does not exist", field)
    q = select(getattr(spec.model, spec.pk)).where(*spec.dup_where(data))
    if exclude_id is not None:
        q = q.where(getattr(spec.model, spec.pk) != exclude_id)
    hit = db.scalars(q.limit(1)).first()
    if hit is not None:
        raise ConflictError(f"{ci.NATURAL_LABELS[spec.key].capitalize()} already exists ({spec.pk} {hit}).")
    values = dict(data)
    if spec.key == "shipments":
        po = db.get(PurchaseOrder, data["po_id"])
        values = _derive_shipment(values, po.order_date, po.expected_delivery)
    return values


# ------------------------------------------------------------------ CRUD
def list_rows(db: Session, key: str, skip: int = 0, limit: int = 100, **filters):
    """Returns (rows, total). Unknown filter names raise ValidationFailed."""
    spec = get_spec(key)
    bad = [f for f in filters if filters[f] is not None and f not in spec.filters]
    if bad:
        raise ValidationFailed(f"Unsupported filter(s) for {key}: {', '.join(bad)}. Allowed: {', '.join(spec.filters) or 'none'}.")
    q = select(spec.model)
    for f, v in filters.items():
        if v is not None:
            q = q.where(getattr(spec.model, f) == v)
    total = db.scalar(select(func.count()).select_from(q.subquery())) or 0
    rows = db.scalars(q.order_by(getattr(spec.model, spec.pk)).offset(skip).limit(limit)).all()
    return rows, total


def get_row(db: Session, key: str, row_id: int):
    spec = get_spec(key)
    obj = db.get(spec.model, row_id)
    if obj is None:
        raise NotFoundError(f"{spec.label.capitalize()} {row_id} not found.")
    return obj


def create_row(db: Session, key: str, payload, pk_value: int | None = None):
    spec = get_spec(key)
    values = _prepare(db, spec, _as_dict(spec, payload), None)
    if pk_value is not None:
        if db.get(spec.model, pk_value) is not None:
            raise ConflictError(f"{spec.pk} {pk_value} already exists.")
        values[spec.pk] = pk_value
    obj = spec.model(**values)
    db.add(obj)
    if key == "shipments":
        _sync_order_status(db, values["po_id"], values["status"])
    _commit(db)
    db.refresh(obj)
    log.info("Created %s %s", spec.label, getattr(obj, spec.pk))
    return obj


def update_row(db: Session, key: str, row_id: int, payload):
    """Partial update: only the fields in `payload` change; the merged record is validated as a whole."""
    spec = get_spec(key)
    obj = get_row(db, key, row_id)
    changes = payload.model_dump(exclude_unset=True) if isinstance(payload, BaseModel) else dict(payload)
    if not changes:
        raise ValidationFailed("Provide at least one field to change.")
    merged = {f: getattr(obj, f) for f in spec.create.model_fields}
    merged.update(changes)
    values = _prepare(db, spec, _as_dict(spec, merged), row_id)
    old_po = obj.po_id if key == "shipments" else None
    for k, v in values.items():
        setattr(obj, k, v)
    if key == "shipments":
        _sync_order_status(db, values["po_id"], values["status"])
        if old_po != values["po_id"]:
            _sync_order_status(db, old_po, "In Transit")
    _commit(db)
    db.refresh(obj)
    log.info("Updated %s %s (%s)", spec.label, row_id, ", ".join(changes))
    return obj


def delete_row(db: Session, key: str, row_id: int) -> None:
    spec = get_spec(key)
    obj = get_row(db, key, row_id)
    for model, col, label in spec.children:
        n = db.scalar(select(func.count()).select_from(model).where(getattr(model, col) == row_id)) or 0
        if n:
            raise ConflictError(f"Cannot delete {spec.label} {row_id}: {n} {label} still reference it. Delete or reassign those first.")
    db.delete(obj)
    _commit(db)
    log.info("Deleted %s %s", spec.label, row_id)


def counts(db: Session) -> dict:
    return {k: db.scalar(select(func.count()).select_from(s.model)) or 0 for k, s in SPECS.items()}


# ------------------------------------------------------------------ bulk CSV import
def _db_keys(db: Session, spec: EntitySpec) -> set:
    cols = [getattr(spec.model, c) for c in spec.key_columns]
    return {ci.natural_key(spec.key, dict(zip(spec.key_columns, r))) for r in db.execute(select(*cols)).all()}


def _load_orders(db: Session, ids) -> dict:
    ids, out = sorted(set(ids)), {}
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        out.update({p.po_id: p for p in db.scalars(select(PurchaseOrder).where(PurchaseOrder.po_id.in_(chunk)))})
    return out


def _file_error(entity: str, message: str, dry_run: bool) -> sc.ImportResult:
    return sc.ImportResult(entity=entity, dry_run=dry_run, committed=False, total_rows=0, valid_rows=0, inserted=0, rejected=0,
                           error_count=1, errors=[ci.issue(None, None, message)])


def import_csv(db: Session, entity: str, content: bytes, *, dry_run: bool = False, all_or_nothing: bool = True) -> sc.ImportResult:
    """Validate an uploaded CSV and (unless dry_run) insert its valid rows.

    all_or_nothing=True  : any rejected row stops the import; nothing is written.
    all_or_nothing=False : valid rows are written, rejected rows are reported.
    Existing records are never overwritten: rows that already exist are reported as errors."""
    spec = get_spec(entity)
    try:
        parsed = ci.validate_rows(entity, ci.parse_csv(content))
    except ci.CsvError as e:
        return _file_error(entity, str(e), dry_run)

    issues = list(parsed.errors)
    existing = _db_keys(db, spec)
    ref_ids = {f: set(db.scalars(select(getattr(model, pk)))) for f, (model, pk, _l) in spec.refs.items()}
    existing_ids = set(db.scalars(select(getattr(spec.model, spec.pk)))) if any(r.id is not None for r in parsed.rows) else set()
    orders = _load_orders(db, [r.data["po_id"] for r in parsed.rows]) if entity == "shipments" else {}

    good = []
    for pr in parsed.rows:
        row_issues = []
        for f, (_m, _pk, label) in spec.refs.items():
            if pr.data[f] not in ref_ids[f]:
                row_issues.append(ci.issue(pr.row, f, f"{label.capitalize()} {pr.data[f]} does not exist"))
        if ci.natural_key(entity, pr.data) in existing:
            row_issues.append(ci.issue(pr.row, None, f"Already exists in the database: {ci.NATURAL_LABELS[entity]}"))
        if pr.id is not None and pr.id in existing_ids:
            row_issues.append(ci.issue(pr.row, spec.pk, f"{spec.pk} {pr.id} already exists"))
        if entity == "shipments" and not row_issues:
            po = orders[pr.data["po_id"]]
            if pr.data["dispatch_date"] < po.order_date:
                row_issues.append(ci.issue(pr.row, "dispatch_date", f"dispatch_date is before the order date {po.order_date}"))
        (issues.extend(row_issues) if row_issues else good.append(pr))

    inserted, committed = 0, False
    if good and not dry_run and not (all_or_nothing and issues):
        good.sort(key=lambda r: r.id is None)                      # explicit ids first, so generated ids cannot collide with them
        objs = []
        for pr in good:
            values = dict(pr.data)
            if entity == "shipments":
                po = orders[pr.data["po_id"]]
                values = _derive_shipment(values, po.order_date, po.expected_delivery)
                po.status = "Delivered" if values["status"] == "Delivered" else "Open"
            if pr.id is not None:
                values[spec.pk] = pr.id
            objs.append(spec.model(**values))
        db.add_all(objs)
        _commit(db)
        inserted, committed = len(objs), True
        log.info("CSV import into %s: %d inserted, %d rejected", entity, inserted, parsed.total_rows - len(good))

    issues.sort(key=lambda i: (i.row is None, i.row or 0))
    return sc.ImportResult(entity=entity, dry_run=dry_run, committed=committed, total_rows=parsed.total_rows, valid_rows=len(good),
                           inserted=inserted, rejected=parsed.total_rows - len(good), error_count=len(issues),
                           errors=ci.cap_errors(issues), warnings=parsed.warnings)
