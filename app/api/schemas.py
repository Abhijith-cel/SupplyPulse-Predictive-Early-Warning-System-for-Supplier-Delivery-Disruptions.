"""Module 2 - Pydantic request / response models for suppliers, products, orders, shipments and inventory.

Rules follow the columns and meaning of the existing SQLAlchemy models (app/models/entities.py):
  * `<Entity>Create` is used for POST / PUT and for every row of a CSV upload (extra fields are rejected).
  * `<Entity>Update` is generated from it with every field optional (PATCH); the service merges the change into the stored
    record and re-validates the whole record, so cross-field rules still hold.
  * `<Entity>Read` mirrors the table and has no business rules, so existing rows always serialise, even legacy ones.
  * Shipment `delay_days` and `transit_days` are DERIVED from the dates by the service and are not accepted as input.

This module imports only pydantic, so it can be used (and tested) without FastAPI or SQLAlchemy.
"""
import datetime as dt
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, create_model, model_validator

ORDER_STATUSES = ("Open", "Delivered")
SHIPMENT_STATUSES = ("In Transit", "Delivered")
OrderStatus = Literal["Open", "Delivered"]
ShipmentStatus = Literal["In Transit", "Delivered"]


def _text(max_length: int):
    return Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=max_length)]


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class _Output(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# ------------------------------------------------------------------ suppliers
class SupplierCreate(_Input):
    supplier_name: _text(120)
    region: _text(50)
    avg_lead_time: float = Field(gt=0, le=365, description="Average lead time in days")
    reliability_score: float = Field(ge=0, le=1, description="0 (unreliable) to 1 (fully reliable)")


class SupplierRead(_Output):
    supplier_id: int
    supplier_name: str
    region: str
    avg_lead_time: float
    reliability_score: float
    created_at: Optional[dt.datetime] = None


# ------------------------------------------------------------------ products
class ProductCreate(_Input):
    product_name: _text(120)
    category: _text(60)
    unit_price: float = Field(gt=0, le=10_000_000)
    reorder_point: int = Field(ge=0, le=10_000_000)
    safety_stock: int = Field(ge=0, le=10_000_000)


class ProductRead(_Output):
    product_id: int
    product_name: str
    category: str
    unit_price: float
    reorder_point: int
    safety_stock: int


# ------------------------------------------------------------------ purchase orders
class OrderCreate(_Input):
    supplier_id: int = Field(ge=1)
    product_id: int = Field(ge=1)
    order_date: dt.date
    expected_delivery: dt.date
    quantity: int = Field(gt=0, le=10_000_000)
    status: OrderStatus = "Open"

    @model_validator(mode="after")
    def _dates(self):
        if self.expected_delivery < self.order_date:
            raise ValueError("expected_delivery must not be before order_date")
        return self


class OrderRead(_Output):
    po_id: int
    supplier_id: int
    product_id: int
    order_date: dt.date
    expected_delivery: dt.date
    quantity: int
    status: str


# ------------------------------------------------------------------ shipments
class ShipmentCreate(_Input):
    po_id: int = Field(ge=1)
    dispatch_date: dt.date
    actual_delivery_date: Optional[dt.date] = None
    status: ShipmentStatus

    @model_validator(mode="after")
    def _consistent(self):
        if self.status == "Delivered" and self.actual_delivery_date is None:
            raise ValueError("a Delivered shipment needs actual_delivery_date")
        if self.status == "In Transit" and self.actual_delivery_date is not None:
            raise ValueError("an In Transit shipment must not have actual_delivery_date")
        if self.actual_delivery_date is not None and self.actual_delivery_date < self.dispatch_date:
            raise ValueError("actual_delivery_date must not be before dispatch_date")
        return self


class ShipmentRead(_Output):
    shipment_id: int
    po_id: int
    dispatch_date: dt.date
    actual_delivery_date: Optional[dt.date] = None
    status: str
    delay_days: Optional[int] = None
    transit_days: Optional[int] = None


# ------------------------------------------------------------------ inventory
class InventoryCreate(_Input):
    product_id: int = Field(ge=1)
    warehouse_id: int = Field(ge=1)
    date: dt.date
    stock_level: int = Field(ge=0, le=100_000_000, description="Negative stock is impossible and is rejected")
    reorder_point: int = Field(ge=0, le=10_000_000)


class InventoryRead(_Output):
    inventory_id: int
    product_id: int
    warehouse_id: int
    date: dt.date
    stock_level: int
    reorder_point: int


# ------------------------------------------------------------------ generated models
def make_update_model(create: type[BaseModel]) -> type[BaseModel]:
    """PATCH model: same fields and constraints as `create`, all optional. Cross-field rules are re-checked by the service."""
    fields = {}
    for name, f in create.model_fields.items():
        inner = Annotated[(f.annotation, *f.metadata)] if f.metadata else f.annotation
        fields[name] = (Optional[inner], None)
    return create_model(create.__name__.replace("Create", "Update"), __base__=_Input, **fields)


SupplierUpdate = make_update_model(SupplierCreate)
ProductUpdate = make_update_model(ProductCreate)
OrderUpdate = make_update_model(OrderCreate)
ShipmentUpdate = make_update_model(ShipmentCreate)
InventoryUpdate = make_update_model(InventoryCreate)


def make_page_model(read: type[BaseModel]) -> type[BaseModel]:
    return create_model(read.__name__.replace("Read", "Page"), items=(list[read], ...), total=(int, ...),
                        skip=(int, ...), limit=(int, ...))


# ------------------------------------------------------------------ CSV import result
class ImportIssue(BaseModel):
    row: Optional[int] = Field(None, description="Spreadsheet row number (header is row 1); empty for file-level issues")
    field: Optional[str] = None
    message: str


class ImportResult(BaseModel):
    entity: str
    dry_run: bool
    committed: bool = Field(description="True when rows were written to the database")
    total_rows: int
    valid_rows: int
    inserted: int
    rejected: int
    error_count: int
    errors: list[ImportIssue] = Field(default_factory=list, description="Capped at 200; error_count has the true number")
    warnings: list[str] = Field(default_factory=list)
