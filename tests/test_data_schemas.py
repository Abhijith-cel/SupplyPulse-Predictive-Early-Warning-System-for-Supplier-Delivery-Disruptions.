"""Module 2 - Pydantic request validation (pure: needs only pydantic)."""
import datetime as dt

import pytest
from pydantic import ValidationError

from app.api import schemas as sc

D = dt.date


def good_supplier(**kw):
    return {"supplier_name": " Acme ", "region": "Europe", "avg_lead_time": 12, "reliability_score": 0.9, **kw}


def good_order(**kw):
    return {"supplier_id": 1, "product_id": 2, "order_date": "2025-03-01", "expected_delivery": "2025-03-15", "quantity": 100, **kw}


# ------------------------------------------------------------------ suppliers / products
def test_supplier_valid_is_trimmed():
    s = sc.SupplierCreate(**good_supplier())
    assert s.supplier_name == "Acme" and s.avg_lead_time == 12.0


@pytest.mark.parametrize("bad", [{"supplier_name": "  "}, {"supplier_name": "x" * 121}, {"region": ""},
                                 {"avg_lead_time": 0}, {"avg_lead_time": -3}, {"avg_lead_time": 400},
                                 {"reliability_score": 1.2}, {"reliability_score": -0.1}, {"avg_lead_time": "soon"}])
def test_supplier_rejects_bad_values(bad):
    with pytest.raises(ValidationError):
        sc.SupplierCreate(**good_supplier(**bad))


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError) as e:
        sc.SupplierCreate(**good_supplier(colour="red"))
    assert "colour" in str(e.value)


def test_required_fields():
    with pytest.raises(ValidationError) as e:
        sc.SupplierCreate(supplier_name="A")
    assert {err["loc"][0] for err in e.value.errors()} == {"region", "avg_lead_time", "reliability_score"}


@pytest.mark.parametrize("bad", [{"unit_price": 0}, {"unit_price": -1}, {"reorder_point": -1}, {"safety_stock": -5},
                                 {"reorder_point": 1.5}, {"category": " "}])
def test_product_rejects_bad_values(bad):
    base = {"product_name": "Widget", "category": "Tools", "unit_price": 9.5, "reorder_point": 50, "safety_stock": 20}
    assert sc.ProductCreate(**base).unit_price == 9.5
    with pytest.raises(ValidationError):
        sc.ProductCreate(**{**base, **bad})


# ------------------------------------------------------------------ orders
def test_order_defaults_and_dates_parse():
    o = sc.OrderCreate(**good_order())
    assert o.status == "Open" and o.order_date == D(2025, 3, 1)


@pytest.mark.parametrize("bad", [{"quantity": 0}, {"quantity": -4}, {"quantity": 2.5}, {"status": "Cancelled"},
                                 {"supplier_id": 0}, {"order_date": "01/03/2025"}, {"expected_delivery": "2025-02-01"}])
def test_order_rejects_bad_values(bad):
    with pytest.raises(ValidationError):
        sc.OrderCreate(**good_order(**bad))


def test_order_same_day_delivery_is_allowed():
    assert sc.OrderCreate(**good_order(expected_delivery="2025-03-01"))


# ------------------------------------------------------------------ shipments
def good_ship(**kw):
    return {"po_id": 1, "dispatch_date": "2025-03-02", "status": "In Transit", **kw}


def test_shipment_in_transit_and_delivered():
    assert sc.ShipmentCreate(**good_ship()).actual_delivery_date is None
    assert sc.ShipmentCreate(**good_ship(status="Delivered", actual_delivery_date="2025-03-10")).status == "Delivered"


@pytest.mark.parametrize("bad", [{"status": "Delivered"},                                          # no delivery date
                                 {"actual_delivery_date": "2025-03-10"},                           # in transit with a delivery date
                                 {"status": "Delivered", "actual_delivery_date": "2025-03-01"},    # before dispatch
                                 {"status": "Lost"}, {"delay_days": 3}, {"transit_days": 8}])      # derived fields are not inputs
def test_shipment_rejects_inconsistent_input(bad):
    with pytest.raises(ValidationError):
        sc.ShipmentCreate(**good_ship(**bad))


# ------------------------------------------------------------------ inventory
@pytest.mark.parametrize("bad", [{"stock_level": -1}, {"warehouse_id": 0}, {"date": "yesterday"}, {"reorder_point": -2}])
def test_inventory_rejects_bad_values(bad):
    base = {"product_id": 1, "warehouse_id": 2, "date": "2025-01-01", "stock_level": 40, "reorder_point": 10}
    assert sc.InventoryCreate(**base).stock_level == 40
    with pytest.raises(ValidationError):
        sc.InventoryCreate(**{**base, **bad})


# ------------------------------------------------------------------ generated update / page models
def test_update_models_keep_constraints_but_every_field_is_optional():
    assert sc.SupplierUpdate().model_dump(exclude_unset=True) == {}
    assert sc.SupplierUpdate(reliability_score=0.5).model_dump(exclude_unset=True) == {"reliability_score": 0.5}
    with pytest.raises(ValidationError):
        sc.SupplierUpdate(reliability_score=2)
    with pytest.raises(ValidationError):
        sc.OrderUpdate(quantity=0)
    with pytest.raises(ValidationError):
        sc.ShipmentUpdate(status="Lost")
    with pytest.raises(ValidationError):
        sc.ProductUpdate(unknown=1)
    assert sc.ShipmentUpdate(actual_delivery_date=None).model_dump(exclude_unset=True) == {"actual_delivery_date": None}


def test_update_model_names_and_all_entities_covered():
    for create, update in ((sc.SupplierCreate, sc.SupplierUpdate), (sc.ProductCreate, sc.ProductUpdate), (sc.OrderCreate, sc.OrderUpdate),
                           (sc.ShipmentCreate, sc.ShipmentUpdate), (sc.InventoryCreate, sc.InventoryUpdate)):
        assert set(update.model_fields) == set(create.model_fields)
        assert update.__name__ == create.__name__.replace("Create", "Update")


def test_read_models_serialise_legacy_rows_without_business_rules():
    class Row:                      # a stored order whose dates violate today's rules must still be readable
        po_id, supplier_id, product_id, quantity, status = 1, 1, 1, -5, "Weird"
        order_date, expected_delivery = D(2025, 5, 1), D(2025, 4, 1)
    r = sc.OrderRead.model_validate(Row())
    assert r.quantity == -5


def test_page_model():
    Page = sc.make_page_model(sc.SupplierRead)
    p = Page(items=[], total=0, skip=0, limit=100)
    assert Page.__name__ == "SupplierPage" and p.total == 0


def test_import_result_model_defaults():
    r = sc.ImportResult(entity="orders", dry_run=True, committed=False, total_rows=2, valid_rows=1, inserted=0, rejected=1,
                        error_count=1, errors=[sc.ImportIssue(row=3, field="quantity", message="bad")])
    assert r.warnings == [] and r.errors[0].row == 3
