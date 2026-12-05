"""Module 2 integration tests: FastAPI routes + data service + SQLAlchemy models on an in-memory SQLite database.

They run wherever FastAPI, SQLAlchemy, httpx and python-multipart are installed (your .venv); they are skipped otherwise.
Every record is created through the API itself - no sample data files are used.
The signed-in user is stubbed as an Admin (Module 1 access rules are covered in test_auth_api.py)."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")
pytest.importorskip("httpx")
try:
    import python_multipart  # noqa: F401
except ImportError:
    pytest.importorskip("multipart")

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import app.models.entities as E
from app.api.deps import get_current_user
from app.api.routes import api_router
from app.core.security import AuthUser
from app.database.base import Base
from app.database.session import get_db

API = "/api/v1"


@pytest.fixture()
def env():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)

    @event.listens_for(engine, "connect")
    def _fk(conn, _):
        conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    def override():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    app = FastAPI()
    app.include_router(api_router)
    app.dependency_overrides[get_db] = override
    # These tests are about data rules, not login: act as an Admin. Access control itself is tested in test_auth_api.py.
    app.dependency_overrides[get_current_user] = lambda: AuthUser(1, "tester", "Admin")
    yield TestClient(app), Session
    engine.dispose()


# ------------------------------------------------------------------ helpers (all go through the API)
def supplier(c, name="Acme", region="Europe", **kw):
    r = c.post(f"{API}/suppliers", json={"supplier_name": name, "region": region, "avg_lead_time": 10, "reliability_score": 0.9, **kw})
    assert r.status_code == 201, r.text
    return r.json()["supplier_id"]


def product(c, name="Widget", category="Tools"):
    r = c.post(f"{API}/products", json={"product_name": name, "category": category, "unit_price": 5.5, "reorder_point": 50, "safety_stock": 20})
    assert r.status_code == 201, r.text
    return r.json()["product_id"]


def order(c, s, p, **kw):
    body = {"supplier_id": s, "product_id": p, "order_date": "2025-03-01", "expected_delivery": "2025-03-15", "quantity": 100, **kw}
    r = c.post(f"{API}/orders", json=body)
    assert r.status_code == 201, r.text
    return r.json()["po_id"]


def base(c):
    s, p = supplier(c), product(c)
    return s, p, order(c, s, p)


def upload(c, entity, text, **params):
    return c.post(f"{API}/uploads/{entity}", params=params, files={"file": ("data.csv", text.encode(), "text/csv")})


# ------------------------------------------------------------------ suppliers CRUD
def test_supplier_crud_cycle(env):
    c, _ = env
    sid = supplier(c)
    got = c.get(f"{API}/suppliers/{sid}").json()
    assert got["supplier_name"] == "Acme" and got["created_at"] is not None
    assert c.patch(f"{API}/suppliers/{sid}", json={"reliability_score": 0.5}).json()["reliability_score"] == 0.5
    put = c.put(f"{API}/suppliers/{sid}", json={"supplier_name": "Acme2", "region": "Asia", "avg_lead_time": 3, "reliability_score": 0.7})
    assert put.status_code == 200 and put.json()["region"] == "Asia"
    assert c.delete(f"{API}/suppliers/{sid}").status_code == 204
    assert c.get(f"{API}/suppliers/{sid}").status_code == 404


def test_supplier_validation_and_duplicates(env):
    c, _ = env
    supplier(c, "Acme")
    bad = c.post(f"{API}/suppliers", json={"supplier_name": "X", "region": "Asia", "avg_lead_time": -1, "reliability_score": 2})
    assert bad.status_code == 422
    assert c.post(f"{API}/suppliers", json={"supplier_name": "X"}).status_code == 422
    assert c.post(f"{API}/suppliers", json={"supplier_name": "X", "region": "A", "avg_lead_time": 1, "reliability_score": 1, "colour": "red"}).status_code == 422
    dup = c.post(f"{API}/suppliers", json={"supplier_name": " acme ", "region": "Asia", "avg_lead_time": 1, "reliability_score": 0.5})
    assert dup.status_code == 409 and "already exists" in dup.json()["detail"]


def test_patch_rules(env):
    c, _ = env
    a, b = supplier(c, "A"), supplier(c, "B")
    assert c.patch(f"{API}/suppliers/{a}", json={}).status_code == 422                       # nothing to change
    assert c.patch(f"{API}/suppliers/{a}", json={"supplier_name": "b"}).status_code == 409   # would duplicate B
    assert c.patch(f"{API}/suppliers/{a}", json={"reliability_score": 3}).status_code == 422
    assert c.patch(f"{API}/suppliers/9999", json={"region": "X"}).status_code == 404
    assert c.patch(f"{API}/suppliers/{a}", json={"supplier_name": "A"}).status_code == 200   # keeping its own name is fine


def test_list_pagination_filters_and_errors(env):
    c, _ = env
    for i in range(5):
        supplier(c, f"S{i}", region="Asia" if i < 3 else "Europe")
    page = c.get(f"{API}/suppliers", params={"skip": 1, "limit": 2}).json()
    assert page["total"] == 5 and len(page["items"]) == 2 and page["skip"] == 1
    assert [s["supplier_name"] for s in page["items"]] == ["S1", "S2"]
    assert c.get(f"{API}/suppliers", params={"region": "Asia"}).json()["total"] == 3
    assert c.get(f"{API}/suppliers", params={"colour": "red"}).status_code == 422
    assert c.get(f"{API}/suppliers", params={"limit": 5000}).status_code == 422
    assert c.get(f"{API}/suppliers", params={"skip": -1}).status_code == 422
    assert c.get(f"{API}/orders", params={"supplier_id": "abc"}).status_code == 422


# ------------------------------------------------------------------ products / orders
def test_product_rules_and_duplicates(env):
    c, _ = env
    product(c, "Bolt", "HW")
    assert c.post(f"{API}/products", json={"product_name": "bolt", "category": "hw", "unit_price": 1, "reorder_point": 1, "safety_stock": 1}).status_code == 409
    product(c, "Bolt", "Other")                                                               # same name, different category is fine
    assert c.post(f"{API}/products", json={"product_name": "N", "category": "C", "unit_price": 0, "reorder_point": 1, "safety_stock": 1}).status_code == 422


def test_order_references_and_rules(env):
    c, _ = env
    s, p = supplier(c), product(c)
    miss = c.post(f"{API}/orders", json={"supplier_id": 99, "product_id": p, "order_date": "2025-03-01", "expected_delivery": "2025-03-05", "quantity": 5})
    assert miss.status_code == 422 and "Supplier 99 does not exist" in miss.json()["detail"]
    assert c.post(f"{API}/orders", json={"supplier_id": s, "product_id": 99, "order_date": "2025-03-01", "expected_delivery": "2025-03-05", "quantity": 5}).status_code == 422
    assert c.post(f"{API}/orders", json={"supplier_id": s, "product_id": p, "order_date": "2025-03-10", "expected_delivery": "2025-03-05", "quantity": 5}).status_code == 422
    po = order(c, s, p)
    assert c.get(f"{API}/orders/{po}").json()["status"] == "Open"
    again = c.post(f"{API}/orders", json={"supplier_id": s, "product_id": p, "order_date": "2025-03-01", "expected_delivery": "2025-03-15", "quantity": 100})
    assert again.status_code == 409
    # the merged record is re-validated: moving expected_delivery before the stored order_date fails
    assert c.patch(f"{API}/orders/{po}", json={"expected_delivery": "2025-02-01"}).status_code == 422
    assert c.patch(f"{API}/orders/{po}", json={"quantity": 250}).json()["quantity"] == 250
    assert len(c.get(f"{API}/orders", params={"supplier_id": s, "status": "Open"}).json()["items"]) == 1


def test_delete_is_blocked_while_records_depend_on_it(env):
    c, _ = env
    s, p, po = base(c)
    r = c.delete(f"{API}/suppliers/{s}")
    assert r.status_code == 409 and "purchase order" in r.json()["detail"]
    assert c.delete(f"{API}/products/{p}").status_code == 409
    c.post(f"{API}/shipments", json={"po_id": po, "dispatch_date": "2025-03-02", "status": "In Transit"})
    assert c.delete(f"{API}/orders/{po}").status_code == 409
    sh = c.get(f"{API}/shipments").json()["items"][0]["shipment_id"]
    assert c.delete(f"{API}/shipments/{sh}").status_code == 204
    assert c.delete(f"{API}/orders/{po}").status_code == 204
    assert c.delete(f"{API}/suppliers/{s}").status_code == 204
    assert c.delete(f"{API}/products/{p}").status_code == 204


# ------------------------------------------------------------------ shipments
def test_delivered_shipment_derives_days_and_marks_order_delivered(env):
    c, _ = env
    _, _, po = base(c)                                                   # order 2025-03-01, expected 2025-03-15
    r = c.post(f"{API}/shipments", json={"po_id": po, "dispatch_date": "2025-03-03", "actual_delivery_date": "2025-03-18", "status": "Delivered"})
    assert r.status_code == 201
    body = r.json()
    assert body["transit_days"] == 15 and body["delay_days"] == 3
    assert c.get(f"{API}/orders/{po}").json()["status"] == "Delivered"


def test_in_transit_shipment_has_no_derived_days_and_order_stays_open(env):
    c, _ = env
    _, _, po = base(c)
    body = c.post(f"{API}/shipments", json={"po_id": po, "dispatch_date": "2025-03-03", "status": "In Transit"}).json()
    assert body["delay_days"] is None and body["transit_days"] is None
    assert c.get(f"{API}/orders/{po}").json()["status"] == "Open"


def test_shipment_rules(env):
    c, _ = env
    _, _, po = base(c)
    assert c.post(f"{API}/shipments", json={"po_id": 999, "dispatch_date": "2025-03-03", "status": "In Transit"}).status_code == 422
    early = c.post(f"{API}/shipments", json={"po_id": po, "dispatch_date": "2025-02-20", "status": "In Transit"})
    assert early.status_code == 422 and "before the order date" in early.json()["detail"]
    assert c.post(f"{API}/shipments", json={"po_id": po, "dispatch_date": "2025-03-03", "status": "Delivered"}).status_code == 422
    assert c.post(f"{API}/shipments", json={"po_id": po, "dispatch_date": "2025-03-03", "status": "In Transit", "delay_days": 2}).status_code == 422
    assert c.post(f"{API}/shipments", json={"po_id": po, "dispatch_date": "2025-03-03", "status": "In Transit"}).status_code == 201
    assert c.post(f"{API}/shipments", json={"po_id": po, "dispatch_date": "2025-03-04", "status": "In Transit"}).status_code == 409   # one per order


def test_delivering_a_shipment_by_patch_recomputes_everything(env):
    c, _ = env
    _, _, po = base(c)
    sid = c.post(f"{API}/shipments", json={"po_id": po, "dispatch_date": "2025-03-03", "status": "In Transit"}).json()["shipment_id"]
    r = c.patch(f"{API}/shipments/{sid}", json={"status": "Delivered", "actual_delivery_date": "2025-03-13"})
    assert r.status_code == 200 and r.json()["delay_days"] == -2 and r.json()["transit_days"] == 10
    assert c.get(f"{API}/orders/{po}").json()["status"] == "Delivered"
    assert c.patch(f"{API}/shipments/{sid}", json={"status": "In Transit"}).status_code == 422      # still has a delivery date
    back = c.patch(f"{API}/shipments/{sid}", json={"status": "In Transit", "actual_delivery_date": None})
    assert back.status_code == 200 and back.json()["delay_days"] is None
    assert c.get(f"{API}/orders/{po}").json()["status"] == "Open"
    assert c.get(f"{API}/shipments", params={"status": "In Transit"}).json()["total"] == 1


# ------------------------------------------------------------------ inventory / meta
def test_inventory_rules(env):
    c, _ = env
    p = product(c)
    body = {"product_id": p, "warehouse_id": 1, "date": "2025-04-01", "stock_level": 40, "reorder_point": 10}
    assert c.post(f"{API}/inventory", json=body).status_code == 201
    assert c.post(f"{API}/inventory", json=body).status_code == 409                                  # one row per product/warehouse/day
    assert c.post(f"{API}/inventory", json={**body, "date": "2025-04-02", "stock_level": -3}).status_code == 422
    assert c.post(f"{API}/inventory", json={**body, "product_id": 77, "date": "2025-04-03"}).status_code == 422
    assert c.post(f"{API}/inventory", json={**body, "warehouse_id": 2}).status_code == 201
    assert c.get(f"{API}/inventory", params={"warehouse_id": 2}).json()["total"] == 1
    inv = c.get(f"{API}/inventory").json()["items"][0]["inventory_id"]
    assert c.patch(f"{API}/inventory/{inv}", json={"stock_level": 35}).json()["stock_level"] == 35
    assert c.delete(f"{API}/inventory/{inv}").status_code == 204


def test_meta_counts(env):
    c, _ = env
    assert c.get(f"{API}/meta/counts").json() == {k: 0 for k in ("suppliers", "products", "orders", "shipments", "inventory")}
    base(c)
    got = c.get(f"{API}/meta/counts").json()
    assert got["suppliers"] == got["products"] == got["orders"] == 1


# ------------------------------------------------------------------ CSV upload
SUP_CSV = "supplier_name,region,avg_lead_time,reliability_score\nAlpha,Asia,10,0.9\nBeta,Europe,4,0.5\n"


def test_template_download(env):
    c, _ = env
    r = c.get(f"{API}/uploads/orders/template")
    assert r.status_code == 200 and r.text.strip() == "po_id,supplier_id,product_id,order_date,expected_delivery,quantity,status"
    assert c.get(f"{API}/uploads/alerts/template").status_code == 404


def test_dry_run_validates_without_writing(env):
    c, _ = env
    r = upload(c, "suppliers", SUP_CSV, dry_run="true").json()
    assert r["valid_rows"] == 2 and r["inserted"] == 0 and not r["committed"] and r["dry_run"]
    assert c.get(f"{API}/meta/counts").json()["suppliers"] == 0


def test_upload_inserts_and_second_upload_is_rejected_as_duplicates(env):
    c, _ = env
    first = upload(c, "suppliers", SUP_CSV).json()
    assert first["inserted"] == 2 and first["committed"] and first["error_count"] == 0
    second = upload(c, "suppliers", SUP_CSV).json()
    assert second["inserted"] == 0 and second["error_count"] == 2 and not second["committed"]
    assert "Already exists" in second["errors"][0]["message"]
    assert c.get(f"{API}/meta/counts").json()["suppliers"] == 2                                  # nothing doubled


def test_all_or_nothing_versus_partial_import(env):
    c, _ = env
    csv = SUP_CSV + "Bad,Asia,-4,0.9\n"
    blocked = upload(c, "suppliers", csv).json()
    assert blocked["inserted"] == 0 and blocked["rejected"] == 1 and blocked["valid_rows"] == 2
    assert blocked["errors"][0]["row"] == 4 and blocked["errors"][0]["field"] == "avg_lead_time"
    assert c.get(f"{API}/meta/counts").json()["suppliers"] == 0
    partial = upload(c, "suppliers", csv, all_or_nothing="false").json()
    assert partial["inserted"] == 2 and partial["rejected"] == 1 and partial["committed"]
    assert c.get(f"{API}/meta/counts").json()["suppliers"] == 2


def test_upload_reports_missing_references_per_row(env):
    c, _ = env
    s, p = supplier(c), product(c)
    csv = (f"supplier_id,product_id,order_date,expected_delivery,quantity\n{s},{p},2025-03-01,2025-03-09,10\n"
           f"99,{p},2025-03-01,2025-03-09,10\n{s},88,2025-03-01,2025-03-09,10\n")
    r = upload(c, "orders", csv).json()
    msgs = {(e["row"], e["field"]): e["message"] for e in r["errors"]}
    assert "Supplier 99 does not exist" in msgs[(3, "supplier_id")] and "Product 88 does not exist" in msgs[(4, "product_id")]
    assert r["inserted"] == 0
    ok = upload(c, "orders", csv, all_or_nothing="false").json()
    assert ok["inserted"] == 1


def test_explicit_ids_are_kept_and_can_be_referenced_by_a_later_upload(env):
    c, _ = env
    s, p = supplier(c), product(c)
    orders_csv = (f"po_id,supplier_id,product_id,order_date,expected_delivery,quantity\n"
                  f"500,{s},{p},2025-03-01,2025-03-09,10\n,{s},{p},2025-03-02,2025-03-09,11\n501,{s},{p},2025-03-03,2025-03-09,12\n")
    r = upload(c, "orders", orders_csv).json()
    assert r["inserted"] == 3 and r["error_count"] == 0
    ids = sorted(o["po_id"] for o in c.get(f"{API}/orders").json()["items"])
    assert 500 in ids and 501 in ids and len(set(ids)) == 3
    ship = upload(c, "shipments", "po_id,dispatch_date,actual_delivery_date,status\n500,2025-03-02,2025-03-11,Delivered\n501,2025-03-04,,In Transit\n").json()
    assert ship["inserted"] == 2
    items = {x["po_id"]: x for x in c.get(f"{API}/shipments").json()["items"]}
    assert items[500]["delay_days"] == 2 and items[500]["transit_days"] == 9 and items[501]["delay_days"] is None
    assert c.get(f"{API}/orders/500").json()["status"] == "Delivered" and c.get(f"{API}/orders/501").json()["status"] == "Open"
    clash = upload(c, "orders", f"po_id,supplier_id,product_id,order_date,expected_delivery,quantity\n500,{s},{p},2025-04-01,2025-04-09,5\n").json()
    assert "500 already exists" in clash["errors"][0]["message"]


def test_shipment_upload_checks_dispatch_against_order_date(env):
    c, _ = env
    _, _, po = base(c)
    r = upload(c, "shipments", f"po_id,dispatch_date,status\n{po},2025-02-01,In Transit\n").json()
    assert r["inserted"] == 0 and "before the order date" in r["errors"][0]["message"]


def test_unusable_files_give_422_and_nothing_is_written(env):
    c, _ = env
    assert upload(c, "suppliers", "").status_code == 422
    assert upload(c, "suppliers", "supplier_name,region\nA,Asia\n").status_code == 422
    assert upload(c, "suppliers", "supplier_name,region,avg_lead_time,reliability_score\n").status_code == 422
    assert upload(c, "alerts", SUP_CSV).status_code == 404
    assert c.get(f"{API}/meta/counts").json()["suppliers"] == 0


def test_upload_inventory_and_products(env):
    c, _ = env
    r = upload(c, "products", "product_name,category,unit_price,reorder_point,safety_stock\nBolt,HW,0.5,100,30\nNut,HW,0.3,100,30\n").json()
    assert r["inserted"] == 2
    pid = c.get(f"{API}/products").json()["items"][0]["product_id"]
    inv = upload(c, "inventory", f"product_id,warehouse_id,date,stock_level,reorder_point\n{pid},1,2025-01-01,50,10\n{pid},1,2025-01-02,45,10\n").json()
    assert inv["inserted"] == 2


# ------------------------------------------------------------------ existing data is preserved
def test_failed_operations_leave_existing_rows_untouched(env):
    c, Session = env
    s, p, po = base(c)
    before = c.get(f"{API}/meta/counts").json()
    upload(c, "orders", f"supplier_id,product_id,order_date,expected_delivery,quantity\n{s},{p},2025-05-01,2025-05-09,5\n99,{p},2025-05-01,2025-05-09,5\n")
    c.post(f"{API}/suppliers", json={"supplier_name": "Acme", "region": "X", "avg_lead_time": 1, "reliability_score": 1})
    c.delete(f"{API}/suppliers/{s}")
    assert c.get(f"{API}/meta/counts").json() == before
    with Session() as db:
        assert db.scalar(select(E.Supplier.supplier_name).where(E.Supplier.supplier_id == s)) == "Acme"


def test_module2_does_not_touch_alert_or_prediction_tables(env):
    c, Session = env
    base(c)
    with Session() as db:
        assert db.scalars(select(E.Alert)).first() is None and db.scalars(select(E.Prediction)).first() is None
