"""Module 2 - REST API for supply-chain data (suppliers, products, purchase orders, shipments, inventory) and CSV upload.

Mount it in app/main.py with:

    from app.api.routes import api_router
    app.include_router(api_router)

Endpoints (all under /api/v1)
    GET    /{entity}                list with skip / limit and the entity's filters
    GET    /{entity}/{id}           one record
    POST   /{entity}                create (201)
    PUT    /{entity}/{id}           replace all fields
    PATCH  /{entity}/{id}           change some fields
    DELETE /{entity}/{id}           delete (204; 409 while other records depend on it)
    POST   /uploads/{entity}        bulk CSV upload (?dry_run=true to validate only, ?all_or_nothing=false to keep valid rows)
    GET    /uploads/{entity}/template   header-only CSV template
    GET    /meta/counts             number of records per table
where {entity} is one of: suppliers, products, orders, shipments, inventory.

Error mapping: unknown id -> 404, duplicate / dependent records -> 409, invalid data -> 422 (Pydantic or business rules).
This module deliberately avoids `from __future__ import annotations`: FastAPI reads the real annotation objects.

Access control (Module 1): every endpoint needs a bearer token (POST /api/v1/auth/login). Read = any role; create / update /
upload = Admin or Manager; delete = Admin. Successful changes are written to the activity log with the caller's name.
The authentication, user-management, activity-log and alert endpoints live in app/api/auth_routes.py and are included below.
"""
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import PlainTextResponse
from sqlalchemy.orm import Session

from app.api import schemas as sc
from app.api.auth_routes import router as auth_router
from app.api.deps import API_PREFIX, require_permission
from app.core.security import AuthUser
from app.database.session import get_db
from app.services import auth_service as auth_svc
from app.services import csv_import as ci
from app.services import data_service as ds

log = logging.getLogger(__name__)
INT_FILTERS = {"supplier_id", "product_id", "po_id", "warehouse_id"}


def _http(e: ds.DataError) -> HTTPException:
    return HTTPException(status_code=e.status, detail=e.message)


def _filters(request: Request, allowed: tuple) -> dict:
    """Entity filters from the query string (type-converted); anything else except skip/limit is a 422."""
    out = {}
    for k, v in request.query_params.items():
        if k in ("skip", "limit"):
            continue
        if k not in allowed:
            raise HTTPException(status_code=422, detail=f"Unsupported filter '{k}'. Allowed: skip, limit, {', '.join(allowed) or 'none'}.")
        if k in INT_FILTERS:
            try:
                out[k] = int(v)
            except ValueError:
                raise HTTPException(status_code=422, detail=f"Filter '{k}' must be a whole number.")
        else:
            out[k] = v
    return out


def _crud_router(key: str) -> APIRouter:
    spec = ds.SPECS[key]
    Create, Update, Read = spec.create, spec.update, spec.read
    Page = sc.make_page_model(Read)
    tag = key.capitalize()
    router = APIRouter(prefix=f"/{key}", tags=[tag])
    filters_doc = ", ".join(spec.filters) or "none"

    @router.get("", response_model=Page, summary=f"List {key}", description=f"Paginated list. Filters: {filters_doc}.")
    def list_items(request: Request, skip: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=1000), db: Session = Depends(get_db),
                   user: AuthUser = Depends(require_permission("data.read"))):
        try:
            rows, total = ds.list_rows(db, key, skip, limit, **_filters(request, spec.filters))
        except ds.DataError as e:
            raise _http(e)
        return Page(items=[Read.model_validate(r) for r in rows], total=total, skip=skip, limit=limit)

    @router.get("/{row_id}", response_model=Read, summary=f"Get one {spec.label}")
    def get_item(row_id: int, db: Session = Depends(get_db), user: AuthUser = Depends(require_permission("data.read"))):
        try:
            return Read.model_validate(ds.get_row(db, key, row_id))
        except ds.DataError as e:
            raise _http(e)

    @router.post("", response_model=Read, status_code=201, summary=f"Create a {spec.label}")
    def create_item(payload: Create, db: Session = Depends(get_db), user: AuthUser = Depends(require_permission("data.write"))):
        try:
            obj = ds.create_row(db, key, payload)
        except ds.DataError as e:
            raise _http(e)
        auth_svc.log_activity(db, "DATA_CREATED", user, entity_type=key, entity_id=getattr(obj, spec.pk))
        return Read.model_validate(obj)

    @router.put("/{row_id}", response_model=Read, summary=f"Replace a {spec.label}")
    def replace_item(row_id: int, payload: Create, db: Session = Depends(get_db),
                     user: AuthUser = Depends(require_permission("data.write"))):
        try:
            obj = ds.update_row(db, key, row_id, payload.model_dump())
        except ds.DataError as e:
            raise _http(e)
        auth_svc.log_activity(db, "DATA_UPDATED", user, entity_type=key, entity_id=row_id, details={"mode": "replace"})
        return Read.model_validate(obj)

    @router.patch("/{row_id}", response_model=Read, summary=f"Change fields of a {spec.label}")
    def patch_item(row_id: int, payload: Update, db: Session = Depends(get_db),
                   user: AuthUser = Depends(require_permission("data.write"))):
        try:
            obj = ds.update_row(db, key, row_id, payload)
        except ds.DataError as e:
            raise _http(e)
        auth_svc.log_activity(db, "DATA_UPDATED", user, entity_type=key, entity_id=row_id,
                              details={"mode": "patch", "fields": sorted(payload.model_dump(exclude_unset=True))})
        return Read.model_validate(obj)

    @router.delete("/{row_id}", status_code=204, summary=f"Delete a {spec.label}")
    def delete_item(row_id: int, db: Session = Depends(get_db), user: AuthUser = Depends(require_permission("data.delete"))):
        try:
            ds.delete_row(db, key, row_id)
        except ds.DataError as e:
            raise _http(e)
        auth_svc.log_activity(db, "DATA_DELETED", user, entity_type=key, entity_id=row_id)
        return Response(status_code=204)

    return router


def _has_multipart() -> bool:
    for name in ("python_multipart", "multipart"):
        try:
            __import__(name)
            return True
        except ImportError:
            continue
    return False


def _upload_router() -> APIRouter:
    router = APIRouter(prefix="/uploads", tags=["CSV upload"])

    @router.get("/{entity}/template", response_class=PlainTextResponse, summary="Header-only CSV template")
    def template(entity: str, user: AuthUser = Depends(require_permission("data.read"))):
        try:
            return PlainTextResponse(ci.template_csv(entity), media_type="text/csv")
        except ci.CsvError as e:
            raise HTTPException(status_code=404, detail=str(e))

    if _has_multipart():
        from fastapi import File, UploadFile

        @router.post("/{entity}", response_model=sc.ImportResult, summary="Bulk CSV upload",
                     description="Validates every row, then inserts. dry_run=true only validates. all_or_nothing=true (default) "
                                 "writes nothing if any row is rejected; false writes the valid rows. Existing records are never "
                                 "overwritten.")
        def upload(entity: str, file: UploadFile = File(...), dry_run: bool = Query(False), all_or_nothing: bool = Query(True),
                   db: Session = Depends(get_db), user: AuthUser = Depends(require_permission("data.import"))):
            try:
                ds.get_spec(entity)
            except ds.DataError as e:
                raise _http(e)
            content = file.file.read(ci.MAX_BYTES + 1)
            result = ds.import_csv(db, entity, content, dry_run=dry_run, all_or_nothing=all_or_nothing)
            if result.total_rows == 0 and result.error_count:       # the file as a whole is unusable
                raise HTTPException(status_code=422, detail=result.errors[0].message)
            if result.committed:
                auth_svc.log_activity(db, "DATA_IMPORTED", user, entity_type=entity,
                                      details={"inserted": result.inserted, "rejected": result.rejected, "all_or_nothing": all_or_nothing})
            return result
    else:                                                          # keep the rest of the API working
        log.warning("python-multipart is not installed: CSV upload endpoint disabled. Run: python -m pip install python-multipart")

    return router


def _meta_router() -> APIRouter:
    router = APIRouter(prefix="/meta", tags=["Meta"])

    @router.get("/counts", summary="Number of records per table")
    def counts(db: Session = Depends(get_db), user: AuthUser = Depends(require_permission("data.read"))) -> dict:
        return ds.counts(db)

    return router


api_router = APIRouter(prefix=API_PREFIX)
api_router.include_router(auth_router)               # login, users, activity log, alerts (Module 1)
api_router.include_router(_meta_router())
api_router.include_router(_upload_router())       # before the {row_id} routes so '/uploads/...' is never read as an id
for _key in ds.ENTITIES:
    api_router.include_router(_crud_router(_key))
