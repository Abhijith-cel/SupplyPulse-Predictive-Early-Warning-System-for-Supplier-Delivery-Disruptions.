"""FastAPI entry point.  Run:  python -m app.main"""
import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from sqlalchemy import func, select, text

from app.api.routes import api_router          # includes /api/v1/auth/*, /users, /activity-log, /alerts and the data endpoints
from app.core.config import get_settings
from app.core.logging_config import setup_logging
from app.database.init_db import init_db
from app.database.session import SessionLocal
from app.models import Alert, Inventory, Product, PurchaseOrder, SalesHistory, Shipment, Supplier

setup_logging()
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    log.info("SupplyPulse API started")
    yield


app = FastAPI(title="SupplyPulse API", version="0.1.0", lifespan=lifespan)
app.include_router(api_router)


@app.get("/health")
def health() -> dict:
    """Reports API status, database connectivity and row counts per table."""
    try:
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))
            models = {"suppliers": Supplier, "products": Product, "purchase_orders": PurchaseOrder,
                      "shipments": Shipment, "inventory": Inventory, "sales_history": SalesHistory,
                      "alerts": Alert}
            counts = {k: db.scalar(select(func.count()).select_from(m)) for k, m in models.items()}
        return {"status": "ok", "database": "connected", "counts": counts}
    except Exception:
        log.exception("Health check failed")
        return {"status": "error", "database": "unavailable", "counts": {}}


if __name__ == "__main__":
    s = get_settings()
    uvicorn.run("app.main:app", host=s.API_HOST, port=s.API_PORT, reload=False)