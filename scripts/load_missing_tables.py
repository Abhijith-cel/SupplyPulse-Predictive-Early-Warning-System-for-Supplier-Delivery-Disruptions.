"""Fill EMPTY database tables from data/raw/*.csv without resetting anything (users and alerts are kept).

Run:  python -m scripts.load_missing_tables
Tables that already have rows are left untouched.
"""
import pandas as pd
from sqlalchemy import Date, DateTime, func, insert, select

from app.core.config import BASE_DIR
from app.database.init_db import init_db
from app.database.session import SessionLocal
from app.models import Inventory, Product, PurchaseOrder, SalesHistory, Shipment, Supplier

RAW = BASE_DIR / "data" / "raw"
ORDER = [("suppliers", Supplier), ("products", Product), ("purchase_orders", PurchaseOrder),
         ("shipments", Shipment), ("inventory", Inventory), ("sales_history", SalesHistory)]


def main() -> None:
    init_db(reset=False)
    with SessionLocal() as db:
        for name, model in ORDER:
            if db.scalar(select(func.count()).select_from(model)):
                print(f"{name}: already has rows, skipped")
                continue
            path = RAW / f"{name}.csv"
            if not path.exists():
                print(f"{name}: {path} not found, skipped")
                continue
            df = pd.read_csv(path)
            cols = {c.name: c for c in model.__table__.columns}
            df = df[[c for c in df.columns if c in cols]]
            for c in df.columns:
                if isinstance(cols[c].type, (Date, DateTime)):
                    s = pd.to_datetime(df[c], errors="coerce")
                    df[c] = s.dt.date if isinstance(cols[c].type, Date) else s.dt.to_pydatetime()
            df = df.astype(object).where(df.notna(), None)
            records = df.to_dict("records")
            for i in range(0, len(records), 5000):
                db.execute(insert(model), records[i:i + 5000])
            db.commit()
            print(f"{name}: loaded {len(records)} rows")


if __name__ == "__main__":
    main()