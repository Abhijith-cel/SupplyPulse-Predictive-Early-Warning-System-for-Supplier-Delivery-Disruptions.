"""Copy the new supplier / product names from data/raw/*.csv into the existing database.

Non-destructive: only supplier_name and product_name are updated, matched by id. Users, alerts,
activity log and every other table and column are untouched.

Usage:  python -m scripts.rename_entities
"""
import pandas as pd
from sqlalchemy import update

from app.core.config import BASE_DIR
from app.database.session import SessionLocal
from app.models import Product, Supplier

RAW = BASE_DIR / "data" / "raw"


def main() -> None:
    sup = pd.read_csv(RAW / "suppliers.csv")
    prod = pd.read_csv(RAW / "products.csv")
    with SessionLocal() as db:
        for r in sup.itertuples():
            db.execute(update(Supplier).where(Supplier.supplier_id == int(r.supplier_id))
                       .values(supplier_name=r.supplier_name))
        for r in prod.itertuples():
            db.execute(update(Product).where(Product.product_id == int(r.product_id))
                       .values(product_name=r.product_name))
        db.commit()
    print(f"Renamed {len(sup)} suppliers and {len(prod)} products.")


if __name__ == "__main__":
    main()