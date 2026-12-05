"""
Synthetic supply-chain data generator.

Relationships built in (so ML has real signal to learn):
  * Supplier reliability drives delay probability and delay size.
  * Demand = trend x yearly seasonality x weekday pattern x promotions + spikes + anomalies.
  * Inventory is SIMULATED day by day: stock falls with sales and rises when a purchase order
    arrives. A PO is raised when stock hits the reorder point, so delays cause real stockouts.

Usage:
  python -m data.generate_data                       # defaults, writes CSVs + loads database
  python -m data.generate_data --suppliers 40 --products 80 --seed 7
  python -m data.generate_data --csv-only            # skip database
Note: results are synthetic; model accuracy on this data does not imply real-world accuracy.
"""
import argparse
import datetime as dt
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
from app.core.config import BASE_DIR
from data.names import product_names, supplier_names

log = logging.getLogger(__name__)
RAW_DIR = BASE_DIR / "data" / "raw"
REGIONS = ["North India", "West India", "South India", "East India", "Central India"]
CATEGORIES = ["Electronics", "Apparel", "Home & Kitchen", "Grocery", "Sports", "Health"]
HIGH_DEMAND_SHARE = 0.2   # fraction of products that are fast movers


def generate(n_suppliers=30, n_products=50, n_warehouses=3,
             start="2024-01-01", end="2025-12-31", seed=42) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, freq="D")
    n_days = len(days)

    # ---- suppliers: ~25% unreliable, rest reliable --------------------------------
    rel = np.where(rng.random(n_suppliers) < 0.25,
                   rng.uniform(0.55, 0.78, n_suppliers), rng.uniform(0.86, 0.99, n_suppliers))
    suppliers = pd.DataFrame({
        "supplier_id": np.arange(1, n_suppliers + 1),
        "supplier_name": [f"Supplier {i:03d}" for i in range(1, n_suppliers + 1)],
        "region": rng.choice(REGIONS, n_suppliers, p=[0.25, 0.25, 0.25, 0.15, 0.10]),
        "avg_lead_time": rng.integers(5, 31, n_suppliers).astype(float),
        "reliability_score": rel.round(3),
    })
    suppliers["supplier_name"] = supplier_names(suppliers["region"].tolist(), seed)

    # ---- products -----------------------------------------------------------------
    fast = rng.random(n_products) < HIGH_DEMAND_SHARE
    base_demand = np.where(fast, rng.uniform(60, 140, n_products), rng.uniform(3, 30, n_products))
    prod_supplier = rng.integers(1, n_suppliers + 1, n_products)   # primary supplier per product
    lead = suppliers.set_index("supplier_id").loc[prod_supplier, "avg_lead_time"].to_numpy()
    safety = np.ceil(base_demand * 4).astype(int)
    products = pd.DataFrame({
        "product_id": np.arange(1, n_products + 1),
        "product_name": [f"Product P{i:03d}" for i in range(1, n_products + 1)],
        "category": rng.choice(CATEGORIES, n_products),
        "unit_price": (rng.uniform(5, 400, n_products) * 20).round(0),   # rupees
        "reorder_point": np.ceil(base_demand * lead + safety).astype(int),
        "safety_stock": safety,
    })
    products["product_name"] = product_names(products["category"].tolist(), seed)

    # ---- sales --------------------------------------------------------------------
    t = np.arange(n_days)
    doy = days.day_of_year.to_numpy()
    month = days.month.to_numpy()
    weekday = days.day_of_week.to_numpy()
    season_flag = np.isin(month, [10, 11])   # festive season (Diwali).astype(int)
    sales_rows = []
    sales_by_product = {}
    for i, pid in enumerate(products["product_id"]):
        phase = rng.uniform(0, 2 * math.pi)
        trend = 1 + rng.uniform(-0.1, 0.4) * t / n_days
        seasonal = 1 + 0.25 * np.sin(2 * math.pi * doy / 365 + phase) + 0.3 * season_flag
        weekly = 1 + 0.12 * (weekday >= 5)
        promo = (rng.random(n_days) < 0.06).astype(int)
        mean = base_demand[i] * trend * seasonal * weekly * (1 + 0.45 * promo)
        units = rng.poisson(mean).astype(float)
        spike = rng.random(n_days) < 0.01            # demand spikes
        units[spike] *= rng.uniform(1.8, 3.0, spike.sum())
        drop = rng.random(n_days) < 0.004            # abnormal drops
        units[drop] *= rng.uniform(0.0, 0.2, drop.sum())
        units = np.round(units).astype(int)
        sales_by_product[pid] = units
        sales_rows.append(pd.DataFrame({"product_id": pid, "date": days.date, "units_sold": units,
                                        "promotions": promo, "seasonality_flag": season_flag}))
    sales = pd.concat(sales_rows, ignore_index=True)
    sales.insert(0, "sales_id", np.arange(1, len(sales) + 1))

    # ---- inventory + purchase orders + shipments (day-by-day simulation) ---------
    shares = rng.dirichlet(np.ones(n_warehouses) * 4, n_products)   # warehouse demand split
    sup_idx = suppliers.set_index("supplier_id")
    inv_rows, po_rows, ship_rows = [], [], []
    po_id = ship_id = 1
    end_date = days[-1].date()

    for i, pid in enumerate(products["product_id"]):
        sid = int(prod_supplier[i])
        s_rel = float(sup_idx.at[sid, "reliability_score"])
        s_lead = float(sup_idx.at[sid, "avg_lead_time"])
        for w in range(n_warehouses):
            share = shares[i, w]
            demand = sales_by_product[pid] * share
            reorder = max(1, int(products.at[i, "reorder_point"] * share))
            avg_d = max(0.5, base_demand[i] * share)
            stock = reorder * 2.5
            pending = None   # (arrival_index, quantity, po_id)
            for d in range(n_days):
                if pending and d >= pending[0]:
                    stock += pending[1]
                    pending = None
                stock = max(0.0, stock - demand[d])          # unmet demand is lost -> stockout
                inv_rows.append((pid, w + 1, days[d].date(), int(round(stock)), reorder))
                if pending is None and stock <= reorder and d < n_days - 1:
                    qty = int(math.ceil(avg_d * (s_lead + 25)))
                    lt = max(2, int(round(s_lead + rng.normal(0, 1.5))))
                    # delay: probability and size depend on supplier reliability
                    delayed = rng.random() < (1 - s_rel) * 1.3
                    delay = 0
                    if delayed:
                        delay = int(rng.integers(1, 6))
                        if rng.random() < 0.12:               # occasional major delay
                            delay += int(rng.integers(8, 20))
                    elif rng.random() < 0.15:
                        delay = -1                            # slightly early
                    dispatch = d + int(rng.integers(1, 4))
                    arrive = d + lt + delay
                    arrive = max(arrive, dispatch + 1)
                    odate = days[d].date()
                    exp = (days[d] + pd.Timedelta(days=lt)).date()
                    arr_date = (days[d] + pd.Timedelta(days=arrive - d)).date()
                    done = arr_date <= end_date
                    po_rows.append((po_id, sid, pid, odate, exp, qty, "Delivered" if done else "Open"))
                    ship_rows.append((ship_id, po_id, (days[d] + pd.Timedelta(days=dispatch - d)).date(),
                                      arr_date if done else None, "Delivered" if done else "In Transit",
                                      (arr_date - exp).days if done else None,
                                      (arr_date - (days[d] + pd.Timedelta(days=dispatch - d)).date()).days if done else None))
                    pending = (arrive, qty, po_id)
                    po_id += 1
                    ship_id += 1

    inventory = pd.DataFrame(inv_rows, columns=["product_id", "warehouse_id", "date", "stock_level", "reorder_point"])
    inventory.insert(0, "inventory_id", np.arange(1, len(inventory) + 1))
    pos = pd.DataFrame(po_rows, columns=["po_id", "supplier_id", "product_id", "order_date",
                                         "expected_delivery", "quantity", "status"])
    ships = pd.DataFrame(ship_rows, columns=["shipment_id", "po_id", "dispatch_date", "actual_delivery_date",
                                             "status", "delay_days", "transit_days"])
    return {"suppliers": suppliers, "products": products, "purchase_orders": pos,
            "shipments": ships, "inventory": inventory, "sales_history": sales}


def save_csv(tables: dict[str, pd.DataFrame], out_dir: Path = RAW_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
        log.info("Wrote %s (%d rows)", name, len(df))


def load_to_db(tables: dict[str, pd.DataFrame], reset: bool = True) -> None:
    from sqlalchemy import insert
    from app.database.init_db import init_db
    from app.database.session import SessionLocal
    from app.models import Inventory, Product, PurchaseOrder, SalesHistory, Shipment, Supplier

    init_db(reset=reset)
    order = [("suppliers", Supplier), ("products", Product), ("purchase_orders", PurchaseOrder),
             ("shipments", Shipment), ("inventory", Inventory), ("sales_history", SalesHistory)]
    with SessionLocal() as db:
        for name, model in order:
            df = tables[name].astype(object)
            records = df.where(df.notna(), None).to_dict("records")
            for i in range(0, len(records), 5000):
                db.execute(insert(model), records[i:i + 5000])
            db.commit()
            log.info("Loaded %s (%d rows)", name, len(records))


def main() -> None:
    p = argparse.ArgumentParser(description="Generate SupplyPulse synthetic data")
    p.add_argument("--suppliers", type=int, default=30)
    p.add_argument("--products", type=int, default=50)
    p.add_argument("--warehouses", type=int, default=3)
    p.add_argument("--start", default="2024-01-01")
    p.add_argument("--end", default="2025-12-31")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--csv-only", action="store_true")
    a = p.parse_args()
    from app.core.logging_config import setup_logging
    setup_logging()
    tables = generate(a.suppliers, a.products, a.warehouses, a.start, a.end, a.seed)
    save_csv(tables)
    if not a.csv_only:
        load_to_db(tables)
    print({k: len(v) for k, v in tables.items()})


if __name__ == "__main__":
    main()