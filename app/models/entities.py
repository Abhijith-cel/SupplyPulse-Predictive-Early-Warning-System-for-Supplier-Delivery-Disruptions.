"""All SQLAlchemy models (9 tables)."""
import datetime as dt

from sqlalchemy import Date, DateTime, Float, ForeignKey, Index, Integer, String, Text, func, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base


class Supplier(Base):
    __tablename__ = "suppliers"
    supplier_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    supplier_name: Mapped[str] = mapped_column(String(120), unique=True)
    region: Mapped[str] = mapped_column(String(50), index=True)
    avg_lead_time: Mapped[float] = mapped_column(Float)
    reliability_score: Mapped[float] = mapped_column(Float)  # 0-1
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, server_default=func.now())
    purchase_orders: Mapped[list["PurchaseOrder"]] = relationship(back_populates="supplier")


class Product(Base):
    __tablename__ = "products"
    product_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    product_name: Mapped[str] = mapped_column(String(120))
    category: Mapped[str] = mapped_column(String(60), index=True)
    unit_price: Mapped[float] = mapped_column(Float)
    reorder_point: Mapped[int] = mapped_column(Integer)
    safety_stock: Mapped[int] = mapped_column(Integer)


class PurchaseOrder(Base):
    __tablename__ = "purchase_orders"
    po_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    supplier_id: Mapped[int] = mapped_column(ForeignKey("suppliers.supplier_id"), index=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.product_id"), index=True)
    order_date: Mapped[dt.date] = mapped_column(Date, index=True)
    expected_delivery: Mapped[dt.date] = mapped_column(Date)
    quantity: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(20))  # Open / Delivered
    supplier: Mapped["Supplier"] = relationship(back_populates="purchase_orders")
    shipment: Mapped["Shipment"] = relationship(back_populates="purchase_order", uselist=False)


class Shipment(Base):
    __tablename__ = "shipments"
    shipment_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    po_id: Mapped[int] = mapped_column(ForeignKey("purchase_orders.po_id"), unique=True)
    dispatch_date: Mapped[dt.date] = mapped_column(Date)
    actual_delivery_date: Mapped[dt.date | None] = mapped_column(Date, nullable=True)
    status: Mapped[str] = mapped_column(String(20))  # In Transit / Delivered
    delay_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    transit_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    purchase_order: Mapped["PurchaseOrder"] = relationship(back_populates="shipment")


class Inventory(Base):
    __tablename__ = "inventory"
    inventory_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.product_id"))
    warehouse_id: Mapped[int] = mapped_column(Integer)
    date: Mapped[dt.date] = mapped_column(Date)
    stock_level: Mapped[int] = mapped_column(Integer)
    reorder_point: Mapped[int] = mapped_column(Integer)
    __table_args__ = (Index("ix_inventory_prod_wh_date", "product_id", "warehouse_id", "date"),)


class SalesHistory(Base):
    __tablename__ = "sales_history"
    sales_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.product_id"))
    date: Mapped[dt.date] = mapped_column(Date)
    units_sold: Mapped[int] = mapped_column(Integer)
    promotions: Mapped[int] = mapped_column(Integer, default=0)  # 0/1
    seasonality_flag: Mapped[int] = mapped_column(Integer, default=0)  # 0/1
    __table_args__ = (Index("ix_sales_prod_date", "product_id", "date"),)


class Prediction(Base):
    __tablename__ = "predictions"
    prediction_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[int | None] = mapped_column(ForeignKey("products.product_id"), nullable=True, index=True)
    prediction_type: Mapped[str] = mapped_column(String(30), index=True)  # delay / demand / stockout
    prediction_value: Mapped[float] = mapped_column(Float)
    risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    prediction_date: Mapped[dt.datetime] = mapped_column(DateTime, server_default=func.now())
    model_version: Mapped[str] = mapped_column(String(30))


class Alert(Base):
    __tablename__ = "alerts"
    alert_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    alert_type: Mapped[str] = mapped_column(String(40))
    product_id: Mapped[int | None] = mapped_column(ForeignKey("products.product_id"), nullable=True)
    supplier_id: Mapped[int | None] = mapped_column(ForeignKey("suppliers.supplier_id"), nullable=True)
    severity: Mapped[str] = mapped_column(String(20))  # INFO / WARNING / HIGH / CRITICAL
    message: Mapped[str] = mapped_column(Text)
    risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, server_default=func.now())
    # OPEN / ACKNOWLEDGED / RESOLVED  (legacy value "New" is treated as OPEN by app/services/alert_service.py)
    status: Mapped[str] = mapped_column(String(20), default="OPEN", index=True)
    # --- added for Module 14 (existing databases are upgraded by alert_service.ensure_alert_schema) ---
    entity_key: Mapped[str | None] = mapped_column(String(80), nullable=True, index=True)   # e.g. "po:12", "product:5:wh:2"
    recommendation: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[dt.datetime | None] = mapped_column(DateTime, nullable=True)
    resolved_at: Mapped[dt.datetime | None] = mapped_column(DateTime, nullable=True)
    # at most one unresolved alert per (alert_type, entity_key): database-level duplicate prevention
    __table_args__ = (Index("ux_alerts_unresolved_key", "alert_type", "entity_key", unique=True,
                            sqlite_where=text("status <> 'RESOLVED'"),
                            postgresql_where=text("status <> 'RESOLVED'")),)


class User(Base):
    __tablename__ = "users"
    user_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(50), unique=True)
    password_hash: Mapped[str] = mapped_column(String(255))  # never plaintext
    role: Mapped[str] = mapped_column(String(20))  # Admin / Manager / Viewer
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, server_default=func.now())
