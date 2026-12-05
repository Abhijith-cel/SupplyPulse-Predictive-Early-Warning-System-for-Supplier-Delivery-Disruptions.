"""
Module 15 - management reporting: KPIs, filters, report tables and CSV / ZIP / PDF export.

Everything here is computed from the project's real tables and outputs; no figure is hard-coded:
  * shipment / supplier KPIs  -> ml.preprocessing.eda (shipment_kpis, supplier_summary) - the same functions as the EDA page
  * risk figures              -> Module 12 report (ml.risk_scoring.scorer)  [delay + stockout models + provisional anomaly]
  * alerts                    -> Module 14 alert table (app.services.alert_service.list_alerts)

Filter semantics
  * date range  - applies to purchase orders by ORDER date (and so to their shipments), to inventory and to sales.
  * supplier / product - applies to orders, shipments, risk rankings, stockout scores and alerts (alerts must match).
  * warehouse   - applies to inventory, stockout scores and stockout alerts.
  * risk level  - applies to the composite rankings (Low / Medium / High / Critical); for the stockout model's own
                  LOW / MEDIUM / HIGH levels Low->LOW, Medium->MEDIUM, High and Critical->HIGH.
  Risk scores and alerts describe the CURRENT state, so the date range does not change them.
"""
from __future__ import annotations

import datetime as dt
import io
import logging
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ml.preprocessing import eda
from ml.risk_scoring.scorer import LEVELS, RiskConfig, classify

log = logging.getLogger(__name__)
HIGH_LEVELS = ("High", "Critical")
_STOCK_LEVEL_MAP = {"Low": "LOW", "Medium": "MEDIUM", "High": "HIGH", "Critical": "HIGH"}


def _cfg(cfg: dict | None) -> dict:
    if cfg is None:
        from app.core.config import get_business_config
        cfg = get_business_config()
    return cfg


def get_sales(tables: dict) -> pd.DataFrame | None:
    return tables.get("sales_history", tables.get("sales"))


# ------------------------------------------------------------------ filters
@dataclass(frozen=True)
class Filters:
    start: dt.date | None = None
    end: dt.date | None = None
    supplier_ids: tuple | None = None
    product_ids: tuple | None = None
    warehouse_ids: tuple | None = None
    risk_levels: tuple | None = None

    def describe(self) -> str:
        parts = []
        if self.start or self.end:
            parts.append(f"order dates {self.start or 'start'} to {self.end or 'end'}")
        for label, v in (("suppliers", self.supplier_ids), ("products", self.product_ids), ("warehouses", self.warehouse_ids),
                         ("risk levels", self.risk_levels)):
            if v is not None:
                parts.append(f"{label}: {', '.join(map(str, v))}")
        return "; ".join(parts) if parts else "none (all data)"


def _in(s: pd.Series, ids) -> pd.Series:
    return pd.Series(True, index=s.index) if ids is None else s.isin(list(ids))


def _date_mask(s: pd.Series, f: Filters) -> pd.Series:
    m = pd.Series(True, index=s.index)
    if f.start:
        m &= s >= pd.Timestamp(f.start)
    if f.end:
        m &= s <= pd.Timestamp(f.end)
    return m


def filter_tables(tables: dict[str, pd.DataFrame], f: Filters) -> dict[str, pd.DataFrame]:
    """Consistent filtered copy of the tables the analytics need (orders, shipments, inventory, sales, masters)."""
    t = dict(tables)
    po = tables["purchase_orders"]
    po = po[_date_mask(po["order_date"], f) & _in(po["supplier_id"], f.supplier_ids) & _in(po["product_id"], f.product_ids)]
    t["purchase_orders"] = po
    t["shipments"] = tables["shipments"][tables["shipments"]["po_id"].isin(po["po_id"])]
    t["suppliers"] = tables["suppliers"][_in(tables["suppliers"]["supplier_id"], f.supplier_ids)]
    t["products"] = tables["products"][_in(tables["products"]["product_id"], f.product_ids)]
    inv = tables.get("inventory")
    if inv is not None:
        t["inventory"] = inv[_date_mask(inv["date"], f) & _in(inv["product_id"], f.product_ids) & _in(inv["warehouse_id"], f.warehouse_ids)]
    key = "sales_history" if "sales_history" in tables else "sales"
    if tables.get(key) is not None:
        s = tables[key]
        t[key] = s[_date_mask(s["date"], f) & _in(s["product_id"], f.product_ids)]
    return t


def _level_mask(df: pd.DataFrame, f: Filters, col: str = "risk_level") -> pd.Series:
    return pd.Series(True, index=df.index) if f.risk_levels is None else df[col].isin(list(f.risk_levels))


def filter_risk_frame(df: pd.DataFrame, f: Filters) -> pd.DataFrame:
    """Composite ranking (shipments / products / suppliers) by supplier, product and risk level where those columns exist."""
    m = _level_mask(df, f)
    if "supplier_id" in df:
        m &= _in(df["supplier_id"], f.supplier_ids)
    if "product_id" in df:
        m &= _in(df["product_id"], f.product_ids)
    return df[m]


def filter_report(report, f: Filters):
    """Filtered copy of a Module 12 RiskReport (the product ranking has no supplier column, so only product / level apply)."""
    from dataclasses import replace
    return replace(report, shipments=filter_risk_frame(report.shipments, f), products=filter_risk_frame(report.products, f),
                   suppliers=filter_risk_frame(report.suppliers, f))


def filter_stockout(df: pd.DataFrame, f: Filters) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    m = _in(df["product_id"], f.product_ids) & _in(df["warehouse_id"], f.warehouse_ids)
    if f.risk_levels is not None:
        m &= df["risk_level"].isin({_STOCK_LEVEL_MAP[x] for x in f.risk_levels})
    return df[m]


def filter_alerts(df: pd.DataFrame, f: Filters) -> pd.DataFrame:
    """Alerts must match every active filter; an alert without that attribute does not match."""
    if df is None or df.empty:
        return df
    m = pd.Series(True, index=df.index)
    if f.supplier_ids is not None:
        m &= df["supplier_id"].isin(list(f.supplier_ids))
    if f.product_ids is not None:
        m &= df["product_id"].isin(list(f.product_ids))
    if f.warehouse_ids is not None:
        wh = df["entity_key"].astype(str).str.extract(r":wh:(\d+)$")[0].astype("float")
        m &= wh.isin([float(w) for w in f.warehouse_ids])
    return df[m]


# ------------------------------------------------------------------ KPIs
def compute_kpis(ft: dict, report, alerts: pd.DataFrame | None, cfg: dict | None = None,
                 risk_cfg: RiskConfig | None = None) -> dict:
    """KPIs from already-filtered tables, a (filtered) risk report and the alert table. None = not available."""
    cfg = _cfg(cfg)
    thr = cfg["delay"]["threshold_days"]
    sk = eda.shipment_kpis(ft["shipments"], ft["purchase_orders"], thr)
    k = {"suppliers": int(len(ft["suppliers"])), "products": int(len(ft["products"])), "shipments": int(len(ft["shipments"])),
         "delivered": sk["delivered"], "in_transit": sk["in_transit"],
         "on_time_pct": None if np.isnan(sk["on_time_pct"]) else sk["on_time_pct"],
         "avg_delay_days": None if np.isnan(sk["avg_delay_days"]) else sk["avg_delay_days"],
         "overall_risk_score": None, "overall_risk_level": None, "high_risk_suppliers": None, "high_risk_products": None,
         "active_alerts": None, "critical_alerts": None}
    if report is not None:
        risk_cfg = risk_cfg or report.config or RiskConfig.from_settings(cfg)
        scored = report.products["risk_score"].dropna()
        if len(scored):
            k["overall_risk_score"] = float(scored.mean())
            k["overall_risk_level"] = str(classify([round(k["overall_risk_score"], 2)], risk_cfg).iloc[0])
        k["high_risk_suppliers"] = int(report.suppliers["risk_level"].isin(HIGH_LEVELS).sum())
        k["high_risk_products"] = int(report.products["risk_level"].isin(HIGH_LEVELS).sum())
    if alerts is not None:
        active = alerts[alerts["status"].isin(["OPEN", "ACKNOWLEDGED"])] if len(alerts) else alerts
        k["active_alerts"] = int(len(active))
        k["critical_alerts"] = int((active["severity"] == "CRITICAL").sum()) if len(active) else 0
    return k


KPI_LABELS = [("suppliers", "Total suppliers", "{:,}"), ("products", "Total products", "{:,}"),
              ("shipments", "Total shipments", "{:,}"), ("on_time_pct", "On-time delivery rate", "{:.1f}%"),
              ("avg_delay_days", "Average delivery delay (days)", "{:.2f}"),
              ("overall_risk_score", "Overall supply-chain risk (mean product score, 0-100)", "{:.1f}"),
              ("high_risk_suppliers", "High-risk suppliers (High + Critical)", "{:,}"),
              ("high_risk_products", "High-risk products (High + Critical)", "{:,}"),
              ("active_alerts", "Active alerts (open + acknowledged)", "{:,}"), ("critical_alerts", "Critical alerts (active)", "{:,}")]


def kpi_frame(k: dict) -> pd.DataFrame:
    rows = []
    for key, label, fmt in KPI_LABELS:
        v = k.get(key)
        txt = "n/a" if v is None else fmt.format(v)
        if key == "overall_risk_score" and v is not None and k.get("overall_risk_level"):
            txt += f" ({k['overall_risk_level']})"
        rows.append({"KPI": label, "Value": txt})
    return pd.DataFrame(rows)


def distribution(df: pd.DataFrame | None, col: str = "risk_level", order=None) -> pd.DataFrame:
    order = list(order if order is not None else LEVELS)
    if df is None or df.empty:
        return pd.DataFrame({col: order, "count": 0})
    c = df[col].value_counts()
    extra = [x for x in c.index if x not in order]
    return pd.DataFrame({col: order + extra, "count": [int(c.get(x, 0)) for x in order + extra]})


# ------------------------------------------------------------------ report tables
def supplier_risk_report(ft: dict, report, cfg: dict | None = None) -> pd.DataFrame:
    """Every supplier: delivery performance (EDA definitions) + composite risk. Suppliers without open orders have no
    risk score (blank), which is not the same as zero risk."""
    cfg = _cfg(cfg)
    s = eda.supplier_summary(ft["suppliers"], ft["purchase_orders"], ft["shipments"], cfg["delay"]["threshold_days"], cfg["supplier"])
    keep = ["supplier_id", "supplier_name", "region", "reliability_score", "total_orders", "delivered_orders", "delayed_orders",
            "delay_rate", "avg_delay_days", "avg_lead_time_actual", "trend"]
    out = s[[c for c in keep if c in s]].copy()
    if report is not None and not report.suppliers.empty:
        r = report.suppliers[["supplier_id", "open_orders", "delay_probability", "delay_score", "stockout_score", "anomaly_score",
                              "risk_score", "risk_level", "missing_components"]].rename(columns={"delay_probability": "avg_open_order_delay_probability"})
        out = out.merge(r, on="supplier_id", how="left")
    else:
        for c in ("open_orders", "avg_open_order_delay_probability", "risk_score", "risk_level"):
            out[c] = np.nan
    return out.sort_values("risk_score", ascending=False, na_position="last").reset_index(drop=True)


def shipment_delay_report(ft: dict, report, cfg: dict | None = None) -> pd.DataFrame:
    """Every shipment: dates and observed delay (delivered) or predicted delay risk (open)."""
    cfg = _cfg(cfg)
    thr = cfg["delay"]["threshold_days"]
    po = ft["purchase_orders"][["po_id", "supplier_id", "product_id", "order_date", "expected_delivery", "quantity"]]
    d = ft["shipments"][["po_id", "dispatch_date", "actual_delivery_date", "status", "delay_days", "transit_days"]].merge(po, on="po_id", how="left")
    d = d.merge(ft["suppliers"][["supplier_id", "supplier_name"]], on="supplier_id", how="left") \
         .merge(ft["products"][["product_id", "product_name"]], on="product_id", how="left")
    d["delayed"] = np.where(d["status"] == "Delivered", d["delay_days"] > thr, np.nan)
    if report is not None and not report.shipments.empty:
        r = report.shipments[["po_id", "delay_probability", "risk_score", "risk_level"]].rename(
            columns={"delay_probability": "predicted_delay_probability", "risk_score": "composite_risk_score", "risk_level": "composite_risk_level"})
        d = d.merge(r, on="po_id", how="left")
    cols = ["po_id", "supplier_name", "product_name", "order_date", "expected_delivery", "dispatch_date", "actual_delivery_date",
            "status", "delay_days", "delayed", "transit_days", "quantity", "predicted_delay_probability", "composite_risk_score", "composite_risk_level"]
    return d[[c for c in cols if c in d]].sort_values(["delay_days"], ascending=False, na_position="last").reset_index(drop=True)


def stockout_risk_report(stockout: pd.DataFrame | None, products: pd.DataFrame | None) -> pd.DataFrame:
    if stockout is None or stockout.empty:
        return pd.DataFrame(columns=["product_id", "product_name", "warehouse_id", "stockout_probability", "risk_level"])
    out = stockout.copy()
    if products is not None and "product_name" in products:
        out = out.merge(products[["product_id", "product_name"]], on="product_id", how="left")
    cols = ["product_id", "product_name", "warehouse_id", "category", "stock_level", "reorder_point", "days_of_cover", "open_po_count",
            "days_to_expected", "overdue_days", "stockout_probability", "risk_level", "reason"]
    return out[[c for c in cols if c in out]].sort_values("stockout_probability", ascending=False).reset_index(drop=True)


def critical_shipments(report, ft: dict, n: int = 15) -> pd.DataFrame:
    if report is None or report.shipments.empty:
        return pd.DataFrame()
    s = report.shipments.merge(ft["suppliers"][["supplier_id", "supplier_name"]], on="supplier_id", how="left") \
                        .merge(ft["products"][["product_id", "product_name"]], on="product_id", how="left")
    s = s[s["risk_level"].isin(HIGH_LEVELS)]
    cols = ["po_id", "supplier_name", "product_name", "expected_delivery", "delay_probability", "stockout_score", "risk_score", "risk_level"]
    return s[[c for c in cols if c in s]].head(n).reset_index(drop=True)


# ------------------------------------------------------------------ export
def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")        # BOM so Excel opens UTF-8 correctly


def build_zip(reports: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, df in reports.items():
            z.writestr(f"{name}.csv", to_csv_bytes(df))
    return buf.getvalue()


def build_management_pdf(kpis: dict, reports: dict[str, pd.DataFrame], filters_text: str, notes: list[str],
                         distributions: dict[str, pd.DataFrame] | None = None, generated_at: dt.datetime | None = None) -> bytes:
    """Management report as PDF bytes: KPI summary, risk distribution, top suppliers / products / critical shipments,
    stockout risk, active alerts and the data limitations."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    navy, grey, line = colors.HexColor("#1f3a5f"), colors.HexColor("#f2f4f7"), colors.HexColor("#c9d1dc")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=20, textColor=navy)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, textColor=navy, spaceBefore=10, spaceAfter=4, keepWithNext=1)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9, leading=12)
    cell = ParagraphStyle("c", parent=body, fontSize=7.5, leading=9.5)
    head = ParagraphStyle("hd", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)

    def fmt(v):
        if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NaT:
            return ""
        if isinstance(v, (pd.Timestamp, dt.datetime, dt.date)):
            return str(pd.Timestamp(v).date())
        if isinstance(v, (float, np.floating)):
            return f"{v:.3g}" if abs(v) < 1 else f"{v:,.1f}"
        return str(v)

    def table(df: pd.DataFrame, cols: list[str], widths: list[float] | None = None, max_rows: int = 12):
        cols = [c for c in cols if c in df.columns]
        if df is None or df.empty or not cols:
            return Paragraph("No data for the selected filters.", body)
        data = [[Paragraph(c.replace("_", " "), head) for c in cols]] + \
               [[Paragraph(fmt(v), cell) for v in row] for row in df[cols].head(max_rows).itertuples(index=False)]
        w = [x * mm for x in widths] if widths else [174 * mm / len(cols)] * len(cols)
        t = Table(data, colWidths=w, repeatRows=1)
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, line), ("BACKGROUND", (0, 0), (-1, 0), navy),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
                              + [("BACKGROUND", (0, i), (-1, i), grey) for i in range(2, len(data), 2)]))
        return t

    now = generated_at or dt.datetime.now()
    S = [Paragraph("SupplyPulse - Management Report", h1),
         Paragraph(f"Generated {now:%Y-%m-%d %H:%M}. Filters applied: {filters_text}.", body), Spacer(1, 6),
         Paragraph("Executive KPI summary", h2), table(kpi_frame(kpis), ["KPI", "Value"], [120, 54], 20)]
    for title, df in (distributions or {}).items():
        S += [Paragraph(title, h2), table(df, list(df.columns), None, 10)]
    r = reports
    S += [Paragraph("Highest-risk suppliers", h2),
          table(r["supplier_risk"], ["supplier_name", "region", "delay_rate", "avg_delay_days", "trend", "open_orders", "risk_score", "risk_level"], None, 10),
          Paragraph("Critical and high-risk open shipments", h2),
          table(r["critical_shipments"], ["po_id", "supplier_name", "product_name", "expected_delivery", "delay_probability", "stockout_score", "risk_score", "risk_level"], None, 12),
          Paragraph("Highest-risk products", h2),
          table(r["product_risk"], ["product_name", "delay_score", "stockout_score", "anomaly_score", "risk_score", "risk_level"], None, 10),
          Paragraph("Stockout risk (current stock positions)", h2),
          table(r["stockout_risk"], ["product_name", "warehouse_id", "stock_level", "days_of_cover", "stockout_probability", "risk_level"], None, 12),
          Paragraph("Active alerts", h2),
          table(r["alerts"], ["severity", "alert_type", "status", "risk_score", "message"], [18, 30, 22, 14, 90], 12),
          Paragraph("Notes and limitations", h2)]
    S += [Paragraph(f"&bull; {n}", body) for n in notes]
    buf = io.BytesIO()

    def footer(c, d):
        c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.HexColor("#777777"))
        c.drawString(18 * mm, 9 * mm, "SupplyPulse management report"); c.drawRightString(192 * mm, 9 * mm, f"Page {d.page}"); c.restoreState()

    SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm, bottomMargin=16 * mm,
                      title="SupplyPulse management report", author="SupplyPulse").build(S, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


DEFAULT_NOTES = ["All data is synthetic; figures illustrate the system and do not predict real-world performance.",
                 "Anomaly risk comes from Module 11 (robust z-score and Isolation Forest checks against the history in the data); it is retrospective, not a live monitor. If Module 11 cannot run, static IQR flags are used and the risk page says so.",
                 "Risk scores and alerts describe the current state and are not changed by the date filter."]
