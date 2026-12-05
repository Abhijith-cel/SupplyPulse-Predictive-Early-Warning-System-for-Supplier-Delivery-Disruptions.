"""
Module 14 - early-warning alert service.

  build_candidates()   pure: Module 12 risk report + existing model predictions + recommendations -> alert candidates
  persist_candidates() writes to the existing `alerts` table; never creates a second unresolved alert for the same
                       (alert_type, entity_key) - it refreshes the existing one instead
  update_alert_status() OPEN -> ACKNOWLEDGED -> RESOLVED workflow
  run_alert_cycle()    one complete manual run (also the entry point a future scheduler can call)

Alert types: DELAY_PROBABILITY (one per open order), STOCKOUT_PROBABILITY (one per product-warehouse),
COMPOSITE_RISK (one per High/Critical product or supplier). Severity: INFO < WARNING < HIGH < CRITICAL.

Importing this module needs only pandas; SQLAlchemy / ORM classes are imported inside the database functions.
Status changes are attributed to the signed-in user (Module 1) when the caller passes `actor`.
"""
from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass, field

import pandas as pd

from ml.recommendations.engine import Recommendation, delay_key, generate_recommendations, stockout_key

log = logging.getLogger(__name__)

OPEN, ACKNOWLEDGED, RESOLVED = "OPEN", "ACKNOWLEDGED", "RESOLVED"
STATUSES = (OPEN, ACKNOWLEDGED, RESOLVED)
UNRESOLVED = (OPEN, ACKNOWLEDGED)
SEVERITIES = ("INFO", "WARNING", "HIGH", "CRITICAL")
_RANK = {s: i for i, s in enumerate(SEVERITIES)}
_TRANSITIONS = {OPEN: {ACKNOWLEDGED, RESOLVED}, ACKNOWLEDGED: {OPEN, RESOLVED}, RESOLVED: set()}
DELAY_ALERT, STOCKOUT_ALERT, COMPOSITE_ALERT = "DELAY_PROBABILITY", "STOCKOUT_PROBABILITY", "COMPOSITE_RISK"
NEW_ALERT_COLUMNS = ("entity_key", "recommendation", "updated_at", "resolved_at")


class AlertError(Exception):
    """Base class for alert service errors."""


class AlertNotFoundError(AlertError):
    pass


class InvalidStatusTransition(AlertError):
    pass


# ------------------------------------------------------------------ configuration and severity
def _cfg(cfg: dict | None) -> dict:
    if cfg is None:
        from app.core.config import get_business_config
        cfg = get_business_config()
    a = cfg["alerts"]
    out = {"delay_p": float(a["delay_probability"]), "stock_p": float(a["stockout_probability"]),
           "crit_p": float(a["critical_probability"]), "min_sev": str(a.get("min_severity", "WARNING")).upper(),
           "entities": list(a.get("composite_entities", ["product", "supplier"])),
           "delay_model": cfg["delay_model"], "stockout_model": cfg["stockout_model"]}
    if out["min_sev"] not in _RANK:
        raise ValueError(f"alerts.min_severity must be one of {SEVERITIES}, got {out['min_sev']!r}")
    if out["crit_p"] < max(out["delay_p"], out["stock_p"]):
        raise ValueError("alerts.critical_probability must be >= the delay and stockout alert probabilities")
    return out


def severity_for_probability(p: float, kind: str, cfg: dict | None = None) -> str | None:
    """CRITICAL >= critical_probability; HIGH >= alerts.<kind>_probability; WARNING >= the model's own high-risk
    level; INFO >= the model's medium level; otherwise None. `kind` is 'delay' or 'stockout'."""
    c = _cfg(cfg)
    if p is None or pd.isna(p):
        return None
    high = c["delay_p"] if kind == "delay" else c["stock_p"]
    model = c["delay_model" if kind == "delay" else "stockout_model"]
    if p >= c["crit_p"]:
        return "CRITICAL"
    if p >= high:
        return "HIGH"
    if p >= model["risk_high"]:
        return "WARNING"
    if p >= model["risk_medium"]:
        return "INFO"
    return None


def meets_min_severity(sev: str | None, cfg: dict | None = None) -> bool:
    return sev is not None and _RANK[sev] >= _RANK[_cfg(cfg)["min_sev"]]


def normalize_status(status) -> str:
    """'New' (the old default) and empty values are OPEN. Anything else must be a known status."""
    s = "OPEN" if status is None else str(status).strip().upper()
    s = OPEN if s == "NEW" else s
    if s not in STATUSES:
        raise ValueError(f"Unknown alert status {status!r}; expected one of {STATUSES}")
    return s


# ------------------------------------------------------------------ candidates (pure)
@dataclass(frozen=True)
class AlertCandidate:
    alert_type: str
    entity_key: str
    severity: str
    message: str
    risk_score: float | None
    product_id: int | None = None
    supplier_id: int | None = None
    recommendation: str | None = None


def _lookup(df: pd.DataFrame | None, key: str, ident, col: str):
    if df is None or df.empty or col not in df or key not in df:
        return None
    m = df.loc[df[key] == ident, col]
    return None if m.empty or pd.isna(m.iloc[0]) else m.iloc[0]


def _rec_text(recs: list[Recommendation]) -> str | None:
    return "\n".join(f"- {r.action}" for r in recs) if recs else None


def build_candidates(report, delay_scores: pd.DataFrame | None, stockout_scores: pd.DataFrame | None,
                     recommendations: list[Recommendation] | None = None, cfg: dict | None = None,
                     products: pd.DataFrame | None = None, suppliers: pd.DataFrame | None = None) -> list[AlertCandidate]:
    c = _cfg(cfg)
    recs = recommendations or []
    by_key: dict[str, list[Recommendation]] = {}
    for r in recs:
        by_key.setdefault(r.entity_key, []).append(r)
    out: dict[tuple[str, str], AlertCandidate] = {}

    def add(cand: AlertCandidate):
        k = (cand.alert_type, cand.entity_key)
        if k not in out or _RANK[cand.severity] > _RANK[out[k].severity]:
            out[k] = cand

    def pname(pid):
        return _lookup(products, "product_id", pid, "product_name") or f"product {pid}"

    def sname(sid):
        return _lookup(suppliers, "supplier_id", sid, "supplier_name") or f"supplier {sid}"

    # 1) delay probability, one alert per open order
    if delay_scores is not None and not delay_scores.empty:
        ship_risk = ({} if report is None or report.shipments.empty
                     else report.shipments.set_index("po_id")["risk_score"].to_dict())
        for r in delay_scores.dropna(subset=["delay_probability"]).itertuples():
            sev = severity_for_probability(r.delay_probability, "delay", cfg)
            if not meets_min_severity(sev, cfg):
                continue
            exp = getattr(r, "expected_delivery", None)
            exp_txt = f", expected {pd.Timestamp(exp).date()}" if exp is not None and pd.notna(exp) else ""
            rs = ship_risk.get(r.po_id)
            risk = float(rs) if rs is not None and pd.notna(rs) else float(r.delay_probability) * 100
            key = delay_key(r.po_id)
            add(AlertCandidate(DELAY_ALERT, key, sev,
                               f"Order {int(r.po_id)} ({pname(r.product_id)} from {sname(r.supplier_id)}{exp_txt}) has a "
                               f"{r.delay_probability:.0%} predicted probability of delay.", round(risk, 2),
                               int(r.product_id), int(r.supplier_id), _rec_text(by_key.get(key, []))))

    # 2) stockout probability, one alert per product-warehouse
    if stockout_scores is not None and not stockout_scores.empty:
        horizon = c["stockout_model"]["horizon_days"]
        for r in stockout_scores.dropna(subset=["stockout_probability"]).itertuples():
            sev = severity_for_probability(r.stockout_probability, "stockout", cfg)
            if not meets_min_severity(sev, cfg):
                continue
            key = stockout_key(r.product_id, r.warehouse_id)
            reason = getattr(r, "reason", None)
            add(AlertCandidate(STOCKOUT_ALERT, key, sev,
                               f"{pname(r.product_id)} in warehouse {int(r.warehouse_id)} has a {r.stockout_probability:.0%} "
                               f"probability of running out within {horizon} days"
                               f"{f' ({reason})' if reason and reason != 'no warning sign' else ''}.",
                               round(float(r.stockout_probability) * 100, 2), int(r.product_id), None,
                               _rec_text(by_key.get(key, []))))

    # 3) High / Critical composite risk
    if report is not None:
        if "product" in c["entities"] and not report.products.empty:
            for r in report.products[report.products["risk_level"].isin(["High", "Critical"])].itertuples():
                add(AlertCandidate(COMPOSITE_ALERT, f"product:{int(r.product_id)}",
                                   "CRITICAL" if r.risk_level == "Critical" else "HIGH",
                                   _composite_msg("Product", pname(r.product_id), r), float(r.risk_score), int(r.product_id),
                                   None, _rec_text([x for x in recs if x.product_id == r.product_id])))
        if "supplier" in c["entities"] and not report.suppliers.empty:
            for r in report.suppliers[report.suppliers["risk_level"].isin(["High", "Critical"])].itertuples():
                add(AlertCandidate(COMPOSITE_ALERT, f"supplier:{int(r.supplier_id)}",
                                   "CRITICAL" if r.risk_level == "Critical" else "HIGH",
                                   _composite_msg("Supplier", sname(r.supplier_id), r), float(r.risk_score), None,
                                   int(r.supplier_id), _rec_text([x for x in recs if x.supplier_id == r.supplier_id])))
    result = sorted(out.values(), key=lambda a: (-_RANK[a.severity], -(a.risk_score or 0)))
    log.info("Built %d alert candidates", len(result))
    return result


def _composite_msg(kind: str, name: str, r) -> str:
    used = str(r.components_used).replace("+", ", ")
    note = f" Based on {used} only (missing: {r.missing_components})." if r.partial else ""
    return f"{kind} {name} has a {r.risk_level} composite risk score of {r.risk_score:.1f}/100.{note}"


# ------------------------------------------------------------------ database
def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


def ensure_alert_schema(engine) -> list[str]:
    """Idempotent upgrade of an existing `alerts` table: add the Module 14 columns and the duplicate-prevention
    index. Creates the table when it does not exist. Existing rows and other tables are not touched."""
    from sqlalchemy import inspect, text
    from app.models.entities import Alert

    insp, changes = inspect(engine), []
    if not insp.has_table("alerts"):
        Alert.__table__.create(engine)
        return ["created table alerts"]
    existing = {c["name"] for c in insp.get_columns("alerts")}
    with engine.begin() as conn:
        for col in Alert.__table__.columns:
            if col.name in NEW_ALERT_COLUMNS and col.name not in existing:
                conn.execute(text(f"ALTER TABLE alerts ADD COLUMN {col.name} {col.type.compile(dialect=engine.dialect)}"))
                changes.append(f"added column alerts.{col.name}")
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_alerts_entity_key ON alerts (entity_key)"))
        conn.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS ux_alerts_unresolved_key "
                          "ON alerts (alert_type, entity_key) WHERE status <> 'RESOLVED'"))
    if changes:
        log.info("Alert schema upgraded: %s", changes)
    return changes


@dataclass
class AlertRunSummary:
    candidates: int = 0
    created: int = 0
    updated: int = 0
    unchanged: int = 0
    reopened: int = 0

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def persist_candidates(session, candidates: list[AlertCandidate], now: dt.datetime | None = None) -> AlertRunSummary:
    """Insert new alerts; refresh (never duplicate) an existing unresolved alert with the same type and entity.
    A refreshed alert whose severity rises while ACKNOWLEDGED is re-opened."""
    from sqlalchemy import select
    from sqlalchemy.exc import SQLAlchemyError
    from app.models.entities import Alert

    now, summary = now or _utcnow(), AlertRunSummary(candidates=len(candidates))
    if not candidates:
        return summary
    try:
        keys = sorted({c.entity_key for c in candidates})
        existing: dict[tuple[str, str], Alert] = {}
        for i in range(0, len(keys), 500):
            rows = session.execute(select(Alert).where(Alert.status != RESOLVED,
                                                       Alert.entity_key.in_(keys[i:i + 500]))).scalars().all()
            for a in rows:
                existing.setdefault((a.alert_type, a.entity_key), a)
        for c in candidates:
            a = existing.get((c.alert_type, c.entity_key))
            if a is None:
                session.add(Alert(alert_type=c.alert_type, entity_key=c.entity_key, product_id=c.product_id,
                                  supplier_id=c.supplier_id, severity=c.severity, message=c.message,
                                  risk_score=c.risk_score, recommendation=c.recommendation, status=OPEN,
                                  updated_at=now))
                summary.created += 1
                continue
            escalated = _RANK[c.severity] > _RANK.get(a.severity, -1)
            same = (a.severity, a.message, a.risk_score, a.recommendation) == (c.severity, c.message, c.risk_score, c.recommendation)
            if same:
                summary.unchanged += 1
                continue
            a.severity, a.message, a.risk_score, a.recommendation, a.updated_at = (
                c.severity, c.message, c.risk_score, c.recommendation, now)
            if escalated and normalize_status(a.status) == ACKNOWLEDGED:
                a.status = OPEN
                summary.reopened += 1
            summary.updated += 1
        session.commit()
    except SQLAlchemyError as e:
        session.rollback()
        log.exception("Could not store alerts")
        raise AlertError(f"Could not store alerts: {e}") from e
    log.info("Alerts stored: %s", summary.as_dict())
    return summary


def update_alert_status(session, alert_id: int, new_status: str, now: dt.datetime | None = None, actor=None, source: str = "dashboard"):
    """OPEN <-> ACKNOWLEDGED, and either -> RESOLVED. RESOLVED is final (a new alert is raised if the risk returns).

    actor: the signed-in user (app.core.security.AuthUser); when given, the change is written to the activity log (Module 1)."""
    from sqlalchemy.exc import SQLAlchemyError
    from app.models.entities import Alert

    new = normalize_status(new_status)
    alert = session.get(Alert, alert_id)
    if alert is None:
        raise AlertNotFoundError(f"Alert {alert_id} does not exist")
    cur = normalize_status(alert.status)
    if cur == new:
        return alert
    if new not in _TRANSITIONS[cur]:
        raise InvalidStatusTransition(f"Cannot change alert {alert_id} from {cur} to {new}")
    now = now or _utcnow()
    try:
        alert.status, alert.updated_at = new, now
        alert.resolved_at = now if new == RESOLVED else None
        session.commit()
    except SQLAlchemyError as e:
        session.rollback()
        log.exception("Could not update alert %s", alert_id)
        raise AlertError(f"Could not update alert {alert_id}: {e}") from e
    log.info("Alert %s: %s -> %s", alert_id, cur, new)
    if actor is not None:
        try:
            from app.services.auth_service import log_activity
            log_activity(session, "ALERT_STATUS_CHANGED", actor, entity_type="alert", entity_id=alert_id,
                         details={"from": cur, "to": new, "alert_type": alert.alert_type, "severity": alert.severity}, source=source)
        except Exception:                                   # auditing must never undo or hide the status change
            log.exception("Could not audit alert %s status change", alert_id)
    return alert


_COLUMNS = ["alert_id", "alert_type", "severity", "status", "risk_score", "product_id", "supplier_id", "message",
            "recommendation", "entity_key", "created_at", "updated_at", "resolved_at"]


def list_alerts(session, statuses=None, severities=None) -> pd.DataFrame:
    """Alerts as a DataFrame, newest and most severe first. statuses=None -> all (use UNRESOLVED for active)."""
    from sqlalchemy import select
    from app.models.entities import Alert

    rows = session.execute(select(Alert)).scalars().all()
    df = pd.DataFrame([{c: getattr(a, c) for c in _COLUMNS} for a in rows], columns=_COLUMNS)
    if df.empty:
        return df
    df["status"] = df["status"].map(normalize_status)
    if statuses is not None:
        df = df[df["status"].isin([normalize_status(s) for s in statuses])]
    if severities is not None:
        df = df[df["severity"].isin(severities)]
    df = df.assign(_r=df["severity"].map(_RANK).fillna(-1)).sort_values(["_r", "created_at"], ascending=False)
    return df.drop(columns="_r").reset_index(drop=True)


def generate_alerts(session, report, delay_scores, stockout_scores, recommendations=None, cfg=None,
                    products=None, suppliers=None) -> AlertRunSummary:
    cands = build_candidates(report, delay_scores, stockout_scores, recommendations, cfg, products, suppliers)
    return persist_candidates(session, cands)


@dataclass
class CycleResult:
    summary: AlertRunSummary
    report: object
    recommendations: list = field(default_factory=list)
    candidates: list = field(default_factory=list)


def run_alert_cycle(session, tables: dict | None = None, cfg: dict | None = None, dry_run: bool = False) -> CycleResult:
    """One full manual run: existing models -> Module 12 scores -> recommendations -> alerts in the database.
    dry_run=True builds everything but writes nothing (session may then be None).
    Plain function with no UI dependency, so a scheduler (cron, Task Scheduler, APScheduler) can call it later."""
    from ml.risk_scoring.scorer import load_processed_tables, run_risk_scoring

    if not dry_run:
        ensure_alert_schema(session.get_bind())
    tables = tables if tables is not None else load_processed_tables()
    report, delay_scores, stockout_scores = run_risk_scoring(tables)
    as_of = stockout_scores["date"].max() if "date" in stockout_scores and len(stockout_scores) else None
    recs = generate_recommendations(stockout_scores, delay_scores, tables.get("products"), tables.get("suppliers"),
                                    tables.get("purchase_orders"), as_of=as_of, cfg=cfg)
    cands = build_candidates(report, delay_scores, stockout_scores, recs, cfg, tables.get("products"), tables.get("suppliers"))
    summary = AlertRunSummary(candidates=len(cands)) if dry_run else persist_candidates(session, cands)
    return CycleResult(summary, report, recs, cands)
