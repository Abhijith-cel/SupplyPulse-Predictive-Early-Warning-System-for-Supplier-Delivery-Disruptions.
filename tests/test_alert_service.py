"""Module 14 alert tests.
Part 1 (pure pandas) - severity classification, candidate generation, recommendations attached.
Part 2 (database)    - persistence, duplicate prevention, status workflow, schema upgrade. These need SQLAlchemy and
                       are skipped (not passed) in an environment without it."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from app.services.alert_service import (ACKNOWLEDGED, COMPOSITE_ALERT, DELAY_ALERT, OPEN, RESOLVED, STOCKOUT_ALERT,
                                        AlertCandidate, AlertNotFoundError, InvalidStatusTransition, build_candidates,
                                        ensure_alert_schema, list_alerts, meets_min_severity, normalize_status,
                                        persist_candidates, severity_for_probability, update_alert_status)
from ml.recommendations.engine import generate_recommendations
from ml.risk_scoring.scorer import RiskConfig, build_risk_report

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "settings.yaml").read_text(encoding="utf-8"))


# ================================================================ part 1: pure logic
@pytest.mark.parametrize("p,kind,expected", [
    (0.95, "delay", "CRITICAL"), (0.90, "delay", "CRITICAL"), (0.70, "delay", "HIGH"), (0.69, "delay", "WARNING"),
    (0.35, "delay", "WARNING"), (0.34, "delay", "INFO"), (0.20, "delay", "INFO"), (0.19, "delay", None),
    (0.95, "stockout", "CRITICAL"), (0.70, "stockout", "HIGH"), (0.50, "stockout", "WARNING"),
    (0.49, "stockout", "INFO"), (0.20, "stockout", "INFO"), (0.10, "stockout", None)])
def test_probability_severity_ladder(p, kind, expected):
    assert severity_for_probability(p, kind, CFG) == expected


def test_missing_probability_has_no_severity():
    assert severity_for_probability(np.nan, "delay", CFG) is None and severity_for_probability(None, "stockout", CFG) is None


def test_min_severity_filter():
    assert meets_min_severity("WARNING", CFG) and meets_min_severity("CRITICAL", CFG)
    assert not meets_min_severity("INFO", CFG) and not meets_min_severity(None, CFG)


def test_invalid_alert_config_rejected():
    bad = {**CFG, "alerts": {**CFG["alerts"], "critical_probability": 0.5}}
    with pytest.raises(ValueError):
        severity_for_probability(0.9, "delay", bad)


def test_status_normalisation():
    assert normalize_status("New") == OPEN and normalize_status(None) == OPEN and normalize_status("resolved") == RESOLVED
    with pytest.raises(ValueError):
        normalize_status("Closed")


@pytest.fixture
def world():
    delay = pd.DataFrame({"po_id": [1, 2, 3], "supplier_id": [7, 7, 8], "product_id": [1, 2, 3],
                          "order_date": pd.to_datetime(["2026-03-01"] * 3),
                          "expected_delivery": pd.to_datetime(["2026-03-20"] * 3), "quantity": [100, 50, 20],
                          "delay_probability": [0.95, 0.40, 0.10]})
    stock = pd.DataFrame({"product_id": [1, 2, 3], "warehouse_id": [1, 1, 1], "date": pd.to_datetime(["2026-03-10"] * 3),
                          "stock_level": [50, 400, 300], "reorder_point": [60, 100, 100], "days_of_cover": [5.0, 40.0, 30.0],
                          "open_po_count": [0, 1, 1], "days_to_expected": [np.nan, 5.0, 5.0], "overdue_days": [0, 0, 0],
                          "stockout_probability": [0.92, 0.55, 0.05], "reason": ["no open purchase order", "x", "no warning sign"]})
    products = pd.DataFrame({"product_id": [1, 2, 3], "product_name": ["Bolt", "Nut", "Screw"], "safety_stock": [20, 10, 5]})
    suppliers = pd.DataFrame({"supplier_id": [7, 8], "supplier_name": ["Acme", "Beta"], "avg_lead_time": [10.0, 4.0],
                              "reliability_score": [0.8, 0.9]})
    history = pd.DataFrame({"po_id": [1, 2, 3], "supplier_id": [7, 7, 8], "product_id": [1, 2, 3],
                            "order_date": pd.to_datetime(["2026-03-01"] * 3)})
    flags = history.assign(is_outlier=[True, False, False])
    report = build_risk_report(delay, stock, flags, RiskConfig.from_settings(CFG), products, suppliers)
    recs = generate_recommendations(stock, delay, products, suppliers, history, cfg=CFG)
    return dict(delay=delay, stock=stock, products=products, suppliers=suppliers, report=report, recs=recs)


def cands(w, cfg=CFG):
    return build_candidates(w["report"], w["delay"], w["stock"], w["recs"], cfg, w["products"], w["suppliers"])


def test_alerts_generated_for_high_delay_and_stockout(world):
    c = {(a.alert_type, a.entity_key): a for a in cands(world)}
    d = c[(DELAY_ALERT, "po:1")]
    s = c[(STOCKOUT_ALERT, "product:1:wh:1")]
    assert d.severity == "CRITICAL" and "95%" in d.message and "Bolt" in d.message and "Acme" in d.message
    assert s.severity == "CRITICAL" and s.product_id == 1 and "92%" in s.message
    assert c[(DELAY_ALERT, "po:2")].severity == "WARNING"           # 40% delay is above the model's high band only
    assert c[(STOCKOUT_ALERT, "product:2:wh:1")].severity == "WARNING"


def test_low_probabilities_raise_nothing(world):
    keys = {(a.alert_type, a.entity_key) for a in cands(world)}
    assert (DELAY_ALERT, "po:3") not in keys and (STOCKOUT_ALERT, "product:3:wh:1") not in keys


def test_composite_alerts_only_for_high_and_critical(world):
    comp = [a for a in cands(world) if a.alert_type == COMPOSITE_ALERT]
    levels = world["report"].products.set_index("product_id")["risk_level"]
    expected = {f"product:{p}" for p, lv in levels.items() if lv in ("High", "Critical")} | \
               {f"supplier:{s}" for s, lv in world["report"].suppliers.set_index("supplier_id")["risk_level"].items()
                if lv in ("High", "Critical")}
    assert {a.entity_key for a in comp} == expected and expected            # non-empty, nothing else
    assert all(a.severity in ("HIGH", "CRITICAL") for a in comp)
    assert all(lv not in ("Low", "Medium") for lv in [world["report"].products.set_index("product_id").loc[int(a.entity_key.split(":")[1]), "risk_level"]
                                                       for a in comp if a.entity_key.startswith("product")])


def test_composite_message_states_partial_data(world):
    msg = next(a.message for a in cands(world) if a.entity_key == "product:1" and a.alert_type == COMPOSITE_ALERT)
    assert "composite risk score" in msg and "/100" in msg


def test_recommendations_are_attached_to_matching_alerts(world):
    c = {(a.alert_type, a.entity_key): a for a in cands(world)}
    assert "emergency reorder" in c[(STOCKOUT_ALERT, "product:1:wh:1")].recommendation.lower()
    assert "Contact Acme" in c[(DELAY_ALERT, "po:1")].recommendation
    assert c[(DELAY_ALERT, "po:2")].recommendation is None                  # nothing data-supported -> nothing invented


def test_min_severity_can_be_raised(world):
    strict = {**CFG, "alerts": {**CFG["alerts"], "min_severity": "HIGH"}}
    assert {a.severity for a in cands(world, strict)} <= {"HIGH", "CRITICAL"}
    loose = {**CFG, "alerts": {**CFG["alerts"], "min_severity": "INFO"}}
    w = {**world, "delay": world["delay"].assign(delay_probability=[0.95, 0.40, 0.25])}   # PO 3 now in the INFO band
    assert len(cands(w, loose)) == len(cands(w)) + 1
    assert next(a for a in cands(w, loose) if a.entity_key == "po:3").severity == "INFO"


def test_composite_entities_configurable(world):
    only_p = {**CFG, "alerts": {**CFG["alerts"], "composite_entities": ["product"]}}
    assert not any(a.entity_key.startswith("supplier:") for a in cands(world, only_p))


def test_candidates_sorted_most_severe_first_and_unique(world):
    c = cands(world)
    ranks = [("INFO", "WARNING", "HIGH", "CRITICAL").index(a.severity) for a in c]
    assert ranks == sorted(ranks, reverse=True)
    assert len({(a.alert_type, a.entity_key) for a in c}) == len(c)


def test_no_inputs_no_alerts():
    assert build_candidates(None, None, None, None, CFG) == []
    assert build_candidates(None, pd.DataFrame(), pd.DataFrame(), [], CFG) == []


# ================================================================ part 2: database
@pytest.fixture
def engine():
    pytest.importorskip("sqlalchemy")
    from sqlalchemy import create_engine, event
    from sqlalchemy.pool import StaticPool
    from app.database.base import Base
    from app.models import entities  # noqa: F401  (registers tables)

    eng = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)

    @event.listens_for(eng, "connect")
    def _fk(conn, _):
        conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(eng)
    return eng


@pytest.fixture
def db(engine):
    from sqlalchemy.orm import sessionmaker
    from app.models.entities import Product, Supplier
    Session = sessionmaker(bind=engine, autoflush=False)
    with Session() as s:
        s.add_all([Supplier(supplier_id=7, supplier_name="Acme", region="N", avg_lead_time=10, reliability_score=.8),
                   Product(product_id=1, product_name="Bolt", category="c", unit_price=1, reorder_point=60, safety_stock=20)])
        s.commit()
        yield s


def cand(key="po:1", sev="HIGH", msg="m", score=70.0, typ=DELAY_ALERT, rec=None):
    return AlertCandidate(typ, key, sev, msg, score, product_id=1, supplier_id=7, recommendation=rec)


def test_new_alert_is_stored_open(db):
    s = persist_candidates(db, [cand()])
    df = list_alerts(db)
    assert s.created == 1 and len(df) == 1
    r = df.iloc[0]
    assert r["status"] == OPEN and r["severity"] == "HIGH" and r["entity_key"] == "po:1" and pd.notna(r["created_at"])


def test_duplicate_unresolved_alert_is_not_created(db):
    persist_candidates(db, [cand()])
    s2 = persist_candidates(db, [cand()])
    assert s2.created == 0 and s2.unchanged == 1 and len(list_alerts(db)) == 1


def test_duplicate_inside_one_run_is_collapsed_by_builder_and_db(db):
    s = persist_candidates(db, [cand("po:1"), cand("po:2")])
    assert s.created == 2 and len(list_alerts(db)) == 2


def test_changed_values_update_existing_alert(db):
    persist_candidates(db, [cand(msg="old", score=70)])
    s = persist_candidates(db, [cand(msg="new", score=75, rec="do x")])
    r = list_alerts(db).iloc[0]
    assert s.updated == 1 and len(list_alerts(db)) == 1 and r["message"] == "new" and r["risk_score"] == 75 and r["recommendation"] == "do x"


def test_acknowledged_alert_not_duplicated_and_escalation_reopens(db):
    persist_candidates(db, [cand(sev="HIGH")])
    aid = int(list_alerts(db).iloc[0]["alert_id"])
    update_alert_status(db, aid, ACKNOWLEDGED)
    s = persist_candidates(db, [cand(sev="HIGH", msg="same severity new text")])
    assert len(list_alerts(db)) == 1 and list_alerts(db).iloc[0]["status"] == ACKNOWLEDGED and s.reopened == 0
    s = persist_candidates(db, [cand(sev="CRITICAL", msg="worse")])
    r = list_alerts(db).iloc[0]
    assert s.reopened == 1 and r["status"] == OPEN and r["severity"] == "CRITICAL"


def test_resolved_alert_allows_a_new_one_for_the_same_entity(db):
    persist_candidates(db, [cand()])
    update_alert_status(db, int(list_alerts(db).iloc[0]["alert_id"]), RESOLVED)
    s = persist_candidates(db, [cand()])
    df = list_alerts(db)
    assert s.created == 1 and len(df) == 2 and set(df["status"]) == {OPEN, RESOLVED}


def test_status_workflow_and_timestamps(db):
    persist_candidates(db, [cand()])
    aid = int(list_alerts(db).iloc[0]["alert_id"])
    a = update_alert_status(db, aid, "ACKNOWLEDGED")
    assert a.status == ACKNOWLEDGED and a.updated_at is not None and a.resolved_at is None
    a = update_alert_status(db, aid, "RESOLVED")
    assert a.status == RESOLVED and a.resolved_at is not None
    with pytest.raises(InvalidStatusTransition):
        update_alert_status(db, aid, OPEN)                                # resolved is final


def test_same_status_is_noop_and_unknown_cases_raise(db):
    persist_candidates(db, [cand()])
    aid = int(list_alerts(db).iloc[0]["alert_id"])
    assert update_alert_status(db, aid, OPEN).status == OPEN
    with pytest.raises(AlertNotFoundError):
        update_alert_status(db, 9999, ACKNOWLEDGED)
    with pytest.raises(ValueError):
        update_alert_status(db, aid, "CLOSED")


def test_active_vs_history_listing(db):
    persist_candidates(db, [cand("po:1"), cand("po:2", sev="CRITICAL")])
    ids = list_alerts(db)["alert_id"].tolist()
    update_alert_status(db, int(ids[0]), RESOLVED)
    assert len(list_alerts(db, statuses=(OPEN, ACKNOWLEDGED))) == 1 and len(list_alerts(db)) == 2
    assert list_alerts(db, severities=["CRITICAL"]).shape[0] == 1


def test_alerts_persist_across_sessions(engine, db):
    from sqlalchemy.orm import sessionmaker
    persist_candidates(db, [cand()])
    with sessionmaker(bind=engine)() as other:
        assert len(list_alerts(other)) == 1


def test_database_unique_index_blocks_duplicate_unresolved_rows(db):
    from sqlalchemy.exc import IntegrityError
    from app.models.entities import Alert
    db.add(Alert(alert_type=DELAY_ALERT, entity_key="po:9", severity="HIGH", message="a", status=OPEN))
    db.commit()
    db.add(Alert(alert_type=DELAY_ALERT, entity_key="po:9", severity="HIGH", message="b", status=OPEN))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()


def test_legacy_alerts_table_is_upgraded_without_losing_rows():
    pytest.importorskip("sqlalchemy")
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker
    eng = create_engine("sqlite://")
    with eng.begin() as c:
        c.execute(text("CREATE TABLE alerts (alert_id INTEGER PRIMARY KEY AUTOINCREMENT, alert_type VARCHAR(40) NOT NULL, "
                       "product_id INTEGER, supplier_id INTEGER, severity VARCHAR(20) NOT NULL, message TEXT NOT NULL, "
                       "risk_score FLOAT, created_at DATETIME DEFAULT CURRENT_TIMESTAMP, status VARCHAR(20))"))
        c.execute(text("INSERT INTO alerts (alert_type, severity, message, status) VALUES ('OLD', 'HIGH', 'legacy', 'New')"))
    changes = ensure_alert_schema(eng)
    assert {"added column alerts.entity_key", "added column alerts.recommendation",
            "added column alerts.updated_at", "added column alerts.resolved_at"} <= set(changes)
    assert ensure_alert_schema(eng) == []                                   # idempotent
    with sessionmaker(bind=eng)() as s:
        df = list_alerts(s)
        assert len(df) == 1 and df.iloc[0]["status"] == OPEN and df.iloc[0]["message"] == "legacy"
        persist_candidates(s, [cand()])
        assert len(list_alerts(s)) == 2
