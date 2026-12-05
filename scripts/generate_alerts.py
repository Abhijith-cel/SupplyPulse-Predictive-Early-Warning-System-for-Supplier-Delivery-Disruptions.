"""Manual alert generation (Module 14).

    python -m scripts.generate_alerts              # score, recommend and store alerts
    python -m scripts.generate_alerts --dry-run    # show what would be raised, write nothing

Everything is in app.services.alert_service.run_alert_cycle(), so a scheduler (cron / Windows Task Scheduler /
APScheduler) can later call this script or that function unchanged."""
from __future__ import annotations

import argparse
import logging
import sys

log = logging.getLogger("generate_alerts")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate SupplyPulse early-warning alerts")
    ap.add_argument("--dry-run", action="store_true", help="build alerts but do not write to the database")
    args = ap.parse_args(argv)

    from app.core.config import get_settings
    logging.basicConfig(level=get_settings().LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from app.services.alert_service import run_alert_cycle

    try:
        if args.dry_run:
            result = run_alert_cycle(None, dry_run=True)
        else:
            from app.database.session import SessionLocal
            with SessionLocal() as db:
                result = run_alert_cycle(db)
    except FileNotFoundError as e:       # missing cleaned data or untrained model
        log.error("%s", e)
        return 2
    except Exception:
        log.exception("Alert generation failed")
        return 1

    s = result.summary
    if args.dry_run:
        by_sev = {}
        for c in result.candidates:
            by_sev[c.severity] = by_sev.get(c.severity, 0) + 1
        print(f"[dry run] {s.candidates} alerts would be raised: {by_sev}; {len(result.recommendations)} recommendations")
    else:
        print(f"Alerts: {s.candidates} candidates -> {s.created} created, {s.updated} updated "
              f"({s.reopened} re-opened), {s.unchanged} unchanged. Recommendations: {len(result.recommendations)}")
    for note in result.report.limitations:
        print("NOTE:", note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
