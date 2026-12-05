"""Module 1 - account rules that need no database: lockout, token staleness, administrator safeguards."""
from __future__ import annotations

import datetime as dt

from app.core.security import ADMIN, AuthSettings


class AdminRuleError(Exception):
    """An account change that would lock everyone out or let a user remove their own access."""


def as_utc(value: dt.datetime | None) -> dt.datetime | None:
    """SQLite returns naive datetimes; the application stores UTC, so naive means UTC."""
    if value is None:
        return None
    return value.replace(tzinfo=dt.timezone.utc) if value.tzinfo is None else value.astimezone(dt.timezone.utc)


def is_locked(locked_until: dt.datetime | None, now: dt.datetime) -> bool:
    lu = as_utc(locked_until)
    return lu is not None and lu > as_utc(now)


def after_failed_login(failed_attempts: int, now: dt.datetime, settings: AuthSettings) -> tuple[int, dt.datetime | None]:
    """(new failed count, locked_until). Reaching the limit locks the account and restarts the count."""
    n = int(failed_attempts or 0) + 1
    if n >= settings.max_failed_attempts:
        return 0, as_utc(now) + dt.timedelta(minutes=settings.lockout_minutes)
    return n, None


def token_is_stale(token_version: int, current_version: int | None) -> bool:
    """A token is only valid for the token version it was issued under; a password change or reset raises the version."""
    return int(token_version) != int(current_version or 0)


def check_user_update(actor_id: int | None, target_id: int, target_role: str, target_active: bool,
                      new_role: str | None, new_active: bool | None, active_admin_ids: set[int]) -> None:
    """Safeguards: nobody changes their own role or deactivates themselves, and the last active Admin stays."""
    role_after = new_role if new_role is not None else target_role
    active_after = target_active if new_active is None else new_active
    if actor_id is not None and actor_id == target_id:
        if new_role is not None and new_role != target_role:
            raise AdminRuleError("You cannot change your own role.")
        if new_active is False:
            raise AdminRuleError("You cannot deactivate your own account.")
    was_active_admin = target_role == ADMIN and target_active
    stays_active_admin = role_after == ADMIN and active_after
    if was_active_admin and not stays_active_admin and active_admin_ids <= {target_id}:
        raise AdminRuleError("At least one active Admin must remain.")
