"""Module 1 - authentication and user-management service shared by the FastAPI routes, the Streamlit pages and the
command-line script, so every entry point applies the same rules.

  ensure_auth_schema(engine)   create the auth tables if missing (never alters or deletes existing data)
  authenticate(...)            username/password -> (AuthUser, JWT); lockout after repeated failures; uniform error message
  authenticate_token(...)      validate a JWT AND re-check the database (active user, current role, not revoked,
                               not issued before the last password change or reset)
  logout(...)                  revoke the token's id
  create_user / update_user / change_own_password / list_users     user administration (Admin)
  log_activity / list_activity                                       activity log (never stores passwords or tokens)
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import re
import weakref

from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from app.core.security import (ROLES, AuthSettings, AuthUser, PasswordPolicyError, TokenError, create_access_token,
                               decode_token, dummy_verify, hash_password, normalize_username, validate_password,
                               verify_password)
from app.models.auth_entities import ActivityLog, RevokedToken, UserSecurity, utcnow
from app.models.entities import User
from app.services.auth_policy import after_failed_login, as_utc, check_user_update, is_locked, token_is_stale

log = logging.getLogger(__name__)
LOGIN_FAILED_MESSAGE = "Login failed: invalid credentials, or the account is locked or inactive."
_SENSITIVE = re.compile(r"pass|token|secret|hash|authorization", re.I)
_schema_ready = weakref.WeakSet()      # engines already checked (weak, so a discarded engine is never mistaken for a new one)


class AuthError(Exception):
    """Base class of service errors."""


class AuthenticationError(AuthError):
    pass


class UserNotFoundError(AuthError):
    pass


class UserExistsError(AuthError):
    pass


# ------------------------------------------------------------------ schema
def ensure_auth_schema(engine) -> None:
    """Create user_security, activity_log and revoked_tokens (and `users` if the database is brand new). Idempotent."""
    if engine in _schema_ready:
        return
    from app.database.base import Base
    Base.metadata.create_all(engine, tables=[User.__table__, UserSecurity.__table__, ActivityLog.__table__, RevokedToken.__table__])
    _schema_ready.add(engine)


# ------------------------------------------------------------------ activity log
def _clean(value):
    if isinstance(value, dict):
        return {k: ("[redacted]" if _SENSITIVE.search(str(k)) else _clean(v)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def log_activity(db, action: str, user=None, *, username: str | None = None, entity_type: str | None = None,
                 entity_id=None, details: dict | None = None, success: bool = True, source: str = "api") -> None:
    """Append one activity row. Never raises: a logging problem must not break the action being logged."""
    try:
        text = json.dumps(_clean(details), default=str)[:2000] if details else None
        db.add(ActivityLog(user_id=getattr(user, "user_id", None), username=(getattr(user, "username", None) or username),
                           action=action[:60], entity_type=entity_type, entity_id=None if entity_id is None else str(entity_id)[:60],
                           details=text, success=success, source=source))
        db.commit()
    except Exception:
        db.rollback()
        log.exception("Could not write activity log entry %s", action)


def list_activity(db, limit: int = 200, offset: int = 0, action: str | None = None, username: str | None = None,
                  success: bool | None = None, since: dt.datetime | None = None) -> list[dict]:
    q = select(ActivityLog).order_by(ActivityLog.log_id.desc()).limit(max(1, min(int(limit), 1000))).offset(max(0, int(offset)))
    if action:
        q = q.where(ActivityLog.action == action)
    if username:
        q = q.where(func.lower(ActivityLog.username) == username.strip().lower())
    if success is not None:
        q = q.where(ActivityLog.success == success)
    if since is not None:
        q = q.where(ActivityLog.created_at >= since)
    return [{"log_id": r.log_id, "created_at": r.created_at, "user_id": r.user_id, "username": r.username, "action": r.action,
             "entity_type": r.entity_type, "entity_id": r.entity_id, "details": r.details, "success": bool(r.success),
             "source": r.source} for r in db.scalars(q)]


# ------------------------------------------------------------------ lookups
def _find(db, username: str) -> User | None:
    return db.scalar(select(User).where(func.lower(User.username) == str(username or "").strip().lower()))


def _security(db, user: User) -> UserSecurity:
    sec = db.get(UserSecurity, user.user_id)
    if sec is None:
        sec = UserSecurity(user_id=user.user_id, is_active=True, failed_attempts=0)
        db.add(sec)
        db.flush()
    return sec


def _to_auth_user(user: User, sec: UserSecurity, claims=None) -> AuthUser:
    return AuthUser(user.user_id, user.username, user.role, getattr(claims, "jti", ""), getattr(claims, "exp", 0), sec.full_name)


def count_users(db) -> int:
    return int(db.scalar(select(func.count()).select_from(User)) or 0)


def _active_admin_ids(db) -> set[int]:
    out = set()
    for u in db.scalars(select(User).where(User.role == "Admin")):
        sec = db.get(UserSecurity, u.user_id)
        if sec is None or sec.is_active:
            out.add(u.user_id)
    return out


def _row(user: User, sec: UserSecurity | None, now: dt.datetime | None = None) -> dict:
    now = now or utcnow()
    return {"user_id": user.user_id, "username": user.username, "role": user.role, "full_name": sec.full_name if sec else None,
            "is_active": True if sec is None else bool(sec.is_active), "created_at": user.created_at,
            "last_login_at": sec.last_login_at if sec else None,
            "locked": bool(sec and is_locked(sec.locked_until, now))}


# ------------------------------------------------------------------ login / token / logout
def authenticate(db, username: str, password: str, settings: AuthSettings, source: str = "api", client: str | None = None,
                 now: dt.datetime | None = None) -> tuple[AuthUser, str, object]:
    """Returns (AuthUser, JWT, claims). Every failure raises AuthenticationError with the SAME message, so the response does
    not reveal whether the username exists, is inactive or is locked (the activity log records the real reason)."""
    now = now or utcnow()
    uname = str(username or "").strip().lower()
    det = {"client": client} if client else {}
    user = _find(db, uname) if uname else None

    def fail(reason: str):
        log_activity(db, "LOGIN_FAILED", user, username=uname[:50] or None, entity_type="user",
                     entity_id=getattr(user, "user_id", None), details={**det, "reason": reason}, success=False, source=source)
        raise AuthenticationError(LOGIN_FAILED_MESSAGE)

    if user is None:
        dummy_verify(password, settings.bcrypt_rounds)
        fail("unknown_user")
    sec = _security(db, user)
    if not sec.is_active:
        dummy_verify(password, settings.bcrypt_rounds)
        db.commit()
        fail("inactive")
    if is_locked(sec.locked_until, now):
        dummy_verify(password, settings.bcrypt_rounds)       # no password check while locked: no guessing during lockout
        db.commit()
        fail("locked")
    if not verify_password(password, user.password_hash):
        sec.failed_attempts, locked_until = after_failed_login(sec.failed_attempts, now, settings)
        if locked_until is not None:
            sec.locked_until = locked_until.replace(tzinfo=None)
        sec.updated_at = now
        db.commit()
        fail("wrong_password" + ("_locked" if locked_until is not None else ""))
    sec.failed_attempts, sec.locked_until, sec.last_login_at, sec.updated_at = 0, None, now, now
    db.commit()
    token, claims = create_access_token(user.user_id, user.username, user.role, settings, now=as_utc(now),
                                        token_version=sec.token_version or 0)
    auth_user = _to_auth_user(user, sec, claims)
    log_activity(db, "LOGIN_SUCCESS", auth_user, entity_type="user", entity_id=user.user_id, details=det, source=source)
    return auth_user, token, claims


def authenticate_token(db, token: str, settings: AuthSettings, now: dt.datetime | None = None) -> AuthUser:
    """Validate a JWT and re-check the database on every call, so deactivation, role changes, password changes and logout
    take effect immediately. Raises AuthenticationError."""
    try:
        claims = decode_token(token, settings, now=as_utc(now) if now else None)
    except TokenError as e:
        raise AuthenticationError("Invalid or expired token.") from e
    if db.get(RevokedToken, claims.jti) is not None:
        raise AuthenticationError("Invalid or expired token.")
    user = db.get(User, claims.user_id)
    if user is None:
        raise AuthenticationError("Invalid or expired token.")
    sec = db.get(UserSecurity, user.user_id)
    if sec is not None and (not sec.is_active or token_is_stale(claims.ver, sec.token_version)):
        raise AuthenticationError("Invalid or expired token.")
    if user.role not in ROLES:
        raise AuthenticationError("Invalid or expired token.")
    return AuthUser(user.user_id, user.username, user.role, claims.jti, claims.exp, sec.full_name if sec else None)


def logout(db, user: AuthUser, source: str = "api") -> None:
    now = utcnow()
    try:
        if user.jti and db.get(RevokedToken, user.jti) is None:
            db.add(RevokedToken(jti=user.jti, expires_at=dt.datetime.fromtimestamp(user.token_exp, dt.timezone.utc).replace(tzinfo=None),
                                revoked_at=now))
        db.execute(delete(RevokedToken).where(RevokedToken.expires_at < now))      # expired tokens are invalid anyway
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        log.exception("Could not revoke token")
        raise AuthError("Could not log out; please try again.")
    log_activity(db, "LOGOUT", user, entity_type="user", entity_id=user.user_id, source=source)


# ------------------------------------------------------------------ user administration
def list_users(db) -> list[dict]:
    now = utcnow()
    return [_row(u, db.get(UserSecurity, u.user_id), now) for u in db.scalars(select(User).order_by(User.user_id))]


def get_user(db, user_id: int) -> dict:
    u = db.get(User, user_id)
    if u is None:
        raise UserNotFoundError(f"User {user_id} does not exist")
    return _row(u, db.get(UserSecurity, u.user_id))


def create_user(db, actor: AuthUser | None, username: str, password: str, role: str, settings: AuthSettings,
                full_name: str | None = None, source: str = "api") -> dict:
    """actor=None is allowed only for the bootstrap script that creates the first Admin."""
    name = normalize_username(username)
    if role not in ROLES:
        raise ValueError(f"Role must be one of: {', '.join(ROLES)}")
    validate_password(password, settings.min_password_length, name)
    if _find(db, name) is not None:
        raise UserExistsError(f"User '{name}' already exists")
    now = utcnow()
    try:
        user = User(username=name, password_hash=hash_password(password, settings.bcrypt_rounds), role=role)
        db.add(user)
        db.flush()
        db.add(UserSecurity(user_id=user.user_id, is_active=True, failed_attempts=0, full_name=(full_name or "").strip() or None,
                            token_version=0, updated_at=now))
        db.commit()
    except IntegrityError as e:
        db.rollback()
        raise UserExistsError(f"User '{name}' already exists") from e
    log_activity(db, "USER_CREATED", actor, entity_type="user", entity_id=user.user_id, details={"username": name, "role": role},
                 source=source)
    return get_user(db, user.user_id)


def update_user(db, actor: AuthUser | None, user_id: int, settings: AuthSettings, *, role: str | None = None,
                is_active: bool | None = None, new_password: str | None = None, full_name: str | None = None,
                source: str = "api") -> dict:
    user = db.get(User, user_id)
    if user is None:
        raise UserNotFoundError(f"User {user_id} does not exist")
    if role is None and is_active is None and new_password is None and full_name is None:
        raise ValueError("Nothing to change.")
    if role is not None and role not in ROLES:
        raise ValueError(f"Role must be one of: {', '.join(ROLES)}")
    sec = _security(db, user)
    check_user_update(getattr(actor, "user_id", None), user.user_id, user.role, bool(sec.is_active),
                      role if role != user.role else None, is_active, _active_admin_ids(db))
    now, events = utcnow(), []
    if new_password is not None:
        validate_password(new_password, settings.min_password_length, user.username)
        user.password_hash = hash_password(new_password, settings.bcrypt_rounds)
        sec.password_changed_at, sec.failed_attempts, sec.locked_until = now, 0, None
        sec.token_version = (sec.token_version or 0) + 1
        events.append(("PASSWORD_RESET", {"username": user.username}))
    if role is not None and role != user.role:
        events.append(("USER_ROLE_CHANGED", {"username": user.username, "from": user.role, "to": role}))
        user.role = role
    if is_active is not None and bool(is_active) != bool(sec.is_active):
        sec.is_active = bool(is_active)
        if is_active:
            sec.failed_attempts, sec.locked_until = 0, None
        events.append(("USER_ACTIVATED" if is_active else "USER_DEACTIVATED", {"username": user.username}))
    if full_name is not None:
        sec.full_name = full_name.strip() or None
        events.append(("USER_UPDATED", {"username": user.username, "field": "full_name"}))
    sec.updated_at = now
    try:
        db.commit()
    except SQLAlchemyError as e:
        db.rollback()
        log.exception("Could not update user %s", user_id)
        raise AuthError(f"Could not update user {user_id}") from e
    for action, details in events:
        log_activity(db, action, actor, entity_type="user", entity_id=user.user_id, details=details, source=source)
    return get_user(db, user_id)


def change_own_password(db, user: AuthUser, current_password: str, new_password: str, settings: AuthSettings,
                        source: str = "api") -> None:
    """Old tokens (including the caller's) stop working; sign in again with the new password."""
    row = db.get(User, user.user_id)
    if row is None or not verify_password(current_password, row.password_hash):
        log_activity(db, "PASSWORD_CHANGE_FAILED", user, entity_type="user", entity_id=user.user_id, success=False, source=source)
        raise AuthenticationError("Current password is incorrect.")
    validate_password(new_password, settings.min_password_length, row.username)
    sec = _security(db, row)
    row.password_hash = hash_password(new_password, settings.bcrypt_rounds)
    sec.password_changed_at = sec.updated_at = utcnow()
    sec.token_version = (sec.token_version or 0) + 1
    db.commit()
    log_activity(db, "PASSWORD_CHANGED", user, entity_type="user", entity_id=user.user_id, source=source)
