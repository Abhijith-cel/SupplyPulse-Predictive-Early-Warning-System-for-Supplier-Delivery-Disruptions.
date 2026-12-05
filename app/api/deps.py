"""Module 1 - FastAPI dependencies: who is calling, and are they allowed.

    get_current_user              401 unless a valid, unexpired, unrevoked bearer token for an active user is sent
    require_permission("x.y")     403 unless the caller's role holds that permission (denials are written to the activity log)

The JWT secret comes from the environment (SUPPLYPULSE_JWT_SECRET); if it is missing every protected endpoint answers 503
instead of running unprotected.
"""
import logging
from functools import lru_cache

from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.core.permissions import has_permission
from app.core.security import AuthConfigError, AuthSettings, AuthUser, load_auth_settings
from app.database.session import engine, get_db
from app.services import auth_service as svc

log = logging.getLogger(__name__)
API_PREFIX = "/api/v1"
oauth2_scheme = OAuth2PasswordBearer(tokenUrl=f"{API_PREFIX}/auth/login", auto_error=False)


@lru_cache(maxsize=1)
def _cached_settings() -> AuthSettings:
    return load_auth_settings()


def get_auth_settings() -> AuthSettings:
    try:
        return _cached_settings()
    except AuthConfigError:
        log.error("Authentication is not configured: SUPPLYPULSE_JWT_SECRET is missing or too short")
        raise HTTPException(status_code=503, detail="Authentication is not configured on the server.")


def _unauthorized(detail: str = "Not authenticated") -> HTTPException:
    return HTTPException(status_code=401, detail=detail, headers={"WWW-Authenticate": "Bearer"})


def get_current_user(token: str | None = Depends(oauth2_scheme), db: Session = Depends(get_db),
                     settings: AuthSettings = Depends(get_auth_settings)) -> AuthUser:
    if not token:
        raise _unauthorized()
    try:
        svc.ensure_auth_schema(db.get_bind())
        return svc.authenticate_token(db, token, settings)
    except svc.AuthenticationError as e:
        raise _unauthorized(str(e))


def require_permission(permission: str):
    def checker(user: AuthUser = Depends(get_current_user), db: Session = Depends(get_db)) -> AuthUser:
        if not has_permission(user.role, permission):
            svc.log_activity(db, "ACCESS_DENIED", user, entity_type="permission", entity_id=permission, success=False)
            raise HTTPException(status_code=403, detail="You do not have permission to perform this action.")
        return user
    return checker


__all__ = ["API_PREFIX", "get_auth_settings", "get_current_user", "require_permission", "get_db", "engine"]
