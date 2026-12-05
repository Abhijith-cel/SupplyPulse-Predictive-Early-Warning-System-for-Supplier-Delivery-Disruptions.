"""Module 1 - authentication, user management, activity log and alert-status endpoints (all under /api/v1).

    POST /auth/login             form fields username + password -> bearer token          (public)
    POST /auth/logout            revoke the current token
    GET  /auth/me                who am I
    POST /auth/change-password   change own password (signs every old token out)
    GET/POST /users, GET/PATCH /users/{id}     Admin only. Users are deactivated (PATCH is_active=false), never deleted.
    GET  /activity-log           Admin only
    GET  /alerts, PATCH /alerts/{id}/status    view: any role; change status: Admin, Manager
"""
import functools
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session

from app.api import auth_schemas as sc
from app.api.deps import get_auth_settings, get_current_user, require_permission
from app.core.security import AuthSettings, AuthUser, PasswordPolicyError
from app.database.session import get_db
from app.services import auth_service as svc
from app.services.auth_policy import AdminRuleError

log = logging.getLogger(__name__)
router = APIRouter()


def _ready(db: Session) -> None:
    svc.ensure_auth_schema(db.get_bind())


def _client(request: Request) -> str | None:
    return request.client.host if request.client else None


def _service_errors(fn):
    """Map service errors to HTTP status codes."""
    @functools.wraps(fn)
    def wrapper(*a, **k):
        try:
            return fn(*a, **k)
        except svc.UserNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except svc.UserExistsError as e:
            raise HTTPException(status_code=409, detail=str(e))
        except svc.AuthenticationError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except PasswordPolicyError as e:
            raise HTTPException(status_code=422, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
        except AdminRuleError as e:
            raise HTTPException(status_code=409, detail=str(e))
        except svc.AuthError as e:
            raise HTTPException(status_code=500, detail=str(e))
    return wrapper


# ------------------------------------------------------------------ authentication
auth = APIRouter(prefix="/auth", tags=["Authentication"])


@auth.post("/login", response_model=sc.TokenResponse, summary="Sign in and receive a bearer token")
def login(request: Request, form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db),
          settings: AuthSettings = Depends(get_auth_settings)):
    _ready(db)
    try:
        user, token, claims = svc.authenticate(db, form.username, form.password, settings, source="api", client=_client(request))
    except svc.AuthenticationError as e:
        raise HTTPException(status_code=401, detail=str(e), headers={"WWW-Authenticate": "Bearer"})
    return sc.TokenResponse(access_token=token, expires_in=claims.exp - claims.iat, user=sc.UserRead(**svc.get_user(db, user.user_id)))


@auth.post("/logout", status_code=204, summary="Revoke the current token")
def logout(user: AuthUser = Depends(get_current_user), db: Session = Depends(get_db)):
    try:
        svc.logout(db, user)
    except svc.AuthError as e:
        raise HTTPException(status_code=500, detail=str(e))
    return Response(status_code=204)


@auth.get("/me", response_model=sc.UserRead, summary="The signed-in user")
def me(user: AuthUser = Depends(get_current_user), db: Session = Depends(get_db)):
    return sc.UserRead(**svc.get_user(db, user.user_id))


@auth.post("/change-password", status_code=204, summary="Change your own password (all existing tokens stop working)")
@_service_errors
def change_password(payload: sc.PasswordChange, user: AuthUser = Depends(get_current_user), db: Session = Depends(get_db),
                    settings: AuthSettings = Depends(get_auth_settings)):
    svc.change_own_password(db, user, payload.current_password, payload.new_password, settings)
    return Response(status_code=204)


# ------------------------------------------------------------------ user administration (Admin)
users = APIRouter(prefix="/users", tags=["User management"])


@users.get("", response_model=list[sc.UserRead], summary="List users")
def list_users(user: AuthUser = Depends(require_permission("users.manage")), db: Session = Depends(get_db)):
    return [sc.UserRead(**r) for r in svc.list_users(db)]


@users.post("", response_model=sc.UserRead, status_code=201, summary="Create a user")
@_service_errors
def create_user(payload: sc.UserCreate, user: AuthUser = Depends(require_permission("users.manage")), db: Session = Depends(get_db),
                settings: AuthSettings = Depends(get_auth_settings)):
    return sc.UserRead(**svc.create_user(db, user, payload.username, payload.password, payload.role, settings, payload.full_name))


@users.get("/{user_id}", response_model=sc.UserRead, summary="Get one user")
@_service_errors
def get_user(user_id: int, user: AuthUser = Depends(require_permission("users.manage")), db: Session = Depends(get_db)):
    return sc.UserRead(**svc.get_user(db, user_id))


@users.patch("/{user_id}", response_model=sc.UserRead, summary="Change role, deactivate / reactivate, reset password")
@_service_errors
def update_user(user_id: int, payload: sc.UserUpdate, user: AuthUser = Depends(require_permission("users.manage")),
                db: Session = Depends(get_db), settings: AuthSettings = Depends(get_auth_settings)):
    return sc.UserRead(**svc.update_user(db, user, user_id, settings, role=payload.role, is_active=payload.is_active,
                                         new_password=payload.new_password, full_name=payload.full_name))


# ------------------------------------------------------------------ activity log (Admin)
activity = APIRouter(tags=["Activity log"])


@activity.get("/activity-log", response_model=list[sc.ActivityRead], summary="Recent activity, newest first")
def activity_log(limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0), action: Optional[str] = None,
                 username: Optional[str] = None, success: Optional[bool] = None,
                 user: AuthUser = Depends(require_permission("audit.view")), db: Session = Depends(get_db)):
    return svc.list_activity(db, limit, offset, action, username, success)


# ------------------------------------------------------------------ alerts (existing Module 14 service + RBAC + audit)
alerts = APIRouter(prefix="/alerts", tags=["Alerts"])


@alerts.get("", summary="List alerts (optionally ?status=OPEN&status=ACKNOWLEDGED)")
def list_alert_rows(status: Optional[list[str]] = Query(None), user: AuthUser = Depends(require_permission("alerts.view")),
                    db: Session = Depends(get_db)):
    import json
    from app.services.alert_service import AlertError, ensure_alert_schema, list_alerts
    try:
        ensure_alert_schema(db.get_bind())
        df = list_alerts(db, statuses=[s.upper() for s in status] if status else None)
    except AlertError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return json.loads(df.to_json(orient="records", date_format="iso"))


@alerts.patch("/{alert_id}/status", summary="Acknowledge, re-open or resolve an alert")
def change_alert_status(alert_id: int, payload: sc.AlertStatusUpdate,
                        user: AuthUser = Depends(require_permission("alerts.update")), db: Session = Depends(get_db)):
    from app.services.alert_service import AlertError, AlertNotFoundError, InvalidStatusTransition, ensure_alert_schema, update_alert_status
    try:
        ensure_alert_schema(db.get_bind())
        a = update_alert_status(db, alert_id, payload.status, actor=user, source="api")
    except AlertNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except InvalidStatusTransition as e:
        raise HTTPException(status_code=409, detail=str(e))
    except AlertError as e:
        raise HTTPException(status_code=500, detail=str(e))
    return {"alert_id": a.alert_id, "status": a.status, "updated_at": a.updated_at}


for _r in (auth, users, activity, alerts):
    router.include_router(_r)
