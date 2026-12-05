"""Module 1 integration tests: login / logout, bearer-token protection, role-based access to the data, user-management,
activity-log and alert endpoints. FastAPI TestClient on an in-memory SQLite database; skipped when FastAPI, SQLAlchemy,
httpx, python-multipart, bcrypt or PyJWT are missing."""
import datetime as dt

import pytest

for _m in ("fastapi", "sqlalchemy", "httpx", "bcrypt", "jwt"):
    pytest.importorskip(_m)
try:
    import python_multipart  # noqa: F401
except ImportError:
    pytest.importorskip("multipart")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

import app.models.entities as E  # noqa: E402
from app.api import deps  # noqa: E402
from app.api.routes import api_router  # noqa: E402
from app.core import security as S  # noqa: E402
from app.database.base import Base  # noqa: E402
from app.database.session import get_db  # noqa: E402
from app.services import auth_service as svc  # noqa: E402

API = "/api/v1"
ST = S.AuthSettings(secret="api-test-secret-" + "k" * 40, token_minutes=30, max_failed_attempts=3, lockout_minutes=10,
                    bcrypt_rounds=4, min_password_length=10)
PW = "Str0ng-Passw0rd"
SUPPLIER = {"supplier_name": "Acme", "region": "Europe", "avg_lead_time": 10, "reliability_score": 0.9}
CSV = b"supplier_name,region,avg_lead_time,reliability_score\nZed Co,Asia,5,0.8\n"


@pytest.fixture()
def env():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    def override_db():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    app = FastAPI()
    app.include_router(api_router)
    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[deps.get_auth_settings] = lambda: ST
    with Session() as db:                                    # accounts are created with the service, as the setup script does
        for name, role in (("boss", "Admin"), ("mgr", "Manager"), ("view", "Viewer")):
            svc.create_user(db, None, name, PW, role, ST)
    yield TestClient(app), Session
    engine.dispose()


def token(c, name, pw=PW):
    r = c.post(f"{API}/auth/login", data={"username": name, "password": pw})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


def hdr(c, name):
    return {"Authorization": f"Bearer {token(c, name)}"}


def log_actions(c):
    r = c.get(f"{API}/activity-log", headers=hdr(c, "boss"), params={"limit": 500})
    assert r.status_code == 200
    return r.json()


# ------------------------------------------------------------------ login
def test_login_returns_a_bearer_token_and_the_user(env):
    c, _ = env
    r = c.post(f"{API}/auth/login", data={"username": "MGR", "password": PW})
    body = r.json()
    assert r.status_code == 200 and body["token_type"] == "bearer" and body["expires_in"] == 30 * 60
    assert body["user"]["username"] == "mgr" and body["user"]["role"] == "Manager"
    assert "password" not in r.text.lower() and "$2" not in r.text
    me = c.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {body['access_token']}"})
    assert me.status_code == 200 and me.json()["username"] == "mgr"


def test_invalid_credentials_are_401_with_one_generic_message(env):
    c, _ = env
    details = set()
    for name, pw in (("mgr", "Wrong-Passw0rd-1"), ("nobody", PW)):
        r = c.post(f"{API}/auth/login", data={"username": name, "password": pw})
        assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
        details.add(r.json()["detail"])
    assert len(details) == 1
    assert c.post(f"{API}/auth/login", data={"username": "mgr"}).status_code == 422          # password missing


def test_repeated_wrong_passwords_lock_the_account(env):
    c, _ = env
    for _ in range(3):
        assert c.post(f"{API}/auth/login", data={"username": "view", "password": "Wrong-Passw0rd-1"}).status_code == 401
    assert c.post(f"{API}/auth/login", data={"username": "view", "password": PW}).status_code == 401      # locked
    assert c.post(f"{API}/auth/login", data={"username": "mgr", "password": PW}).status_code == 200       # others unaffected


def test_failed_and_successful_logins_are_in_the_activity_log(env):
    c, _ = env
    c.post(f"{API}/auth/login", data={"username": "mgr", "password": "Wrong-Passw0rd-1"})
    token(c, "mgr")
    rows = log_actions(c)
    assert any(r["action"] == "LOGIN_FAILED" and r["username"] == "mgr" and r["success"] is False for r in rows)
    assert any(r["action"] == "LOGIN_SUCCESS" and r["username"] == "mgr" for r in rows)
    assert not any("Wrong-Passw0rd-1" in (r["details"] or "") for r in rows)


def test_missing_server_secret_answers_503_instead_of_running_unprotected(env, monkeypatch):
    c, _ = env
    c.app.dependency_overrides.pop(deps.get_auth_settings)

    def broken():
        raise S.AuthConfigError("no secret")
    monkeypatch.setattr(deps, "_cached_settings", broken)
    assert c.post(f"{API}/auth/login", data={"username": "mgr", "password": PW}).status_code == 503
    assert c.get(f"{API}/suppliers", headers={"Authorization": "Bearer whatever"}).status_code == 503


# ------------------------------------------------------------------ unauthorized access
PROTECTED = [("get", "/suppliers"), ("get", "/suppliers/1"), ("post", "/suppliers"), ("patch", "/suppliers/1"), ("put", "/suppliers/1"),
             ("delete", "/suppliers/1"), ("get", "/products"), ("get", "/orders"), ("get", "/shipments"), ("get", "/inventory"),
             ("get", "/meta/counts"), ("post", "/uploads/suppliers"), ("get", "/uploads/suppliers/template"), ("get", "/auth/me"),
             ("post", "/auth/logout"), ("post", "/auth/change-password"), ("get", "/users"), ("post", "/users"), ("get", "/activity-log"),
             ("get", "/alerts"), ("patch", "/alerts/1/status")]


@pytest.mark.parametrize("method,path", PROTECTED)
def test_every_endpoint_requires_a_token(env, method, path):
    c, _ = env
    r = getattr(c, method)(f"{API}{path}")
    assert r.status_code == 401, (method, path, r.status_code)


def test_login_is_the_only_public_endpoint(env):
    """Every operation in the OpenAPI description carries the bearer-token requirement except POST /auth/login."""
    c, _ = env
    ops = [(method, path, op) for path, item in c.app.openapi()["paths"].items() for method, op in item.items()
           if method in ("get", "post", "put", "patch", "delete") and path.startswith(API)]
    assert len(ops) >= 40                                                       # the whole API is covered, not an empty list
    unprotected = [(m, p) for m, p, op in ops if not op.get("security")]
    assert unprotected == [("post", f"{API}/auth/login")]


def test_bad_expired_forged_and_foreign_tokens_are_refused(env):
    c, Session = env
    for bad in ("garbage", "a.b.c", ""):
        assert c.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {bad}"}).status_code == 401
    past = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=2)
    expired, _ = S.create_access_token(1, "boss", "Admin", ST, now=past)
    assert c.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {expired}"}).status_code == 401
    foreign, _ = S.create_access_token(1, "boss", "Admin", S.AuthSettings(secret="another-secret-" + "q" * 40))
    assert c.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {foreign}"}).status_code == 401
    good = token(c, "view")
    head, body, sig = good.split(".")
    assert c.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {head}.{body}.{sig[:-3]}abc"}).status_code == 401
    ghost, _ = S.create_access_token(999, "ghost", "Admin", ST)                    # valid signature, no such user
    assert c.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {ghost}"}).status_code == 401


def test_a_token_claiming_a_higher_role_does_not_grant_it(env):
    c, Session = env
    with Session() as db:
        viewer_id = svc.list_users(db)[2]["user_id"]
    lie, _ = S.create_access_token(viewer_id, "view", "Admin", ST)                  # forged-by-the-server-secret-holder scenario
    r = c.get(f"{API}/users", headers={"Authorization": f"Bearer {lie}"})
    assert r.status_code == 403                                                    # the database says Viewer


# ------------------------------------------------------------------ role permissions on the data endpoints
def test_viewer_can_read_but_not_change_data(env):
    c, _ = env
    sid = c.post(f"{API}/suppliers", json=SUPPLIER, headers=hdr(c, "mgr")).json()["supplier_id"]
    h = hdr(c, "view")
    assert c.get(f"{API}/suppliers", headers=h).status_code == 200
    assert c.get(f"{API}/suppliers/{sid}", headers=h).status_code == 200
    assert c.get(f"{API}/meta/counts", headers=h).status_code == 200
    assert c.post(f"{API}/suppliers", json={**SUPPLIER, "supplier_name": "Other"}, headers=h).status_code == 403
    assert c.patch(f"{API}/suppliers/{sid}", json={"region": "Asia"}, headers=h).status_code == 403
    assert c.put(f"{API}/suppliers/{sid}", json=SUPPLIER, headers=h).status_code == 403
    assert c.delete(f"{API}/suppliers/{sid}", headers=h).status_code == 403
    assert c.post(f"{API}/uploads/suppliers", files={"file": ("s.csv", CSV, "text/csv")}, headers=h).status_code == 403
    assert c.get(f"{API}/suppliers/{sid}", headers=h).json()["region"] == "Europe"           # nothing changed


def test_manager_can_write_and_import_but_not_delete(env):
    c, _ = env
    h = hdr(c, "mgr")
    r = c.post(f"{API}/suppliers", json=SUPPLIER, headers=h)
    assert r.status_code == 201
    sid = r.json()["supplier_id"]
    assert c.patch(f"{API}/suppliers/{sid}", json={"region": "Asia"}, headers=h).status_code == 200
    up = c.post(f"{API}/uploads/suppliers", params={"dry_run": True}, files={"file": ("s.csv", CSV, "text/csv")}, headers=h)
    assert up.status_code == 200 and up.json()["valid_rows"] == 1
    assert c.post(f"{API}/uploads/suppliers", files={"file": ("s.csv", CSV, "text/csv")}, headers=h).json()["inserted"] == 1
    assert c.delete(f"{API}/suppliers/{sid}", headers=h).status_code == 403
    assert c.get(f"{API}/suppliers/{sid}", headers=h).status_code == 200


def test_admin_can_delete(env):
    c, _ = env
    h = hdr(c, "boss")
    sid = c.post(f"{API}/suppliers", json=SUPPLIER, headers=h).json()["supplier_id"]
    assert c.delete(f"{API}/suppliers/{sid}", headers=h).status_code == 204
    assert c.get(f"{API}/suppliers/{sid}", headers=h).status_code == 404


def test_data_changes_and_denials_are_logged_with_the_user(env):
    c, _ = env
    sid = c.post(f"{API}/suppliers", json=SUPPLIER, headers=hdr(c, "mgr")).json()["supplier_id"]
    c.patch(f"{API}/suppliers/{sid}", json={"region": "Asia"}, headers=hdr(c, "mgr"))
    c.delete(f"{API}/suppliers/{sid}", headers=hdr(c, "mgr"))                       # refused
    c.delete(f"{API}/suppliers/{sid}", headers=hdr(c, "boss"))
    rows = log_actions(c)
    got = {(r["action"], r["username"]) for r in rows}
    assert {("DATA_CREATED", "mgr"), ("DATA_UPDATED", "mgr"), ("DATA_DELETED", "boss"), ("ACCESS_DENIED", "mgr")} <= got
    denied = [r for r in rows if r["action"] == "ACCESS_DENIED"][0]
    assert denied["success"] is False and denied["entity_id"] == "data.delete"


# ------------------------------------------------------------------ logout and password change
def test_logout_invalidates_the_token(env):
    c, _ = env
    h = hdr(c, "mgr")
    assert c.get(f"{API}/auth/me", headers=h).status_code == 200
    assert c.post(f"{API}/auth/logout", headers=h).status_code == 204
    assert c.get(f"{API}/auth/me", headers=h).status_code == 401
    assert c.get(f"{API}/suppliers", headers=h).status_code == 401
    assert any(r["action"] == "LOGOUT" and r["username"] == "mgr" for r in log_actions(c))


def test_change_password(env):
    c, _ = env
    h = hdr(c, "view")
    assert c.post(f"{API}/auth/change-password", json={"current_password": "Wrong-Passw0rd-1", "new_password": "N3w-Passw0rd-ok"}, headers=h).status_code == 400
    assert c.post(f"{API}/auth/change-password", json={"current_password": PW, "new_password": "weak"}, headers=h).status_code == 422
    assert c.post(f"{API}/auth/change-password", json={"current_password": PW, "new_password": "N3w-Passw0rd-ok"}, headers=h).status_code == 204
    assert c.get(f"{API}/auth/me", headers=h).status_code == 401                    # old token is dead
    assert c.post(f"{API}/auth/login", data={"username": "view", "password": PW}).status_code == 401
    assert c.post(f"{API}/auth/login", data={"username": "view", "password": "N3w-Passw0rd-ok"}).status_code == 200


# ------------------------------------------------------------------ user management (Admin only)
def test_only_admin_can_manage_users_or_read_the_activity_log(env):
    c, _ = env
    for who in ("mgr", "view"):
        h = hdr(c, who)
        assert c.get(f"{API}/users", headers=h).status_code == 403
        assert c.get(f"{API}/users/1", headers=h).status_code == 403
        assert c.post(f"{API}/users", json={"username": "x-new", "password": PW, "role": "Viewer"}, headers=h).status_code == 403
        assert c.patch(f"{API}/users/1", json={"role": "Viewer"}, headers=h).status_code == 403
        assert c.get(f"{API}/activity-log", headers=h).status_code == 403
    assert [u["username"] for u in c.get(f"{API}/users", headers=hdr(c, "boss")).json()] == ["boss", "mgr", "view"]


def test_admin_creates_updates_and_deactivates_users(env):
    c, _ = env
    h = hdr(c, "boss")
    r = c.post(f"{API}/users", json={"username": "New.User", "password": PW, "role": "Viewer", "full_name": "New User"}, headers=h)
    assert r.status_code == 201 and r.json()["username"] == "new.user" and r.json()["is_active"] is True
    assert "password" not in r.text.lower() and "hash" not in r.text.lower()
    uid = r.json()["user_id"]
    assert c.post(f"{API}/users", json={"username": "new.user", "password": PW, "role": "Viewer"}, headers=h).status_code == 409
    assert c.post(f"{API}/users", json={"username": "weakling", "password": "weak", "role": "Viewer"}, headers=h).status_code == 422
    assert c.post(f"{API}/users", json={"username": "badrole", "password": PW, "role": "Root"}, headers=h).status_code == 422
    assert c.post(f"{API}/users", json={"username": "extra", "password": PW, "role": "Viewer", "is_admin": True}, headers=h).status_code == 422
    assert c.patch(f"{API}/users/{uid}", json={"role": "Manager"}, headers=h).json()["role"] == "Manager"
    assert c.patch(f"{API}/users/{uid}", json={}, headers=h).status_code == 422
    assert c.get(f"{API}/users/{uid}", headers=h).status_code == 200
    assert c.get(f"{API}/users/999", headers=h).status_code == 404
    assert c.patch(f"{API}/users/999", json={"role": "Viewer"}, headers=h).status_code == 404
    names = {(r["action"], r["username"]) for r in log_actions(c)}
    assert {("USER_CREATED", "boss"), ("USER_ROLE_CHANGED", "boss")} <= names


def test_deactivated_user_is_signed_out_and_cannot_return(env):
    c, Session = env
    victim = hdr(c, "mgr")
    with Session() as db:
        mid = [u for u in svc.list_users(db) if u["username"] == "mgr"][0]["user_id"]
    r = c.patch(f"{API}/users/{mid}", json={"is_active": False}, headers=hdr(c, "boss"))
    assert r.status_code == 200 and r.json()["is_active"] is False
    assert c.get(f"{API}/suppliers", headers=victim).status_code == 401
    assert c.post(f"{API}/auth/login", data={"username": "mgr", "password": PW}).status_code == 401
    assert c.patch(f"{API}/users/{mid}", json={"is_active": True}, headers=hdr(c, "boss")).status_code == 200
    assert c.post(f"{API}/auth/login", data={"username": "mgr", "password": PW}).status_code == 200
    assert any(r["action"] == "USER_DEACTIVATED" for r in log_actions(c))


def test_admin_cannot_lock_themselves_out_and_reset_signs_user_out(env):
    c, Session = env
    h = hdr(c, "boss")
    me = c.get(f"{API}/auth/me", headers=h).json()["user_id"]
    assert c.patch(f"{API}/users/{me}", json={"is_active": False}, headers=h).status_code == 409
    assert c.patch(f"{API}/users/{me}", json={"role": "Viewer"}, headers=h).status_code == 409
    old = hdr(c, "view")
    with Session() as db:
        vid = [u for u in svc.list_users(db) if u["username"] == "view"][0]["user_id"]
    assert c.patch(f"{API}/users/{vid}", json={"new_password": "Reset-Passw0rd-1"}, headers=h).status_code == 200
    assert c.get(f"{API}/auth/me", headers=old).status_code == 401
    assert c.post(f"{API}/auth/login", data={"username": "view", "password": "Reset-Passw0rd-1"}).status_code == 200


# ------------------------------------------------------------------ alerts: view for all, status change for Admin / Manager, audited
def _alert(Session, status="OPEN"):
    with Session() as db:
        a = E.Alert(alert_type="DELAY_PROBABILITY", severity="HIGH", message="late", status=status, entity_key=f"po:{status}")
        db.add(a)
        db.commit()
        return a.alert_id


def test_alert_status_rbac_and_audit(env):
    c, Session = env
    aid = _alert(Session)
    assert c.get(f"{API}/alerts", headers=hdr(c, "view")).status_code == 200
    assert c.patch(f"{API}/alerts/{aid}/status", json={"status": "ACKNOWLEDGED"}, headers=hdr(c, "view")).status_code == 403
    assert c.get(f"{API}/alerts", headers=hdr(c, "view")).json()[0]["status"] == "OPEN"
    r = c.patch(f"{API}/alerts/{aid}/status", json={"status": "ACKNOWLEDGED"}, headers=hdr(c, "mgr"))
    assert r.status_code == 200 and r.json()["status"] == "ACKNOWLEDGED"
    ev = [x for x in log_actions(c) if x["action"] == "ALERT_STATUS_CHANGED"]
    assert len(ev) == 1 and ev[0]["username"] == "mgr" and ev[0]["entity_id"] == str(aid) and ev[0]["source"] == "api"
    assert c.patch(f"{API}/alerts/{aid}/status", json={"status": "RESOLVED"}, headers=hdr(c, "boss")).status_code == 200
    assert c.patch(f"{API}/alerts/{aid}/status", json={"status": "OPEN"}, headers=hdr(c, "boss")).status_code == 409      # resolved is final
    assert c.patch(f"{API}/alerts/9999/status", json={"status": "OPEN"}, headers=hdr(c, "boss")).status_code == 404
    assert c.patch(f"{API}/alerts/{aid}/status", json={"status": "DONE"}, headers=hdr(c, "boss")).status_code == 422