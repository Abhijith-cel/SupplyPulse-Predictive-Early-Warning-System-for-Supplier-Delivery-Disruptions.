"""Module 1 database tests: users, login, lockout, token validation against the database, logout, deactivation, password
changes, administrator safeguards, activity log and the safe schema upgrade. In-memory SQLite; skipped when SQLAlchemy,
bcrypt or PyJWT are missing."""
import datetime as dt
import json

import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("bcrypt")
pytest.importorskip("jwt")

from sqlalchemy import create_engine, func, inspect, select  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

import app.models.auth_entities as AE  # noqa: E402
import app.models.entities as E  # noqa: E402
from app.core import security as S  # noqa: E402
from app.database.base import Base  # noqa: E402
from app.services import auth_service as svc  # noqa: E402
from app.services.auth_policy import AdminRuleError  # noqa: E402

ST = S.AuthSettings(secret="service-test-secret-" + "z" * 32, token_minutes=30, max_failed_attempts=3, lockout_minutes=10,
                    bcrypt_rounds=4, min_password_length=10)
PW = "Str0ng-Passw0rd"
NOW = dt.datetime(2026, 11, 18, 10, 0, 0)          # naive UTC, as stored by SQLite


@pytest.fixture()
def engine():
    eng = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(eng)
    yield eng
    eng.dispose()


@pytest.fixture()
def db(engine):
    s = sessionmaker(bind=engine, autoflush=False, autocommit=False)()
    yield s
    s.close()


def mk(db, name="ana", role="Admin", pw=PW):
    return svc.create_user(db, None, name, pw, role, ST)


def actor_of(row):
    return S.AuthUser(row["user_id"], row["username"], row["role"])


def actions(db):
    return [r["action"] for r in svc.list_activity(db, limit=500)]


# ------------------------------------------------------------------ creating users
def test_create_user_stores_a_bcrypt_hash_and_lowercase_username(db):
    row = mk(db, "  Ana.G ", "Manager")
    u = db.get(E.User, row["user_id"])
    assert u.username == "ana.g" and u.role == "Manager"
    assert u.password_hash.startswith("$2") and PW not in u.password_hash
    assert row["is_active"] is True and "USER_CREATED" in actions(db)


def test_create_user_rules(db):
    mk(db, "ana")
    with pytest.raises(svc.UserExistsError):
        mk(db, "ANA", "Viewer")
    with pytest.raises(S.PasswordPolicyError):
        mk(db, "bob", pw="weak")
    with pytest.raises(ValueError):
        mk(db, "bob", role="Root")
    with pytest.raises(ValueError):
        mk(db, "b!")
    assert svc.count_users(db) == 1


# ------------------------------------------------------------------ login
def test_login_success_returns_a_token_the_database_accepts(db):
    row = mk(db, "ana", "Manager")
    user, token, claims = svc.authenticate(db, "ANA", PW, ST, now=NOW)
    assert (user.username, user.role) == ("ana", "Manager") and claims.exp - claims.iat == 30 * 60
    again = svc.authenticate_token(db, token, ST, now=NOW + dt.timedelta(minutes=1))
    assert again.user_id == row["user_id"] and again.role == "Manager"
    assert svc.get_user(db, row["user_id"])["last_login_at"] == NOW
    assert "LOGIN_SUCCESS" in actions(db)


def test_every_login_failure_gives_the_same_message_and_is_logged_without_the_password(db):
    mk(db, "ana")
    mk(db, "gone")
    svc.update_user(db, S.AuthUser(1, "ana", "Admin"), 2, ST, is_active=False)
    messages = set()
    for name, pw in (("ana", "Wrong-Passw0rd-xyz"), ("nobody", "Wrong-Passw0rd-xyz"), ("gone", PW), ("", "Wrong-Passw0rd-xyz")):
        with pytest.raises(svc.AuthenticationError) as e:
            svc.authenticate(db, name, pw, ST, now=NOW)
        messages.add(str(e.value))
    assert messages == {svc.LOGIN_FAILED_MESSAGE}
    rows = [r for r in svc.list_activity(db, limit=100) if r["action"] == "LOGIN_FAILED"]
    assert len(rows) == 4 and all(r["success"] is False for r in rows)
    reasons = {json.loads(r["details"])["reason"] for r in rows}
    assert {"wrong_password", "unknown_user", "inactive"} <= reasons
    assert all("Wrong-Passw0rd-xyz" not in (r["details"] or "") and PW not in (r["details"] or "") for r in rows)


def test_account_locks_after_repeated_failures_and_unlocks_later(db):
    mk(db, "ana")
    for _ in range(3):
        with pytest.raises(svc.AuthenticationError):
            svc.authenticate(db, "ana", "Wrong-Passw0rd-xyz", ST, now=NOW)
    with pytest.raises(svc.AuthenticationError):                       # right password is refused while locked
        svc.authenticate(db, "ana", PW, ST, now=NOW + dt.timedelta(minutes=5))
    user, _, _ = svc.authenticate(db, "ana", PW, ST, now=NOW + dt.timedelta(minutes=11))
    assert user.username == "ana"
    row = db.get(AE.UserSecurity, user.user_id)
    assert row.failed_attempts == 0 and row.locked_until is None


def test_a_successful_login_resets_the_failure_counter(db):
    mk(db, "ana")
    for _ in range(2):
        with pytest.raises(svc.AuthenticationError):
            svc.authenticate(db, "ana", "Wrong-Passw0rd-xyz", ST, now=NOW)
    svc.authenticate(db, "ana", PW, ST, now=NOW)
    for _ in range(2):                                                 # would be the 4th failure overall without the reset
        with pytest.raises(svc.AuthenticationError):
            svc.authenticate(db, "ana", "Wrong-Passw0rd-xyz", ST, now=NOW)
    svc.authenticate(db, "ana", PW, ST, now=NOW)                       # still not locked


# ------------------------------------------------------------------ token checks against the database
def test_token_expiry(db):
    mk(db, "ana")
    _, token, _ = svc.authenticate(db, "ana", PW, ST, now=NOW)
    svc.authenticate_token(db, token, ST, now=NOW + dt.timedelta(minutes=29))
    with pytest.raises(svc.AuthenticationError):
        svc.authenticate_token(db, token, ST, now=NOW + dt.timedelta(minutes=31))


@pytest.mark.parametrize("bad", ["", "garbage", "a.b.c"])
def test_bad_tokens_are_refused(db, bad):
    with pytest.raises(svc.AuthenticationError):
        svc.authenticate_token(db, bad, ST)


def test_token_for_a_deleted_user_is_refused(db):
    row = mk(db, "ana")
    _, token, _ = svc.authenticate(db, "ana", PW, ST, now=NOW)
    db.delete(db.get(AE.UserSecurity, row["user_id"]))
    db.delete(db.get(E.User, row["user_id"]))
    db.commit()
    with pytest.raises(svc.AuthenticationError):
        svc.authenticate_token(db, token, ST, now=NOW)


def test_logout_revokes_the_token_and_purges_expired_entries(db):
    mk(db, "ana")
    db.add(AE.RevokedToken(jti="old", expires_at=dt.datetime(2020, 1, 1), revoked_at=dt.datetime(2020, 1, 1)))
    db.commit()
    user, token, _ = svc.authenticate(db, "ana", PW, ST)
    svc.logout(db, svc.authenticate_token(db, token, ST))
    with pytest.raises(svc.AuthenticationError):
        svc.authenticate_token(db, token, ST)
    assert db.get(AE.RevokedToken, user.jti) is not None and db.get(AE.RevokedToken, "old") is None
    assert "LOGOUT" in actions(db)


def test_deactivation_signs_the_user_out_immediately_and_blocks_login(db):
    admin, user = mk(db, "boss"), mk(db, "ana", "Viewer")
    _, token, _ = svc.authenticate(db, "ana", PW, ST)
    svc.update_user(db, actor_of(admin), user["user_id"], ST, is_active=False)
    with pytest.raises(svc.AuthenticationError):
        svc.authenticate_token(db, token, ST)
    with pytest.raises(svc.AuthenticationError):
        svc.authenticate(db, "ana", PW, ST)
    assert "USER_DEACTIVATED" in actions(db)
    svc.update_user(db, actor_of(admin), user["user_id"], ST, is_active=True)
    svc.authenticate(db, "ana", PW, ST)                                # reactivated accounts can sign in again
    assert "USER_ACTIVATED" in actions(db)


def test_role_comes_from_the_database_not_the_token(db):
    admin, user = mk(db, "boss"), mk(db, "ana", "Admin")
    _, token, _ = svc.authenticate(db, "ana", PW, ST)
    svc.update_user(db, actor_of(admin), user["user_id"], ST, role="Viewer")
    assert svc.authenticate_token(db, token, ST).role == "Viewer"      # the old token still says Admin
    ev = [r for r in svc.list_activity(db) if r["action"] == "USER_ROLE_CHANGED"][0]
    assert json.loads(ev["details"])["from"] == "Admin" and json.loads(ev["details"])["to"] == "Viewer"


def test_admin_password_reset_signs_old_tokens_out(db):
    admin, user = mk(db, "boss"), mk(db, "ana", "Viewer")
    _, token, _ = svc.authenticate(db, "ana", PW, ST)
    svc.update_user(db, actor_of(admin), user["user_id"], ST, new_password="N3w-Passw0rd-ok")
    with pytest.raises(svc.AuthenticationError):
        svc.authenticate_token(db, token, ST)
    with pytest.raises(svc.AuthenticationError):
        svc.authenticate(db, "ana", PW, ST)
    svc.authenticate(db, "ana", "N3w-Passw0rd-ok", ST)
    assert "PASSWORD_RESET" in actions(db)


def test_change_own_password(db):
    row = mk(db, "ana", "Manager")
    me, token, _ = svc.authenticate(db, "ana", PW, ST)
    with pytest.raises(svc.AuthenticationError):
        svc.change_own_password(db, me, "wrong-current-1", "N3w-Passw0rd-ok", ST)
    with pytest.raises(S.PasswordPolicyError):
        svc.change_own_password(db, me, PW, "weak", ST)
    svc.change_own_password(db, me, PW, "N3w-Passw0rd-ok", ST)
    with pytest.raises(svc.AuthenticationError):
        svc.authenticate_token(db, token, ST)
    svc.authenticate(db, "ana", "N3w-Passw0rd-ok", ST)
    assert {"PASSWORD_CHANGED", "PASSWORD_CHANGE_FAILED"} <= set(actions(db))
    assert row["user_id"] == me.user_id


# ------------------------------------------------------------------ administrator safeguards
def test_nobody_can_lock_everyone_out(db):
    a = mk(db, "boss")
    with pytest.raises(AdminRuleError):
        svc.update_user(db, actor_of(a), a["user_id"], ST, is_active=False)
    with pytest.raises(AdminRuleError):
        svc.update_user(db, actor_of(a), a["user_id"], ST, role="Viewer")
    b = mk(db, "second")
    with pytest.raises(AdminRuleError):                                # still cannot touch yourself
        svc.update_user(db, actor_of(a), a["user_id"], ST, is_active=False)
    svc.update_user(db, actor_of(a), b["user_id"], ST, role="Manager")           # fine: another admin (boss) remains
    with pytest.raises(AdminRuleError):                                # boss is now the last admin
        svc.update_user(db, actor_of(b), a["user_id"], ST, is_active=False)


def test_update_user_errors(db):
    a = mk(db, "boss")
    with pytest.raises(svc.UserNotFoundError):
        svc.update_user(db, actor_of(a), 999, ST, role="Viewer")
    with pytest.raises(ValueError):
        svc.update_user(db, actor_of(a), a["user_id"], ST)
    with pytest.raises(ValueError):
        svc.update_user(db, actor_of(a), a["user_id"], ST, role="Root")
    with pytest.raises(svc.UserNotFoundError):
        svc.get_user(db, 999)


# ------------------------------------------------------------------ activity log
def test_activity_log_redacts_secrets_and_filters(db):
    svc.log_activity(db, "TEST_EVENT", None, username="x", details={"password": "p-1234-secret", "ok": 1,
                                                                    "nested": {"access_token": "tok-5678", "hash": "$2b$..."}})
    row = svc.list_activity(db, action="TEST_EVENT")[0]
    assert "p-1234-secret" not in row["details"] and "tok-5678" not in row["details"] and "$2b$" not in row["details"]
    assert json.loads(row["details"])["ok"] == 1
    svc.log_activity(db, "BAD", None, username="Eve", success=False)
    assert [r["action"] for r in svc.list_activity(db, success=False)] == ["BAD"]
    assert [r["action"] for r in svc.list_activity(db, username="eve")] == ["BAD"]
    assert svc.list_activity(db, limit=1)[0]["action"] == "BAD"                # newest first


def test_logging_failure_never_breaks_the_action():
    class Broken:
        def add(self, *_):
            raise RuntimeError("database is gone")

        def rollback(self):
            pass
    svc.log_activity(Broken(), "WHATEVER", None)                               # must not raise


# ------------------------------------------------------------------ safe upgrade of an existing database
def test_schema_upgrade_adds_tables_and_keeps_existing_users_working():
    eng = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(eng, tables=[E.User.__table__])                  # a database from before Module 1
    with eng.begin() as conn:
        conn.execute(E.User.__table__.insert().values(username="legacy", role="Viewer", password_hash=S.hash_password(PW, 4)))
    assert not inspect(eng).has_table("activity_log")
    svc.ensure_auth_schema(eng)
    svc.ensure_auth_schema(eng)                                                # idempotent
    names = set(inspect(eng).get_table_names())
    assert {"user_security", "activity_log", "revoked_tokens", "users"} <= names
    s = sessionmaker(bind=eng)()
    assert s.scalar(select(func.count()).select_from(E.User)) == 1             # nothing lost
    user, _, _ = svc.authenticate(s, "legacy", PW, ST)                        # a user without a user_security row is active
    assert user.role == "Viewer"
    s.close()
    eng.dispose()


# ------------------------------------------------------------------ alert status changes are audited
def _alert(db):
    a = E.Alert(alert_type="DELAY_PROBABILITY", severity="HIGH", message="test alert", status="OPEN", entity_key="po:1")
    db.add(a)
    db.commit()
    return a.alert_id


def test_alert_status_change_is_recorded_with_the_user(db):
    from app.services.alert_service import update_alert_status
    me = actor_of(mk(db, "ana", "Manager"))
    aid = _alert(db)
    update_alert_status(db, aid, "ACKNOWLEDGED", actor=me, source="dashboard")
    ev = [r for r in svc.list_activity(db) if r["action"] == "ALERT_STATUS_CHANGED"]
    assert len(ev) == 1 and ev[0]["username"] == "ana" and ev[0]["entity_id"] == str(aid) and ev[0]["source"] == "dashboard"
    d = json.loads(ev[0]["details"])
    assert (d["from"], d["to"]) == ("OPEN", "ACKNOWLEDGED")
    update_alert_status(db, aid, "ACKNOWLEDGED", actor=me)                    # no change -> nothing new logged
    assert len([r for r in svc.list_activity(db) if r["action"] == "ALERT_STATUS_CHANGED"]) == 1


def test_alert_status_still_works_without_a_user(db):
    from app.services.alert_service import update_alert_status
    aid = _alert(db)
    assert update_alert_status(db, aid, "RESOLVED").status == "RESOLVED"      # existing callers (scripts, tests) are unaffected
