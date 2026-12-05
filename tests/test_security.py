"""Module 1 unit tests (no database, no web framework): password hashing, JWT tokens, settings, RBAC matrix,
account rules and the page-guard installer."""
import datetime as dt
import json
from pathlib import Path

import pytest

pytest.importorskip("bcrypt")
jwt = pytest.importorskip("jwt")

from app.core import permissions as P  # noqa: E402
from app.core import security as S  # noqa: E402
from app.services import auth_policy as AP  # noqa: E402

SECRET = "unit-test-secret-" + "x" * 32
ST = S.AuthSettings(secret=SECRET, token_minutes=30, bcrypt_rounds=4)
NOW = dt.datetime(2026, 11, 18, 10, 0, 0, tzinfo=dt.timezone.utc)


# ------------------------------------------------------------------ password hashing
def test_hash_is_bcrypt_never_plaintext_and_salted():
    h1, h2 = S.hash_password("Correct-Horse-9", 4), S.hash_password("Correct-Horse-9", 4)
    assert h1.startswith("$2") and "Correct-Horse-9" not in h1
    assert h1 != h2                                    # random salt


def test_verify_accepts_right_and_rejects_wrong_password():
    h = S.hash_password("Correct-Horse-9", 4)
    assert S.verify_password("Correct-Horse-9", h)
    assert not S.verify_password("correct-horse-9", h)
    assert not S.verify_password("Correct-Horse-9 ", h)


@pytest.mark.parametrize("pw,hashed", [("", "x"), (None, "x"), ("pw", ""), ("pw", None), ("pw", "not-a-bcrypt-hash"), (123, "x"), ("pw", 5)])
def test_verify_never_raises_on_bad_input(pw, hashed):
    assert S.verify_password(pw, hashed) is False


def test_unicode_password_roundtrip():
    h = S.hash_password("pässwörd-密码-7", 4)
    assert S.verify_password("pässwörd-密码-7", h)


def test_password_over_72_bytes_is_rejected_not_truncated():
    with pytest.raises(S.PasswordPolicyError):
        S.hash_password("a1" * 40, 4)
    h = S.hash_password("a1" * 20, 4)
    assert S.verify_password("a1" * 40, h) is False


@pytest.mark.parametrize("pw", ["short1", "alllettersonly", "1234567890123", "password123", "x" * 10 + "1" * 70])
def test_password_policy_rejects_weak(pw):
    with pytest.raises(S.PasswordPolicyError):
        S.validate_password(pw, 10)


def test_password_policy_rejects_username_and_accepts_good():
    with pytest.raises(S.PasswordPolicyError):
        S.validate_password("Ananya12345", 10, username="ananya12345")
    S.validate_password("Tr1cky-Passphrase", 10, username="ananya")


def test_usernames_are_normalised_and_validated():
    assert S.normalize_username("  Ananya.G ") == "ananya.g"
    for bad in ("ab", "", "has space", "-leading", "x" * 51, "semi;colon", None):
        with pytest.raises(ValueError):
            S.normalize_username(bad)


# ------------------------------------------------------------------ JWT
def test_token_roundtrip_and_claims():
    token, claims = S.create_access_token(7, "ananya", "Manager", ST, now=NOW)
    got = S.decode_token(token, ST, now=NOW)
    assert (got.user_id, got.username, got.role, got.jti) == (7, "ananya", "Manager", claims.jti)
    assert got.exp - got.iat == 30 * 60
    assert S.create_access_token(7, "ananya", "Manager", ST, now=NOW)[1].jti != claims.jti       # unique id per token


def test_token_expires_exactly_at_exp():
    token, claims = S.create_access_token(1, "a", "Viewer", ST, now=NOW)
    S.decode_token(token, ST, now=NOW + dt.timedelta(minutes=29, seconds=59))
    with pytest.raises(S.TokenExpired):
        S.decode_token(token, ST, now=NOW + dt.timedelta(minutes=30))
    with pytest.raises(S.TokenExpired):
        S.decode_token(token, ST, now=NOW + dt.timedelta(days=2))


def test_token_with_wrong_secret_is_rejected():
    token, _ = S.create_access_token(1, "a", "Viewer", ST, now=NOW)
    other = S.AuthSettings(secret="a-completely-different-secret-" + "y" * 20)
    with pytest.raises(S.TokenError):
        S.decode_token(token, other, now=NOW)


def test_tampered_payload_is_rejected():
    token, _ = S.create_access_token(1, "a", "Viewer", ST, now=NOW)
    head, body, sig = token.split(".")
    forged = jwt.api_jws.base64url_encode(json.dumps({**json.loads(jwt.utils.base64url_decode(body)), "role": "Admin"}).encode()).decode()
    with pytest.raises(S.TokenError):
        S.decode_token(f"{head}.{forged}.{sig}", ST, now=NOW)


def test_alg_none_and_other_algorithms_are_rejected():
    payload = {"sub": "1", "username": "a", "role": "Admin", "iat": int(NOW.timestamp()), "exp": int(NOW.timestamp()) + 600,
               "iss": "supplypulse", "jti": "abc"}
    none_token = jwt.encode(payload, None, algorithm="none")
    with pytest.raises(S.TokenError):
        S.decode_token(none_token, ST, now=NOW)
    hs512 = jwt.encode(payload, SECRET, algorithm="HS512")
    with pytest.raises(S.TokenError):
        S.decode_token(hs512, ST, now=NOW)


def _signed(**over):
    p = {"sub": "1", "username": "a", "role": "Viewer", "iat": int(NOW.timestamp()), "exp": int(NOW.timestamp()) + 600,
         "iss": "supplypulse", "jti": "abc", **over}
    return jwt.encode({k: v for k, v in p.items() if v is not None}, SECRET, algorithm="HS256")


@pytest.mark.parametrize("over", [{"exp": None}, {"sub": None}, {"jti": None}, {"iss": "someone-else"}, {"role": "Root"},
                                  {"sub": "not-a-number"}, {"iat": int(NOW.timestamp()) + 3600}])
def test_missing_or_invalid_claims_are_rejected(over):
    with pytest.raises(S.TokenError):
        S.decode_token(_signed(**over), ST, now=NOW)


@pytest.mark.parametrize("bad", [None, "", "garbage", "a.b.c", 12345])
def test_garbage_tokens_are_rejected(bad):
    with pytest.raises(S.TokenError):
        S.decode_token(bad, ST, now=NOW)


def test_unknown_role_cannot_be_issued():
    with pytest.raises(ValueError):
        S.create_access_token(1, "a", "SuperUser", ST, now=NOW)


# ------------------------------------------------------------------ settings (secrets only from the environment)
def test_no_default_secret_login_is_refused_without_one():
    with pytest.raises(S.AuthConfigError):
        S.load_auth_settings(env={})


@pytest.mark.parametrize("secret", ["", "short", "change-me", "x" * 31, "   "])
def test_short_or_placeholder_secret_is_refused(secret):
    with pytest.raises(S.AuthConfigError):
        S.load_auth_settings(env={S.SECRET_ENV: secret})


def test_secret_is_read_from_environment_and_hidden_from_repr(tmp_path):
    s = S.load_auth_settings(env={S.SECRET_ENV: SECRET}, config_path=tmp_path / "missing.yaml")
    assert s.secret == SECRET and SECRET not in repr(s)
    assert s.token_minutes == 60 and s.bcrypt_rounds == 12 and s.max_failed_attempts == 5       # safe defaults


def test_settings_block_and_overrides(tmp_path):
    cfg = tmp_path / "settings.yaml"
    cfg.write_text("auth:\n  token_minutes: 15\n  lockout_minutes: 5\n  bcrypt_rounds: 11\n", encoding="utf-8")
    s = S.load_auth_settings(env={S.SECRET_ENV: SECRET}, config_path=cfg)
    assert (s.token_minutes, s.lockout_minutes, s.bcrypt_rounds) == (15, 5, 11)
    s2 = S.load_auth_settings(env={S.SECRET_ENV: SECRET, "SUPPLYPULSE_TOKEN_MINUTES": "120"}, config_path=cfg)
    assert s2.token_minutes == 120


@pytest.mark.parametrize("minutes", ["0", "-5", "99999", "abc"])
def test_out_of_range_token_lifetime_is_refused(minutes):
    with pytest.raises(S.AuthConfigError):
        S.load_auth_settings(env={S.SECRET_ENV: SECRET, "SUPPLYPULSE_TOKEN_MINUTES": minutes})


def test_hashing_scripts_do_not_need_the_secret():
    assert S.load_auth_settings(env={}, require_secret=False).secret == ""


def test_repository_contains_no_hardcoded_secret_or_default_password():
    root = Path(__file__).resolve().parents[1]
    offenders = []
    for path in list((root / "app").rglob("*.py")) + list((root / "scripts").glob("*.py")) + list((root / "dashboard").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for needle in ('SECRET = "', "SECRET = '", '"admin123"', 'password="admin', "password='admin", 'default_password'):
            if needle in text:
                offenders.append((path.name, needle))
    assert not offenders


# ------------------------------------------------------------------ RBAC matrix
def test_admin_has_every_permission():
    assert all(P.has_permission(S.ADMIN, p) for p in P.PERMISSIONS)


def test_manager_can_work_data_and_alerts_but_not_admin_things():
    for p in ("analytics.view", "data.read", "data.write", "data.import", "alerts.update", "alerts.generate"):
        assert P.has_permission(S.MANAGER, p), p
    for p in ("data.delete", "users.manage", "audit.view"):
        assert not P.has_permission(S.MANAGER, p), p


def test_viewer_is_read_only():
    for p in ("analytics.view", "reports.download", "data.read", "alerts.view"):
        assert P.has_permission(S.VIEWER, p), p
    for p in ("data.write", "data.import", "data.delete", "alerts.update", "alerts.generate", "users.manage", "audit.view"):
        assert not P.has_permission(S.VIEWER, p), p


@pytest.mark.parametrize("role", [None, "", "Root", "admin", "ADMIN", "Guest"])
def test_unknown_roles_are_denied_everything(role):
    assert not any(P.has_permission(role, p) for p in P.PERMISSIONS)


def test_unknown_permission_is_denied_even_for_admin():
    assert not P.has_permission(S.ADMIN, "nope.nothing")


def test_require_raises_for_denied_role():
    P.require(S.ADMIN, "users.manage")
    with pytest.raises(P.PermissionDenied):
        P.require(S.VIEWER, "users.manage")


def test_page_permissions_reference_real_permissions():
    assert set(P.PAGE_PERMISSIONS.values()) <= set(P.PERMISSIONS)
    assert P.PAGE_PERMISSIONS["User Management"] == "users.manage"


# ------------------------------------------------------------------ account rules
def test_lockout_after_configured_failures_and_expiry():
    st = S.AuthSettings(secret=SECRET, max_failed_attempts=3, lockout_minutes=10, bcrypt_rounds=4)
    n, locked = AP.after_failed_login(0, NOW, st)
    assert (n, locked) == (1, None)
    n, locked = AP.after_failed_login(2, NOW, st)
    assert n == 0 and locked == NOW + dt.timedelta(minutes=10)
    assert AP.is_locked(locked, NOW + dt.timedelta(minutes=9))
    assert not AP.is_locked(locked, NOW + dt.timedelta(minutes=10))
    assert not AP.is_locked(None, NOW)
    assert AP.is_locked(locked.replace(tzinfo=None), NOW)          # naive values (SQLite) are treated as UTC


def test_token_version_staleness():
    assert not AP.token_is_stale(0, 0) and not AP.token_is_stale(0, None)
    assert AP.token_is_stale(0, 1) and AP.token_is_stale(2, 1)


def test_admin_safeguards():
    with pytest.raises(AP.AdminRuleError):
        AP.check_user_update(1, 1, "Admin", True, None, False, {1, 2})        # deactivate yourself
    with pytest.raises(AP.AdminRuleError):
        AP.check_user_update(1, 1, "Admin", True, "Viewer", None, {1, 2})     # demote yourself
    with pytest.raises(AP.AdminRuleError):
        AP.check_user_update(2, 1, "Admin", True, "Manager", None, {1})       # last admin demoted by someone else
    with pytest.raises(AP.AdminRuleError):
        AP.check_user_update(2, 1, "Admin", True, None, False, {1})           # last admin deactivated
    AP.check_user_update(2, 1, "Admin", True, "Manager", None, {1, 2})        # fine: another admin remains
    AP.check_user_update(2, 5, "Viewer", True, "Manager", None, {1})          # ordinary change
    AP.check_user_update(1, 1, "Admin", True, "Admin", None, {1})             # no-op role "change"


# ------------------------------------------------------------------ page guard installer
def test_guard_installer_inserts_after_multiline_page_config_and_is_idempotent():
    from scripts import add_auth_guard as G
    src = 'import streamlit as st\n\nst.set_page_config(\n    page_title="X",\n    layout="wide",\n)\nst.title("X")\n'
    new = G.patch_source(src)
    lines = new.splitlines()
    i = lines.index("require_login()")
    assert lines[i - 1].startswith("from dashboard.components.auth_ui import require_login")
    assert lines[i - 2] == ")" and lines[i + 1] == 'st.title("X")'
    assert G.patch_source(new) is None                         # second run changes nothing


def test_guard_installer_skips_pages_without_page_config_and_keeps_crlf():
    from scripts import add_auth_guard as G
    assert G.patch_source("import streamlit as st\nst.title('x')\n") is None
    crlf = G.patch_source('import streamlit as st\r\nst.set_page_config(page_title="X")\r\nst.title("X")\r\n')
    assert "\r\n" in crlf and "\n" not in crlf.replace("\r\n", "")


def test_every_dashboard_page_is_protected():
    root = Path(__file__).resolve().parents[1] / "dashboard"
    files = list((root / "pages").glob("*.py")) + ([root / "Home.py"] if (root / "Home.py").exists() else [])
    assert files
    unprotected = [f.name for f in files if "require_login(" not in f.read_text(encoding="utf-8")]
    assert not unprotected, f"pages without a sign-in guard: {unprotected}"


def test_restricted_pages_demand_their_permission():
    pages = Path(__file__).resolve().parents[1] / "dashboard" / "pages"
    expect = {"8_Data_Management.py": "data.write", "9_User_Management.py": "users.manage", "10_Activity_Log.py": "audit.view"}
    for name, perm in expect.items():
        assert f'require_login("{perm}")' in (pages / name).read_text(encoding="utf-8"), name
