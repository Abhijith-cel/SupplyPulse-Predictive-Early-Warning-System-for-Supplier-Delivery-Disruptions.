"""Module 1 - password hashing (bcrypt) and JWT access tokens (PyJWT).

Pure module: no database, FastAPI or Streamlit imports, so it is easy to test.

* Passwords are hashed with bcrypt (random salt, configurable cost). Plain-text passwords are never stored or logged.
  bcrypt only uses the first 72 bytes of a password, so longer passwords are rejected instead of silently truncated.
* Access tokens are HS256 JWTs signed with SUPPLYPULSE_JWT_SECRET (environment variable or .env file, at least 32
  characters). There is no default secret: without one, login is refused. The algorithm is pinned on decoding
  (so "alg: none" tokens are rejected) and exp / iat / sub / jti / iss are required.
* Non-secret settings (token lifetime, lockout, password length, bcrypt cost) come from the `auth:` block of
  config/settings.yaml; SUPPLYPULSE_TOKEN_MINUTES overrides the token lifetime.
"""
from __future__ import annotations

import datetime as dt
import logging
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

ADMIN, MANAGER, VIEWER = "Admin", "Manager", "Viewer"
ROLES = (ADMIN, MANAGER, VIEWER)
SECRET_ENV = "SUPPLYPULSE_JWT_SECRET"
MIN_SECRET_LENGTH = 32
MAX_PASSWORD_BYTES = 72
_PLACEHOLDER_SECRETS = {"changeme", "change-me", "change_me", "secret", "your-secret-here", "replace-me", "password"}
_COMMON_PASSWORDS = {"password", "password1", "password123", "passw0rd123", "qwerty12345", "1234567890", "admin12345",
                     "letmein1234", "welcome1234", "supplypulse1"}
_USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,49}$")
_DEFAULTS = {"token_minutes": 60, "max_failed_attempts": 5, "lockout_minutes": 15, "min_password_length": 10, "bcrypt_rounds": 12}


class AuthConfigError(RuntimeError):
    """The server is not configured for authentication (for example no JWT secret)."""


class PasswordPolicyError(ValueError):
    pass


class TokenError(Exception):
    """The token is malformed, forged, or has missing/invalid claims."""


class TokenExpired(TokenError):
    pass


@dataclass(frozen=True)
class AuthSettings:
    secret: str = field(repr=False)
    algorithm: str = "HS256"
    issuer: str = "supplypulse"
    token_minutes: int = 60
    max_failed_attempts: int = 5
    lockout_minutes: int = 15
    min_password_length: int = 10
    bcrypt_rounds: int = 12


@dataclass(frozen=True)
class TokenClaims:
    user_id: int
    username: str
    role: str
    jti: str
    iat: int
    exp: int
    ver: int = 0          # the user's token version when issued; a password change or reset raises it and so signs old tokens out


@dataclass(frozen=True)
class AuthUser:
    """The authenticated caller. Role and active state always come from the database, not from the token."""
    user_id: int
    username: str
    role: str
    jti: str = ""
    token_exp: int = 0
    full_name: str | None = None


# ------------------------------------------------------------------ settings
def _project_root() -> Path:
    try:
        from app.core.config import BASE_DIR
        return Path(BASE_DIR)
    except Exception:
        return Path(__file__).resolve().parents[2]


def _file_settings(path: Path | None) -> dict:
    path = path or _project_root() / "config" / "settings.yaml"
    try:
        import yaml
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        block = data.get("auth") or {}
        return block if isinstance(block, dict) else {}
    except Exception:
        log.warning("Could not read the auth block of %s; using defaults", path)
        return {}


def _bounded(name: str, value, low: int, high: int) -> int:
    try:
        v = int(value)
    except (TypeError, ValueError):
        raise AuthConfigError(f"auth.{name} must be a whole number")
    if not low <= v <= high:
        raise AuthConfigError(f"auth.{name} must be between {low} and {high}")
    return v


def load_auth_settings(env=None, config_path: Path | None = None, require_secret: bool = True) -> AuthSettings:
    """Build AuthSettings. The JWT secret is read ONLY from the environment (or the project's .env file).
    require_secret=False is for offline scripts that only hash passwords."""
    if env is None:
        try:
            from dotenv import load_dotenv
            load_dotenv(_project_root() / ".env", override=False)
        except Exception:
            pass
        env = os.environ
    secret = str(env.get(SECRET_ENV, "")).strip()
    if require_secret:
        if len(secret) < MIN_SECRET_LENGTH or secret.lower() in _PLACEHOLDER_SECRETS:
            raise AuthConfigError(
                f"{SECRET_ENV} is not set (or is shorter than {MIN_SECRET_LENGTH} characters). Generate one with: "
                'python -c "import secrets; print(secrets.token_urlsafe(48))"  and put it in the .env file.')
    f = {**_DEFAULTS, **_file_settings(config_path)}
    if env.get("SUPPLYPULSE_TOKEN_MINUTES"):
        f["token_minutes"] = env.get("SUPPLYPULSE_TOKEN_MINUTES")
    return AuthSettings(
        secret=secret,
        token_minutes=_bounded("token_minutes", f["token_minutes"], 1, 1440),
        max_failed_attempts=_bounded("max_failed_attempts", f["max_failed_attempts"], 3, 20),
        lockout_minutes=_bounded("lockout_minutes", f["lockout_minutes"], 1, 1440),
        min_password_length=_bounded("min_password_length", f["min_password_length"], 8, 64),
        bcrypt_rounds=_bounded("bcrypt_rounds", f["bcrypt_rounds"], 10, 15))


# ------------------------------------------------------------------ usernames and passwords
def normalize_username(username) -> str:
    name = str(username or "").strip().lower()
    if not _USERNAME_RE.match(name):
        raise ValueError("Username must be 3-50 characters: lowercase letters, digits, '.', '_' or '-', starting with a letter or digit.")
    return name


def validate_password(password, min_length: int = 10, username: str | None = None) -> None:
    if not isinstance(password, str) or not password:
        raise PasswordPolicyError("Password is required.")
    if len(password) < min_length:
        raise PasswordPolicyError(f"Password must be at least {min_length} characters.")
    if len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
        raise PasswordPolicyError(f"Password must be at most {MAX_PASSWORD_BYTES} bytes.")
    if not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        raise PasswordPolicyError("Password must contain at least one letter and one digit.")
    low = password.lower()
    if low in _COMMON_PASSWORDS or (username and low == str(username).lower()):
        raise PasswordPolicyError("Password is too easy to guess.")


def hash_password(password: str, rounds: int = 12) -> str:
    """bcrypt hash (random salt) as str. Raises PasswordPolicyError for empty or over-long passwords."""
    import bcrypt
    if not isinstance(password, str) or not password:
        raise PasswordPolicyError("Password is required.")
    raw = password.encode("utf-8")
    if len(raw) > MAX_PASSWORD_BYTES:
        raise PasswordPolicyError(f"Password must be at most {MAX_PASSWORD_BYTES} bytes.")
    return bcrypt.hashpw(raw, bcrypt.gensalt(rounds)).decode("ascii")


def verify_password(password, hashed) -> bool:
    """True only when the password matches; False (never an exception) for wrong, empty, over-long or malformed input."""
    import bcrypt
    if not isinstance(password, str) or not isinstance(hashed, str) or not password or not hashed:
        return False
    raw = password.encode("utf-8")
    if len(raw) > MAX_PASSWORD_BYTES:
        return False
    try:
        return bool(bcrypt.checkpw(raw, hashed.encode("ascii")))
    except (ValueError, TypeError, UnicodeEncodeError):
        return False


_dummy_hashes: dict[int, str] = {}


def dummy_verify(password, rounds: int = 12) -> None:
    """Spend the same time as a real check, so an unknown username is not distinguishable by response time."""
    if rounds not in _dummy_hashes:
        _dummy_hashes[rounds] = hash_password(uuid.uuid4().hex, rounds)
    verify_password(password if isinstance(password, str) else "", _dummy_hashes[rounds])


# ------------------------------------------------------------------ JWT
def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def create_access_token(user_id: int, username: str, role: str, settings: AuthSettings, now: dt.datetime | None = None,
                        jti: str | None = None, token_version: int = 0) -> tuple[str, TokenClaims]:
    import jwt
    if role not in ROLES:
        raise ValueError(f"Unknown role '{role}'")
    now = now or _utcnow()
    iat = int(now.timestamp())
    exp = int((now + dt.timedelta(minutes=settings.token_minutes)).timestamp())
    claims = TokenClaims(int(user_id), username, role, jti or uuid.uuid4().hex, iat, exp, int(token_version))
    payload = {"sub": str(claims.user_id), "username": username, "role": role, "iat": iat, "exp": exp,
               "iss": settings.issuer, "jti": claims.jti, "ver": claims.ver}
    return jwt.encode(payload, settings.secret, algorithm=settings.algorithm), claims


def decode_token(token, settings: AuthSettings, now: dt.datetime | None = None) -> TokenClaims:
    """Verify signature, issuer and required claims; raise TokenExpired / TokenError. `now` is injectable for tests."""
    import jwt
    if not isinstance(token, str) or not token:
        raise TokenError("Missing token")
    try:
        data = jwt.decode(token, settings.secret, algorithms=[settings.algorithm], issuer=settings.issuer,
                          options={"require": ["exp", "iat", "sub", "jti", "iss"], "verify_exp": False, "verify_iat": False})
    except jwt.InvalidTokenError as e:
        raise TokenError("Invalid token") from e
    now = now or _utcnow()
    try:
        claims = TokenClaims(int(data["sub"]), str(data["username"]), str(data["role"]), str(data["jti"]),
                             int(data["iat"]), int(data["exp"]), int(data.get("ver", 0)))
    except (KeyError, TypeError, ValueError) as e:
        raise TokenError("Invalid token claims") from e
    if claims.role not in ROLES:
        raise TokenError("Invalid token claims")
    if claims.exp <= int(now.timestamp()):
        raise TokenExpired("Token has expired")
    if claims.iat > int(now.timestamp()) + 60:
        raise TokenError("Token was issued in the future")
    return claims
