"""Module 1 - Streamlit sign-in, session handling and page protection.

Every page calls `require_login()` right after `st.set_page_config(...)`. It shows the sign-in form (and stops the page)
unless this browser session holds a valid token, then shows who is signed in with Sign out and Change password in the sidebar.

* The JWT is kept in st.session_state (server memory); it is never put in the URL, a cookie or the page.
* The token is re-validated against the database on EVERY page run, so deactivation, a role change, a password change
  or logout take effect immediately, and tokens expire after the configured lifetime (default 60 minutes).
* Reloading the browser tab starts a new Streamlit session, which asks for the password again.
"""
import logging

import streamlit as st

from app.core.permissions import has_permission
from app.core.security import AuthConfigError, AuthUser, load_auth_settings
from app.database.session import SessionLocal, engine
from app.services import auth_service as svc
from dashboard.components.ui_helpers import load_custom_css, role_access_matrix

log = logging.getLogger(__name__)
TOKEN_KEY, NOTICE_KEY = "auth_token", "auth_notice"


def _settings():
    try:
        return load_auth_settings()
    except AuthConfigError as e:
        log.error("Authentication is not configured: %s", e)
        st.error("Authentication is not configured. Set SUPPLYPULSE_JWT_SECRET in the .env file (see README), then restart the dashboard.")
        st.code('python -c "import secrets; print(secrets.token_urlsafe(48))"')
        st.stop()


@st.cache_resource(show_spinner=False)
def _prepare_schema() -> bool:
    svc.ensure_auth_schema(engine)
    return True


def current_user() -> AuthUser | None:
    """The signed-in user for this browser session, or None (an invalid or expired token is discarded)."""
    token = st.session_state.get(TOKEN_KEY)
    if not token:
        return None
    try:
        with SessionLocal() as db:
            return svc.authenticate_token(db, token, _settings())
    except svc.AuthenticationError:
        st.session_state.pop(TOKEN_KEY, None)
        st.session_state[NOTICE_KEY] = "Your session has ended (expired, signed out elsewhere, or the account changed). Please sign in again."
        return None


def _sign_in_form() -> None:
    load_custom_css()
    st.title("SupplyPulse")
    st.subheader("Sign in")
    notice = st.session_state.pop(NOTICE_KEY, None)
    if notice:
        st.warning(notice)
    with SessionLocal() as db:
        empty = svc.count_users(db) == 0
    if empty:
        st.info("No user accounts exist yet. Create the first administrator from the project folder:  "
                "`python -m scripts.manage_users create-admin`")
    with st.form("login_form"):
        username = st.text_input("Username", autocomplete="username")
        password = st.text_input("Password", type="password", autocomplete="current-password")
        submitted = st.form_submit_button("Sign in", type="primary")

    # --- Who can use SupplyPulse ---
    st.markdown("### :material/groups: Who can use SupplyPulse")
    personas = [
        ("🏭", "Supply Chain Manager", "Monitor risks, generate reports"),
        ("📋", "Procurement Officer", "Manage orders, track suppliers"),
        ("📦", "Inventory/Warehouse Planner", "Monitor stockout risk, track inventory"),
        ("⚙️", "System Administrator", "Full platform control"),
    ]
    cols = st.columns(4)
    for col, (icon, title, desc) in zip(cols, personas):
        with col:
            with st.container(border=True):
                st.markdown(f"**{icon} {title}**")
                st.caption(desc)

    # --- Role Access Matrix ---
    role_access_matrix()

    # --- Quick start note ---
    st.info("No account? Create the first administrator: python -m scripts.manage_users create-admin")

    if submitted:
        try:
            with SessionLocal() as db:
                _, token, _ = svc.authenticate(db, username, password, _settings(), source="dashboard")
            st.session_state[TOKEN_KEY] = token
            st.rerun()
        except svc.AuthenticationError as e:
            st.error(str(e))


def _sidebar(user: AuthUser) -> None:
    with st.sidebar:
        st.markdown(f"Signed in as **{user.username}** ({user.role})")
        if st.button("Sign out", key="auth_signout"):
            try:
                with SessionLocal() as db:
                    svc.logout(db, user, source="dashboard")
            except Exception:
                log.exception("Logout could not be recorded")
            st.session_state.pop(TOKEN_KEY, None)
            st.rerun()
        with st.expander("Change password"):
            with st.form("auth_change_pw"):
                cur = st.text_input("Current password", type="password")
                new = st.text_input("New password", type="password")
                go = st.form_submit_button("Change password")
            if go:
                try:
                    with SessionLocal() as db:
                        svc.change_own_password(db, user, cur, new, _settings(), source="dashboard")
                    st.session_state.pop(TOKEN_KEY, None)
                    st.session_state[NOTICE_KEY] = "Password changed. Please sign in with the new password."
                    st.rerun()
                except (svc.AuthError, ValueError) as e:
                    st.error(str(e))
        st.divider()


def require_login(permission: str | None = None) -> AuthUser:
    """Call right after st.set_page_config. Returns the signed-in user, or stops the page. `permission` (for example
    "data.write") additionally restricts the page to roles that hold it; refusals are written to the activity log."""
    try:
        _prepare_schema()
    except Exception as e:
        log.exception("Could not prepare authentication tables")
        st.error(f"The database is not available for sign-in: {e}")
        st.stop()
    user = current_user()
    if user is None:
        _sign_in_form()
        st.stop()
    _sidebar(user)
    if permission and not has_permission(user.role, permission):
        try:
            with SessionLocal() as db:
                svc.log_activity(db, "ACCESS_DENIED", user, entity_type="page", entity_id=permission, success=False, source="dashboard")
        except Exception:
            log.exception("Could not log denied page access")
        st.error("You do not have permission to view this page.")
        st.caption(f"Your role is {user.role}. Ask an administrator if you need access.")
        st.stop()
    return user


def can(user: AuthUser, permission: str) -> bool:
    return has_permission(user.role, permission)
