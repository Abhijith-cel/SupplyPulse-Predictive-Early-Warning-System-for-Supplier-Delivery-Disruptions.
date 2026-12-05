"""User management (Module 1, Admin only): view, create, update role / name, reset password, deactivate and reactivate users."""
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.core.permissions import permissions_for
from app.core.security import ROLES, AuthConfigError, PasswordPolicyError, load_auth_settings
from app.database.session import SessionLocal
from app.services import auth_service as svc
from app.services.auth_policy import AdminRuleError

log = logging.getLogger(__name__)

st.set_page_config(page_title="User Management", layout="wide")
from dashboard.components.ui_helpers import load_custom_css
load_custom_css()
from dashboard.components.auth_ui import require_login  # noqa: E402
admin = require_login("users.manage")

st.title("User Management")
st.caption("Accounts are deactivated, never deleted, so the activity log always keeps a real user behind every action. "
           "Deactivating an account, changing its role or resetting its password signs that user out immediately.")
try:
    settings = load_auth_settings()
except AuthConfigError as e:
    st.error(str(e))
    st.stop()


def run(action, ok_message: str):
    try:
        with SessionLocal() as db:
            action(db)
        st.success(ok_message)
        return True
    except (svc.AuthError, AdminRuleError, PasswordPolicyError, ValueError) as e:
        st.error(str(e))
    except Exception as e:
        log.exception("User management action failed")
        st.error(f"Unexpected error: {e}")
    return False


with SessionLocal() as db:
    rows = svc.list_users(db)
frame = pd.DataFrame(rows)
m = st.columns(4)
m[0].metric("Users", len(rows))
m[1].metric("Active", sum(r["is_active"] for r in rows))
for c, role in zip(m[2:], ("Admin", "Manager")):
    c.metric(f"{role}s (active)", sum(r["is_active"] and r["role"] == role for r in rows))

t_list, t_create, t_edit, t_roles = st.tabs(["Users", "Create user", "Edit / deactivate", "Roles and permissions"])

with t_list:
    if frame.empty:
        st.info("No users yet.")
    else:
        st.dataframe(frame[["user_id", "username", "full_name", "role", "is_active", "locked", "last_login_at", "created_at"]], hide_index=True)

with t_create:
    st.caption(f"Password: at least {settings.min_password_length} characters with a letter and a digit.")
    with st.form("create_user"):
        name = st.text_input("Username", help="3-50 characters: lowercase letters, digits, . _ -")
        full = st.text_input("Full name (optional)")
        role = st.selectbox("Role", ROLES, index=ROLES.index("Viewer"))
        pw = st.text_input("Initial password", type="password")
        go = st.form_submit_button("Create user", type="primary")
    if go:
        if run(lambda db: svc.create_user(db, admin, name, pw, role, settings, full_name=full, source="dashboard"), f"Created {role} '{name.strip().lower()}'."):
            st.rerun() if False else None

with t_edit:
    if not rows:
        st.info("No users yet.")
    else:
        by_id = {r["user_id"]: r for r in rows}
        uid = st.selectbox("User", list(by_id), format_func=lambda i: f"{by_id[i]['username']} ({by_id[i]['role']}, {'active' if by_id[i]['is_active'] else 'deactivated'})")
        target = by_id[uid]
        with st.form(f"edit_user_{uid}"):
            new_role = st.selectbox("Role", ROLES, index=ROLES.index(target["role"]))
            new_name = st.text_input("Full name", value=target["full_name"] or "")
            save = st.form_submit_button("Save changes", type="primary")
        if save:
            changes = {}
            if new_role != target["role"]:
                changes["role"] = new_role
            if new_name != (target["full_name"] or ""):
                changes["full_name"] = new_name
            if not changes:
                st.info("Nothing to change.")
            else:
                run(lambda db: svc.update_user(db, admin, uid, settings, source="dashboard", **changes), "Saved.")
        c1, c2 = st.columns(2)
        with c1:
            with st.form(f"reset_pw_{uid}"):
                np1 = st.text_input("New password", type="password")
                reset = st.form_submit_button("Reset password")
            if reset:
                run(lambda db: svc.update_user(db, admin, uid, settings, new_password=np1, source="dashboard"),
                    "Password reset. The user has been signed out.")
        with c2:
            st.write("Account status")
            if target["is_active"]:
                if st.button("Deactivate account", key=f"deact_{uid}"):
                    run(lambda db: svc.update_user(db, admin, uid, settings, is_active=False, source="dashboard"), "Account deactivated.")
            else:
                if st.button("Reactivate account", key=f"react_{uid}"):
                    run(lambda db: svc.update_user(db, admin, uid, settings, is_active=True, source="dashboard"), "Account reactivated.")
        st.caption("You cannot deactivate or change the role of your own account, and the last active Admin cannot be removed.")

with t_roles:
    st.write("Pages marked Admin or Manager are refused to other roles even if opened by link.")
    st.dataframe(pd.DataFrame({"role": list(ROLES), "permissions": [", ".join(permissions_for(r)) for r in ROLES]}), hide_index=True)
