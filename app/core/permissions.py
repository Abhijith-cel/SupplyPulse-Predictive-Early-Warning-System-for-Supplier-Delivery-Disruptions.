"""Module 1 - role-based access control (RBAC): which role may do what. Pure and easy to test.

Roles: Admin (everything, including user management and the activity log), Manager (read, edit and import data,
work alerts), Viewer (read-only analytics and data via the API).
"""
from __future__ import annotations

from app.core.security import ADMIN, MANAGER, VIEWER, ROLES

_ALL = (ADMIN, MANAGER, VIEWER)
PERMISSIONS: dict[str, tuple[str, ...]] = {
    "analytics.view": _ALL,        # dashboards: executive summary, EDA, forecasting, risk, anomalies
    "reports.download": _ALL,      # CSV / PDF reports
    "data.read": _ALL,             # GET on suppliers, products, orders, shipments, inventory (API)
    "data.write": (ADMIN, MANAGER),    # create / update records, Data Management page
    "data.import": (ADMIN, MANAGER),   # bulk CSV upload
    "data.delete": (ADMIN,),           # delete records
    "alerts.view": _ALL,
    "alerts.update": (ADMIN, MANAGER),     # acknowledge / re-open / resolve
    "alerts.generate": (ADMIN, MANAGER),   # run alert generation
    "users.manage": (ADMIN,),              # create / update / deactivate users
    "audit.view": (ADMIN,),                # activity log
}

# Streamlit pages that need more than a login. Pages not listed need only a valid login.
PAGE_PERMISSIONS = {"Data Management": "data.write", "User Management": "users.manage", "Activity Log": "audit.view"}


class PermissionDenied(Exception):
    def __init__(self, permission: str, role: str | None = None):
        super().__init__(f"Role '{role}' is not allowed to do '{permission}'")
        self.permission, self.role = permission, role


def has_permission(role: str | None, permission: str) -> bool:
    """Unknown roles and unknown permissions are always denied."""
    allowed = PERMISSIONS.get(permission)
    return bool(allowed) and role in allowed


def permissions_for(role: str) -> list[str]:
    return sorted(p for p, roles in PERMISSIONS.items() if role in roles)


def require(role: str | None, permission: str) -> None:
    if not has_permission(role, permission):
        raise PermissionDenied(permission, role)
