"""Offline user administration (Module 1). The FIRST administrator must be created here: no default account exists.

    python -m scripts.manage_users create-admin                 # asks for username and password (hidden input)
    python -m scripts.manage_users create-user --role Manager   # add a Manager or Viewer
    python -m scripts.manage_users reset-password --username ananya
    python -m scripts.manage_users list
    python -m scripts.manage_users demo-users                   # demo.manager + demo.viewer (add --with-admin for demo.admin)
    python -m scripts.manage_users demo-users --deactivate      # switch the demo accounts off again

Passwords are read from a hidden prompt (twice), or from the SUPPLYPULSE_NEW_PASSWORD environment variable for automation.
They are never accepted as command-line arguments (shell history) and never printed. There are no built-in passwords:
demo accounts use the password you type, pass the normal password policy, and use the normal login (nothing is bypassed).
"""
import argparse
import getpass
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# (username, role, full name) - usernames only; the password is always chosen by the person running the command
DEMO_ACCOUNTS = [("demo.manager", "Manager", "Demo Manager"), ("demo.viewer", "Viewer", "Demo Viewer")]
DEMO_ADMIN = ("demo.admin", "Admin", "Demo Admin")


def _password(prompt: str = "Password") -> str:
    env = os.environ.get("SUPPLYPULSE_NEW_PASSWORD")
    if env:
        return env
    first = getpass.getpass(f"{prompt}: ")
    if first != getpass.getpass("Repeat password: "):
        raise SystemExit("The two passwords do not match.")
    return first


def _demo(db, svc, settings, with_admin: bool, deactivate: bool) -> int:
    accounts = DEMO_ACCOUNTS + ([DEMO_ADMIN] if with_admin else [])
    if deactivate:
        for name, role, _ in DEMO_ACCOUNTS + [DEMO_ADMIN]:
            user = svc._find(db, name)
            if user is None:
                continue
            svc.update_user(db, None, user.user_id, settings, is_active=False, source="script")
            print(f"Deactivated '{name}'.")
        return 0
    pw = _password("Password for the demo accounts")
    for name, role, full in accounts:
        try:
            svc.create_user(db, None, name, pw, role, settings, full_name=full, source="script")
            print(f"Created {role} '{name}'.")
        except svc.UserExistsError:
            print(f"'{name}' already exists - left unchanged (use reset-password to change its password).")
    print("Share the password privately. Switch the accounts off with:  python -m scripts.manage_users demo-users --deactivate")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("create-admin", "create-user"):
        p = sub.add_parser(name)
        p.add_argument("--username")
        p.add_argument("--full-name")
        if name == "create-user":
            p.add_argument("--role", choices=["Manager", "Viewer", "Admin"], required=True)
    rp = sub.add_parser("reset-password")
    rp.add_argument("--username", required=True)
    sub.add_parser("list")
    dp = sub.add_parser("demo-users", help="create (or deactivate) demo Manager and Viewer accounts")
    dp.add_argument("--with-admin", action="store_true", help="also create demo.admin")
    dp.add_argument("--deactivate", action="store_true", help="deactivate the demo accounts instead")
    args = ap.parse_args(argv)

    from app.core.security import AuthConfigError, PasswordPolicyError, load_auth_settings
    from app.database.session import SessionLocal, engine
    from app.services import auth_service as svc
    from app.services.auth_policy import AdminRuleError
    try:
        settings = load_auth_settings(require_secret=False)          # hashing needs no JWT secret
    except AuthConfigError as e:
        print(f"Configuration error: {e}")
        return 2
    svc.ensure_auth_schema(engine)
    try:
        with SessionLocal() as db:
            if args.cmd == "list":
                for u in svc.list_users(db):
                    print(f"{u['user_id']:>3}  {u['username']:<20} {u['role']:<8} {'active' if u['is_active'] else 'DEACTIVATED'}")
                return 0
            if args.cmd == "demo-users":
                return _demo(db, svc, settings, args.with_admin, args.deactivate)
            if args.cmd == "reset-password":
                user = svc._find(db, args.username)
                if user is None:
                    print(f"No user named '{args.username}'.")
                    return 1
                svc.update_user(db, None, user.user_id, settings, new_password=_password("New password"), source="script")
                print(f"Password reset for '{user.username}'. Existing sessions for that user are signed out.")
                return 0
            username = args.username or input("Username: ").strip()
            role = "Admin" if args.cmd == "create-admin" else args.role
            row = svc.create_user(db, None, username, _password(), role, settings, full_name=args.full_name, source="script")
            print(f"Created {row['role']} '{row['username']}' (id {row['user_id']}).")
            return 0
    except (PasswordPolicyError, ValueError, svc.AuthError, AdminRuleError) as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())