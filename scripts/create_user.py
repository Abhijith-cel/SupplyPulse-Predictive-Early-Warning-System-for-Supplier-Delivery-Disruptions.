"""Create a user.  Usage:  python -m scripts.create_user --username admin --role Admin"""
import argparse
import getpass
import sys

from sqlalchemy import select

from app.core.security import ROLES, hash_password
from app.database.init_db import init_db
from app.database.session import SessionLocal
from app.models.entities import User


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--username", required=True)
    p.add_argument("--role", choices=ROLES, default="Viewer")
    p.add_argument("--password", help="omit to be prompted (recommended)")
    a = p.parse_args()

    username = a.username.strip()
    if not 3 <= len(username) <= 50:
        print("Username must be 3-50 characters.")
        return 1
    password = a.password or getpass.getpass("Password: ")
    if len(password) < 8:
        print("Password must be at least 8 characters.")
        return 1

    init_db()  # makes sure the users table exists
    with SessionLocal() as db:
        if db.scalar(select(User).where(User.username == username)):
            print(f"User '{username}' already exists.")
            return 1
        db.add(User(username=username, password_hash=hash_password(password), role=a.role))
        db.commit()
    print(f"Created user '{username}' with role {a.role}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())