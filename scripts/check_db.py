"""Shows which database the app really uses, and whether the users table exists."""
from sqlalchemy import inspect, select, func

from app.database.session import engine, SessionLocal
from app.models.entities import User

print("Dialect :", engine.dialect.name)
print("URL     :", engine.url.render_as_string(hide_password=True))
tables = inspect(engine).get_table_names()
print("Tables  :", sorted(tables))
if "users" in tables:
    with SessionLocal() as db:
        print("Users   :", db.scalar(select(func.count()).select_from(User)))
else:
    print("Users table NOT found (run: python -m scripts.init_db)")