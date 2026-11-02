"""Create all tables.  Usage: python -m scripts.init_db [--reset]"""
import sys

from app.core.logging_config import setup_logging
from app.database.init_db import init_db

if __name__ == "__main__":
    setup_logging()
    init_db(reset="--reset" in sys.argv)
    print("Database initialised.")
