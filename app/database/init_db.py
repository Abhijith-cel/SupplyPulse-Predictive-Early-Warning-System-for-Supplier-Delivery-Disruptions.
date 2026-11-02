import logging

import app.models  # noqa: F401  (registers models on Base.metadata)
from app.database.base import Base
from app.database.session import engine

log = logging.getLogger(__name__)


def init_db(reset: bool = False) -> None:
    if reset:
        Base.metadata.drop_all(engine)
        log.info("Dropped all tables")
    Base.metadata.create_all(engine)
    log.info("Tables ready: %s", ", ".join(Base.metadata.tables))
