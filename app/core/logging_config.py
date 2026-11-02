import logging
from logging.handlers import RotatingFileHandler

from app.core.config import BASE_DIR, get_settings


def setup_logging() -> None:
    (BASE_DIR / "logs").mkdir(exist_ok=True)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    root = logging.getLogger()
    if root.handlers:  # already configured
        return
    root.setLevel(get_settings().LOG_LEVEL)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    file = RotatingFileHandler(BASE_DIR / "logs" / "supplypulse.log", maxBytes=1_000_000, backupCount=3)
    file.setFormatter(fmt)
    root.addHandler(console)
    root.addHandler(file)
