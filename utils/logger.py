"""
utils/logger.py – Centralised logging utility.
Replace all print() calls in the codebase with logger.info/warning/error.
"""

import logging
import sys
from datetime import datetime


def get_logger(name: str = "ai_trend_analyst") -> logging.Logger:
    """
    Return a named logger with consistent formatting.
    Call once per module:  logger = get_logger(__name__)
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger  # Already configured – avoid duplicate handlers

    logger.setLevel(logging.DEBUG)

    # Console handler (INFO+)
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(
        logging.Formatter(
            "[%(asctime)s] %(levelname)-8s %(name)s – %(message)s",
            datefmt="%H:%M:%S",
        )
    )

    # File handler (DEBUG+) – writes to logs/app.log
    try:
        import os
        os.makedirs("logs", exist_ok=True)
        file_handler = logging.FileHandler(
            f"logs/app_{datetime.now().strftime('%Y%m%d')}.log",
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter(
                "[%(asctime)s] %(levelname)-8s %(name)s – %(message)s"
            )
        )
        logger.addHandler(file_handler)
    except Exception:
        pass  # If log directory can't be created, skip file logging

    logger.addHandler(console)
    return logger
