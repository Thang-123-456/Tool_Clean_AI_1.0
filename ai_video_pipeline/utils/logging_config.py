# =============================================================================
# utils/logging_config.py
# Consistent logging configuration for all pipeline threads.
#
# The pipeline runs 4+ threads simultaneously.  Without structured logging
# it's impossible to tell which thread emitted which message.  This module
# sets up a format that always includes:
#   timestamp | thread name (padded) | level | module:line | message
# =============================================================================

import logging
import logging.handlers
import os
import sys
from typing import Optional


PIPELINE_LOG_FORMAT = (
    "%(asctime)s.%(msecs)03d "
    "[%(threadName)-14s] "
    "%(levelname)-7s "
    "%(name)s:%(lineno)d — "
    "%(message)s"
)
PIPELINE_DATE_FORMAT = "%H:%M:%S"


def configure_logging(
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    max_bytes: int = 10 * 1024 * 1024,   # 10 MB
    backup_count: int = 3,
) -> None:
    """
    Configure the root logger for the pipeline.

    Call once at the top of pipeline.py (or in __main__) before spawning
    any threads.

    Parameters
    ----------
    level        : Logging level (logging.DEBUG, INFO, WARNING, …)
    log_file     : Optional path for a rotating file handler.
                   If None, logs go to stderr only.
    max_bytes    : Rotate log file when it exceeds this size.
    backup_count : Number of rotated files to keep.
    """
    root = logging.getLogger()
    root.setLevel(level)

    # Clear any handlers that basicConfig or pytest may have already added.
    root.handlers.clear()

    formatter = logging.Formatter(PIPELINE_LOG_FORMAT, datefmt=PIPELINE_DATE_FORMAT)

    # ── stderr handler ────────────────────────────────────────────────
    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setFormatter(formatter)
    stderr_handler.setLevel(level)
    root.addHandler(stderr_handler)

    # ── Optional rotating file handler ───────────────────────────────
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(logging.DEBUG)   # always verbose to file
        root.addHandler(file_handler)
        logging.getLogger(__name__).info(f"Log file: {log_file}")

    # Silence noisy third-party loggers
    for noisy in ("urllib3", "PIL", "matplotlib", "torchaudio", "numba"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Convenience wrapper — use in every module instead of logging.getLogger."""
    return logging.getLogger(name)
