"""
Simple file logger with timestamp.
"""

import logging
import os
import sys
from datetime import datetime


class Logger:
    """Logs to both stdout and a file."""

    def __init__(self, log_path: str, level=logging.INFO):
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self._logger = logging.getLogger(log_path)
        self._logger.setLevel(level)

        if not self._logger.handlers:
            fmt = logging.Formatter(
                "[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
            )
            fh = logging.FileHandler(log_path)
            fh.setFormatter(fmt)
            sh = logging.StreamHandler(sys.stdout)
            sh.setFormatter(fmt)
            self._logger.addHandler(fh)
            self._logger.addHandler(sh)

    def info(self, msg: str):
        self._logger.info(msg)

    def warning(self, msg: str):
        self._logger.warning(msg)

    def error(self, msg: str):
        self._logger.error(msg)
