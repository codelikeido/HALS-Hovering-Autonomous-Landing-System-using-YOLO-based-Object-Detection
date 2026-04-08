"""
utils/logger.py
Centralised logger using loguru. Import get_logger() everywhere.
"""
import sys
from pathlib import Path
from loguru import logger as _logger


def get_logger(name: str = "HALS", log_dir: str = "logs/", level: str = "DEBUG"):
    _logger.remove()
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    fmt = ("<green>{time:HH:mm:ss.SSS}</green> | "
           "<level>{level: <8}</level> | "
           "<cyan>{extra[module]}</cyan> | {message}")

    _logger.add(sys.stderr, format=fmt, level=level,
                colorize=True)
    _logger.add(f"{log_dir}/hals_{{time:YYYYMMDD_HHmmss}}.log",
                format=fmt, level="DEBUG", rotation="10 MB")

    return _logger.bind(module=name)
