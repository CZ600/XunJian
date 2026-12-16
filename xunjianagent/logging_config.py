"""项目运行日志的统一配置。

与开发观察日志（``dev/run_log.py``）互补：开发观察日志面向开发调试时间线，
本模块配置的是标准库 ``logging``，面向生产环境的级别化排查。
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Mapping

_LEVELS = {
    "CRITICAL": logging.CRITICAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
}

_DEFAULT_FORMAT = "%(asctime)s %(levelname)s %(name)s | %(message)s"
_DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_DEFAULT_LOGGER_NAME = "xunjianagent"

_CONFIGURED = False


def _resolve_level(environment: Mapping[str, str]) -> int:
    raw = environment.get("XUNJIAN_LOG_LEVEL", "INFO").strip().upper()
    return _LEVELS.get(raw, logging.INFO)


def configure_logging(
    environment: Mapping[str, str] | None = None,
    *,
    force: bool = False,
) -> logging.Logger:
    """配置项目根 logger 并返回它。

    重复调用默认是幂等的：只有首次调用（或 ``force=True``）才会真正配置。
    这避免 pytest 等场景下重复添加 handler。
    """

    global _CONFIGURED
    values = os.environ if environment is None else environment
    level = _resolve_level(values)

    logger = logging.getLogger(_DEFAULT_LOGGER_NAME)
    if _CONFIGURED and not force:
        logger.setLevel(level)
        return logger

    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setFormatter(
        logging.Formatter(_DEFAULT_FORMAT, datefmt=_DEFAULT_DATE_FORMAT),
    )
    if force:
        logger.handlers.clear()
    if not any(
        isinstance(h, logging.StreamHandler) and h.stream is sys.stderr
        for h in logger.handlers
    ):
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    _CONFIGURED = True
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """获取归属在项目命名空间下的 logger。"""

    if not name:
        return logging.getLogger(_DEFAULT_LOGGER_NAME)
    if name.startswith(_DEFAULT_LOGGER_NAME):
        return logging.getLogger(name)
    return logging.getLogger(f"{_DEFAULT_LOGGER_NAME}.{name}")
