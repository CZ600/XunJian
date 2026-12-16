from __future__ import annotations

import logging

from xunjianagent.logging_config import (
    _DEFAULT_LOGGER_NAME,
    configure_logging,
    get_logger,
)


def test_configure_logging_attaches_stream_handler_and_level(monkeypatch) -> None:
    # 重置全局已配置标记，确保从干净状态测试。
    import xunjianagent.logging_config as logging_config

    monkeypatch.setattr(logging_config, "_CONFIGURED", False)
    root_logger = logging.getLogger(_DEFAULT_LOGGER_NAME)
    root_logger.handlers.clear()

    logger = configure_logging({"XUNJIAN_LOG_LEVEL": "DEBUG"})

    assert logger.name == _DEFAULT_LOGGER_NAME
    assert logger.level == logging.DEBUG
    stream_handlers = [
        handler
        for handler in logger.handlers
        if isinstance(handler, logging.StreamHandler)
    ]
    assert len(stream_handlers) == 1


def test_configure_logging_is_idempotent(monkeypatch) -> None:
    import xunjianagent.logging_config as logging_config

    monkeypatch.setattr(logging_config, "_CONFIGURED", False)
    root_logger = logging.getLogger(_DEFAULT_LOGGER_NAME)
    root_logger.handlers.clear()

    configure_logging({"XUNJIAN_LOG_LEVEL": "INFO"})
    handler_count = len(root_logger.handlers)
    configure_logging({"XUNJIAN_LOG_LEVEL": "INFO"})

    # 重复调用不应继续追加 handler。
    assert len(root_logger.handlers) == handler_count


def test_configure_logging_force_replaces_handlers(monkeypatch) -> None:
    import xunjianagent.logging_config as logging_config

    monkeypatch.setattr(logging_config, "_CONFIGURED", False)
    root_logger = logging.getLogger(_DEFAULT_LOGGER_NAME)
    root_logger.handlers.clear()

    configure_logging({"XUNJIAN_LOG_LEVEL": "INFO"})
    configure_logging({"XUNJIAN_LOG_LEVEL": "DEBUG"}, force=True)

    stream_handlers = [
        handler
        for handler in root_logger.handlers
        if isinstance(handler, logging.StreamHandler)
    ]
    assert len(stream_handlers) == 1
    assert root_logger.level == logging.DEBUG


def test_configure_logging_falls_back_to_info_for_unknown_level(monkeypatch) -> None:
    import xunjianagent.logging_config as logging_config

    monkeypatch.setattr(logging_config, "_CONFIGURED", False)
    root_logger = logging.getLogger(_DEFAULT_LOGGER_NAME)
    root_logger.handlers.clear()

    logger = configure_logging({"XUNJIAN_LOG_LEVEL": "BOGUS"})

    assert logger.level == logging.INFO


def test_get_logger_namespaces_under_project() -> None:
    assert get_logger("workflow").name == f"{_DEFAULT_LOGGER_NAME}.workflow"
    # 已经带命名空间的不重复拼接。
    assert (
        get_logger(f"{_DEFAULT_LOGGER_NAME}.scenario").name
        == f"{_DEFAULT_LOGGER_NAME}.scenario"
    )
    assert get_logger().name == _DEFAULT_LOGGER_NAME
