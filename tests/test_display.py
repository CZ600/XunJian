from __future__ import annotations

import os

import pytest

from xunjianagent import display
from xunjianagent.display import (
    _display_width,
    bold,
    disable_color,
    enable_color_for_test,
    footer,
    header,
    kv,
    status_colored,
)


@pytest.fixture(autouse=True)
def _reset_color_cache():
    """每个测试前后清空颜色检测缓存，保证环境隔离。"""

    display._color_enabled.cache_clear()
    yield
    display._color_enabled.cache_clear()
    os.environ.pop("NO_COLOR", None)
    os.environ.pop("CLICOLOR_FORCE", None)


def test_display_width_counts_cjk_as_two_columns() -> None:
    assert _display_width("abc") == 3
    assert _display_width("公司") == 4
    assert _display_width("状态库") == 6
    assert _display_width("a公司") == 5


def test_styles_emit_ansi_when_color_forced() -> None:
    enable_color_for_test()

    assert bold("x") == "\033[1mx\033[0m"
    assert "\033[32m" in status_colored("accepted")
    assert "\033[33m" in status_colored("discarded")


def test_styles_degrade_to_plain_when_disabled() -> None:
    disable_color()

    assert bold("x") == "x"
    assert status_colored("accepted") == "accepted"
    assert status_colored("discarded") == "discarded"


def test_status_colored_default_is_gray() -> None:
    enable_color_for_test()

    assert "\033[90m" in status_colored("pending")


def test_kv_aligns_label_by_display_width() -> None:
    disable_color()

    line_short = kv("报告", "v")
    line_long = kv("状态库", "v")

    # 值的起始位置应按显示列对齐（中英文标签都对齐到第 8 列），
    # 因此两行在等宽终端中 "v" 出现的视觉列一致。
    assert _display_width(line_short.split("v")[0]) == _display_width(
        line_long.split("v")[0],
    )


def test_header_and_footer_width_stable_for_cjk_title() -> None:
    disable_color()

    # 中英文标题分隔线总显示宽度应一致（都在 _DEFAULT_RULE_WIDTH 附近）。
    cn = header("研判启动")
    en = header("Boot")

    assert _display_width(cn) == _display_width(en)


def test_footer_is_green_when_color_enabled() -> None:
    enable_color_for_test()

    assert "\033[32m" in footer("研判完成")


def test_no_color_env_disables_even_under_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("CLICOLOR_FORCE", raising=False)

    assert display._color_enabled() is False


def test_clicolor_force_overrides_non_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLICOLOR_FORCE", "1")
    monkeypatch.delenv("NO_COLOR", raising=False)

    assert display._color_enabled() is True
