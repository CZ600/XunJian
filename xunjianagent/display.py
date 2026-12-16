"""用户 CLI 的彩色分区输出工具。

封装 ANSI 颜色与样式，并自动检测当前终端是否支持颜色：不支持时降级为纯文本，
确保在日志重定向、管道或受限终端中仍可读。颜色码不依赖任何第三方库。
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable
from functools import lru_cache

# ANSI 样式码（SGR）。
_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_ITALIC = "\033[3m"
_UNDERLINE = "\033[4m"

# 前景色（信息类型）。
_RED = "\033[31m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_BLUE = "\033[34m"
_MAGENTA = "\033[35m"
_CYAN = "\033[36m"
_WHITE = "\033[37m"
_GRAY = "\033[90m"
_BRIGHT_WHITE = "\033[97m"

# 背景色。
_BG_BLUE = "\033[44m"
_BG_CYAN = "\033[46m"
_BG_GRAY = "\033[100m"

# 终端宽度下限：小于此值时不画分隔框，避免折行。
_MIN_WIDTH_FOR_RULE = 40
_DEFAULT_RULE_WIDTH = 52
_BOX_WIDTH = 46


@lru_cache(maxsize=1)
def _color_enabled() -> bool:
    """检测当前环境是否应启用 ANSI 颜色。"""

    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("CLICOLOR_FORCE"):
        return True
    stream = sys.stdout
    if not stream.isatty():
        return False
    if os.name == "nt":
        term = os.environ.get("TERM", "")
        return bool(os.environ.get("WT_SESSION")) or term in {
            "xterm",
            "xterm-256color",
        } or bool(os.environ.get("ANSICON"))
    return True


def _style(text: str, *codes: str) -> str:
    """按色码包裹文本；未启用颜色时原样返回。"""

    if not _color_enabled() or not codes:
        return text
    return f"{''.join(codes)}{text}{_RESET}"


# ---- 便捷样式 ----


def bold(text: str) -> str:
    return _style(text, _BOLD)


def dim(text: str) -> str:
    return _style(text, _DIM)


def italic(text: str) -> str:
    return _style(text, _ITALIC)


def underline(text: str) -> str:
    return _style(text, _UNDERLINE)


def green(text: str) -> str:
    return _style(text, _GREEN)


def red(text: str) -> str:
    return _style(text, _RED)


def yellow(text: str) -> str:
    return _style(text, _YELLOW)


def blue(text: str) -> str:
    return _style(text, _BLUE)


def cyan(text: str) -> str:
    return _style(text, _CYAN)


def magenta(text: str) -> str:
    return _style(text, _MAGENTA)


def gray(text: str) -> str:
    return _style(text, _GRAY)


def white(text: str) -> str:
    return _style(text, _BRIGHT_WHITE)


def bold_green(text: str) -> str:
    return _style(text, _BOLD, _GREEN)


def bold_red(text: str) -> str:
    return _style(text, _BOLD, _RED)


def bold_blue(text: str) -> str:
    return _style(text, _BOLD, _BLUE)


def bold_cyan(text: str) -> str:
    return _style(text, _BOLD, _CYAN)


def bold_magenta(text: str) -> str:
    return _style(text, _BOLD, _MAGENTA)


def bold_yellow(text: str) -> str:
    return _style(text, _BOLD, _YELLOW)


# ---- 结构化输出原语 ----


def header(title: str) -> str:
    """生成彩色分区标题行。"""

    rule = _rule_for(title)
    return bold_cyan(f"━━ {title} {rule}")


def footer(title: str) -> str:
    """生成成功收尾的彩色分隔行（绿色）。"""

    rule = _rule_for(title)
    if not _color_enabled():
        return f"━━ {title} {rule}"
    return f"{_GREEN}━━ {title} {rule}{_RESET}"


def _rule_for(title: str) -> str:
    """按标题显示宽度补齐分隔符，使分隔线总宽度稳定。"""

    fill = _DEFAULT_RULE_WIDTH - _display_width(title) - 5
    return "━" * max(fill, 4)


def _display_width(text: str) -> int:
    """估算字符串在等宽终端中的显示宽度（中文/全角占 2 列）。"""

    import unicodedata

    width = 0
    for char in text:
        east_asian = unicodedata.east_asian_width(char)
        width += 2 if east_asian in ("W", "F") else 1
    return width


def kv(label: str, value: str, *, label_width: int = 8) -> str:
    """生成对齐的"标签 值"键值行。"""

    padding = max(label_width - _display_width(label), 1)
    return f"{bold(label)}{' ' * padding}{value}"


def status_colored(status: str) -> str:
    """按风险终态着色：采信绿、丢弃黄、其他灰。"""

    normalized = status.lower()
    if normalized == "accepted":
        return green(status)
    if normalized == "discarded":
        return yellow(status)
    return gray(status)


# ---- Banner / 盒子 ----


def banner(title: str, subtitle: str = "") -> str:
    """生成醒目的程序 Banner 框。"""

    if not _color_enabled():
        lines = [f"  {title}"]
        if subtitle:
            lines.append(f"  {subtitle}")
        return "\n".join(lines)

    top = f"{_BLUE}╔{'═' * _BOX_WIDTH}╗{_RESET}"
    mid_top = f"{_BLUE}║{_RESET}"
    mid_bot = f"{_BLUE}║{_RESET}"
    bot = f"{_BLUE}╚{'═' * _BOX_WIDTH}╝{_RESET}"

    title_width = _display_width(title)
    left_pad = (_BOX_WIDTH - title_width) // 2
    right_pad = _BOX_WIDTH - title_width - left_pad
    title_line = (
        f"{_BLUE}║{_RESET}"
        f"{' ' * left_pad}{bold_cyan(title)}{' ' * right_pad}"
        f"{_BLUE}║{_RESET}"
    )

    parts = [top, title_line]

    if subtitle:
        sub_width = _display_width(subtitle)
        sub_left = (_BOX_WIDTH - sub_width) // 2
        sub_right = _BOX_WIDTH - sub_width - sub_left
        parts.append(
            f"{_BLUE}║{_RESET}"
            f"{' ' * sub_left}{dim(subtitle)}{' ' * sub_right}"
            f"{_BLUE}║{_RESET}"
        )

    parts.append(bot)
    return "\n".join(parts)


def menu(options: list[tuple[str, str, str]]) -> str:
    """生成交互式菜单。

    options: [(key, title, description), ...]
    示例：menu([("1", "默认模式", "使用预设测试数据运行"), ("2", "自定义模式", "逐项设置参数")])
    """

    lines = []
    lines.append(f"\n  {bold('请选择运行模式:')}\n")

    for key, title, desc in options:
        lines.append(f"  {bold_cyan(f'[{key}]')} {bold(title)}")
        lines.append(f"      {dim(desc)}")
        lines.append("")

    return "\n".join(lines)


def section(title: str) -> str:
    """生成小节标题。"""

    return f"\n{bold_cyan(f'▸ {title}')}"


def step(indicator: str, text: str) -> str:
    """生成步骤提示。"""

    return f"  {bold_blue(indicator)} {text}"


def success(text: str) -> str:
    """生成成功消息。"""

    return f"  {bold_green('✓')} {text}"


def error(text: str) -> str:
    """生成错误消息。"""

    return f"  {bold_red('✗')} {text}"


def warn(text: str) -> str:
    """生成警告消息。"""

    return f"  {bold_yellow('⚠')} {text}"


def info(text: str) -> str:
    """生成信息提示。"""

    return f"  {blue('ℹ')} {dim(text)}"


def separator(char: str = "─", width: int = _BOX_WIDTH + 2) -> str:
    """生成水平分隔线。"""

    return dim(char * min(width, 80))


def card(title: str, fields: list[tuple[str, str]]) -> str:
    """生成信息卡片。

    fields: [(label, value), ...]
    """

    lines = [f"  {bold(title)}"]
    for label, value in fields:
        lines.append(kv(f"    {label}", value, label_width=12))
    return "\n".join(lines)


# ---- 进度/加载动画 ----


def _spinner_frames() -> list[str]:
    return ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]


class Spinner:
    """终端旋转加载动画。

    用法::

        spinner = Spinner("加载中...")
        spinner.start()
        # ... 执行任务 ...
        spinner.stop("完成 ✓")
    """

    def __init__(self, message: str, stream=None) -> None:
        self._message = message
        self._stream = stream or sys.stderr
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not _color_enabled() or not self._stream.isatty():
            print(self._message, file=self._stream)
            return

        self._running = True

        def _spin() -> None:
            frames = _spinner_frames()
            idx = 0
            while self._running:
                print(
                    f"\r  {cyan(frames[idx])} {self._message}",
                    end="",
                    file=self._stream,
                    flush=True,
                )
                idx = (idx + 1) % len(frames)
                time.sleep(0.08)
            # 清除 spinner 行
            print("\r" + " " * (len(self._message) + 10), end="\r", file=self._stream)

        self._thread = threading.Thread(target=_spin, daemon=True)
        self._thread.start()

    def stop(self, final_message: str = "") -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        if final_message:
            print(f"  {final_message}", file=self._stream)


# ---- 工具 ----


def disable_color() -> None:
    """强制关闭颜色输出（供测试使用）。"""

    _color_enabled.cache_clear()
    os.environ["NO_COLOR"] = "1"


def enable_color_for_test() -> None:
    """强制开启颜色输出（供测试使用）。"""

    _color_enabled.cache_clear()
    os.environ.pop("NO_COLOR", None)
    os.environ["CLICOLOR_FORCE"] = "1"


def printer_for(stream=None) -> Callable[[str], None]:
    """返回绑定到指定流的 print 函数。"""

    import builtins

    target = stream if stream is not None else sys.stdout

    def _print(text: str) -> None:
        builtins.print(text, file=target, flush=True)

    return _print
