"""研判报告的按需渲染、受控缓存与读取。"""

from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
import logging
import os
from pathlib import Path
import tempfile

from xunjianagent.api.settings import ApiSettings
from xunjianagent.workflow import (
    AssessmentTaskView,
    WorkflowPhase,
    WorkflowStateError,
)
from xunjianagent.workflow.script_report import REPORT_RENDER_VERSION, render_report


MAX_REPORT_BYTES = 5 * 1024 * 1024
_REPORT_VERSION_META_NAME = "xunjian-report-version"
_LOGGER = logging.getLogger(__name__)


class ReportAccessError(RuntimeError):
    """报告存储状态异常，且不应向客户端泄露内部路径。"""


@dataclass(frozen=True, slots=True)
class ReportDocument:
    """已经过业务状态与缓存安全校验的报告文档。"""

    task_id: str
    filename: str
    content: str
    content_bytes: bytes


class _ReportVersionParser(HTMLParser):
    """读取缓存 HTML 中不可见的渲染器版本元数据。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.matches = False

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        if tag.casefold() != "meta":
            return
        attributes = {
            name.casefold(): value.strip()
            for name, value in attrs
            if value is not None
        }
        if (
            attributes.get("name", "").casefold() == _REPORT_VERSION_META_NAME
            and attributes.get("content") == REPORT_RENDER_VERSION
        ):
            self.matches = True

    def handle_startendtag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        self.handle_starttag(tag, attrs)


def read_report(
    task: AssessmentTaskView,
    settings: ApiSettings,
    *,
    persist: bool = False,
) -> ReportDocument:
    """读取报告；缓存无效时按权威业务状态即时渲染。

    ``persist=True`` 仅供下载接口使用：即时渲染成功后尽力写入规范缓存，
    缓存写入失败不影响本次返回。
    """

    _require_report_available(task)
    reports_directory = settings.reports_directory.resolve()
    canonical_path = (reports_directory / f"{task.task_id}.html").resolve()
    for candidate in _candidate_paths(task, reports_directory):
        cached = _read_valid_cache(candidate, reports_directory)
        if cached is not None:
            if persist and candidate != canonical_path:
                _write_cache_best_effort(
                    canonical_path,
                    reports_directory,
                    cached,
                )
            return _document(task, cached)

    content = render_report(task, company_info_db=settings.company_info_db)
    content_bytes = content.encode("utf-8")
    if persist:
        _write_cache_best_effort(
            canonical_path,
            reports_directory,
            content_bytes,
        )
    return _document(task, content_bytes, content=content)


def download_report(
    task: AssessmentTaskView,
    settings: ApiSettings,
) -> ReportDocument:
    """下载入口：与查看共用渲染器，并在需要时更新规范缓存。"""

    return read_report(task, settings, persist=True)


def _require_report_available(task: AssessmentTaskView) -> None:
    if (
        task.workflow_phase != WorkflowPhase.COMPLETED
        or task.comprehensive_judgment is None
    ):
        raise WorkflowStateError("研判报告尚未生成")


def _candidate_paths(
    task: AssessmentTaskView,
    reports_directory: Path,
) -> tuple[Path, ...]:
    canonical = (reports_directory / f"{task.task_id}.html").resolve()
    candidates = [canonical]
    # report_path 是历史兼容定位信息，不再决定报告是否可用；只有通过同一
    # 报告目录边界检查的旧文件才有机会被复用。
    if task.report_path:
        try:
            legacy = Path(task.report_path).resolve()
        except (OSError, RuntimeError, ValueError):
            legacy = None
        if legacy is not None and legacy != canonical:
            candidates.append(legacy)
    return tuple(candidates)


def _read_valid_cache(path: Path, reports_directory: Path) -> bytes | None:
    try:
        if (
            not path.is_relative_to(reports_directory)
            or path.suffix.casefold() != ".html"
            or not path.is_file()
        ):
            return None
        if path.stat().st_size > MAX_REPORT_BYTES:
            return None
        content = path.read_bytes()
        if len(content) > MAX_REPORT_BYTES:
            return None
        content.decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    if not _has_current_version(content):
        return None
    return content


def _has_current_version(content: bytes) -> bool:
    try:
        parser = _ReportVersionParser()
        parser.feed(content.decode("utf-8"))
        parser.close()
    except (UnicodeDecodeError, ValueError, RecursionError):
        return False
    return parser.matches


def _document(
    task: AssessmentTaskView,
    content_bytes: bytes,
    *,
    content: str | None = None,
) -> ReportDocument:
    return ReportDocument(
        task_id=task.task_id,
        filename=_download_filename(task.company_code),
        content=content if content is not None else content_bytes.decode("utf-8"),
        content_bytes=content_bytes,
    )


def _download_filename(company_code: str) -> str:
    """生成不破坏 Content-Disposition 的证券代码文件名。"""

    safe_code = "".join(
        "_" if character in '\r\n\\"/' or ord(character) < 0x20 else character
        for character in company_code
    ).strip()
    return f"{safe_code or 'report'}.html"


def _write_cache_best_effort(
    path: Path,
    reports_directory: Path,
    content: bytes,
) -> None:
    """在规范报告目录内原子更新缓存；失败只记录诊断。"""

    temporary_path: Path | None = None
    try:
        path = path.resolve()
        if (
            not path.is_relative_to(reports_directory)
            or path.suffix.casefold() != ".html"
        ):
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    except (OSError, RuntimeError, ValueError):
        _LOGGER.warning(
            "研判报告缓存写入失败（task_cache=%s）",
            path,
            exc_info=True,
        )
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                _LOGGER.warning(
                    "清理研判报告临时缓存失败（path=%s）",
                    temporary_path,
                    exc_info=True,
                )
