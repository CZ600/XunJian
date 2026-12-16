"""主 Agent 会话终止诊断:零提交根因归类与终止原因观测。

低能力模型在 ReAct 会话中可能整场零受控提交(文本逃逸、提交被校验
打回、参数错误循环、读取死循环、轮次耗尽),外层空转重试又可能继承
失败现场,最终触发阶段中断。本模块在 reply 返回后扫描 AgentState 的
对话历史做根因归类,产出纯观测事件;不读取、不改变任何业务状态。

零提交会话的对话快照按根因分流:有提交尝试或实质阅读进展的会话
保留现场供重跑续接(开发 E2E 实测存在"读取→打回→修对提交"的跨轮
自愈路径);纯死循环/文本逃逸则不固化,避免重试条件逐次恶化。风险验证
调用方另行持久化已成功返回的内容项读取账本，以保证来源门禁不因少量
读取后的中断或重试而失效。
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from agentscope.message import ToolResultState
from agentscope.types import ReplyFinishedReason

# 零提交会话仍保留快照所需的最小不同来源读取数;低于该值视为无实质
# 进展(重复读少量来源或纯文本逃逸),不固化现场。
_PERSIST_MIN_DISTINCT_READ_SOURCES = 8

# 零提交根因到重跑引导的映射;只覆盖行为类根因,reply_error/interrupted
# 等非行为问题不引导。文案注入重跑的 workflow_message,用于矫正上一轮
# 的具体失败行为。
_RETRY_GUIDANCE = {
    "submission_rejected": (
        "上一轮的受控提交全部被业务校验打回。提交前必须先 read_section_text "
        "读取要引用的公告内容项；公司公告引用只填已返回的 entry_ref + item_no，"
        "quote、定位和指纹由系统生成，不要自行填写。数据库快照引用另填"
        "database_citations，并保留 source_id 与连续 quote。每条事实主张至少"
        "绑定一条 support 用途引用；建议先完整读取一个章节，再就单条主张提交。"
    ),
    "read_loop": (
        "上一轮反复浏览/读取同类资料、未做任何受控提交。"
        "本轮严格控制阅读广度:复用已有信息,每个方向最多补充读取两三个"
        "来源即形成判断,把时间留给提交动作。"
    ),
    "text_escape": (
        "上一轮以纯文本总结收尾,未做任何受控提交——纯文本回复不代表"
        "完成核查。本轮禁止只输出结论文字:每个对象必须通过受控提交工具"
        "(提交/完成/丢弃/跳过)给出处置结果后,核查才算完成。"
    ),
    "text_escape_early": (
        "上一轮几乎没有调用工具就以文字总结收尾。核查必须基于信息库原文:"
        "先读取资料,再通过受控提交工具给出处置结果,不得凭空下结论。"
    ),
    "tool_argument_errors": (
        "上一轮大量工具调用因参数构造错误而失败。调用工具前先核对其参数"
        "定义,尤其枚举取值与嵌套字段名;同类错误连续出现时改用更简单的"
        "参数组合重试,不要反复提交相同结构。"
    ),
    "exhausted_unclassified": (
        "上一轮未形成任何受控提交。本轮以完成处置为最高"
        "优先级:阅读从简,尽快对每个对象提交或说明跳过理由。"
    ),
}


def retry_guidance(cause: str | None) -> str | None:
    """返回零提交根因对应的重跑引导;无对应引导时返回 None。"""

    if cause is None:
        return None
    return _RETRY_GUIDANCE.get(cause)


# 零提交归类结果到人读描述的映射;cause 值同时作为观测 details 字段。
_CAUSE_LABELS = {
    "reply_error": "会话因错误终止",
    "interrupted": "会话被中断",
    "submission_rejected": "受控提交全部被业务校验打回",
    "tool_argument_errors": "过半工具调用以错误结束（疑似参数构造失败）",
    "read_loop": "轮次耗尽前大量重复同类工具调用（疑似读取/检索循环）",
    "exhausted_unclassified": "轮次预算耗尽",
    "text_escape_early": "几乎未调用工具即输出总结文本（文本逃逸）",
    "text_escape": "结束于纯文本回复而非受控提交（文本逃逸）",
    "unclassified": "无法归类",
}


@dataclass(frozen=True, slots=True)
class SessionDiagnostics:
    """一次会话终止诊断的归类结果。"""

    cause: str
    summary: str
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def should_persist_state(self) -> bool:
        """零提交会话是否应保留完整对话现场。

        有提交尝试(即使全被打回,已在逼近成功)或读取了足量不同
        来源(实质阅读进展)时保留对话现场,重跑可续接;否则视为死循环
        痕迹,不保留对话现场。内容项读取账本是否保存由调用方按实际
        成功读取另行决定。
        """

        return bool(
            self.details.get("submission_attempts")
            or self.details.get("distinct_read_sources", 0)
            >= _PERSIST_MIN_DISTINCT_READ_SOURCES
        )


def diagnose_session(
    reply: Any,
    state: Any,
    submission_tool_names: set[str],
) -> SessionDiagnostics:
    """归类一次零受控提交会话的失败根因。

    只依赖 reply 的 ``finished_reason`` 与 ``state.context`` 中的
    tool_call / tool_result 块;两者缺失(测试 fake 对象等)时按
    可得信息归类,不抛异常。
    """

    finished = _finished_reason(reply)
    stats = _scan_tool_history(state, submission_tool_names)
    cause = _classify(finished, stats)
    details: dict[str, Any] = {
        "cause": cause,
        "finished_reason": finished,
        **stats.as_details(),
    }
    return SessionDiagnostics(
        cause=cause,
        summary=_CAUSE_LABELS.get(cause, cause),
        details=details,
    )


def observe_session_outcome(
    reply: Any,
    state: Any,
    *,
    had_submissions: bool,
    submission_tool_names: set[str],
    agent_name: str,
    emit: Callable[..., None],
) -> SessionDiagnostics | None:
    """发出会话终止观测;零提交时返回诊断结果供快照决策。

    ``emit`` 为各阶段主 Agent 的观测回调,签名兼容
    ``(category, name, summary, details=None)``。非正常完成
    (轮次耗尽/中断/错误)即使有提交也单独可见,供诊断连续重跑。
    有提交时返回 None;零提交时返回归类结果,调用方据此决定是否
    固化 agent_reply 快照(``should_persist_state``)。
    """

    finished = _finished_reason(reply)
    if finished not in (None, ReplyFinishedReason.COMPLETED.value):
        emit(
            "agent",
            agent_name,
            (
                f"会话以 {finished} 终止，本轮未正常收尾"
                + ("；且零受控提交。" if not had_submissions else "。")
            ),
            {"finished_reason": finished, "had_submissions": had_submissions},
        )
    if had_submissions:
        return None
    diagnostics = diagnose_session(reply, state, submission_tool_names)
    if diagnostics.should_persist_state:
        outcome = "检测到提交尝试或实质阅读进展，保留会话现场供重跑续接。"
    else:
        outcome = "不固化 Agent 状态快照，重跑将自上一提交点或全新开始。"
    emit(
        "diagnostics",
        "zero_submission",
        f"零受控提交，疑似{_CAUSE_LABELS[diagnostics.cause]}；{outcome}",
        diagnostics.details,
    )
    return diagnostics


def _finished_reason(reply: Any) -> str | None:
    value = getattr(reply, "finished_reason", None)
    resolved = getattr(value, "value", value)
    return str(resolved) if resolved is not None else None


@dataclass(slots=True)
class _SessionStats:
    """从 AgentState.context 扫描得到的会话统计。"""

    cur_iter: int | None = None
    tool_calls_total: int = 0
    tool_results_total: int = 0
    tool_errors_total: int = 0
    submission_attempts: int = 0
    submission_rejections: int = 0
    max_repeat_per_tool: int = 0
    distinct_read_sources: int = 0

    def as_details(self) -> dict[str, Any]:
        return {
            "cur_iter": self.cur_iter,
            "tool_calls_total": self.tool_calls_total,
            "tool_results_total": self.tool_results_total,
            "tool_errors_total": self.tool_errors_total,
            "submission_attempts": self.submission_attempts,
            "submission_rejections": self.submission_rejections,
            "max_repeat_per_tool": self.max_repeat_per_tool,
            "distinct_read_sources": self.distinct_read_sources,
        }


def _scan_tool_history(
    state: Any,
    submission_tool_names: set[str],
) -> _SessionStats:
    stats = _SessionStats(
        cur_iter=getattr(
            getattr(state, "reply_context", None),
            "cur_iter",
            None,
        ),
    )
    call_counter: Counter[str] = Counter()
    read_sources: set[str] = set()
    for message in getattr(state, "context", None) or []:
        for block in _content_blocks(message, "tool_call"):
            name = str(getattr(block, "name", "") or "")
            if not name:
                continue
            stats.tool_calls_total += 1
            call_counter[name] += 1
            read_sources.update(_call_source_ids(block))
        for block in _content_blocks(message, "tool_result"):
            name = str(getattr(block, "name", "") or "")
            if not name:
                continue
            stats.tool_results_total += 1
            failed = _result_failed(block)
            if failed:
                stats.tool_errors_total += 1
            if name in submission_tool_names:
                stats.submission_attempts += 1
                if failed:
                    stats.submission_rejections += 1
    stats.max_repeat_per_tool = max(call_counter.values(), default=0)
    stats.distinct_read_sources = len(read_sources)
    return stats


def _call_source_ids(block: Any) -> tuple[str, ...]:
    """从工具调用参数提取单项或批量读取的来源标识。"""

    raw = getattr(block, "input", None)
    if not isinstance(raw, str):
        return ()
    try:
        arguments = json.loads(raw)
    except json.JSONDecodeError:
        return ()
    if not isinstance(arguments, dict):
        return ()
    source_ids: list[str] = []
    batch = arguments.get("entry_refs")
    if not isinstance(batch, list):
        # 兼容旧会话记录；新工具 schema 只会产生 entry_refs。
        batch = arguments.get("entry_ids")
    if isinstance(batch, list):
        source_ids.extend(
            value for value in batch
            if isinstance(value, str) and value
        )
    for key in ("entry_ref", "entry_id", "source_id"):
        value = arguments.get(key)
        if isinstance(value, str) and value:
            source_ids.append(value)
    return tuple(source_ids)


def _content_blocks(message: Any, block_type: str) -> list[Any]:
    getter = getattr(message, "get_content_blocks", None)
    if getter is None:
        return []
    try:
        return list(getter(block_type))
    except Exception:
        return []


def _result_failed(block: Any) -> bool:
    """只按工具结果的正式状态判断调用是否失败。"""

    # ToolResultBlock 以 use_enum_values 存储,state 可能是枚举或字符串。
    raw = getattr(block, "state", None)
    state = str(getattr(raw, "value", raw) or "")
    return state in {
        ToolResultState.ERROR.value,
        "failure",
        "failed",
        "denied",
        "interrupted",
    }

def _classify(
    finished: str | None,
    stats: _SessionStats,
) -> str:
    if finished == ReplyFinishedReason.ERROR.value:
        return "reply_error"
    if finished == ReplyFinishedReason.INTERRUPTED.value:
        return "interrupted"
    if stats.submission_attempts > 0 and stats.submission_rejections == stats.submission_attempts:
        return "submission_rejected"
    if (
        stats.tool_results_total >= 3
        and stats.tool_errors_total * 2 >= stats.tool_results_total
    ):
        return "tool_argument_errors"
    if finished == ReplyFinishedReason.EXCEED_MAX_ITERS.value:
        repeated_heavily = stats.max_repeat_per_tool >= 5
        worked_without_submitting = (
            stats.tool_calls_total >= 8 and stats.tool_errors_total == 0
        )
        if repeated_heavily or worked_without_submitting:
            return "read_loop"
        return "exhausted_unclassified"
    if stats.tool_calls_total <= 3:
        return "text_escape_early"
    return "text_escape"
