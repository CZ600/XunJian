"""开发 E2E 的无颜色终端观察。"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from threading import Event, Thread
from time import monotonic
from typing import Any, TextIO

from xunjianagent.dev.run_log import sanitize_for_run


_PHASE_LABELS = {
    "risk_hypothesis": "风险假设",
    "risk-hypothesis": "风险假设",
    "risk_verification": "风险验证",
    "risk-verification": "风险验证",
    "evidence_tracing": "证据溯源",
    "evidence-tracing": "证据溯源",
    "report_generation": "报告生成",
    "report-generation": "报告生成",
    "completed": "已完成",
    "all": "完整工作流",
}
@dataclass(slots=True)
class _Call:
    tool_name: str
    skill_name: str | None = None
    subagent_name: str | None = None


class _Spinner:
    def __init__(self, output: TextIO, enabled: bool) -> None:
        self._output = output
        self._enabled = enabled
        self._stop = Event()
        self._thread: Thread | None = None
        self._label = ""
        self._started = 0.0

    def start(self, label: str) -> None:
        if not self._enabled:
            return
        self.stop()
        self._label = label
        self._started = monotonic()
        self._stop.clear()
        self._thread = Thread(target=self._animate, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self._enabled or self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=0.2)
        self._output.write("\r\x1b[2K")
        self._output.flush()
        self._thread = None

    def _animate(self) -> None:
        frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
        index = 0
        while not self._stop.wait(0.1):
            elapsed = int(monotonic() - self._started)
            self._output.write(
                f"\r{frames[index % len(frames)]} {self._label}  {elapsed // 60:02d}:{elapsed % 60:02d}",
            )
            self._output.flush()
            index += 1


class DevelopmentTerminal:
    """把统一事件流投影为适合代码 Agent 阅读的终端文本。"""

    def __init__(
        self,
        *,
        output: TextIO | None = None,
        transcript: TextIO | None = None,
        interactive: bool | None = None,
        secrets: tuple[str, ...] = (),
    ) -> None:
        self._output = output or sys.stdout
        self._transcript = transcript
        self._secrets = secrets
        enabled = self._output.isatty() if interactive is None else interactive
        self._spinner = _Spinner(self._output, enabled)
        self._calls: dict[tuple[int, int], _Call] = {}
        self._agents: dict[int, tuple[str, float, bool]] = {}
        self._pending_report: dict[str, Any] | None = None
        self._pending_transition: dict[str, Any] | None = None
        self._named_subagents: dict[str, float] = {}
        self._explicit_agent_runs: dict[str, tuple[str, int, float, int]] = {}

    def print(self, text: str = "") -> None:
        self._spinner.stop()
        sanitized = str(sanitize_for_run(text, self._secrets))
        print(sanitized, file=self._output, flush=True)
        if self._transcript is not None:
            print(sanitized, file=self._transcript, flush=True)

    def handle_event(self, event: dict[str, Any]) -> None:
        event_type = str(event.get("type", ""))
        details = event.get("details", {})
        if not isinstance(details, dict):
            return
        if event.get("category") == "subagent":
            self._handle_subagent_event(details)
            return
        if event.get("category") == "diagnostics":
            self.print(f"[诊断] {details.get('summary', '')}")
            return
        if event_type == "agent_run_started":
            self._explicit_agent_run_started(details)
            return
        if event_type == "agent_run_finished":
            self._explicit_agent_run_finished(details)
            return
        if event_type == "agent.model_call.input":
            self._agent_started(details.get("agent"))
            self._spinner.start("Agent 正在响应")
            return
        if event_type in {"agent.model_call.output", "agent.model_call.error"}:
            self._spinner.stop()
            return
        if event_type == "agent.tool_call.input":
            self._tool_started(details)
            return
        if event_type in {"agent.tool_call.output", "agent.tool_call.error"}:
            self._tool_finished(details, event_type, event.get("sequence"))
            return
        if event_type == "workflow_stage_started":
            self.flush_transition()
            phase = str(details.get("phase") or details.get("stage") or "")
            attempt = int(details.get("phase_attempt") or 1)
            self.print(f"[阶段执行 #{attempt} 开始] {_phase_label(phase)}")
            return
        if event_type == "workflow_stage_finished":
            self._stage_finished(details)
            return
        if event_type == "workflow_phase_changed":
            self._pending_transition = details
            return
        if event_type == "report_completed":
            self.finish_agents(failed=False)
            self._pending_report = details
            return
        if event_type in {
            "retryable_failure_retried",
            "interrupted_execution_retried",
            "idle_step_retried",
            "agent_retry_scheduled",
            "agent_retry_exhausted",
        }:
            self.print(
                f"[重试] {event.get('summary') or details.get('summary', '')}",
            )
            return
        if "prefetch_" in event_type:
            self._print_prefetch(event_type, details)

    def finish_agents(self, *, failed: bool, reason: str = "") -> None:
        self._spinner.stop()
        for run_id, (name, attempt, started, react_max) in list(
            self._explicit_agent_runs.items(),
        ):
            outcome = "失败" if failed else "结束"
            suffix = f"  {reason}" if failed and reason else ""
            self.print(
                f"[Agent 执行 #{attempt} {outcome}] {name}  "
                f"ReAct ?/{react_max}  {monotonic() - started:.2f}s{suffix}",
            )
            self._explicit_agent_runs.pop(run_id, None)
        for instance, (name, started, subagent) in list(self._agents.items()):
            elapsed = monotonic() - started
            kind = "Subagent" if subagent else "Agent"
            outcome = "失败" if failed else "结束"
            suffix = f"  {reason}" if failed and reason else ""
            self.print(f"[{kind} {outcome}] {name}  {elapsed:.2f}s{suffix}")
            self._agents.pop(instance, None)

    def flush_transition(self) -> None:
        """在阶段 Agent 真正返回后输出先前已经提交的业务阶段转换。"""

        if self._pending_transition is None:
            return
        details = self._pending_transition
        self._pending_transition = None
        from_phase = str(details.get("from", ""))
        self.print(
            f"[阶段转换] {_phase_label(from_phase)}"
            f" → {_phase_label(str(details.get('to', '')))}",
        )
        if from_phase == "report_generation" and self._pending_report is not None:
            self._print_report(self._pending_report)
            self._pending_report = None

    def _agent_started(self, value: Any) -> None:
        if not isinstance(value, dict):
            return
        instance = int(value.get("instance") or 0)
        if instance in self._agents:
            return
        name = str(value.get("name") or "未知 Agent")
        if any(active[0] == name for active in self._explicit_agent_runs.values()):
            return
        # 子 Agent 的真实身份来自正式运行时的 subagent 观测事件。
        subagent = name in self._named_subagents
        if not subagent:
            self._finish_matching(subagents=False, failed=False)
        started = self._named_subagents.get(name, monotonic())
        self._agents[instance] = (name, started, subagent)
        if subagent:
            return
        kind = "Subagent" if subagent else "Agent"
        self.print(f"[{kind} 开始] {name}")

    def _tool_started(self, details: dict[str, Any]) -> None:
        agent: dict[str, Any] = (
            details["agent"] if isinstance(details.get("agent"), dict) else {}
        )
        instance = int(agent.get("instance") or 0)
        call = int(details.get("call") or 0)
        data: dict[str, Any] = (
            details["data"] if isinstance(details.get("data"), dict) else {}
        )
        tool_call: dict[str, Any] = (
            data["tool_call"] if isinstance(data.get("tool_call"), dict) else {}
        )
        name = str(tool_call.get("name") or "unknown")
        arguments = _parse_arguments(tool_call.get("input"))
        skill_name = _skill_name(arguments) if name.casefold() == "skill" else None
        subagent_name = (
            str(arguments.get("name") or "").strip()
            if name == "create_subagent"
            else None
        )
        self._calls[(instance, call)] = _Call(name, skill_name, subagent_name)
        if name == "create_subagent":
            return
        self._spinner.start(name)

    def _tool_finished(
        self,
        details: dict[str, Any],
        event_type: str,
        sequence: Any,
    ) -> None:
        self._spinner.stop()
        agent: dict[str, Any] = (
            details["agent"] if isinstance(details.get("agent"), dict) else {}
        )
        instance = int(agent.get("instance") or 0)
        call_number = int(details.get("call") or 0)
        call = self._calls.pop((instance, call_number), _Call("unknown"))
        if call.tool_name == "create_subagent":
            failed = (
                str(details.get("status") or "unknown") == "failure"
                or event_type.endswith(".error")
            )
            reason = _failure_reason(details.get("data"))[:100] if failed else ""
            if call.subagent_name:
                self._finish_named_subagent(
                    call.subagent_name,
                    failed=failed,
                    reason=reason,
                )
            return
        status = str(details.get("status") or "unknown")
        if call.tool_name.casefold() == "skill":
            skill = call.skill_name or "未知 Skill"
            if status == "success":
                self.print(f"[Skill] 已加载 {skill}")
            else:
                reason = _failure_reason(details.get("data"))[:100]
                self.print(f"[Skill] 加载失败 {skill} {reason}".rstrip())
            return
        duration = float(details.get("duration_seconds") or 0.0)
        prefix = ""
        agent_name = str(agent.get("name") or "")
        active = self._agents.get(instance)
        if active is not None and active[2]:
            prefix = f"{agent_name} / "
        if status == "success":
            # 默认终端只保留方向性的业务进展。成功工具调用数量已汇总在
            # Agent 执行结束事件中，无需逐条刷屏；失败仍保留以便定位。
            return
        elif status == "failure" or event_type.endswith(".error"):
            reason = _failure_reason(details.get("data"))[:100]
            failure_label = (
                f"工具失败 #{sequence}"
                if isinstance(sequence, int) and not isinstance(sequence, bool)
                else "工具失败"
            )
            self.print(
                f"[{failure_label}] {prefix}{call.tool_name}  "
                f"{duration:.2f}s  {reason}".rstrip(),
            )
        else:
            self.print(
                f"[工具完成，状态未知] {prefix}{call.tool_name}  {duration:.2f}s",
            )

    def _print_prefetch(self, event_type: str, details: dict[str, Any]) -> None:
        duration = float(details.get("duration_seconds") or 0.0)
        if event_type == "lgbm_prefetch_done" or event_type == "quantitative_prefetch_done":
            probability = details.get("probability")
            value = f"  概率 {float(probability):.2f}" if probability is not None else ""
            self.print(f"[量化预测] 完成{value}  {duration:.2f}s")
        elif event_type == "industry_prefetch_done":
            industry = str(details.get("industry_name") or "未知行业")
            self.print(f"[行业识别] {industry}  {duration:.2f}s")
        elif event_type == "industry_benchmark_prefetch_done":
            industry = str(details.get("industry_name") or "未知行业")
            company_n = int(details.get("company_n") or 0)
            metric_count = int(details.get("metric_count") or 0)
            self.print(
                f"[行业基准] {industry}  公司 {company_n} 家  "
                f"指标 {metric_count} 项  {duration:.2f}s",
            )
        elif event_type.startswith(("lgbm_", "quantitative_")):
            reason = str(details.get("summary") or details.get("reason") or "不可用")
            self.print(f"[量化预测] 不可用  {reason[:100]}  {duration:.2f}s")

    def _explicit_agent_run_started(self, details: dict[str, Any]) -> None:
        run_id = str(details.get("agent_run_id") or "")
        if not run_id:
            return
        name = str(details.get("agent_name") or "未知 Agent")
        attempt = int(details.get("run_attempt") or 1)
        react_max = int(details.get("react_max_iters") or 0)
        self._explicit_agent_runs[run_id] = (
            name,
            attempt,
            monotonic(),
            react_max,
        )
        self.print(
            f"[Agent 执行 #{attempt} 开始] {name}  ReAct 预算 {react_max}",
        )

    def _explicit_agent_run_finished(self, details: dict[str, Any]) -> None:
        run_id = str(details.get("agent_run_id") or "")
        active = self._explicit_agent_runs.pop(run_id, None)
        name = str(details.get("agent_name") or (active[0] if active else "未知 Agent"))
        attempt = int(details.get("run_attempt") or (active[1] if active else 1))
        used = details.get("react_iters_used")
        used_text = str(int(used)) if isinstance(used, (int, float)) else "?"
        react_max = int(
            details.get("react_max_iters")
            or (active[3] if active else 0),
        )
        reason = _finished_reason_label(str(details.get("finished_reason") or ""))
        submissions = int(details.get("submission_count") or 0)
        duration = float(details.get("duration_seconds") or 0.0)
        self.print(
            f"[Agent 执行 #{attempt} 结束] {name}  ReAct {used_text}/{react_max}  "
            f"退出 {reason}  提交 {submissions}  {duration:.2f}s",
        )

    def _stage_finished(self, details: dict[str, Any]) -> None:
        phase = str(details.get("phase") or "")
        attempt = int(details.get("phase_attempt") or 1)
        status = "正常完成" if details.get("status") == "completed" else "执行失败"
        duration = float(details.get("duration_seconds") or 0.0)
        self.print(
            f"[阶段执行 #{attempt} 结束] {_phase_label(phase)}  "
            f"{status}  {duration:.2f}s",
        )

    def _print_report(self, details: dict[str, Any]) -> None:
        del details
        self.print("[阶段完成] 报告生成")

    def _handle_subagent_event(self, details: dict[str, Any]) -> None:
        name = str(details.get("name") or "未知 Subagent")
        summary = str(details.get("summary") or "")
        if "开始" in summary:
            if name not in self._named_subagents:
                self._named_subagents[name] = monotonic()
                self.print(f"[Subagent 开始] {name}")
            return
        if "返回" in summary or "结束" in summary:
            self._finish_named_subagent(name, failed=False)

    def _finish_named_subagent(
        self,
        name: str,
        *,
        failed: bool,
        reason: str = "",
    ) -> None:
        started = self._named_subagents.pop(name, None)
        for instance, (agent_name, agent_started, is_subagent) in list(self._agents.items()):
            if is_subagent and agent_name == name:
                started = started or agent_started
                self._agents.pop(instance, None)
        if started is None:
            return
        outcome = "失败" if failed else "结束"
        suffix = f"  {reason}" if failed and reason else ""
        self.print(f"[Subagent {outcome}] {name}  {monotonic() - started:.2f}s{suffix}")

    def _finish_matching(self, *, subagents: bool, failed: bool) -> None:
        for instance, (name, started, is_subagent) in list(self._agents.items()):
            if is_subagent != subagents:
                continue
            elapsed = monotonic() - started
            kind = "Subagent" if is_subagent else "Agent"
            outcome = "失败" if failed else "结束"
            self.print(f"[{kind} {outcome}] {name}  {elapsed:.2f}s")
            self._agents.pop(instance, None)


def _phase_label(value: str) -> str:
    return _PHASE_LABELS.get(value, value or "未知阶段")


def _finished_reason_label(value: str) -> str:
    return {
        "completed": "正常完成",
        "exceed_max_iters": "轮次耗尽",
        "interrupted": "被中断",
        "error": "异常",
    }.get(value, value or "未知")


def _parse_arguments(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _skill_name(arguments: dict[str, Any]) -> str | None:
    for key in ("name", "skill", "skill_name"):
        value = arguments.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _failure_reason(value: Any) -> str:
    if isinstance(value, BaseException):
        return str(value)
    if isinstance(value, dict):
        direct = value.get("message") or value.get("error_message")
        if direct:
            return str(direct)
        for block in value.get("content", []):
            if isinstance(block, dict) and block.get("text"):
                return str(block["text"])
    return str(value or "未知错误").replace("\r", " ").replace("\n", " ")
