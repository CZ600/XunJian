"""按 agent 分桶累加大模型 token 与调用次数的轻量计数器。

设计要点
========

- **不采集、只聚合**：原始 ``usage`` 已经由 ``AgentConversationRecordingMiddleware``
  随 ``model_call.output`` 事件送进 sink 管道。本计数器作为 ``TeeSink`` 的并联
  分支，复用同一份事件流，零额外 SDK 拦截。
- **双管道接入**：token/错误经 sink 管道（``__call__``），重试信号经 observe
  管道（``observe``）。``TeeObserve`` 把 observe 回调分流给 collector，与
  ``TeeSink`` 对 sink 的分流对称。
- **显式阶段**：工作流执行器在进入阶段时通过 ``set_workflow_phase`` 注入当前
  阶段；指标落库使用该上下文，不从 Agent 显示名称反推阶段。
- **容错对齐**：与 ``JsonlConversationLogSink`` / ``AgentConversationRecordingMiddleware``
  约定一致，任何解析异常都静默吞掉，绝不反向中断业务执行。
"""

from __future__ import annotations

from threading import Lock
from typing import Any
from urllib.parse import urlparse

from xunjianagent.runtime_observation import RuntimeObservation

#: agent 名缺失时的占位桶名，保证未携带 agent 元数据的事件也能被统计到。
_UNKNOWN_AGENT = "<unknown>"
#: executor 层级重试信号的归属名（工作流层级，不属单个 agent）。
_EXECUTOR_AGENT = "<executor>"
#: 任务级失败的归属名（系统层级，由 run_manager 注入）。
_TASK_AGENT = "<task>"
#: 事件 record 中各字段的缺省值，缺失字段视为 0 而非报错。
_USAGE_FIELD_MAP = {
    "input_tokens": "input_tokens",
    "output_tokens": "output_tokens",
    "cache_creation_input_tokens": "cache_creation_tokens",
    "cache_input_tokens": "cache_read_tokens",
}
#: observe retry 信号 name → reason_type 映射。
#: executor 三类重试 name 是事件名，映射到 reason_type 并归到 ``<executor>`` 桶。
#: agent 内重试 name 直接是 agent 名（如"报告生成 Agent"），不在表中，
#: 走默认分支 reason_type="agent_retry"，agent 名取自 name 本身。
_RETRY_NAME_MAP: dict[str, tuple[str, str]] = {
    # 仅保留旧日志的读取兼容性；当前执行器不再发出该阶段空转事件。
    "idle_step_retried": ("phase_idle_retry", _EXECUTOR_AGENT),
    "interrupted_execution_retried": ("interrupted_retry", _EXECUTOR_AGENT),
    "retryable_failure_retried": ("retryable_failure_retry", _EXECUTOR_AGENT),
}


class LlmMetricsCollector:
    """累加 ``model_call.output`` 事件的 token 与调用次数，按 agent 分桶。

    线程安全：与 sink 在中间件线程中被调用，但落盘读取（``snapshot``）可能来
    自执行线程，故内部用锁保护累积字典。
    """

    def __init__(self, env_label: str) -> None:
        self._env_label = env_label
        # agent_name -> 指标字典
        self._buckets: dict[str, dict[str, float]] = {}
        # agent_name -> 显式注入的工作流阶段
        self._workflow_phases: dict[str, str] = {}
        self._active_workflow_phase: str | None = None
        # (agent_name, reason_type) -> {occurrence, last_detail}
        self._retries: dict[tuple[str, str], dict[str, Any]] = {}
        self._lock = Lock()

    def set_workflow_phase(self, workflow_phase: Any) -> None:
        """设置后续模型事件所属的工作流阶段。

        阶段由执行器从权威任务状态显式注入，不能从 Agent 的展示名称推断。
        传入 ``None`` 可清除当前阶段（主要用于测试或执行边界外调用）。
        """

        value = getattr(workflow_phase, "value", workflow_phase)
        normalized = str(value).strip() if value is not None else ""
        with self._lock:
            self._active_workflow_phase = normalized or None

    def __call__(self, kind: str, value: Any) -> None:
        """Sink 协议：处理 ``model_call.output``（token）与 ``model_call.error``。

        Args:
            kind: 事件类型，由 ``AgentConversationRecordingMiddleware._emit`` 传入。
            value: ``{"agent": {"name": ...}, "value": <model result|error>}`` 结构。
        """

        try:
            if kind == "model_call.output":
                self._handle_model_output(value)
            elif kind == "model_call.error":
                self._handle_model_error(value)
            # 其他 kind（input/tool_call.*）不关心。
        except Exception:
            # 容错对齐：聚合失败绝不影响业务执行。
            return

    def observe(self, observation: RuntimeObservation) -> None:
        """Observe 管道入口：仅处理 ``category == "retry"`` 的重试信号。

        供 ``TeeObserve`` 调用。executor 三类重试（name 在 ``_RETRY_NAME_MAP``）
        归到 ``<executor>`` 桶；agent 内重试（name 是 agent 名）走默认分支。
        """

        if observation.category != "retry":
            return
        try:
            mapped = _RETRY_NAME_MAP.get(observation.name)
            if mapped is not None:
                reason_type, agent_name = mapped
            elif observation.name in {
                "agent_retry_scheduled",
                "agent_retry_exhausted",
            }:
                agent_name = str(
                    observation.details.get("agent_name")
                    or _UNKNOWN_AGENT,
                )
                reason_type = observation.name.removeprefix("agent_retry_")
            else:
                # agent 内重试：name 直接是 agent 名（如"报告生成 Agent"）。
                reason_type = "agent_retry"
                agent_name = observation.name or _UNKNOWN_AGENT
            self._record_retry(agent_name, reason_type, observation.summary)
        except Exception:
            return

    def record_task_failure(
        self,
        error_type: str,
        *,
        agent_name: str = _TASK_AGENT,
    ) -> None:
        """供运行管理层注入任务级失败（阶段/任务最终失败）。

        与 observe/sink 两路独立：task_failure 是系统级失败信号，不经过中间件，
        故由 ``LiveAssessmentRunner.run()`` 的 except 分支显式调用。
        """

        self._record_retry(agent_name, "task_failure", error_type)

    def snapshot(self) -> dict[str, dict[str, float]]:
        """返回当前 token 累积值的浅拷贝；调用方修改不影响内部状态。"""

        with self._lock:
            return {
                agent: dict(metrics) for agent, metrics in self._buckets.items()
            }

    @property
    def workflow_phases(self) -> dict[str, str]:
        """返回模型指标桶对应的显式工作流阶段。"""

        with self._lock:
            return dict(self._workflow_phases)

    def retry_snapshot(self) -> list[dict[str, Any]]:
        """返回重试/错误记录列表，每项形如::

            {"agent_name": ..., "reason_type": ..., "occurrence": int,
             "last_detail": str}
        """

        with self._lock:
            return [
                {
                    "agent_name": agent,
                    "reason_type": reason_type,
                    "occurrence": bucket["occurrence"],
                    "last_detail": bucket["last_detail"],
                }
                for (agent, reason_type), bucket in self._retries.items()
            ]

    @property
    def env_label(self) -> str:
        return self._env_label

    def _handle_model_output(self, value: Any) -> None:
        """从 model_call.output 的 value.usage 累加 token。"""

        record_agent = value.get("agent") if isinstance(value, dict) else None
        agent_name = (
            record_agent.get("name") if isinstance(record_agent, dict) else None
        ) or _UNKNOWN_AGENT
        result = value.get("value") if isinstance(value, dict) else None
        usage = result.get("usage") if isinstance(result, dict) else None
        if not isinstance(usage, dict):
            # 模型返回未带 usage（如部分流式或异常路径），只计调用次数。
            model_seconds = 0.0
            token_fields: dict[str, float] = {}
        else:
            model_seconds = _coerce_float(usage.get("time"))
            token_fields = {
                target: _coerce_float(usage.get(source))
                for source, target in _USAGE_FIELD_MAP.items()
            }
        explicit_phase = (
            value.get("workflow_phase")
            if isinstance(value, dict)
            else None
        )
        normalized_explicit_phase = (
            str(getattr(explicit_phase, "value", explicit_phase)).strip()
            if explicit_phase is not None
            else ""
        )
        with self._lock:
            workflow_phase = (
                normalized_explicit_phase or self._active_workflow_phase
            )
        self._accumulate(
            agent_name,
            calls=1,
            model_seconds=model_seconds,
            workflow_phase=workflow_phase,
            **token_fields,
        )

    def _handle_model_error(self, value: Any) -> None:
        """从 model_call.error 提取异常类型，记为 model_call_error。"""

        record_agent = value.get("agent") if isinstance(value, dict) else None
        agent_name = (
            record_agent.get("name") if isinstance(record_agent, dict) else None
        ) or _UNKNOWN_AGENT
        error_payload = value.get("value") if isinstance(value, dict) else None
        # error 经 _to_json_value 序列化为 {"type": ..., "message": ..., "arguments": ...}
        error_type = ""
        if isinstance(error_payload, dict):
            error_type = str(
                error_payload.get("type") or error_payload.get("message") or "",
            )
        self._record_retry(agent_name, "model_call_error", error_type)

    def _record_retry(
        self,
        agent_name: str,
        reason_type: str,
        detail: str,
    ) -> None:
        with self._lock:
            key = (agent_name, reason_type)
            bucket = self._retries.setdefault(
                key,
                {"occurrence": 0, "last_detail": ""},
            )
            bucket["occurrence"] += 1
            bucket["last_detail"] = detail

    def _accumulate(
        self,
        agent_name: str,
        *,
        calls: int,
        model_seconds: float,
        workflow_phase: str | None = None,
        input_tokens: float = 0.0,
        output_tokens: float = 0.0,
        cache_creation_tokens: float = 0.0,
        cache_read_tokens: float = 0.0,
    ) -> None:
        with self._lock:
            bucket = self._buckets.setdefault(agent_name, _new_bucket())
            if workflow_phase is not None:
                self._workflow_phases[agent_name] = workflow_phase
            bucket["model_calls"] += calls
            bucket["model_seconds"] += model_seconds
            bucket["input_tokens"] += input_tokens
            bucket["output_tokens"] += output_tokens
            bucket["cache_creation_tokens"] += cache_creation_tokens
            bucket["cache_read_tokens"] += cache_read_tokens


def _new_bucket() -> dict[str, float]:
    """新建一个归零的指标桶。"""

    return {
        "model_calls": 0,
        "input_tokens": 0.0,
        "output_tokens": 0.0,
        "cache_creation_tokens": 0.0,
        "cache_read_tokens": 0.0,
        "model_seconds": 0.0,
    }


def _coerce_float(value: Any) -> float:
    """把 usage 中的值安全转为 float；None/非法值视为 0。"""

    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def derive_env_label(base_url: str, model_name: str) -> str:
    """从 base_url + model_name 派生环境标识，便于跨环境对比。

    规则：取 base_url 的 host（去 ``www.`` 前缀，取末两段域名），与 model_name
    用 ``/`` 拼接。示例：
        ``https://open.bigmodel.cn/api/paas/v4`` + ``glm-4-flash``
        → ``bigmodel.cn/glm-4-flash``
        ``https://your-endpoint.example/v1`` + ``deepseek-v4-flash``
        → ``example/deepseek-v4-flash``

    同一模型的不同部署（本地 vs 线上）天然区分；同一部署换模型也区分。
    base_url 无法解析时回落到原串，确保始终有非空标签。
    """

    host = _extract_host(base_url) or base_url.strip() or "unknown"
    model = (model_name or "").strip() or "unknown-model"
    return f"{host}/{model}"


def _extract_host(base_url: str) -> str:
    """从 base_url 提取 host，去 ``www.`` 前缀并取末两段域名。"""

    if not base_url:
        return ""
    parsed = urlparse(base_url.strip())
    host = parsed.hostname or ""
    if host.startswith("www."):
        host = host[4:]
    # 取末两段：open.bigmodel.cn -> bigmodel.cn；单段/两段保持原样。
    parts = host.rsplit(".", 2)
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return host
