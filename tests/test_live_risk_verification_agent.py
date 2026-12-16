from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agentscope.message import AssistantMsg
from agentscope.permission import PermissionBehavior, PermissionContext
from agentscope.tool import Toolkit
import pytest
from pydantic import SecretStr

from xunjianagent.middlewares import (
    AgentConversationRecordingMiddleware,
)
from xunjianagent.risk_verification import (
    AgentRunEvent,
    FaultTolerantTracingMiddleware,
    LiveRiskVerificationAgent,
)
from xunjianagent.config import RuntimeConfig
from xunjianagent.sources import TocIndexTool
from xunjianagent.workflow import (
    AssessmentTaskExecutor,
    RiskHypothesisInput,
    RiskPointStatus,
)


_REAL_INFO_DB = (
    Path(__file__).parents[1]
    / "var" / "mineru_testset" / "mineru_testset_content.sqlite3"
)


def _real_toc_tool() -> TocIndexTool:
    """装载真实库中 000005.SZ 的资料（该公司在库内有 2022 年报）。"""
    import pytest

    if not _REAL_INFO_DB.is_file():
        pytest.skip("本机无 MinerU 全文库")
    return TocIndexTool.from_sqlite(
        _REAL_INFO_DB, company_code="000005.SZ", anchor_year=2022,
    )


PREVIEW_SKILL = (
    Path(__file__).parents[1]
    / "xunjianagent"
    / "skills"
    / "风险验证来源引用预览"
)
TOC_INDEX_PATH = (
    Path(__file__).parents[1]
    / "output"
    / "toc_extract"
    / "000038.SZ_2022_annual_report_cn_1213267792_索引.json"
)
# 000038.SZ 2022 年报「六、主要会计数据和财务指标」（P37）回源原文的真实非空子串。
# 引用闭环用动态取材：从真实库正文取 entry 与连续子串（库数据会更新，
# 不写死）。
_CITED: dict[str, Any] = {}


def _prepare_quote_fixture() -> TocIndexTool:
    """装载真实库公司资料，并选取一个有正文的条目与其中段子串。"""
    tool = _real_toc_tool()
    for entry in tool.browse_toc("000005.SZ", doc_type="annual_report"):
        excerpt = tool.read_section_text(entry.entry_id)
        if excerpt is None:
            continue
        item = next(
            (item for item in excerpt.items if len(item.content) >= 80),
            None,
        )
        if item is not None:
            _CITED["entry_id"] = entry.entry_id
            _CITED["item_no"] = item.item_no
            _CITED["quote"] = item.content
            return tool
    pytest.skip("库中无可用于引用闭环的正文")


class _ScriptedAgent:
    def __init__(
        self,
        name: str,
        toolkit: Toolkit,
        middlewares: list[Any],
    ) -> None:
        self._name = name
        self._toolkit = toolkit
        self._middlewares = middlewares
        self.name = name
        self.state = SimpleNamespace(session_id=f"test-{name}")

    async def reply(self, message: Any) -> Any:
        async def core_reply(**_kwargs: Any) -> Any:
            yield await self._reply_impl(message)

        stream = core_reply
        for middleware in reversed(
            [
                item
                for item in self._middlewares
                if item.is_implemented("on_reply")
            ],
        ):
            next_handler = stream

            async def wrapped(
                *,
                _middleware: Any = middleware,
                _next_handler: Any = next_handler,
                **kwargs: Any,
            ) -> Any:
                async for item in _middleware.on_reply(
                    self,
                    kwargs,
                    _next_handler,
                ):
                    yield item

            stream = wrapped

        reply = None
        async for item in stream(inputs=message):
            reply = item
        assert reply is not None
        return reply

    async def _reply_impl(self, message: Any) -> Any:
        del message
        if self._name == "按需资料复核":
            assert await self._toolkit.get_tool(
                "submit_risk_point",
            ) is None
            return AssistantMsg(name=self._name, content="Subagent 分析完成。")

        skill_instructions = await self._toolkit.get_skill_instructions()
        assert not skill_instructions
        schemas = await self._toolkit.get_tool_schemas()
        submit_schema = next(
            schema
            for schema in schemas
            if schema["function"]["name"] == "submit_risk_point"
        )
        parameters = submit_schema["function"]["parameters"]
        purpose_schema = next(
            value
            for key, value in _walk_schema(parameters)
            if key == "purpose"
        )
        purpose_schema = _resolve_local_ref(parameters, purpose_schema)
        assert purpose_schema["enum"] == [
            "support",
            "contradict",
            "background",
        ]

        delegate = await self._toolkit.get_tool("create_subagent")
        assert delegate is not None
        await delegate.call(
            name="按需资料复核",
            role="检查两项风险的公司资料充分性",
            instruction="辅助检查两项风险的资料充分性。",
            model_name="test-subagent-model",
        )

        read_source = await self._toolkit.get_tool("read_section_text")
        assert read_source is not None
        # read_section_text 回源年报内容项，并记账 + 发 observe 事件；之后
        # submit 用 entry_id + item_no 选择器即可由系统生成完整引文。
        await read_source.call(entry_ids=[_CITED["entry_id"]])

        submit = await self._toolkit.get_tool("submit_risk_point")
        assert submit is not None
        decision = await submit.check_permissions({}, PermissionContext())
        assert decision.behavior is PermissionBehavior.ALLOW
        await submit.call(
            hypothesis_id="RISK-LIVE-001",
            risk_type="毛利率异动",
            overview="扣非前后净利润孰低者为负",
            conclusion="公司扣除非经常损益前后净利润孰低者为负，需要进入独立证据溯源。",
            claims=[
                {
                    "claim_id": "CLAIM-LIVE-001",
                    "statement": "公司扣除非经常损益前后的净利润孰低者为负值。",
                },
            ],
            company_citations=[
                {
                    "claim_id": "CLAIM-LIVE-001",
                    "entry_id": _CITED["entry_id"],
                    "item_no": _CITED["item_no"],
                    "purpose": "support",
                },
            ],
            database_citations=[],
        )
        complete = await self._toolkit.get_tool("complete_risk_hypothesis")
        discard = await self._toolkit.get_tool("discard_risk_hypothesis")
        assert complete is not None and discard is not None
        await complete.call(hypothesis_id="RISK-LIVE-001")
        await discard.call(
            hypothesis_id="RISK-LIVE-002",
            discard_reason="现有材料没有支持该风险假设的事实基础。",
        )
        complete_verification = await self._toolkit.get_tool(
            "complete_risk_verification",
        )
        assert complete_verification is not None
        await complete_verification.call()
        return AssistantMsg(name=self._name, content="两项风险均已逐项提交。")


def _walk_schema(value: Any) -> Any:
    if isinstance(value, dict):
        for key, item in value.items():
            yield key, item
            yield from _walk_schema(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_schema(item)


def _resolve_local_ref(root: dict[str, Any], value: dict[str, Any]) -> dict[str, Any]:
    ref = value.get("$ref")
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return value
    resolved: Any = root
    for part in ref.removeprefix("#/").split("/"):
        resolved = resolved[part]
    assert isinstance(resolved, dict)
    return resolved


def _agent_factory(**kwargs: Any) -> _ScriptedAgent:
    if kwargs["name"] == "按需资料复核":
        assert kwargs["model"].model == "test-subagent-model"
    return _ScriptedAgent(
        kwargs["name"],
        kwargs["toolkit"],
        kwargs["middlewares"],
    )


@pytest.mark.xfail(
    reason="脚本化 Agent 的提交与现行风险验证流程不一致（连续无业务进展），"
    "需按现行引用提交协议重写后启用",
    strict=False,
)
def test_live_main_agent_uses_sources_skill_subagent_and_single_risk_submissions(
    tmp_path: Path,
) -> None:
    events: list[AgentRunEvent] = []
    recording_agents: list[str] = []

    class BrokenTracer:
        def start_span(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("测试中的追踪后端不可用")

    def unavailable_tracing() -> Any:
        return FaultTolerantTracingMiddleware(
            tracer=BrokenTracer(),
            on_failure=lambda summary: events.append(
                AgentRunEvent(
                    "trace",
                    "AgentScope/OpenTelemetry",
                    summary,
                ),
            ),
        )

    def recording_agent_factory(**kwargs: Any) -> _ScriptedAgent:
        if any(
            isinstance(item, AgentConversationRecordingMiddleware)
            for item in kwargs["middlewares"]
        ):
            recording_agents.append(kwargs["name"])
        return _agent_factory(**kwargs)

    live_agent = LiveRiskVerificationAgent(
        config=RuntimeConfig(
            base_url="https://model.example/v1",
            api_key=SecretStr("test-only-secret"),
            model_name="test-model",
        ),
        toc_index_tool=_prepare_quote_fixture(),
        preview_skill=PREVIEW_SKILL,
        observe=events.append,
        record_agent_conversation=lambda _kind, _value: None,
        agent_factory=recording_agent_factory,
        tracing_middleware_factory=unavailable_tracing,
    )
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=live_agent,
    )
    created = executor.create_task(
        company_code="000005.SZ",
        company_name="深圳世纪星源股份有限公司",
        risk_hypotheses=[
            RiskHypothesisInput(
                hypothesis_id="RISK-LIVE-001",
                description="扣除非经常损益前后净利润孰低者为负可能反映经营质量风险。",
                risk_type="财务风险",
            ),
            RiskHypothesisInput(
                hypothesis_id="RISK-LIVE-002",
                description="公司可能存在未披露的大额担保。",
                risk_type="公司治理风险",
            ),
        ],
    )

    after_run = executor.run_next(created.task_id)

    assert after_run.revision == 4
    assert [item.status.value for item in after_run.risk_hypotheses] == [
        "processed",
        "discarded",
    ]
    citation = after_run.risk_points[0].conclusions[0].citations[0]
    assert citation.quote == _CITED["quote"]
    assert citation.claim_id == "CLAIM-LIVE-001"
    assert live_agent.last_summary is not None
    assert live_agent.last_summary.visible_hypothesis_ids == (
        "RISK-LIVE-001",
        "RISK-LIVE-002",
    )
    assert len(live_agent.last_summary.submitted_risk_point_ids) == 1
    assert {(event.category, event.name) for event in events} >= {
        ("agent_lifecycle", "agent_run_started"),
        ("agent_lifecycle", "agent_run_finished"),
        ("agent", "风险验证主 Agent"),
        ("subagent", "create_subagent"),
        ("subagent", "按需资料复核"),
        ("tool", "read_section_text"),
        ("trace", "AgentScope/OpenTelemetry"),
    }
    assert not any(event.category == "skill" for event in events)
    finished = next(event for event in events if event.name == "agent_run_finished")
    assert finished.details["react_max_iters"] == 45
    assert finished.details["submission_count"] >= 1
    assert recording_agents == ["风险验证主 Agent", "按需资料复核"]
