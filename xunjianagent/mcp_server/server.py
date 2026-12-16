"""询鉴 MCP server 的 FastMCP 装配与进程入口。

工具注册只依赖轻量模块（FastMCP + workflow 类型），握手立即完成；
运行时经 ``LazyRuntime`` 延迟装配，重依赖导入发生在后台预热线程。
"""

from __future__ import annotations

import atexit
import logging
import sys
from typing import Annotated, Any, Callable, Literal

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from xunjianagent.mcp_server import handlers
from xunjianagent.mcp_server.runtime import LazyRuntime, load_dotenv

logger = logging.getLogger(__name__)

#: 并入 dsh 系统提示的使用引导（MCP server instructions）。
INSTRUCTIONS = """询鉴（上市公司监管问询前瞻研判）工具集。典型使用顺序：
1. create_assessment_task 创建研判任务：company_code 传 6 位证券代码；risk_hypotheses 留空时由风险假设 Agent 依据公司公告库自主生成（需要库内有该公司资料）。
2. start_assessment_run 启动后台执行；研判通常需要数分钟到数十分钟。
3. 期间用 get_assessment_status 轮询进度（建议 30~120 秒一次），workflow_phase 依次经过 risk_hypothesis → risk_verification → evidence_tracing → report_generation → completed。
4. 完成后用 get_assessment_report 获取 Markdown 研判报告并呈现给用户。
失败（retryable_failure）用 retry_assessment_task 恢复；需要停止时用 interrupt_assessment_task（合作式中断，保留已提交进度）；任务列表用 list_assessment_tasks。"""


def build_server(get_runtime: Callable[[], Any]) -> FastMCP:
    """注册全部工具；``get_runtime`` 在每次工具调用时解析运行时。"""

    server = FastMCP("xunjian", instructions=INSTRUCTIONS)

    @server.tool()
    def create_assessment_task(
        company_code: Annotated[str, Field(description="6 位证券代码，如 600519")],
        company_name: Annotated[str, Field(description="公司简称，如 贵州茅台")],
        risk_hypotheses: Annotated[
            list[dict[str, str]] | None,
            Field(
                description=(
                    "预设风险假设列表（可选），每项含 hypothesis_id 与 "
                    "description；留空则由风险假设 Agent 自主生成"
                ),
            ),
        ] = None,
        benchmark_report_type: Literal["年报", "一季报", "半年报", "三季报"] = "年报",
        benchmark_year: Annotated[
            int | None,
            Field(description="基准披露年（如 2025）；缺省时由文档信息库解析最新一期", ge=2000, le=2100),
        ] = None,
    ) -> dict[str, Any]:
        """创建一个上市公司监管问询研判任务（只入库，不执行）。"""

        return handlers.create_assessment_task(
            get_runtime(),
            company_code=company_code,
            company_name=company_name,
            risk_hypotheses=risk_hypotheses,
            benchmark_report_type=benchmark_report_type,
            benchmark_year=benchmark_year,
        )

    @server.tool()
    def start_assessment_run(
        task_id: Annotated[str, Field(description="create_assessment_task 返回的任务 ID")],
    ) -> dict[str, Any]:
        """启动研判任务的后台执行（异步返回，随后用状态工具轮询）。"""

        return handlers.start_assessment_run(get_runtime(), task_id)

    @server.tool()
    def get_assessment_status(
        task_id: Annotated[str, Field(description="任务 ID")],
    ) -> dict[str, Any]:
        """查询研判任务进度：阶段、运行状态、风险假设/风险点计数。"""

        return handlers.get_assessment_status(get_runtime(), task_id)

    @server.tool()
    def get_assessment_report(
        task_id: Annotated[str, Field(description="任务 ID")],
    ) -> str:
        """获取已完成任务的 Markdown 研判报告（综合研判+定量评估+风险点结论）。"""

        return handlers.get_assessment_report(get_runtime(), task_id)

    @server.tool()
    def list_assessment_tasks(
        archived: Annotated[bool, Field(description="是否列出已归档任务")] = False,
    ) -> dict[str, Any]:
        """列出研判任务概要（默认任务工作台，不含已归档）。"""

        return handlers.list_assessment_tasks(get_runtime(), archived=archived)

    @server.tool()
    def retry_assessment_task(
        task_id: Annotated[str, Field(description="任务 ID")],
    ) -> dict[str, Any]:
        """重试失败（retryable_failure）或进程重启遗留（running）的任务。"""

        return handlers.retry_assessment_task(get_runtime(), task_id)

    @server.tool()
    def interrupt_assessment_task(
        task_id: Annotated[str, Field(description="任务 ID")],
        reason: Annotated[str, Field(description="中断原因（写入审计记录）")] = "由 dsh 会话发起的研判任务中断",
    ) -> dict[str, Any]:
        """合作式中断运行中的研判任务，保留已提交进度。"""

        return handlers.interrupt_assessment_task(get_runtime(), task_id, reason=reason)

    return server


def main() -> None:
    """MCP server 入口：加载 .env → 后台预热运行时 → stdio 服务。"""

    # 协议走 stdout，日志一律落 stderr。
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    load_dotenv()
    runtime = LazyRuntime()
    runtime.warm_up()
    atexit.register(runtime.shutdown)
    build_server(runtime.get).run(transport="stdio")
