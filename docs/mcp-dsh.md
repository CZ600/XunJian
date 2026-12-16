# 询鉴 MCP server：接入 dsh 指南

询鉴提供标准 MCP（Model Context Protocol）server（stdio transport），可在
dsh（DeepSeek Harness）会话中直接驱动研判工作流：创建任务 → 后台执行 →
轮询进度 → 取回 Markdown 报告。工作流本体（4 阶段 Agent、RAG、LightGBM、
状态库）原样运行，不经 HTTP、无需认证、不改前端。

## 前置条件

- Python >= 3.12，项目依赖已安装（`uv sync`）；`mcp` 依赖已随本功能引入。
- 模型配置就绪：项目根 `.env` 中的 `XUNJIAN_OPENAI_*` 与数据路径变量
  （MCP server 入口会自行加载 `.env`，行为与 `xunjian` CLI 一致）。
- dsh >= 0.2（`@deepseek-ai/dsh-mcp-client` 随基础 bundle 预装）。

## 快速开始（手动冒烟）

```sh
# 1. stdio 冒烟：MCP Inspector 或任意 MCP 客户端
uv run python -m xunjianagent.mcp_server

# 2. 安装为 console script 后也可用
uv run xunjian-mcp
```

进程无标准输出日志（协议占用 stdout），日志走 stderr。

## dsh 接入配置

写入 `~/.dsh/profiles/<profile>/cordis.patch.yml`（临时试用可用
`dsh web --patch <文件>`；patch 文件保存后热重载，无需重启 dsh）：

```yaml
- insert:
    - id: mcp-xunjian
      name: '@deepseek-ai/dsh-mcp-client'
      config:
        serverName: xunjian            # 工具命名空间 → mcp__xunjian__*
        transport: stdio
        command: '<项目根>/.venv/Scripts/python.exe'   # Linux 为 .venv/bin/python
        args: ['-m', 'xunjianagent.mcp_server']
        cwd: '<项目根>'
        toolCallTimeoutMs: 120000      # 默认 60s；get_status 等工具足够
```

要点：

- `command` 建议 venv python 的绝对路径（Windows 下避免 PATH 差异）。
- **不要**在 `config.env` 传模型密钥：dsh 拉起 stdio 子进程时会清洗名字含
  `KEY/PASSWORD/SECRET/TOKEN` 与 `DSH_*` 的环境变量；server 入口自行加载
  项目根 `.env`，密钥不经过 dsh 配置。
- dsh 启动即拉起本进程并列出全部工具（第一轮对话前就绪）；进程崩溃后
  dsh 自动重连（500ms 起指数退避，上限 30s，连续 10 次失败注销工具）。
  重模块（agentscope/torch）在后台线程预热，不阻塞工具列表。

## 工具清单

| 工具 | 作用 | 对应 REST 语义 |
|---|---|---|
| `create_assessment_task` | 创建研判任务（只入库，不执行）；`risk_hypotheses` 留空时由风险假设 Agent 自主生成 | `POST /api/assessment-tasks` |
| `start_assessment_run` | 后台执行（异步返回） | `POST .../{id}/run` |
| `get_assessment_status` | 阶段/运行状态/风险假设与风险点计数 | `GET .../{id}/status` |
| `get_assessment_report` | 已完成任务的 Markdown 报告摘要 | （Web UI 报告页） |
| `list_assessment_tasks` | 任务概要列表 | `GET /api/assessment-tasks` |
| `retry_assessment_task` | 恢复 retryable_failure / 重启遗留 running | `POST .../{id}/retry` |
| `interrupt_assessment_task` | 合作式中断，保留已提交进度 | `POST .../{id}/interrupt` |

会话内典型剧本（server instructions 已内置该引导）：

1. `create_assessment_task(company_code="600519", company_name="贵州茅台")`；
2. `start_assessment_run(task_id)`；
3. 以 30~120 秒间隔 `get_assessment_status(task_id)`，观察
   `workflow_phase` 依次经过 `risk_hypothesis → risk_verification →
   evidence_tracing → report_generation → completed`；
4. `get_assessment_report(task_id)` 获取 Markdown 报告并呈现。

## 使用约束

- **单实例**：同一状态库（`XUNJIAN_API_STATE_DATABASE`）同一时刻只应有一个
  服务进程在跑任务。请勿在 Web UI/CLI 正在运行任务时同时经 MCP server 启动
  同一任务（SQLite 事务保证状态不损坏，但会出现运行资源竞争）。
- 与 Web UI **共享任务数据**：任一侧创建的任务在另一侧可见；"运行中"的
  进程内快照只归属启动它的进程。状态工具在 `run 为空且业务态 running` 时
  会返回提示（另一进程运行或本进程重启遗留），可用 retry 恢复。
- 自进化每日总结调度不在本进程运行（归 Web 服务进程所有）。

## 故障排查

- **dsh 里看不到工具**：检查 patch 文件位置与 `serverName` 正则
  （`[A-Za-z0-9_-]{1,32}`）；`failOnStartupError` 默认 false，首连失败时
  dsh 仍会启动并进入重试循环，可临时设为 true 暴露启动错误。
- **工具调用报"资源不存在"**：`cwd` 与 `XUNJIAN_API_STATE_DATABASE` 指向
  的状态库不是同一个。
- **首次工具调用偏慢**：运行时装配含 agentscope/torch 导入（约 10 秒级，
  视机器而定）；dsh 工具默认超时 60s，必要时调大 `toolCallTimeoutMs`。
- **手动排查**：`uv run python -c "from xunjianagent.mcp_server import ..."`
  或直接用 MCP Inspector 连 `python -m xunjianagent.mcp_server`。

## 已验证

- `tests/test_mcp_server_handlers.py`：工具语义（创建/启动/状态/中断/
  重启遗留提示/重试/报告渲染），假 runner + 临时状态库。
- `tests/test_mcp_server_stdio.py`：真实子进程 stdio 握手
  （initialize → tools/list → tools/call），即 dsh 接入路径。
- dsh 侧真实联调（P0-4）：在装好 dsh 的机器上执行上述配置，会话中创建并
  跑完一个真实研判任务、报告回流。
