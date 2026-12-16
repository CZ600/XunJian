# API 服务

询鉴是一个单进程 FastAPI 应用，作为前端（`front/`）的唯一后端入口，也承载
Agent 研判主线的后台执行。本文档介绍本地启动、接口概览、认证与相关环境变量。

## 启动

首次运行前复制并填写环境配置：

```powershell
Copy-Item .env.example .env
```

使用 `uv` 加载 `.env` 并启动服务：

```powershell
uv sync
uv run --env-file .env python -m xunjianagent.api
```

默认地址：

- 健康检查：`http://127.0.0.1:8000/api/health`
- OpenAPI：`http://127.0.0.1:8000/docs`

服务启动时只初始化工作流 SQLite，不连接模型端点；健康检查响应中的
`model_configured` 表示模型环境变量是否齐全。完整的接口清单以 OpenAPI 文档为准。

## 任务接口

任务 REST 前缀为 `/api/assessment-tasks`，主要端点：

```text
POST /api/assessment-tasks                      创建研判任务
GET  /api/assessment-tasks                      列出任务
GET  /api/assessment-tasks/{task_id}            任务详情
POST /api/assessment-tasks/{task_id}/archive    软归档任务
POST /api/assessment-tasks/{task_id}/run        后台执行
POST /api/assessment-tasks/{task_id}/retry      恢复失败/中断任务
POST /api/assessment-tasks/{task_id}/interrupt  合作式中断
GET  /api/assessment-tasks/{task_id}/status     运行状态
GET  /api/assessment-tasks/{task_id}/events     SSE 事件流
GET  /api/assessment-tasks/{task_id}/report     读取报告
GET  /api/assessment-tasks/{task_id}/report/download  下载报告
```

创建任务示例：

```json
{
  "company_code": "000036.SZ",
  "company_name": "华联控股股份有限公司",
  "risks": []
}
```

`risks` 为空或省略时，任务从“风险假设”阶段开始，由风险假设 Agent 读取公司信息库
并自主提交待验证风险；保留非空 `risks` 可兼容手工指定风险的调用方。

列出与详情接口只返回 `report_available`，不暴露服务器本地的报告路径。后台运行在
同一应用内调用正式的 `AssessmentTaskExecutor`，不单独启动另一套 AgentScope 服务。

`run` 和 `retry` 成功时立即返回 HTTP 202，由 API 进程内后台管理器执行
`run_to_completion()`。同一任务在当前进程内只允许一个排队中或运行中的执行。
后台运行记录当前是进程内状态，服务重启后会丢失；任务、已提交风险进度、结论、
审计和报告仍保存在 SQLite。真实执行开始排队前会检查模型配置、公司信息库索引目录
和历史案例库；全局配置不足时 `/run` 返回 HTTP 503。

### 归档

`archive` 对任务执行软归档：保留风险、结论、证据、审计和报告，只从默认任务列表
隐藏。排队中、运行中或正在中断的任务不能归档；归档后的任务详情仍可通过任务 ID
读取。

### 中断与恢复

`interrupt` 必须提交非空原因：

```json
{
  "reason": "用户要求暂停并复核输入材料。"
}
```

中断采用合作式取消，不强杀工作线程。排队任务不会进入 Runner；运行中任务在工作流
阶段、业务提交、模型返回和报告落盘等安全点停止。已经成功提交的风险进度不会回滚，
SQLite 将任务记录为 `retryable_failure` 并写入中断审计。当前模型使用非流式调用，
因此正在进行的一次模型请求需要先返回，之后才会在最近安全点响应中断。等运行状态
进入 `interrupted` 后可调用 `retry` 从现有业务进度继续。

### 报告

报告读取与下载接口只允许访问 `XUNJIAN_API_REPORTS_DIRECTORY` 内的 UTF-8 Markdown
文件，并限制单份报告不超过 5 MiB。接口不会返回本地路径；下载响应使用固定的安全
文件名，并设置 `no-store`、`nosniff` 和限制性 CSP。报告尚未生成时返回 HTTP 409。

### SSE 事件

`events` 是任务级 SSE 接口。每个事件的数据都包含 `event_id`、`task_id`、`run_id`、
`sequence`、`timestamp`、`type` 和 `data`。事件包括运行生命周期
（`run.queued`、`run.started`、`run.interrupt_requested`、`run.interrupted`、
`run.succeeded`、`run.failed`）、业务状态（`business.risk_changed`、
`business.phase_changed`、`business.report_completed`）与运行观察
（`runtime.observation`）。

浏览器重连时发送 `Last-Event-ID` 即可回放该序号之后仍在内存缓冲中的事件。每个
任务默认保留最近 512 条事件，事件和运行记录会在 API 进程重启后丢失。终态事件发出
后 SSE 连接结束。SSE 只负责实时体验；断线、重连或收到终态事件后，前端必须重新
读取任务详情，以 SQLite 中的任务视图校准最终状态。

## Skill 库

只读浏览风险验证阶段内置的核查 Skill（`xunjianagent/skills/`）。Skill 与验证组
的绑定关系由后端静态决定（见 `RISK_VERIFICATION_GROUPS`），本组接口不改变 Agent
挂载行为。

```text
GET /api/skills                  Skill 库列表（元数据 + 未绑定 Skill 的验证组）
GET /api/skills/{skill_name}     单个 Skill 详情（SKILL.md 正文 + references 全文）
```

列表条目包含名称、界面显示名（`agents/openai.yaml` 的 `display_name`，缺省回退
验证组名）、描述、绑定验证组、覆盖的一级风险类型与 `references/` 指导文件名
清单；`groups_without_skill` 列出未绑定 Skill 的验证组（如「其他重大风险」）。
详情在此基础上返回 SKILL.md 正文与各指导文件全文（Markdown）。

`skill_name` 即 Skill 目录名（小写字母/数字/连字符）；未知或非法名称返回 404。
两个接口均要求登录。

## 认证与用户

除健康检查和认证接口外，全部 API 都要求登录。认证使用 Bearer 会话令牌：
`POST /api/auth/login` 用用户名和密码换取令牌，后续请求携带
`Authorization: Bearer <token>`。

```text
POST /api/auth/login           用户名密码登录，返回会话令牌
POST /api/auth/logout          注销当前会话
GET  /api/auth/me              读取当前登录用户
GET  /api/auth/users           列出全部用户（不含口令材料）
PUT  /api/auth/me/password     修改本人密码，注销本人其余会话
```

密码使用 scrypt 加盐哈希存储，数据库中不保存明文；会话令牌只保存 SHA-256 摘要，
有效期默认 7 天（`XUNJIAN_AUTH_SESSION_TTL_HOURS`）。登录失败统一返回 401 与
相同提示文案，不区分用户名或密码错误。

服务首次启动时会幂等初始化内置账号 `admin`，初始口令由
`XUNJIAN_AUTH_INITIAL_PASSWORD` 指定（默认 `Xunjian@2026`）；已修改过密码的用户
不会重置。用户与会话存放在独立的 `var/auth.sqlite3`
（`XUNJIAN_API_AUTH_DATABASE`），与工作流状态库互不影响。建议各用户首次登录后
立即通过修改密码接口更换口令。

服务器管理员可在 API 进程外管理账号（重置密码会注销该用户全部会话）：

```powershell
uv run python -m xunjianagent.api.auth_admin list
uv run python -m xunjianagent.api.auth_admin add zhangsan
uv run python -m xunjianagent.api.auth_admin reset-password zhangsan
```

## 环境变量

数据库和报告目录的相对路径统一以项目根目录为基准，不受启动命令当前目录影响。

### 模型与运行

| 变量 | 默认 | 含义 |
| --- | --- | --- |
| `XUNJIAN_OPENAI_BASE_URL` | - | OpenAI 兼容端点 |
| `XUNJIAN_OPENAI_API_KEY` | - | API 密钥（`_2`/`_3`… 可加池，上限 `_32`） |
| `XUNJIAN_MODEL_NAME` | - | 模型名 |
| `XUNJIAN_MODEL_TIMEOUT` | `60` | 单次模型调用超时（秒） |
| `XUNJIAN_MODEL_MAX_RETRIES` | `3` | 模型层可重试异常重试次数 |
| `XUNJIAN_MODEL_RETRY_DELAY` | `1.0` | 模型层重试间隔（秒） |
| `XUNJIAN_AGENT_MAX_IDLE_ATTEMPTS` | `3` | 主 Agent 连续无业务进展的恢复次数 |
| `XUNJIAN_MODEL_RATE_LIMIT_RPM` | `0` | 单 key 每分钟请求数限流（0 不限） |
| `XUNJIAN_MODEL_RATE_LIMIT_TPM` | `0` | 单 key 每分钟 token 数限流（0 不限） |
| `XUNJIAN_MODEL_KEY_RPM` | `0` | key 池：单 key 服务商 RPM 额度 |
| `XUNJIAN_MODEL_KEY_TPM` | `0` | key 池：单 key 服务商 TPM 额度 |
| `XUNJIAN_MODEL_KEY_LANES` | `1` | key 池：共享池并行路数（每路额度=额度÷路数） |
| `XUNJIAN_MODEL_429_DEFERRAL_SECONDS` | `60` | key 池：429 对该 key 的惩罚时长（秒） |
| `XUNJIAN_RISK_VERIFICATION_PARALLEL` | `false` | 风险验证阶段开启并行主 Agent |
| `XUNJIAN_LOG_LEVEL` | `INFO` | 运行日志级别 |

限流按“进程内单 key”语义生效（60 秒滑动窗口）。key 池模式下，每次模型调用从池中
轮换选 key；命中 429 的 key 被惩罚并立即换用池内其他 key 重试；每 key 额度按共享
池路数均分，保证单 key 跨进程总量不超额度。

### API 与存储

| 变量 | 默认 | 含义 |
| --- | --- | --- |
| `XUNJIAN_API_HOST` | `127.0.0.1` | 监听地址 |
| `XUNJIAN_API_PORT` | `8000` | 监听端口 |
| `XUNJIAN_API_STATE_DATABASE` | `var/workflow-state.sqlite3` | 工作流状态库 |
| `XUNJIAN_API_REPORTS_DIRECTORY` | `reports` | 报告目录 |
| `XUNJIAN_API_CASE_DATABASE` | `results.sqlite3` | 历史案例库 |
| `XUNJIAN_API_COMPANY_INFO_DB` | `var/mineru_testset/mineru_testset_content.sqlite3` | 公司信息库（MinerU 全文库） |
| `XUNJIAN_API_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | 允许的前端来源 |
| `XUNJIAN_API_AUTH_DATABASE` | `var/auth.sqlite3` | 用户与会话库 |
| `XUNJIAN_AGENT_CONVERSATION_LOG_DIRECTORY` | `logs/agent-conversations` | Agent 对话记录目录 |
| `XUNJIAN_TRACE_EVENT_LOG_DIRECTORY` | `logs/trace-events` | 运行追踪目录 |
| `XUNJIAN_API_EVOLUTION_DATABASE` | `var/evolution.sqlite3` | 自进化库 |
| `XUNJIAN_API_EVOLUTION_DAILY_SUMMARY` | `true` | 每日自动总结 |

### 认证

| 变量 | 默认 | 含义 |
| --- | --- | --- |
| `XUNJIAN_AUTH_SESSION_TTL_HOURS` | `168` | 会话有效期（小时） |
| `XUNJIAN_AUTH_INITIAL_PASSWORD` | `Xunjian@2026` | 内置账号初始口令（长度 8-128） |
