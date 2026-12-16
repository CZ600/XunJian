# 询鉴前端

询鉴前端是面向上市公司风险研判的任务工作台，与本仓库中的 `XunJianAgent`
后端配套使用。用户可以创建风险研判任务、跟踪 Agent 工作流、核查风险结论与证据、
查看审计记录，并阅读或下载最终报告。

前端只负责交互和展示。任务状态、工作流阶段、风险结论、证据、审计记录和报告均以后端
API 返回的数据为准；SSE 事件流用于展示运行过程，不作为业务状态的权威来源。

## 主要功能

- 创建上市公司风险研判任务，并配置一个或多个风险假设；
- 查看进行中任务、状态统计和已归档任务；
- 启动、重试和协作式中断研判任务；
- 实时展示 Agent、模型、工具、Skill、Subagent、重试和错误等运行事件；
- 查看工作流阶段、风险结论、事实主张、来源引用和审计记录；
- 安全展示结构化报告与 Markdown 报告，并通过后端接口下载报告；
- SSE 断线重连、事件去重，以及任务状态的重新同步。

## 技术栈

- React 19
- TypeScript 6
- Vite 8
- React Router 7
- Tailwind CSS 4
- shadcn、Radix UI
- AgentScope React 组件
- pnpm

## 仓库结构

前后端位于同一个 Git 仓库：

```text
XunJianAgent/
├── front/                  # React 前端
│   ├── public/             # 静态资源
│   ├── src/
│   │   ├── api/            # API 客户端与任务接口
│   │   ├── components/     # 通用组件和询鉴业务组件
│   │   ├── hooks/          # 任务、报告和 SSE 状态逻辑
│   │   ├── pages/          # 页面
│   │   └── types/          # TypeScript DTO
│   ├── .env.example
│   ├── package.json
│   └── vite.config.ts
├── xunjianagent/           # Python 后端
├── tests/                  # 后端测试
└── pyproject.toml
```

`front/src` 中保留了部分 AgentScope 通用基础设施，但当前产品路由只开放询鉴业务页面。

## 环境要求

- Node.js：满足 `package.json` 中 Vite 8 等依赖的运行要求；
- pnpm；
- Python 3.12 和 `uv`，用于运行后端服务。

## 本地开发

### 1. 启动后端

在仓库根目录执行：

```powershell
Copy-Item .env.example .env
# 按需填写 .env 中的模型、数据库和数据目录配置

uv sync
uv run --env-file .env python -m xunjianagent.api
```

后端默认监听 `http://127.0.0.1:8000`：

- 健康检查：`http://127.0.0.1:8000/api/health`
- OpenAPI 文档：`http://127.0.0.1:8000/docs`

后端的完整配置和数据准备方式请参阅仓库根目录的 `README.md`。

### 2. 启动前端

打开另一个 PowerShell 窗口，在仓库根目录执行：

```powershell
Set-Location front
pnpm install --frozen-lockfile
pnpm dev
```

开发服务器默认通过 Vite 将 `/api` 请求代理到
`http://127.0.0.1:8000`，因此本地开发通常不需要配置额外的后端地址。

## 环境变量

如需覆盖默认 API 地址，先在 `front/` 下创建本地环境文件：

```powershell
Copy-Item .env.example .env.local
```

可用配置：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `VITE_API_BASE_URL` | 当前站点域名 | 后端 API 所在的完整源地址，例如 `http://127.0.0.1:8000` |

本地 `.env`、`.env.local` 及其他本地环境文件已被 Git 忽略，不要在前端环境变量中保存
模型密钥、访问令牌或其他服务端凭据。

## 页面路由

| 路由 | 功能 |
| --- | --- |
| `/assessment` | 任务总览、状态统计、搜索、归档和任务详情入口 |
| `/assessment/new` | 创建任务并编辑风险假设 |
| `/assessment/:taskId` | 查看任务详情、工作流、风险、证据、审计和实时事件 |
| `/assessment/:taskId/report` | 查看和下载任务报告 |
| `/assessment/archived` | 查看已归档任务 |
| `/assessment/archived/:taskId` | 查看已归档任务详情 |
| `/assessment/archived/:taskId/report` | 查看已归档任务报告 |

根路径和无法识别的路径会重定向到 `/assessment`。

## 数据流与接口

询鉴任务使用 `/api/assessment-tasks` 接口，主要数据流如下：

```text
React 页面
  → XunJianAgent REST API
  → AssessmentTaskExecutor
  → SQLite 持久化状态
  → AssessmentTaskView DTO
  → React 页面
```

任务事件通过基于 `fetch` 的 SSE 连接读取。前端支持发送 `Last-Event-ID`、
断线重连和事件去重；收到业务状态变化或终态事件后，会重新请求任务详情以校准页面状态。

主要代码位置：

- `src/api/assessmentTasks.ts`：任务、运行、归档、报告和 SSE 接口；
- `src/types/assessment.ts`：与后端 DTO 对应的 TypeScript 类型；
- `src/hooks/useAssessmentTasks.ts`：任务列表、创建和归档；
- `src/hooks/useAssessmentTask.ts`：任务详情、运行、重试和中断；
- `src/hooks/useAssessmentEvents.ts`：SSE 订阅、重连和事件去重；
- `src/hooks/useAssessmentReport.ts`：报告读取和下载；
- `src/pages/assessment/`：询鉴业务页面；
- `src/components/assessment/`：工作流、风险、证据、审计和报告组件。

## 安全边界

- 浏览器不直接读取 SQLite、服务器文件路径或 Python 模块；
- 报告通过受控 HTTP 接口读取和下载，不展示后端 `report_path`；
- Markdown 渲染不执行原始 HTML，外部链接仅允许 HTTP(S)；
- 模型密钥和服务端凭据只保存在后端；
- 前端不根据自然语言或运行事件自行推导任务状态、风险结论或证据状态。

## 质量检查

提交前在 `front/` 目录执行：

```powershell
pnpm lint
pnpm build
```

生产构建输出到 `front/dist/`。该目录和 `node_modules/` 均不会提交到 Git。

## 部署

执行生产构建：

```powershell
Set-Location front
pnpm install --frozen-lockfile
pnpm build
```

部署 `dist/` 时需要：

1. 为 React Router 配置 SPA fallback，使未知页面路径回退到 `index.html`；
2. 将同源 `/api` 反向代理到 XunJianAgent 后端，或在构建时设置
   `VITE_API_BASE_URL`；
3. 确保代理不会缓冲任务 SSE 响应。

更详细的架构边界和开发约定分别参阅 `CONTEXT.md` 与 `AGENTS.md`。
