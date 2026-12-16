# 询鉴 React 前端开发指南

## 开发前必读

本文件适用于 `XunJianFrontend/` 及其全部子目录。开始开发前必须同时阅读
`CONTEXT.md`。

系统只有一个业务后端：`../XunJianAgent/`。本地
`../agentscope-main/agentscope-main/` 是 AgentScope 源码与 React 示例的复用
基线，不作为必须独立启动的第二套业务后端，也不得成为询鉴业务状态的数据源。

询鉴 SQLite 和后端返回的 `AssessmentTaskView` 是任务状态的唯一权威来源。前端不得
直接读取 SQLite、服务器文件路径或 Python 模块，也不得从自然语言回复或运行事件
推导工作流阶段、风险结论、证据状态和审计状态。

## 技术栈与复用边界

统一使用 React、TypeScript、Vite、React Router、pnpm，以及现有 AgentScope
React 示例中的 Tailwind、shadcn、布局、主题和组件体系。不得重新引入 Vue、
Pinia、Vue Router、`.vue` 文件或 Vue 构建插件。

`@agentscope-ai/agentscope` 固定使用项目当前锁定版本。优先复用：

- 消息、内容块、`AgentEvent` 和 `appendEvent`；
- `fetch + ReadableStream` 的 SSE 消费方式；
- 消息气泡、工具调用、错误、人工确认和运行状态组件；
- API 客户端、Hooks、路由、主题和国际化组织方式。

不得直接把 AgentScope 示例的 `/agent`、`/sessions`、`/chat`、凭据或 Workspace
接口当作询鉴业务接口。只有后端正式提供兼容接口时，前端才能调用。

## 目录约定

询鉴代码按以下职责组织：

- `src/api/assessmentTasks.ts`：任务 REST、运行、中断、报告接口；
- `src/types/assessment.ts`：后端 API DTO 对应的 TypeScript 类型；
- `src/hooks/useAssessmentTasks.ts`：任务列表与创建；
- `src/hooks/useAssessmentTask.ts`：任务详情与刷新；
- `src/hooks/useAssessmentEvents.ts`：SSE、重连与完成后刷新；
- `src/pages/assessment/`：列表、创建、详情、报告页面；
- `src/components/assessment/`：步骤、风险、证据、结论、审计和运行动态组件。

组件使用 `PascalCase.tsx`，Hooks 使用 `useXxx.ts`，普通变量和函数使用
`camelCase`。接口响应必须有明确类型，不使用无约束的 `any`。用户可见文案、注释
和项目文档使用简体中文。

## 必须遵守的数据流

```text
React 页面
  → XunJianAgent REST API
  → AssessmentTaskExecutor
  → SQLite 权威状态
  → AssessmentTaskView DTO
  → React 页面
```

SSE 只用于实时展示 Agent、模型、工具、Skill、Subagent、提交、重试和错误过程：

```text
启动页面：先 GET 任务详情，再连接 SSE
SSE 断线：重连后重新 GET 任务详情
阶段/任务完成：重新 GET 任务详情
```

事件流不能替代持久化任务详情。前端不得自行模拟已经成功的业务状态变更。

## 实施顺序

1. 等待并对齐 `XunJianAgent` FastAPI 的正式 DTO 和 OpenAPI。
2. 先打通创建任务、任务列表、任务详情的最小闭环。
3. 再接入后台运行、状态查询、重试和任务级 SSE。
4. 中断接口稳定后再实现中断按钮及状态反馈。
5. 按“列表 → 创建 → 详情 → 报告”顺序开发业务页面。
6. 最后处理认证、权限、Markdown 安全、异常恢复和端到端测试。

不要在后端接口和 DTO 未固定前大规模制作依赖假数据的页面。允许使用测试 fixture
做自动化测试，但 fixture 不能成为生产页面的数据源。

## 质量与安全

- 报告通过受控 HTTP 接口读取和下载，不展示 `report_path`；
- Markdown 必须经过安全渲染，禁止执行不可信 HTML；
- 模型密钥只保存在后端，浏览器和前端环境变量不得保存密钥；
- 不提交 `node_modules/`、`dist/`、`.env`、访问令牌和本地日志；
- 每个阶段至少执行类型检查、lint、生产构建和关键流程测试。

常用命令：

```powershell
cd E:\post_doc\Agent_front\XunJianFrontend
pnpm.cmd install
pnpm.cmd dev
pnpm.cmd lint
pnpm.cmd build
```
