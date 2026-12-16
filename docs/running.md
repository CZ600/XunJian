# 询鉴运行说明

本文面向需要把「询鉴」跑起来的使用者和运维人员，覆盖从准备配置、启动服务、
登录使用到停止重启、故障排查的完整流程。软件本身的接口细节与打包构建分别在
[api.md](api.md) 和 [deployment.md](deployment.md) 中展开，本文只保留运行所需的最小集。

## 1. 软件简介

询鉴（XunJianAgent）是上市公司监管问询的前瞻研判智能体：针对一家上市公司，
基于其公告材料自动生成风险假设，经 **风险假设 → 风险验证 → 证据溯源 → 报告生成**
四个阶段的 Agent 研判，最终产出一份可在线阅读、可下载的 Markdown 研判报告。
系统为单进程 Web 服务：FastAPI 后端承载 API 与 Agent 执行，前端为 React SPA，
由同一服务托管，浏览器访问即可使用。

## 2. 运行形态与选择

| 形态 | 适用场景 | 章节入口 |
| --- | --- | --- |
| 源码运行（`uv`） | 开发调试、二次开发 | [第 5.1 节](#51-源码运行) |
| Windows 便携版（`xunjian.exe`） | 演示、无开发环境的 Windows 机器 | [第 5.2 节](#52-windows-便携版) |
| Linux 服务器（`uv` / Docker） | 服务器部署 | [第 5.3 节](#53-linux-服务器与-docker) |

## 3. 运行环境要求

- **外部模型服务（必需）**：一个 OpenAI 兼容协议的大模型 API（推荐 DeepSeek
  官方服务），需提供 Base URL、API Key 和模型名。
- **向量化（RAG 案例检索用）**：默认使用本地 `BAAI/bge-base-zh-v1.5` 模型
  （首次使用自动下载，国内网络可先设置 `HF_ENDPOINT=https://hf-mirror.com`），
  可用 `XUNJIAN_RAG_MODEL_PATH` 指向本地模型目录；配置
  `XUNJIAN_EMBEDDING_BASE_URL` 与 `XUNJIAN_EMBEDDING_API_KEY` 时改走远程向量化服务。
  **索引与向量模型必须同源，不可混用其他向量模型。**
- **数据资源（自主研判必需）**：仓库随附示例数据——公司信息库
  `var/mineru_testset/mineru_testset_content.sqlite3`（10 家示例公司，约 19 MB）
  与历史案例库 `results.sqlite3`，克隆后即可运行完整研判。RAG 案例索引
  `var/case-index/` 体积较大，不随仓库分发：缺失时案例检索自动回退为分类浏览；
  需要语义检索时按 README 构建索引。
- **硬件**：无 GPU 要求；内存 ≥ 4 GiB，磁盘除程序外预留约 5 GiB 运行数据。
- **源码运行**：Python 3.12 + [uv](https://docs.astral.sh/uv/)；前端分离
  开发另需 Node.js 与 pnpm。Windows 便携版无任何本地环境要求。

## 4. 配置（.env）

服务启动时自动读取**项目根目录**（便携版为 `xunjian.exe` 同级目录）的 `.env`。
最小配置只需三项模型参数：

| 变量 | 必填 | 说明 |
| --- | --- | --- |
| `XUNJIAN_OPENAI_BASE_URL` | 是 | OpenAI 兼容端点，如 `https://api.deepseek.com/v1` |
| `XUNJIAN_OPENAI_API_KEY` | 是 | 模型 API Key（`_2`/`_3`… 可配多 Key 池） |
| `XUNJIAN_MODEL_NAME` | 是 | 实际调用的模型名 |
| `XUNJIAN_EMBEDDING_BASE_URL` / `XUNJIAN_EMBEDDING_API_KEY` | 否 | 可选的远程向量化端点与 Key（须同设）；不设置时使用本地模型 |
| `XUNJIAN_API_HOST` / `XUNJIAN_API_PORT` | 否 | 监听地址与端口，默认 `127.0.0.1:8000`；对外服务改 `0.0.0.0` |
| `XUNJIAN_AUTH_INITIAL_PASSWORD` | 否 | 内置账号初始密码，默认 `Xunjian@2026`，仅首次建号生效 |
| `XUNJIAN_LOG_LEVEL` | 否 | 日志级别，默认 `INFO` |

完整的模型超时、重试、限流、Key 池与存储路径变量见 `.env.example` 注释和
[api.md](api.md#环境变量)。`.env` 中相对路径一律以项目根为基准，与启动时
所在目录无关。

> 注意：便携版使用打包自带的 `.env.example`（只有模型地址、Key 和模型名处于
> 启用状态），不要把项目根目录的开发版 `.env.example` 复制过去。

## 5. 启动

### 5.1 源码运行

在项目根目录执行：

```powershell
Copy-Item .env.example .env    # 首次运行；按第 4 节填写模型配置
uv sync                        # 按锁文件安装依赖
uv run python server.py        # 启动（自动加载根目录 .env）
```

`server.py` 是一体化入口：同时提供 API、Agent 研判与前端页面（优先托管
`web/`，缺失时回退 `front/dist`），并在端口被占时自动向后尝试（8000 → 9000）。
启动成功标志：控制台打印 `服务地址：http://127.0.0.1:8000`。

前后端分离开发时改用两个终端：

```powershell
# 终端一：仅 API（此入口不会自动读 .env，须 --env-file）
uv run --env-file .env python -m xunjianagent.api

# 终端二：前端开发服务器（Vite 把 /api 代理到 127.0.0.1:8000）
Set-Location front
pnpm install --frozen-lockfile
pnpm dev
```

### 5.2 Windows 便携版

分发的是整个 `dist/xunjian/`（或精简版解压后的）目录，不是单个 exe：

1. 全量版：将目录内 `.env.example` 复制为 `.env` 并填写三项模型配置；
   精简直携版（`tar.xz`）会在包内生成已填写打包机模型配置的 `.env`，
   解压后开箱即用（包内含真实密钥，请勿公开分发压缩包）。
2. 双击 `xunjian.exe`，保留控制台窗口（关闭窗口即停止服务），程序会自动
   打开默认浏览器；端口 8000 被占时自动改用 8001、8002……直至 9000。

### 5.3 Linux 服务器与 Docker

```bash
cd xunjianagent-project-root
uv sync --frozen --no-dev
uv run python server.py        # .env 预填后直接启动
```

对外监听需在 `.env` 中设 `XUNJIAN_API_HOST=0.0.0.0`。也提供 Dockerfile：
先在 `front/` 执行 `pnpm build` 并把 `dist/` 复制为项目根的 `web/`，再执行
`docker build -t xunjian:1.0 .`；RAG 案例索引可在运行时挂载到 `/app/var/case-index`。

## 6. 登录

浏览器打开服务地址后先进登录页。系统内置账号 `admin`，初始密码由
`XUNJIAN_AUTH_INITIAL_PASSWORD` 决定，默认 `Xunjian@2026`（仅服务首次创建
账号时生效）。**首次登录后请立即通过页面右上角"修改密码"更换**；修改后其余
设备的会话自动失效。

管理员可在服务外重置密码（会注销该用户全部会话）：

```powershell
uv run python -m xunjianagent.api.auth_admin list
uv run python -m xunjianagent.api.auth_admin reset-password admin
```

## 7. 基本使用流程

1. **创建任务**：工作台「创建研判任务」，填写公司代码与名称（如
   `000036.SZ`；下拉列表为示例公司信息库中的 10 家公司）。不指定风险时，任务从风险假设阶段开始，由 Agent 读取公司
   信息库自主提出待验证风险。
2. **启动运行**：任务详情页启动后，页面通过 SSE 实时展示 Agent、模型、工具
   等运行事件；任务依次推进风险假设 → 风险验证 → 证据溯源 → 报告生成。
   一次完整研判的模型调用量在几十次对话量级，请耐心等待阶段推进。
3. **过程干预**：支持合作式中断（须填原因，在安全点停止、已提交的风险进度
   不回滚）与从中断/失败处重试；已完成任务可软归档（保留全部数据，仅从
   默认列表隐藏）。
4. **查看结果**：研判完成后在任务报告页在线阅读或下载 Markdown 报告，含
   风险结论、事实主张、来源引用与综合研判。

页面路由与前端功能详见 [front/README.md](../front/README.md)。

## 8. 数据、日志与备份

| 内容 | 源码运行默认路径 | 便携版路径 |
| --- | --- | --- |
| 任务状态库（风险、结论、审计、报告记录） | `var/workflow-state.sqlite3` | `data/workflow-state.sqlite3` |
| 用户与会话库 | `var/auth.sqlite3` | `data/auth.sqlite3` |
| 自进化库 | `var/evolution.sqlite3` | `data/evolution.sqlite3` |
| 研判报告 | `reports/` | `data/reports/` |
| Agent 对话 / 运行追踪日志 | `logs/agent-conversations/`、`logs/trace-events/` | `data/logs/…` |
| 公司全文库、案例库、RAG 索引（只读资源） | `var/mineru_testset/…`、`results.sqlite3`、`var/case-index/` | `data/company-info/…`、包内随附 |

重启或升级程序时，保留上述可写数据（便携版即整个 `data/` 目录）即可延续
账号、任务历史与报告。构建产物不要当作唯一的长期数据副本。

## 9. 停止与重启

- 停止：源码运行在控制台按 `Ctrl+C`；便携版直接关闭控制台窗口。
- 重启影响：任务、风险进度、结论、审计与报告均在 SQLite 中持久保存；但
  **排队/运行中的执行与 SSE 事件缓冲是进程内状态，重启会丢失**——重启前
  建议先中断运行中的任务，重启后对其调用「重试」即可从已有业务进度继续。

## 10. 常见问题

| 现象 | 处理 |
| --- | --- |
| 启动报端口被占用 | 服务会自动改用 8001-9000 中的可用端口，控制台会打印实际地址；仍失败说明 8000-9000 全被占用，用 `XUNJIAN_API_PORT` 换端口 |
| 启动任务返回 HTTP 503 | 全局配置检查未通过：依次确认 `.env` 三项模型变量、公司全文库路径 `XUNJIAN_API_COMPANY_INFO_DB` 与历史案例库 `XUNJIAN_API_CASE_DATABASE` 是否有效 |
| 模型调用报 Key 未配置 / 连接失败 | 检查 `XUNJIAN_OPENAI_BASE_URL`、`XUNJIAN_OPENAI_API_KEY`、`XUNJIAN_MODEL_NAME`；其余启动期错误看服务控制台输出 |
| 精简包案例检索失败 | 精简版裁掉了本地向量化链，`.env` 必须保留可用的 `XUNJIAN_EMBEDDING_BASE_URL`/`API_KEY`，且向量模型须与索引同源 |
| 忘记密码 | 用第 6 节 `auth_admin reset-password` 重置 |
| 相对路径不生效 | `.env` 相对路径一律以项目根（便携版以 exe 所在目录）为基准，与启动命令所在目录无关 |

## 11. 相关文档

- [api.md](api.md)：接口清单、认证机制、全部环境变量
- [architecture.md](architecture.md)：架构与各阶段 Agent 职责
- [deployment.md](deployment.md)：Windows 便携版（全量 / 精简）打包
- [front/README.md](../front/README.md)：前端功能、路由与开发说明
