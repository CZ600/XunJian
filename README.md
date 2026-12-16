<p align="center">
  <img src="docs/images/banner-zh.png" alt="询鉴：上市公司监管问询前瞻研判智能体" />
</p>

<p align="center">
  <a href="README.en.md">English</a> · 简体中文
</p>

<p align="center">Python · FastAPI · AgentScope · LightGBM · React · SQLite</p>

询鉴读取一家上市公司的定期报告，研判它在披露后收到监管问询函的可能性，并生成一份可以逐条核对的研判报告。LightGBM 量化模型先给出问询概率，四个阶段的 Agent 依次完成核查与取证，最后融合成综合风险等级。

![研判报告](docs/images/ui-report.png)

## 工作方式

![四阶段研判工作流](docs/images/workflow-zh.png)

| 阶段 | 做什么 | 产出 |
| --- | --- | --- |
| 风险假设 | 通读公司概况与行业位置，结合风险目录、行业基准和问询概率，提出核查方向 | 带来源引用的风险假设 |
| 风险验证 | 逐条核对年报原文，比对核查规范 | 风险点，以及支撑每条结论的事实主张 |
| 证据溯源 | 独立复核事实主张与推理链，检索历史相似问询案例 | 采信的风险点与相似案例 |
| 报告生成 | 把量化概率与风险信号融合定级 | 综合风险等级与研判报告 |

结论进入下一阶段之前，先被拆成一条条可以独立核验的事实主张，每条主张都绑定年报原文。以对示例公司华联控股的一次完整研判为例：6 项风险假设收敛为 10 个风险点，背后是 52 条事实主张、123 处标注了章节和页码的原文引用，以及 37 个历史相似案例。

## 界面

<p align="center">
  <img src="docs/images/ui-console.png" width="49%" alt="任务控制台" />
  <img src="docs/images/ui-new-task.png" width="49%" alt="新建研判任务" />
</p>
<p align="center"><sub>任务控制台 · 新建研判任务</sub></p>

![风险假设与风险点](docs/images/ui-risks.png)

![证据溯源](docs/images/ui-evidence.png)

每个风险点都可以展开，查看核验判定、事实主张和对应的原文引用。

## 核心优势

**判得准。** 在 400 份定期报告的同模型对照中，询鉴的判定准确率为 90.9%，F1 为 68.8%。

**判得稳。** 同一份报告独立运行三次，结论一致率为 99.07%。定级由量化概率和逐条核验过的证据共同决定，重复运行时收敛到同一个结果。

**有据可查。** 每个风险点都拆成可独立核验的事实主张，每条主张绑定年报原文并标注章节与页码，同时附上历史上被问询的相似案例。

**开箱即用。** 仓库自带 10 家示例公司的年报全文、4,785 封历史问询函和训练好的量化模型，配置一个 OpenAI 兼容接口即可跑通完整流程。Web、命令行、HTTP API 与 MCP 共用同一套工作流。

## 测评数据

### 同模型四方案对照

![同模型四方案对照](docs/images/eval-same-model-zh.png)

| 方案 | 准确率 | F1 | 三次运行结论一致率 |
| --- | ---: | ---: | ---: |
| **询鉴** | **90.9%** | **68.8%** | **99.07%** |
| 大模型直答 | 44.0% | 27.7% | 61.21% |
| 通用智能体 Pi | 30.6% | 31.4% | 75.23% |
| DeepSeek Harness | 30.9% | 32.5% | 78.04% |

400 份定期报告（64 正 / 336 负），四个方案使用同一个大模型和同一份提示词，每份报告独立运行 3 次后取多数票。询鉴的精确率为 78.0%，召回率为 61.5%。

### 344 份年报基准

![344 份年报基准](docs/images/eval-bench344-zh.png)

| 方案 | 有效样本 | 准确率 | F1 | AUC | Top 10% 覆盖率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 询鉴（dots3） | 344 | **92.4%** | **66.7%** | **0.892** | 59.1% |
| 询鉴（DeepSeek-V4.1-Flash） | 337 | 91.1% | 61.5% | 0.890 | 52.4% |
| 量化模型 LightGBM | 344 | 91.6% | 59.2% | 0.886 | **61.4%** |
| 通用智能体 Pi | 344 | 78.5% | 43.9% | 0.775 | 38.6% |
| 大模型直答 | 344 | 74.1% | 38.6% | 0.746 | 34.1% |
| DeepSeek Harness | 288 | 47.2% | 28.3% | — | — |

标签为年报披露后 60 天内是否收到问询函（44 正 / 300 负）。Top 10% 覆盖率指问询概率最高的 10% 年报覆盖了多少正例。通用智能体 Pi 和大模型直答使用 mimo-v2.5，DeepSeek Harness 使用 dots3 且只输出 0/1 判定。

### 案例检索

历史案例库收录 4,785 封问询函、29,497 条结构化结果。向量与 BM25 混合检索加上一级分类过滤后，前 10 条结果的二级分类命中率为 78.8%；纯语义检索为 55.1%。

## 快速开始

需要 Python 3.12、[uv](https://docs.astral.sh/uv/)、Node.js 与 pnpm。

```bash
git clone https://github.com/CZ600/XunJian.git
cd XunJian
cp .env.example .env
```

在 `.env` 中填写三项模型配置：`XUNJIAN_OPENAI_BASE_URL`、`XUNJIAN_OPENAI_API_KEY`、`XUNJIAN_MODEL_NAME`。然后安装依赖、构建前端并启动：

```bash
uv sync
cd front
pnpm install --frozen-lockfile
pnpm build
cd ..
uv run python server.py
```

浏览器打开 http://127.0.0.1:8000，用 admin / `Xunjian@2026` 登录，选择一家示例公司新建研判任务。

也可以脱离界面使用：

```bash
uv run xunjian --company-code 000036.SZ --company-name 华联控股股份有限公司   # 命令行研判
uv run xunjian-mcp                                                             # MCP server
uv run --env-file .env python -m xunjianagent.api                              # 仅 HTTP API
```

Windows 便携版（双击 `xunjian.exe` 即可运行）的打包方法见 [docs/deployment.md](docs/deployment.md)。

## 示例数据

| 资源 | 位置 | 内容 |
| --- | --- | --- |
| 公司信息库 | `var/mineru_testset/mineru_testset_content.sqlite3` | 10 家示例公司的公告全文（约 19 MB） |
| 历史案例库 | `results.sqlite3` | 4,785 封问询函及结构化结果 |
| 量化模型 | `xunjianagent/LightGBM/` | LightGBM 模型、89 维特征与训练数据 |
| 风险先验与行业基准 | `xunjianagent/risk_hypothesis/data/` | 风险目录、先验与行业基准 |

案例语义检索依赖向量索引 `var/case-index/`，约 114 MB，由历史案例库构建：

```bash
uv run python scripts/indexing/build_case_index.py
```

纳入更多公司、导入自己的问询案例，见 [scripts/README.md](scripts/README.md)。

## 项目结构

```text
XunJian/
├── front/            # React 前端
├── xunjianagent/     # Python 后端
│   ├── api/          # Web 服务、认证、任务 REST、SSE
│   ├── workflow/     # 工作流状态与执行器
│   ├── risk_hypothesis/ risk_verification/ evidence_tracing/ report_generation/
│   │                 # 四个阶段的 Agent、提示词与工具
│   ├── tools/        # Agent 工具
│   ├── sources/      # 公司信息库、历史案例库与检索
│   ├── skills/       # 核查规范技能包
│   ├── evolution/    # 自进化
│   ├── LightGBM/     # 问询概率预测模型（代码、数据、模型）
│   └── dev/          # 开发 E2E 命令行
├── tests/            # 后端测试
├── scripts/          # 索引构建、回测等离线脚本
├── build/            # PyInstaller 打包
├── docs/             # 架构、接口、运行与部署文档
├── results.sqlite3   # 历史案例库
└── var/              # 示例公司信息库；运行期数据库与索引（不提交）
```

## 测试

后端测试不访问网络，也不需要模型凭据：

```bash
uv run python -m pytest -m "not real_api"
```

前端：

```bash
cd front
pnpm lint
pnpm build
```

## 文档

- [运行说明](docs/running.md)：配置、启动、登录与故障排查
- [API 服务](docs/api.md)：接口、认证与环境变量
- [架构与 Agent 职责](docs/architecture.md)
- [Windows 便携版打包](docs/deployment.md)
- [MCP 接入](docs/mcp-dsh.md)
- [分阶段开发 E2E](docs/agents/development-e2e.md)
- [前端说明](front/README.md)
- [离线脚本](scripts/README.md)
