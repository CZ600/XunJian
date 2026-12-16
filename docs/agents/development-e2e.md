# 代码 Agent 分阶段 E2E

`xunjian --dev` 是修改 Agent、工具、提示词、工作流和相关状态逻辑后的正式验证入口。它复用 GUI/API 的正式执行路径；自动测试用于验证契约，真实 E2E 用于观察 Agent 实际效果，两者不能互相替代。

## 命令

在项目根目录加载真实模型配置运行：

```powershell
uv run --env-file .env xunjian --dev --stage risk-hypothesis
uv run --env-file .env xunjian --dev --stage risk-verification
uv run --env-file .env xunjian --dev --stage evidence-tracing
uv run --env-file .env xunjian --dev --stage report-generation
uv run --env-file .env xunjian --dev
```

单阶段运行在任务首次离开目标阶段时停止。证据溯源打回风险验证也属于正常离开，退出码为 `0`，不会继续运行风险验证。

## 参数与案例来源

- 通用参数：`--output-dir`，用于覆盖运行根目录；每次仍会创建新的独立子目录。
- 完整工作流：可用 `--toc-index`（可重复）和 `--case-database`。
- 风险假设：可用 `--toc-index`。
- 风险验证：可用 `--source-state-database`、`--task-id` 和 `--risks-file`。
- 证据溯源：可用 `--source-state-database`、`--task-id` 和 `--case-database`。
- 报告生成：可用 `--source-state-database` 和 `--task-id`。

完整工作流和风险假设固定使用华联控股股份有限公司（`000036.SZ`），创建空风险任务。后三阶段默认从 `output/workflow-state.sqlite3` 选择按创建时间最新的未归档任务；`--task-id` 可显式选择任务，包括已归档任务。默认最新任务缺少目标阶段前置数据时直接失败，不扫描其他旧任务。

源状态库只读。每次运行都会创建新的任务编号、业务修订和审计链，并把阶段入口投影到隔离状态库。风险验证的 `--risks-file` 只覆盖风险编号和描述，不覆盖源任务的公司身份。

## 终端与运行现场

终端只显示阶段、Agent、Subagent、工具、Skill、量化预测、业务结果和耗时，不显示模型消息、提示词、token 或 reasoning。报告生成阶段只显示完成状态；HTML 报告在 Web 查看或下载时按需渲染，下载才会尽力写入缓存。

默认运行现场位于：

```text
logs/agent-runs/<时间>-<阶段>-<短ID>/
├── events.jsonl
├── summary.json
├── console.txt
└── workflow-state.sqlite3
```

`console.txt` 保存当次开发 CLI 最终呈现的纯文本，不包含交互式旋转动画。`events.jsonl` 是即时 flush 的有序事件流。工具失败行中的编号（例如 `[工具失败 #123]`）就是对应失败事件的 `sequence`；可在 `events.jsonl` 中搜索 `"sequence": 123`，查看该次失败的完整参数、结果或异常。其他问题也可按 `sequence` 查看阶段转换、Agent 消息引用和 traceback；日志不包含 AgentState 快照事件，也不重复保存 AgentScope 在模型调用间持续追加工具过程的 Runtime State assistant 消息。模型、工具、业务和状态事件仍分别保留。报告生成阶段不会在运行现场预先创建 HTML 或报告目录。`summary.json` 用于快速检查退出码、初始/最终阶段、源任务与隔离任务、逐风险统计、逐 Agent/工具聚合以及日志是否完整。

## 退出码与检查方法

- `0`：完整工作流完成，或单阶段正常离开目标阶段。
- `1`：正式系统、Agent、模型、工具或工作流最终异常终止。
- `2`：参数、配置或阶段案例构建失败。
- `130`：用户直接中断。

每次真实 E2E 都必须检查终端和 `summary.json`，必要时检查 `events.jsonl`。不要用预设答案断言风险数量、状态、结论或报告内容；如实记录实际业务结果、失败原因和运行目录。若 E2E 暴露实现缺陷，修复后重跑受影响阶段。

涉及跨阶段语义的修改还必须采用以下任一种方式验证相关阶段之间的衔接：

- 先运行某一阶段，再通过 `--source-state-database` 指定该阶段产出的状态库作为源状态库，运行下一阶段 E2E；
- 运行一次完整工作流 E2E。

若修改使状态库的结构发生变化，必须从能够生成新结构状态库的最早受影响阶段开始运行，并依次将每次运行产出的状态库传给下一阶段。或者运行一次完整工作流 E2R。

常见诊断顺序：先看退出码和终端失败原因，再确认摘要中的 `status`、`final_state` 与 `log.complete`，最后从摘要记录的最后成功事件序号附近检查 JSONL。退出码 `2` 时优先核对阶段参数、源库路径、源任务编号及阶段前置数据；退出码 `1` 时再检查模型、工具和正式工作流异常。
