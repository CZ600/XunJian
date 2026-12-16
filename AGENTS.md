## Agent skills

### Issue tracker

问题与规格使用本地 Markdown，存放在 `.scratch/`。详见 `docs/agents/issue-tracker.md`。
不要读与本次开发之外的 spec 和 issues, 以防旧规范污染本次开发。

### Triage labels

使用默认分诊标签：`needs-triage`、`needs-info`、`ready-for-agent`、`ready-for-human`、`wontfix`。详见 `docs/agents/triage-labels.md`。

### Domain docs

项目采用单上下文领域文档布局。详见 `docs/agents/domain.md`。

## 语言与表述规范

与用户交流、注释、文档，均使用简体中文。

与用户交流时，需要提及某次提交时，不可以只贴出哈希，必须同时需要贴出commit信息。

## 禁止事项

- 随便删注释

## 开发规范
- 本项目为多人开发仓库，对代码进行修改前请先阅读`./GIT_WORKFLOW.md`并按其指示执行。

- 修改 Agent、工具、提示词、工作流或相关状态逻辑后，必须实际运行受影响阶段的开发 E2E，并检查终端、`summary.json` 和必要的 `events.jsonl`；自动测试不能替代真实效果检查。使用方法见 `docs/agents/development-e2e.md`。

- 前端使用 pnpm 而非 npm。
