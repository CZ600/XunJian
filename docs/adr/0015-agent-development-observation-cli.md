---
status: superseded by ADR-0017
---

# 提供用于辅助 Agent 开发的 CLI

系统长期维护一个用于辅助 Agent 开发的 CLI，使开发者和 Coding Agent 能够运行开发场景，并通过经过筛选的简洁输出观察 Agent 的实际运行效果。该 CLI 随 Agent 的设计与运行机制演进，始终排除 thinking block 等冗长推理内容；它不定义正式 Agent 日志的实现，也不限制系统提供其他用途的 CLI。
