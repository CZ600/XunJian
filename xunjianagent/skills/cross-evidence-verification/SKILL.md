---
name: cross-evidence-verification
description: 核查财务舞弊风险或退市风险。用于当前一级风险类型为“财务舞弊风险”或“退市风险”时，指导把异常追到具体舞弊机制和独立证据链，或按当前二级风险定义逐项核验退市触发要件。
---

# 交叉证据核查

`references/*.md` 是本 Skill 的指导文件，应由 Skill 机制加载，不是公司公告条目，不能作为 `read_section_text(entry_refs)` 参数。读取公司材料时，必须先通过目录或科目工具取得 `E` 句柄。

先按当前一级风险类型读取一个分支：

- **财务舞弊风险**：读取 [references/fraud.md](references/fraud.md)，沿“异常 → 机制 → 证据链”验证，避免把异常指标直接升级为舞弊。
- **退市风险**：读取 [references/delisting.md](references/delisting.md)，按当前二级风险定义做“要件核验”，不凭记忆替换规则阈值。

直接监管、司法、审计更正或公司自认已经明确关键事实时，可以直接使用其证明力；没有直接确认时，结论强度必须与证据链强度匹配。
