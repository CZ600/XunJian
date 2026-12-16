---
name: governance-related-verification
description: 核查公司治理风险或关联交易风险。用于当前一级风险类型为“公司治理风险”或“关联交易风险”时，指导验证控制权、内控、治理程序、担保、关联身份、交易公允性、资金往来与利益流向。
---

# 治理与关联核查

`references/*.md` 是本 Skill 的指导文件，应由 Skill 机制加载，不是公司公告条目，不能作为 `read_section_text(entry_refs)` 参数。读取公司材料时，必须先通过目录或科目工具取得 `E` 句柄。

先按当前一级风险类型读取一个分支：

- **公司治理风险**：读取 [references/governance.md](references/governance.md)，沿“权力—程序—结果”验证治理问题。
- **关联交易风险**：读取 [references/related.md](references/related.md)，沿“关系—交易—资金—结果”验证关联安排。

身份、关系或程序上的单一异常通常只是线索。直接材料已经确认某项违规、占用或控制失效时，按直接事实判断；否则继续追到它是否实际改变决策、资金、资产或上市公司利益。
