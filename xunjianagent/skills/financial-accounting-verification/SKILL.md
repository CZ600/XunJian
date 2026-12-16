---
name: financial-accounting-verification
description: 核查财务风险或会计合规风险。用于当前风险假设的一级类型为“财务风险”或“会计合规风险”时，指导验证财务异常、科目勾稽、资产质量、现金流、偿债能力以及会计确认、计量、时点与列报问题。
---

# 财务与会计核查

`references/*.md` 是本 Skill 的指导文件，应由 Skill 机制加载，不是公司公告条目，不能作为 `read_section_text(entry_refs)` 参数。读取公司材料时，必须先通过目录或科目工具取得 `E` 句柄。

先按当前一级风险类型读取一个分支：

- **财务风险**：读取 [references/financial.md](references/financial.md)，用“勾稽链”验证异常是否真实、重要且缺乏合理解释。
- **会计合规风险**：读取 [references/accounting.md](references/accounting.md)，用“确认—计量—时点—列报”验证会计处理。

把同行或历史偏离当作**筛查信号**，不是结论。直接证据已经足以确认或否定当前风险点时，不为凑齐比较项继续扩查；只有异常仍无法解释时，沿对应分支的证据链继续追。
