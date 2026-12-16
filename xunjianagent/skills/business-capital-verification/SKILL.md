---
name: business-capital-verification
description: 核查经营风险或资本运作风险。用于当前一级风险类型为“经营风险”或“资本运作风险”时，指导验证商业模式、客户供应链、持续经营、核心资产与资质，以及并购重组、业绩承诺、股权交易和募资安排。
---

# 经营与资本运作核查

`references/*.md` 是本 Skill 的指导文件，应由 Skill 机制加载，不是公司公告条目，不能作为 `read_section_text(entry_refs)` 参数。读取公司材料时，必须先通过目录或科目工具取得 `E` 句柄。

先按当前一级风险类型读取一个分支：

- **经营风险**：读取 [references/business.md](references/business.md)，用“业务闭环”判断风险是否已经影响经营能力。
- **资本运作风险**：读取 [references/capital.md](references/capital.md)，用“交易闭环”验证交易动机、定价、交割和投后结果。

材料足以直接确认某项经营受阻、违约、交易异常或补偿失败时，按直接事实判断；否则沿闭环追到“承诺/投入”是否真正转化为“经营/交易结果”。
