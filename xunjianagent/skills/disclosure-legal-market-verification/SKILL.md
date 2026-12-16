---
name: disclosure-legal-market-verification
description: 核查信息披露风险、合规与法律风险或市场风险。用于当前一级风险类型为“信息披露风险”“合规与法律风险”或“市场风险”时，指导重建事件时间线、比对前后披露、核实处罚诉讼，并利用现有材料中的市场与媒体信息验证风险。
---

# 披露、法律与市场核查

`references/*.md` 是本 Skill 的指导文件，应由 Skill 机制加载，不是公司公告条目，不能作为 `read_section_text(entry_refs)` 参数。读取公司材料时，必须先通过目录或科目工具取得 `E` 句柄。

先按当前一级风险类型读取一个分支：

- **信息披露风险**：读取 [references/disclosure.md](references/disclosure.md)，用“事实—知悉—披露—修订”时间线核查。
- **合规与法律风险**：读取 [references/legal.md](references/legal.md)，用“义务—事件—程序—后果—整改”核查。
- **市场风险**：读取 [references/market.md](references/market.md)，只使用当前材料中实际存在的市场、媒体和交易事件证据。

同一事项存在多个版本时，优先做前后对照和时间排序。媒体、传闻、股价波动等只能证明“发生了质疑或市场反应”，除非有其他材料支持，不把它们直接当作公司违法或财务事实。
