# 项目脚本

脚本按用途集中放在这里，避免把维护工具散落在仓库根目录或 `.scratch/`。
请从仓库根目录用模块方式或脚本方式运行，确保包导入和项目路径稳定。

- `indexing/`：离线索引工具链，包括 RAG 案例索引构建、年报目录索引的批量/单文件
  入口、索引器注册表、TOC 与科目提取器，以及前端公司列表导出。解析年报 docx/pdf
  的依赖随开发组安装；默认数据集目录为 `test-dataset/定期报告数据集`，
  可用 `--dataset` 指定其他目录。
- `catalog/`：从源材料生成项目内使用的静态目录（风险目录、标签目录）。
- `risk_prior/`：由历史案例库统计生成风险先验表。
- `evolution/`：自进化的离线管线——选样、回测编排、结局核验、复盘、经验模式聚合、
  提案生成与落地。

```powershell
uv run python scripts/indexing/build_case_index.py
uv run python -m scripts.indexing.build_toc_index <年报.docx> --company <证券代码> --year <年份>
uv run python -m scripts.catalog.generate_risk_catalog
uv run python -m scripts.evolution.select_samples --output var/backtest-selection.json
```

`.scratch/` 只存放本地 issue、规格和其他过程文档，不放置可执行脚本。
