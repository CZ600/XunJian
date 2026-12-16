# 模型包：v8b（事件日期补全）+ HybridB 集成 —— 监管问询概率预测

> 版本：v8b + HybridB（当前最强可复现基线）
> 任务：预测上市公司在定期报告披露后 1–60 天内被监管问询的概率（二分类）
> 全样本 F1@opt = **0.5451**，AUC = **0.9022**，Top10% 覆盖率 = **61.2%**
> 本包为**自包含**（代码 + 数据集 + 训练产物 + 文档），可整体拷贝到任意位置运行。

---

## 1. 模型概述

| 项 | 说明 |
|---|---|
| 算法 | LightGBM（GBDT 二分类），89 维特征（v8b） |
| 特征体系 | 财务/市场/时序基础特征（v6 白名单 ~53） + 问询记忆（P0-2，4 维） + 公告事件（P0-3，27 维） + 披露时点（P0-4，5 维） |
| 建模策略 | **HybridB 集成**：年报 / 一季报用各自专属子模型出题，半年报 / 三季报数据过少，回退到单模型全局阈值兜底 |
| 标签定义 | 样本 = (公司, 披露日 t)，label = t 后 1–60 天内是否被监管问询（思路 B 时序样本） |
| 切分 | 公司级 7:1:2（Train / Validation / Test 公司严格不交叉），防信息泄漏 |
| 概率校准 | 无（原生尺度）；HybridB 通过子模型 + 分型阈值解决概率尺度不一致问题 |

**为什么是 HybridB**：半年报 / 三季报正例率仅 ~3.1%，独立建模会过拟合且阈值塌缩；年报 / 一季报正例充足，专属子模型能学到更细模式。增益完全来自年报 / 一季报。

---

## 2. 目录结构

```
model_v8/
├── README.md                      # 本文件
├── code/
│   ├── baseline_lgbm.py           # 基础特征工程 + 问询历史加载（PIT 安全）
│   ├── feat_select_v6.py          # v6 特征白名单精简
│   ├── v8b_filled_events.py       # P0-2 问询记忆 + P0-3 公告事件特征（事件日期已补全）
│   ├── v8c_per_report_type.py     # 分报告类型建模实验（M1/M2/M3/HybridA/HybridB 全对比）
│   ├── train.py                   # 【训练入口】训练 3 个模型并保存
│   ├── predict.py                 # 【预测入口】对新样本打分 / 二分类
│   ├── contribution.py            # 特征贡献度计算与导出（top-N 重要特征）
│   ├── validate_input.py          # 外部样本数据导入的清洗与校验
│   ├── agent_api.py               # Agent 友好的 ModelV8 包装类（编程式调用）
│   ├── agent_demo.py              # ModelV8 用法演示
│   ├── feature_registry.py        # 可扩展特征注册表（注册新特征列）
│   ├── build_pipeline.py          # 唯一特征装配入口（消除重复逻辑）
│   └── requirements.txt           # 依赖
├── data/
│   ├── train_samples_v5.csv       # 建模样本表（33,722 行，含 Train/Val/Test）
│   ├── 问询函列表.csv             # 问询函列表（历史问询特征 + P0-2 来源）
│   ├── announcements_events_filled.csv  # 公告事件表（日期已补全，P0-3 来源）
│   └── dataset_split_labels_local.csv   # 官方标签/切分（参考，模型代码不直接读取）
├── models/                       # 训练产物（由 train.py 生成）
│   ├── model_single.txt           # 单模型（半年报/三季报兜底）
│   ├── model_annual.txt           # 年报子模型
│   ├── model_q1.txt               # 一季报子模型
│   ├── meta.json                  # 特征列表 + 三类阈值 + 样本量
│   ├── feature_contribution.csv   # 特征贡献度综合榜（train.py 生成）
│   ├── feature_contribution_*.csv # 各子模型贡献度分榜（train.py 生成）
│   └── feature_registry.json      # 特征注册表（注册新特征后生成，可选）
└── results/
    ├── 精度评估报告_v8b_HybridB.md   # 完整精度评估报告
    ├── metrics_full_evaluation.csv    # 全变体 × 全子集指标明细（含 Accuracy/MCC）
    └── predictions_demo.csv           # 对 train_samples_v5.csv 的打分 demo
```

> 路径全部相对 `model_v8/`，已无硬编码绝对路径，可整体迁移。

---

## 3. 环境依赖

```bash
pip install -r code/requirements.txt
# 需要: numpy pandas scikit-learn lightgbm
# 注意: 本包在 Python 3.12 + lightgbm 下验证；LightGBM 在多线程下有 ±0.01 随机波动
```

---

## 4. 数据集组成

### 4.1 原始数据集（4 套）

| 数据集 | 内容 | 规模 |
|---|---|---|
| 数据集1 监管问询函及回复 | 问询函 + 回复函 PDF | 10,056 PDF（问询函 4,785 + 回复函 5,271）；1,566 家公司；2020–2024 |
| 数据集2 公司公告与定期报告 | 公告 / 定期报告 PDF | 81,208 PDF；1,886 家公司；2020–2025 |
| 数据集3 标签与评测 | 标签 + 评测真值 | `dataset_split_labels.csv`：1,957 公司 × 公司级 is_risky × split(7:1:2)；`evaluation_ground_truth.csv`：被问询公司 publish_date + focus_points |
| 数据集4 财务市场特征 | 结构化财务特征 | `wind_features_extracted.csv`：37,222 行 × 14 列；1,951 家公司；2020–2024 |

### 4.2 本包建模样本（train_samples_v5.csv）

| 维度 | 值 |
|---|---:|
| 总样本 | 33,722 行 |
| 覆盖公司 | 1,878 家 |
| Train / Validation / Test | 23,502 / 3,377 / 6,843（≈ 7:1:2） |
| 整体正例率 | 7.32%（Test 7.57% = 518 / 6,843） |

**按报告类型拆分（建模样本）**：

| 报告类型 | 总样本 | 正例 | 正例率 | Test 样本 | Test 正例 |
|---|---:|---:|---:|---:|---:|
| 年报 | 8,559 | 863 | 10.08% | 1,732 | 182 |
| 一季报 | 8,368 | 1,088 | 13.00% | 1,695 | 230 |
| 半年报 | 8,378 | 259 | 3.09% | 1,705 | 55 |
| 三季报 | 8,417 | 260 | 3.09% | 1,711 | 51 |

> ⚠️ 半年报 / 三季报正例率极低（~3.1%），是全样本 F1 天花板，非建模策略可救。

### 4.3 特征体系（89 维）

| 类别 | 维度 | 来源 |
|---|---:|---|
| 财务 / 市场 / 时序基础 | ~53 | `feat_select_v6`（数据集4 衍生 + 目标编码 + 缺失指示） |
| 问询记忆 P0-2 | 4 | `is_first_inquiry`, `ind_inq_30/90/180d`（纯问询函列表，PIT 安全） |
| 公告事件 P0-3 | 27 | 11 类事件 ×（180d / ever）+ 3 类 × 90d（关联交易 / 重组 / 担保 / 立案 / 诉讼 / ST / 扭亏 / 预亏 / 更正 / 股价异动） |
| 披露时点 P0-4 | 5 | `disc_days_to_deadline` 等（披露日 vs 法定期限 / 历史间隔 / 行业中位数） |

> **关键前提**：事件表用 `announcements_events_filled.csv`（日期已补全，空值率 33.8% → 2.3%），这是 v8b 相对 v8 的唯一数据差异与增益来源。

---

## 5. 使用方法

### 5.1 训练（生成 / 复现模型）

```bash
cd model_v8/code
python train.py
```

产出：`models/model_single.txt`、`models/model_annual.txt`、`models/model_q1.txt`、`models/meta.json`。
训练约 30 秒，阈值结果与权威记录一致（全局 0.1631 / 年报 0.2939 / 一季报 0.3249）。

### 5.2 评估（全变体对比实验）

```bash
cd model_v8/code
python v8c_per_report_type.py
```

产出：`models/per_report_type_v8c_<时间戳>.json`，给出 M1/M2/M3/M3b/HybridA/**HybridB** 在 Test 上的 AUC / F1 / F1@opt / Top10% 全对比。HybridB 即当前最强方案。

### 5.3 预测（对新样本打分）

```bash
cd model_v8/code
python predict.py --input <样本CSV> --output <预测CSV>
```

- 不指定 `--output` 时默认写到 `../results/predictions.csv`。
- 已内置 demo：对 `data/train_samples_v5.csv` 打分的结果在 `results/predictions_demo.csv`，其 Test 子集指标与报告完全一致（全样本 AUC=0.9022 / F1=0.5285）。

---

## 6. 输入与输出格式

### 6.1 预测输入（`--input` 样本 CSV）

列 schema **与 `data/train_samples_v5.csv` 一致**，至少包含：

| 列名 | 说明 |
|---|---|
| `code` | 公司代码（整数或字符串均可，内部 `zfill(6)`） |
| `t` | 基准日（披露日），如 `2022-04-30` |
| `report_type` | 报告类型：`年报` / `一季报` / `半年报` / `三季报` |
| `industry` | 行业名称（用于同行业问询潮特征） |
| `fy` | 财务年份（整数） |
| `report_period` | 报告期（如 `20211231`） |
| 其余基础财务 / 市场特征列 | 同 `train_samples_v5.csv`（缺失列会按训练逻辑处理） |
| `split` | 可选。含 `Train` 行时用于目标编码基准；纯新样本批量打分可全填 `Train` 或留空（脚本自动回退） |
| `label` | 可选（预测时忽略） |

> 典型用法：把待预测样本整理成与 `train_samples_v5.csv` 相同表头的 CSV 即可直接预测。

### 6.2 预测输出（`--output` CSV）

| 列名 | 说明 |
|---|---|
| `code` | 公司代码 |
| `t` | 基准日 |
| `report_type` | 报告类型 |
| `prob` | 被问询概率（0–1） |
| `pred` | 二分类预测（0/1），由 HybridB 分型阈值得到 |
| `threshold` | 该样本所用阈值（年报 0.2939 / 一季报 0.3249 / 其余 0.1631） |

---

## 7. 精度评估结果（Test 集，HybridB 最强基线）

| 子集 | n | 正例 | AUC | F1@opt | F1(可部署) | Precision | Recall | Accuracy | MCC | Top10% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **全样本** | 6,843 | 518 | **0.9022** | **0.5451** | 0.5285 | 0.5841 | 0.4826 | 0.9348 | 0.4965 | 61.2% |
| 年报 | 1,732 | 182 | 0.9213 | 0.6392 | 0.6322 | 0.6270 | 0.6374 | 0.9221 | 0.5886 | 61.5% |
| 一季报 | 1,695 | 230 | 0.8763 | 0.5767 | 0.5569 | 0.6284 | 0.5000 | 0.8920 | 0.5005 | 47.0% |
| 半年报 | 1,705 | 55 | 0.8415 | 0.2209 | 0.1882 | 0.2667 | 0.1455 | 0.9595 | 0.1776 | 38.2% |
| 三季报 | 1,711 | 51 | 0.8685 | 0.3269 | 0.2716 | 0.3667 | 0.2157 | 0.9655 | 0.2646 | 54.9% |

**口径说明**：
- `F1@opt`：在 Test 上扫描最优阈值得到的 F1（横向版本对比用，0.5451 为当前最高）。
- `F1(可部署)`：用 Validation 派生阈值拼合的全样本 F1（真实上线预期，0.5285）。
- `Accuracy` 在 7.57% 正例率下失真（全负即 92.4%），故同时给出 `MCC`（马修斯相关系数）作为更可靠的均衡指标。
- 完整 6 变体 × 5 子集明细见 `results/metrics_full_evaluation.csv`；完整报告见 `results/精度评估报告_v8b_HybridB.md`。

**已达 / 未达任务目标**：AUC（≥0.75 ✅）、Top10% 覆盖率（≥35% ✅）；F1（≥0.65 ❌，当前 0.5451）。瓶颈在事件驱动型问询（半年报 / 三季报），需文本 / 舆情特征突破。

---

## 8. 注意事项与限制

1. **随机性**：LightGBM 在 `bagging_freq` + 多线程下即使 `seed=42` 也有 ±0.01 波动，单次结果应在此范围内解读。
2. **目标编码**：`build_features` 以输入中 `split=="Train"` 的行拟合目标编码；纯新样本批量打分请用含 Train 行的数据或按 README 说明处理。
3. **事件日期补全**：P0-3 事件特征依赖 `announcements_events_filled.csv`（已补全）；若换用未补全的原始表，事件覆盖率骤降、性能下降。
4. **特征契约**：预测输入列必须与训练时一致（89 维输入特征），否则 `predict.py` 会报错。
5. **复现对照**：任何新实验若声称"超越 0.5451"，须满足：① 用 `announcements_events_filled.csv`；② 同一 `train_samples_v5.csv`；③ 以 F1@opt 对比且 Validation 选型、Test 只报一次（杜绝 cherry-pick）。

---

## 9. 特征贡献度输出与外部数据导入校验

### 9.1 特征贡献度（top-N 重要特征列表）

`code/contribution.py` 提供 `compute_contribution()` / `export_top_features()` 两个函数，输出"贡献度最高的若干特征"列表：

- **口径**：默认 `method="gain"`（LightGBM 增益重要性，零额外依赖，与 `baseline_lgbm.analyze_features` 同源）。`method="shap"` 已预留接口，需 `pip install shap` 后可用。
- **多模型聚合**：对 3 个子模型（single / annual / q1）按权重加权 gain 后归一化，得到**综合榜**；同时返回每个子模型各自的完整榜单。
- **权重**：默认按各报告类型的样本量加权（年报→annual、一季报→q1、半年报+三季报→single）。

**训练时自动产出**：`train.py` 训练完成后会写入：
- `models/feature_contribution.csv` —— 综合榜（top 30）
- `models/feature_contribution_single.csv` / `_annual.csv` / `_q1.csv` —— 各子模型完整榜

**预测时按需产出**：

```bash
python predict.py --input x.csv --output ../results/pred.csv \
                  --contrib-out ../results/contrib.csv --top-n 30
```

**编程式调用**（在任意脚本中 import）：

```python
import importlib.util, lightgbm as lgb, json
spec = importlib.util.spec_from_file_location(
    "contribution", "model_v8/code/contribution.py")
contrib = importlib.util.module_from_spec(spec); spec.loader.exec_module(contrib)

meta = json.load(open("model_v8/models/meta.json", encoding="utf-8"))
feat = meta["feature_list"]
models = {
    "single":  lgb.Booster(model_file="model_v8/models/model_single.txt"),
    "annual":  lgb.Booster(model_file="model_v8/models/model_annual.txt"),
    "q1":      lgb.Booster(model_file="model_v8/models/model_q1.txt"),
}
summary, per_model = contrib.compute_contribution(
    models, feat, weights={"single": 2, "annual": 1, "q1": 1}, top_n=20)
contrib.export_top_features(summary, out_path="top_features.csv")
```

输出 CSV 列：`rank, feature, gain(归一化到[0,1]), split`。

### 9.2 外部样本数据导入校验（清洗 + 校验）

`code/validate_input.py` 的 `validate_sample_df()` 对外部导入的样本 DataFrame 做严格校验 + 清洗，**任一硬错误抛 `ValueError`，消息列出具体列名/比例/期望**，不静默吞掉：

| 校验项 | 失败条件 | 默认阈值 |
|---|---|---|
| 元数据列存在 | 缺 `code/t/report_type/industry/fy/report_period` 任一 | — |
| 原始特征列存在 | `feat_list` 中**外部须提供**的原始列缺失（派生列 `_te`/`_missing`/`evt_*`/`ind_inq_*` 由特征工程内部生成，不校验） | — |
| NaN 缺失率 | 单列 NaN 比例超阈值 | `max_nan_ratio=0.95`* |
| `t` 日期格式 | 无法解析为日期的比例超阈值 | `max_bad_ratio=0.10` |
| `report_type` 取值 | 出现非 {年报/一季报/半年报/三季报} 的值 | — |
| 数值特征格式 | 原始特征列无法转数值的比例超阈值 | `max_bad_ratio=0.10` |

> *\*NaN 阈值默认放宽到 0.95*：本数据集部分财务/同比特征天然高缺失（`ak_goodwill_yoy` ~90%、`ak_*_yoy` ~80%、`d_goodwill_to_equity` ~54%），LightGBM 原生支持 NaN 且 `baseline_lgbm` 会生成 `_missing` 指示符，故仅拦截"几乎全空"的列。需更严格门槛时显式传 `--max-nan-ratio 0.3`。

**CLI 用法**：

```bash
# 仅校验，不预测（外部导入数据预检）
python predict.py --input new_samples.csv --validate-only

# 预测时自动先校验（默认行为已内置校验）
python predict.py --input new_samples.csv --output pred.csv \
                  --max-nan-ratio 0.2 --max-bad-ratio 0.05
```

**报错示例**（带定位信息）：

```
ValueError: 样本数据校验失败, 共 2 类问题 (输入 1000 行 80 列):

[特征契约缺失] 训练特征 feat_list 中有 4 列在输入表不存在 (共需 89 列)。缺失特征无法由模型预测, 请补齐:
  - ind_inq_180d  缺失
  - evt_lawsuit_180d  缺失
  ...

[缺失率过高] 以下 1 列 NaN 比例超过阈值 30%, 数据质量不足, 请补全或删除这些列:
  - pe_ratio  NaN=45.2% > 30%
```

**编程式调用**：

```python
import importlib.util, pandas as pd
spec = importlib.util.spec_from_file_location(
    "validate_input", "model_v8/code/validate_input.py")
v = importlib.util.module_from_spec(spec); spec.loader.exec_module(v)

df = pd.read_csv("new_samples.csv")
df_clean = v.validate_sample_df(df, feat_list=feat, max_nan_ratio=0.3)
# 校验失败会抛 ValueError；通过则返回清洗后的 df（code 已 zfill、t 已转日期、数值列已 to_numeric）
```

> ⚠️ **关于"导入新特征列"**：本包的 89 维特征是训练时固定下来的契约（`meta.json["feature_list"]` + `predict.py` 硬校验）。若要**新增特征列**（如加入 `ar_*` 年报附注特征），必须改 `feat_select_v6.py` 白名单 / 新增工程函数并**重新训练**，否则会与契约冲突。`validate_input.py` 只负责校验"已有特征的样本数据行"，不处理特征体系扩展。

---

## 10. Agent 调用 API（`agent_api.py`）

为 agent / tool-use 场景提供的包装类 `ModelV8`。与第 9 节的 CLI / 散装函数相比，它有三个 agent 友好的特性：

1. **实例化一次、重复调用** —— 模型/meta/特征契约在 `__init__` 缓存，避免每次重载。
2. **结构化 dict 返回** —— 所有方法返回可直接 `json.dumps` 的 dict，含 `ok` 字段。
3. **不抛业务异常** —— 成功返回 `{ok: True, ...}`；失败返回 `{ok: False, errors: [...]}`。错误是结构化 dict，含 `type` 常量供 `switch`。

### 10.1 快速上手

```python
import importlib.util, pandas as pd
spec = importlib.util.spec_from_file_location(
    "agent_api", "model_v8/code/agent_api.py")
api = importlib.util.module_from_spec(spec); spec.loader.exec_module(api)

m = api.ModelV8("model_v8/")          # 实例化一次
df = pd.read_csv("samples.csv")

res = m.predict(df, return_contrib=10)  # 预测 + 顺便拿 top-10 特征
if res["ok"]:
    print(res["n_pos"], "条预测为正")
    print("top3:", [f["feature"] for f in res["top_features"][:3]])
else:
    for e in res["errors"]:            # 结构化错误, 按 type 分支
        if e["type"] == "missing_feat_col":
            print("需要补列:", e["cols"])
```

完整演示见 `code/agent_demo.py`（`python agent_demo.py` 可直接跑）。

### 10.2 三个方法

| 方法 | 返回（成功） | 用途 |
|---|---|---|
| `m.validate(df)` | `{ok, n_rows, n_cols, feat_dim, raw_feat_required, df}` | 仅校验 + 清洗，不加载模型 |
| `m.predict(df, validate=True, return_contrib=N)` | `{ok, n, n_pos, pos_rate, predictions:[...], top_features:[...]}` | 预测（含 HybridB 路由），可选附带贡献度 |
| `m.top_features(n=20, method="gain")` | `{ok, method, n, summary:[...], per_model:{...}}` | 仅算特征贡献度，不需样本 |

所有方法失败时统一返回 `{ok: False, errors: [...]}`。

### 10.3 结构化错误类型

`errors` 列表里每项是一个 dict，`type` 字段取以下常量（定义在 `agent_api.py` 顶部）：

| `type` | 含义 | 额外字段 |
|---|---|---|
| `missing_meta_col` | 缺 `code/t/industry` 等元数据列 | `cols: [...]` |
| `missing_feat_col` | 缺原始特征列（如 `roe`） | `cols: [...]`, `raw_required` |
| `nan_ratio` | 单列 NaN 超阈值 | `cols: [{col, ratio, threshold}]` |
| `bad_report_type` | `report_type` 取值非法 | `bad_values: [{value, count}]`, `valid` |
| `bad_numeric` | 数值列格式不匹配 | `cols: [{col, ratio, threshold}]` |
| `bad_date` | `t` 列无法转日期 | `col`, `ratio`, `threshold` |
| `bad_code` | `code` 列有空值 | `col`, `count` |
| `empty_df` / `not_dataframe` | 输入空或类型错 | — |
| `predict_error` / `load_error` | 预测/加载内部异常（兜底） | `msg` |

每项还带一个 `msg` 字段（预拼接的人话，便于直接打印给用户）。

### 10.4 返回值示例

```json
// m.predict(df, return_contrib=3) 成功
{
  "ok": true,
  "n": 1000, "n_pos": 235, "pos_rate": 0.235,
  "predictions": [
    {"code":"000004","t":"2022-04-30T00:00:00","report_type":"年报",
     "prob":0.647341,"pred":1,"threshold":0.293866},
    ...
  ],
  "top_features": [
    {"rank":1,"feature":"hist_recency_weighted","gain":1.0,"split":92.3},
    ...
  ]
}
```

### 10.5 CLI 与 API 的关系

`predict.py` 的 CLI 现在是 `ModelV8` 的薄壳：人类用法不变（`python predict.py --input ...`），但底层走的是同一套逻辑。退出码语义化：**成功 0、校验/预测失败 1**，便于 agent 以子进程方式调用并判断结果。编程式集成请直接用 `ModelV8`，拿结构化 dict。

---

## 11. 扩展特征体系（注册 + 自动扩契约 + 重训）

第 9 节说过：89 维是训练时固定的契约，加新特征列需要改白名单 + 重训。本节提供**编程式**的注册流程，无需手动改 `feat_select_v6.py`。

### 11.1 三类可注册特征

| 类型 | 注册方式 | 适用场景 |
|---|---|---|
| **raw**（原始输入列） | `register_feature(raw=[...])` | CSV 里已有但不在 89 维白名单里的列（如新增 `ar_bad_debt_ratio`） |
| **event**（事件子类型） | `register_feature(event=[...], from_col=..., windows=...)` | 新的事件类型，自动展开成 `evt_<sub>_<window>`（如 `evt_dividend_180d`） |
| **derived**（派生列） | `register_feature(derived={name: fn})` | 需要计算逻辑生成的列（`fn(df)->Series`；**不持久化**，重启需重注册） |

### 11.2 标准流程：注册 → 重训 → 自动覆盖旧+新

```python
from agent_api import ModelV8
m = ModelV8("model_v8/")

# 1) 注册 (可攒多个, 不立即重训)
m.register_feature(raw=["ar_bad_debt_ratio", "ar_inv_to_rev"], source="年报附注")
m.register_feature(event=["dividend"], from_col="event_type",
                   windows=("180d", "ever"), source="新增事件")

# 2) 重训: 用当前 registry + train_samples_v5.csv, 刷新契约/阈值/贡献度
res = m.retrain_and_refresh()
# res = {"ok": True, "n_features": 92, "n_train": 23502, "thresholds": {...}, ...}

# 3) 之后 predict / top_features 自动用新契约 (旧 89 + 新 3 = 92 维)
m.predict(df)          # 用新模型
m.top_features(20)     # 贡献度榜含新列, 反映它们在旧+新全集上的重要性
```

重训会自动：
- 用新特征契约训练 3 个子模型 → 覆盖 `models/model_*.txt`
- 刷新 `models/meta.json`（`feature_list` 从 89 变 92）
- 重算 `models/feature_contribution*.csv`（**覆盖旧+新全部变量的贡献度**）

### 11.3 持久化

注册内容存 `models/feature_registry.json`（`derived` 的函数除外，重启需重新注册）：

```python
m.register_feature(raw=["ar_bad_debt_ratio"])   # 自动存盘
# 重启进程后
m2 = ModelV8("model_v8/")
m2.list_features()["registered"]  # [{'name':'ar_bad_debt_ratio','kind':'raw',...}]
```

注销：`m.remove_feature("ar_bad_debt_ratio")`（之后需 `retrain_and_refresh()` 才生效）。

### 11.4 契约校验的新语义

预测时的特征契约检查从「严格列表相等」放宽为「**超集检查**」，更可操作：

| 情况 | 行为 |
|---|---|
| 特征工程**缺少**模型需要的列 | ❌ 致命错误，返回 `{ok:False, errors:[{type:..., missing_cols:[...]}]}` |
| 特征工程**多出**列（注册了但没重训） | ⚠️ 仅 warning，仍用旧契约预测（不阻断） |

这意味着：注册后忘记重训不会让预测崩溃，只会静默用旧模型；但模型真正需要的列缺失会被精确报出来。

### 11.5 命令行重训

注册通常通过 API 完成，但重训本身也可命令行触发（读取当前 `feature_registry.json`）：

```bash
cd model_v8/code
python train.py    # 自动应用 feature_registry.json 里的扩展; 不存在则用基线 89 维
```

### 11.6 内部机制（给维护者）

- **`feature_registry.py`**：`FeatureRegistry` 类，单一注册表，JSON 持久化。
- **`build_pipeline.py`**：`build_v8_features()` 唯一特征装配入口，消除原 train/predict/agent_api 三处重复的 `feat_v6 + p02 + p03` 逻辑。
- 注册的 raw 列 → 经 `feat_select_v6.build_v6_features(extra_raw_cols=...)` 并入白名单过滤。
- 注册的 event 子类型 → 经 `v8b.compute_event_features_v8(extra_events=...)` 生成列。
- 注册的 derived 列 → 在 `build_v8_features` 末尾调 `derive_fn` 生成。
- **零行为回归**：不注册任何特征时，整条流水线与原 89 维基线完全一致。
