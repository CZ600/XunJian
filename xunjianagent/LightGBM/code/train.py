# -*- coding: utf-8 -*-
"""train.py —— 训练 v8b + HybridB 模型并保存所有产物
==================================================
复现当前最强基线 (v8b 全量 89 维特征 + HybridB 集成):
  - 单模型 (M1, 全量回退, 用于半年报/三季报兜底)
  - 年报专属子模型
  - 一季报专属子模型

阈值规则 (与 v8c_per_report_type.py 严格一致):
  - 年报   : 年报子模型 + 年报 Validation 最优 F1 阈值
  - 一季报 : 一季报子模型 + 一季报 Validation 最优 F1 阈值
  - 半年报/三季报 : 单模型 + 单模型全局 Validation 最优阈值

产物保存到 model_v8/models/:
  model_single.txt, model_annual.txt, model_q1.txt, meta.json(特征列表+阈值+样本量)

特征体系可通过 FeatureRegistry 扩展 (见 feature_registry.py):
  不注册任何新特征时, 行为与原 89 维基线完全一致。

依赖: numpy pandas lightgbm scikit-learn
运行: cd model_v8/code && python train.py
"""
import os, sys, json, time, importlib.util
import numpy as np, pandas as pd
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
DATA = os.path.join(BASE, "data")
OUT  = os.path.join(BASE, "models")
os.makedirs(OUT, exist_ok=True)

RTS = ["年报", "一季报", "半年报", "三季报"]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


bl  = _load("baseline_lgbm", os.path.join(HERE, "baseline_lgbm.py"))
fsv6 = _load("feat_select_v6", os.path.join(HERE, "feat_select_v6.py"))
v8  = _load("v8b", os.path.join(HERE, "v8b_filled_events.py"))
v8c = _load("v8c", os.path.join(HERE, "v8c_per_report_type.py"))
contrib = _load("contribution", os.path.join(HERE, "contribution.py"))
pipeline = _load("build_pipeline", os.path.join(HERE, "build_pipeline.py"))
registry_mod = _load("feature_registry", os.path.join(HERE, "feature_registry.py"))
te_maps_mod = _load("te_maps", os.path.join(HERE, "te_maps.py"))

# v6 部署协议: 标签可信版样本表 (t<=2024-10-04, 2025+ 假 0 已剔除, 见
# data/train_samples_v6_clean.说明.md) + 官方公司划分 (dataset_split_official.csv)。
bl.SAMPLES_CSV = os.path.join(DATA, "train_samples_v6_clean.csv")
OFFICIAL_SPLIT_CSV = os.path.join(DATA, "dataset_split_official.csv")

REGISTRY_PATH = os.path.join(OUT, "feature_registry.json")


def load_registry():
    """加载特征注册表 (文件不存在返回空表, 不报错)。"""
    return registry_mod.FeatureRegistry(REGISTRY_PATH)


def apply_official_split(df):
    """用官方公司级 Train/Validation/Test 划分覆盖样本表的 split 列。

    官方划分来自数据集附带的 dataset_split_labels.csv (1957 家, 7:1:2 按公司),
    与样本表原有随机划分 96% 一致; 以官方为准对齐评测口径。
    未匹配到的行保留原 split (理论上不存在: 样本表公司是官方集合的子集)。
    """
    sl = pd.read_csv(OFFICIAL_SPLIT_CSV)
    code6 = sl["secucode"].astype(str).str.split(".").str[0]
    split_map = dict(zip(code6, sl["split"]))
    original = df["split"].copy()
    codes = df["code"].astype(str).str.zfill(6)
    matched = codes.map(split_map)
    n_diff = int((matched.notna() & (matched != original)).sum())
    df["split"] = matched.fillna(original)
    print(f"官方划分覆盖: 匹配 {int(matched.notna().sum())}/{len(df)} 行, "
          f"与原划分不一致 {n_diff} 行")
    return df


def build_features(registry=None):
    """v6 部署协议的特征工程: v6_clean 样本 + 官方划分, 经 build_pipeline 统一入口。

    registry : FeatureRegistry, 可选。None 时读 REGISTRY_PATH (可能为空表)。
    """
    if registry is None:
        registry = load_registry()
    df = pd.read_csv(bl.SAMPLES_CSV, encoding="utf-8")
    df = apply_official_split(df)
    return pipeline.build_v8_features(df, bl, fsv6, v8, registry=registry)


def train_models(df_v8, feat_v8, save=True, verbose=True):
    """训练 3 个 HybridB 子模型 + 算阈值。供 main() 和 ModelV8.retrain_and_refresh() 复用。

    参数
    ----
    df_v8 : DataFrame        已完成特征工程的样本表 (含 split/label/report_type)。
    feat_v8 : list[str]      特征列名顺序。
    save : bool              是否落盘 model_*.txt + meta.json + 贡献度 CSV。

    返回
    ----
    dict: {"models": {single,annual,q1}, "thresholds": {global,annual,q1},
           "meta": {...}, "n_train"/"n_val"/"n_test"}
    """
    t0 = time.time()
    tr = df_v8[df_v8.split == "Train"].reset_index(drop=True)
    va = df_v8[df_v8.split == "Validation"].reset_index(drop=True)
    te = df_v8[df_v8.split == "Test"].reset_index(drop=True)
    if verbose:
        print(f"样本: Train={len(tr)} Val={len(va)} Test={len(te)}")

    # 1) 单模型 (全量回退)
    m_single = v8c.train_model(tr[feat_v8], tr["label"], va[feat_v8], va["label"], len(tr))
    thr_global = v8c.find_best_thr(va["label"].values, m_single.predict(va[feat_v8]))
    if verbose:
        print(f"全局阈值: {thr_global:.4f}")

    # 2) 年报子模型
    tr_a, va_a = tr[tr.report_type == "年报"], va[va.report_type == "年报"]
    m_annual = v8c.train_model(tr_a[feat_v8], tr_a["label"], va_a[feat_v8], va_a["label"], len(tr_a))
    thr_annual = v8c.find_best_thr(va_a["label"].values, m_annual.predict(va_a[feat_v8]))
    if verbose:
        print(f"年报阈值: {thr_annual:.4f}")

    # 3) 一季报子模型
    tr_q, va_q = tr[tr.report_type == "一季报"], va[va.report_type == "一季报"]
    m_q1 = v8c.train_model(tr_q[feat_v8], tr_q["label"], va_q[feat_v8], va_q["label"], len(tr_q))
    thr_q1 = v8c.find_best_thr(va_q["label"].values, m_q1.predict(va_q[feat_v8]))
    if verbose:
        print(f"一季报阈值: {thr_q1:.4f}")

    meta = {
        "feature_list": feat_v8,
        "thr_global": thr_global,
        "thr_annual": thr_annual,
        "thr_q1": thr_q1,
        "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
        "strategy": "HybridB: 年报+一季报独立子模型出题, 半年报/三季报用单模型全局阈值兜底",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    models = {"single": m_single, "annual": m_annual, "q1": m_q1}

    if save:
        m_single.save_model(os.path.join(OUT, "model_single.txt"))
        m_annual.save_model(os.path.join(OUT, "model_annual.txt"))
        m_q1.save_model(os.path.join(OUT, "model_q1.txt"))
        with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2, default=float)
        # 持久化训练期 TE 映射: 推理期 (尤其单行预测) 用冻结映射, 避免 TE 退化为
        # 批内自身标签 (见 te_maps.py 模块注释)
        te_maps_mod.save_te_maps(te_maps_mod.compute_te_maps(df_v8),
                                 os.path.join(OUT, "te_maps.json"))
        _save_contribution(models, feat_v8, tr)

    return {
        "models": models,
        "thresholds": {"global": thr_global, "annual": thr_annual, "q1": thr_q1},
        "meta": meta,
        "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
    }


def _save_contribution(models, feat_v8, tr_df):
    """算贡献度并落盘综合榜 + 各子模型分榜。"""
    rt_counts = tr_df["report_type"].value_counts().to_dict()
    weights = {
        "annual": float(rt_counts.get("年报", 0)),
        "q1":     float(rt_counts.get("一季报", 0)),
        "single": float(rt_counts.get("半年报", 0) + rt_counts.get("三季报", 0)),
    }
    summary, per_model = contrib.compute_contribution(
        models, feat_v8, weights=weights, method="gain", top_n=30)
    contrib.export_top_features(summary, out_path=os.path.join(OUT, "feature_contribution.csv"), top_n=30)
    for nm, df_imp in per_model.items():
        contrib.export_top_features(
            df_imp.assign(rank=range(1, len(df_imp) + 1)),
            out_path=os.path.join(OUT, f"feature_contribution_{nm}.csv"), top_n=len(df_imp))
    return summary, per_model


def main():
    t0 = time.time()
    registry = load_registry()
    df_v8, feat_v8 = build_features(registry=registry)
    print(f"特征数: {len(feat_v8)}"
          + (f" (含注册表扩展 {len(registry)} 项)" if not registry.is_empty() else " (基线 89 维)"))

    result = train_models(df_v8, feat_v8, save=True, verbose=True)
    meta = result["meta"]

    print(f"\n已保存 3 个模型 + meta.json -> {OUT}")
    print(f"特征贡献度榜已保存: feature_contribution.csv (+ 3 个子模型分榜)")
    # 重新读贡献度文件并打印 (train_models 内已落盘)
    summary_df = pd.read_csv(os.path.join(OUT, "feature_contribution.csv"))
    print("\n【贡献度综合榜 top 20】")
    print(summary_df.head(20).to_string(index=False))
    print(f"耗时: {meta['elapsed_sec']}s")


if __name__ == "__main__":
    main()
