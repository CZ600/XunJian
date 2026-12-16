# -*- coding: utf-8 -*-
"""contribution.py —— 特征贡献度计算与导出
====================================================
对已训练的 LightGBM 子模型计算特征贡献度, 输出"贡献度最高的若干特征"列表。

支持两种来源:
  - method="gain"  (默认): 调 model.feature_importance(importance_type="gain"),
                          零额外依赖, 与 baseline_lgbm.analyze_features 同口径。
  - method="shap"  (预留): 对每个 booster 算 |SHAP| 均值, 更精确但需 pip install shap。
                          未安装 shap 时抛带提示的 ImportError。

多模型聚合: 按各模型权重加权求和 gain, 归一化后排序, 得到一个综合榜;
另返回每个子模型各自的完整榜单, 便于细分分析。
"""
import numpy as np
import pandas as pd


def _importance_gain(booster, feat_list):
    """从单个 booster 取 gain / split 重要性 (对齐 feat_list 顺序)."""
    gain = booster.feature_importance(importance_type="gain")
    split = booster.feature_importance(importance_type="split")
    # LightGBM 的 feature_name 顺序应与 feat_list 一致, 这里做一次防御性对齐
    names = booster.feature_name()
    if list(names) != list(feat_list):
        # 顺序不一致时按 booster 自身顺序取值, 再映射回 feat_list
        gmap = dict(zip(names, gain))
        smap = dict(zip(names, split))
        gain = np.array([float(gmap.get(f, 0.0)) for f in feat_list])
        split = np.array([int(smap.get(f, 0)) for f in feat_list])
    else:
        gain = np.asarray(gain, dtype=float)
        split = np.asarray(split, dtype=int)
    return gain, split


def _importance_shap(booster, X):
    """用 SHAP 算特征重要性 (|SHAP| 的均值), 返回与特征等长的一维数组。"""
    try:
        import shap
    except ImportError as e:
        raise ImportError(
            "method='shap' 需要 shap 库, 请先安装: pip install shap"
        ) from e
    explainer = shap.TreeExplainer(booster)
    sv = explainer.shap_values(X)
    # 二分类 shap 可能是 list[2] 或 (n, d, 2), 取正例类
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    # |SHAP| 均值作为该特征贡献度
    return np.abs(sv).mean(axis=0)


def compute_contribution(models, feat_list, weights=None, method="gain",
                         top_n=20, X=None):
    """计算特征贡献度, 输出综合榜 + 各子模型榜。

    参数
    ----
    models : dict[str, lightgbm.Booster]
        子模型集合, 形如 {"single": booster, "annual": booster, "q1": booster}。
    feat_list : list[str]
        特征名顺序 (须与各 booster 训练时一致, 通常来自 meta.json["feature_list"])。
    weights : dict[str, float], 可选
        各模型权重 (默认等权)。train/predict 可传入各报告类型样本量做加权。
        缺失的 key 按 0 处理。
    method : str
        "gain" (默认, 零依赖) 或 "shap" (需提供 X 并安装 shap)。
    top_n : int
        综合榜保留前 N 个特征。
    X : pandas.DataFrame, 可选
        仅 method="shap" 时需要, 用于计算 SHAP 值的样本 (建议抽样几百行)。

    返回
    ----
    summary : pandas.DataFrame
        列 [feature, gain, split, rank] —— 加权归一化后的综合贡献度榜 (top_n 行)。
        gain 列已按总权重归一化到 [0, 1]。
    per_model : dict[str, pandas.DataFrame]
        每个子模型各自的完整贡献度榜, 列 [feature, gain, split], 按 gain 降序。
    """
    if not models:
        raise ValueError("models 不能为空")
    if feat_list is None or len(feat_list) == 0:
        raise ValueError("feat_list 不能为空")
    if method not in ("gain", "shap"):
        raise ValueError(f"不支持的 method={method!r}, 仅支持 'gain' / 'shap'")

    if weights is None:
        weights = {k: 1.0 for k in models}
    total_w = sum(float(weights.get(k, 0.0)) for k in models)
    if total_w <= 0:
        raise ValueError(f"weights 全为 0 或负, 无法归一化: {weights}")

    per_model = {}
    agg_gain = np.zeros(len(feat_list), dtype=float)
    agg_split = np.zeros(len(feat_list), dtype=float)

    for name, booster in models.items():
        if method == "gain":
            gain, split = _importance_gain(booster, feat_list)
        else:  # shap
            if X is None:
                raise ValueError("method='shap' 需要传入样本 X")
            imp = _importance_shap(booster, X[feat_list])
            gain = np.asarray(imp, dtype=float)
            split = _importance_gain(booster, feat_list)[1]  # split 仅 gain 模式有意义, 这里仅作占位
        w = float(weights.get(name, 0.0)) / total_w
        agg_gain += gain * w
        agg_split += split * w
        per_model[name] = (
            pd.DataFrame({"feature": feat_list, "gain": gain, "split": split})
            .sort_values("gain", ascending=False)
            .reset_index(drop=True)
        )

    # 归一化综合 gain 到 [0,1] (按最大值), 便于跨实验比较
    gmax = agg_gain.max()
    norm_gain = agg_gain / gmax if gmax > 0 else agg_gain
    summary = (
        pd.DataFrame({"feature": feat_list, "gain": norm_gain, "split": agg_split})
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )
    summary.insert(0, "rank", np.arange(1, len(summary) + 1))
    summary = summary.head(int(top_n)).reset_index(drop=True)
    return summary, per_model


def export_top_features(summary, out_path=None, top_n=20):
    """把综合贡献度榜写 CSV (utf-8-sig), 并返回 (截断到 top_n 的) DataFrame。

    out_path=None 时只返回不落盘。
    """
    out = summary.head(int(top_n)).reset_index(drop=True)
    if out_path:
        import os
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        out.to_csv(out_path, index=False, encoding="utf-8-sig")
    return out


def print_contribution(summary, per_model=None, top_n=20):
    """控制台打印综合榜 (可选各子模型榜), 便于交互查看。"""
    print("\n" + "=" * 70)
    print("【特征贡献度 综合榜】(归一化 gain, 越大越重要)")
    print("=" * 70)
    with pd.option_context("display.max_rows", None, "display.width", 120):
        print(summary.head(int(top_n)).to_string(index=False))
    if per_model:
        for name, df in per_model.items():
            print("\n" + "-" * 70)
            print(f"子模型 [{name}] 贡献度榜 (top {top_n})")
            print("-" * 70)
            print(df.head(int(top_n)).to_string(index=False))
