# -*- coding: utf-8 -*-
"""te_maps.py —— 目标编码 (TE) 映射的持久化与推理期应用
====================================================
背景: baseline_lgbm.build_features 在每个批次上就地重算 5 个 TE 列。
该口径在"单行预测"时会退化为样本自身标签 (批次只有 1 行时, 分组均值=自身 label,
等于把历史真实结果喂给模型, 实测 5 个 TE 全等于 label)。

本模块把训练期 TE 映射固化为模型产物 (models/te_maps.json), 推理时加载并覆盖
TE 列 —— 查不到的类别回退训练先验。公式与 baseline_lgbm.build_features 严格一致:
  - industry / fy / report_type: smooth_n=10
  - hist_cnt_bucket / days_bucket: smooth_n=20
  - 先验 = Train 集 label 均值

典型流程::

    # 训练 (train.py): 特征工程后
    te = compute_te_maps(df_v8)
    save_te_maps(te, "models/te_maps.json")

    # 推理 (agent_api.predict): 特征工程后覆盖
    te = load_te_maps("models/te_maps.json")
    apply_te_maps(df_v8, te)
"""
import json
import os

import numpy as np
import pandas as pd

TE_SPEC = {
    # TE 列 -> (取键表达式, 平滑样本数)  键表达式对应 df 中的列名或分桶函数名
    "industry_te": ("industry", 10),
    "fy_te": ("fy", 10),
    "report_type_te": ("report_type", 10),
    "hist_cnt_bucket_te": ("_hist_cnt_b", 20),
    "days_bucket_te": ("_days_b", 20),
}


def _cnt_bucket(x):
    """历史问询次数分桶 (与 baseline_lgbm.build_features 一致)。"""
    if pd.isna(x) or x == 0: return "0"
    if x == 1: return "1"
    if x == 2: return "2"
    if x <= 5: return "3-5"
    if x <= 10: return "6-10"
    return "10+"


def _days_bucket(x):
    """距上次问询天数分桶 (与 baseline_lgbm.build_features 一致)。"""
    if pd.isna(x) or x >= 9000: return "never"
    if x <= 30: return "<=30"
    if x <= 90: return "30-90"
    if x <= 180: return "90-180"
    if x <= 365: return "180-365"
    if x <= 730: return "365-730"
    return ">730"


def _te_keys(df):
    """返回 (DataFrame[各键列], 键表达式列表), 与 TE_SPEC 顺序一致。"""
    keys = pd.DataFrame(index=df.index)
    keys["industry"] = df["industry"]
    keys["fy"] = df["fy"]
    keys["report_type"] = df["report_type"]
    keys["_hist_cnt_b"] = df["hist_inquiry_count"].apply(_cnt_bucket)
    keys["_days_b"] = df["days_since_last_inq"].apply(_days_bucket)
    return keys


def compute_te_maps(df_v8):
    """从特征工程后的样本表 (含 split/label) 计算 5 个 TE 列的持久化映射。

    只用 split=="Train" 的行统计; 返回可 json 序列化的 dict
    (所有键统一转 str, 便于 JSON 落盘与跨类型查找)。
    """
    tr = df_v8[df_v8["split"] == "Train"]
    if len(tr) == 0:
        raise ValueError("compute_te_maps 需要 split=='Train' 的行, 得到 0 行")
    prior = float(tr["label"].mean())
    keys = _te_keys(tr)
    maps = {}
    for _, (key_expr, smooth_n) in TE_SPEC.items():
        stats = tr.assign(_k=keys[key_expr].values).groupby("_k")["label"].agg(["mean", "count"])
        smoothed = (stats["count"] * stats["mean"] + smooth_n * prior) / (stats["count"] + smooth_n)
        maps[key_expr] = {str(k): float(v) for k, v in smoothed.items()}
    return {"prior": prior, "n_train": int(len(tr)), "maps": maps}


def save_te_maps(te, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(te, f, ensure_ascii=False, indent=2)


def load_te_maps(path):
    """加载持久化 TE 映射; 文件不存在返回 None (调用方回退旧口径)。"""
    if not path or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def apply_te_maps(df_v8, te):
    """就地覆盖 df_v8 的 5 个 TE 列为持久化映射值 (查不到回退先验)。

    df_v8 必须含 industry / fy / report_type / hist_inquiry_count /
    days_since_last_inq 列 (build_v8_features 的产物均满足)。
    """
    if te is None:
        return df_v8
    prior = float(te.get("prior", 0.0))
    maps = te.get("maps", {})
    keys = _te_keys(df_v8)
    for te_col, (key_expr, _smooth_n) in TE_SPEC.items():
        if te_col not in df_v8.columns:
            continue
        mapping = maps.get(key_expr, {})
        df_v8[te_col] = keys[key_expr].map(
            lambda k, _m=mapping: _m.get(str(k), prior))
    return df_v8
