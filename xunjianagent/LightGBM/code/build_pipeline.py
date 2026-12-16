# -*- coding: utf-8 -*-
"""build_pipeline.py —— 唯一的特征装配入口
====================================================
消除 train.py / predict.py / agent_api.py 三处重复的 ``feat_v8 = feat_v6 + p02 + p03``
装配逻辑。所有调用方都通过 :func:`build_v8_features` 进入特征工程, 并应用
FeatureRegistry 注册的扩展特征。

流程:
  1. baseline build_features + v6 白名单过滤 (可并入注册的 raw 列)
  2. P0-2 问询记忆 + P0-3 公告事件 (可扩展注册的事件子类型)
  3. P0-4 披露时点异常 disc_* (v8d_disclosure_timing, 内部读披露宽表)
  4. P0-5 新增时序特征 v9b_* (市场回撤 + 事件衰减 + 财务斜率, 共 13 个)
  5. 注册的 derived 列 (调 derive_fn)
  6. 返回 (df_v8, feat_v8), 顺序固定: feat_v6 + p02 + p03 + disc + v9b + extra_raw + derived
"""
import os
import importlib.util
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_v8d():
    """惰性加载 v8d_disclosure_timing 模块 (文件不存在时返回 None, 不报错)。"""
    path = os.path.join(HERE, "v8d_disclosure_timing.py")
    if not os.path.exists(path):
        return None
    try:
        spec = importlib.util.spec_from_file_location("v8d_disclosure_timing", path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    except Exception as e:
        print(f"⚠️ v8d_disclosure_timing 加载失败, 跳过 disc_* 特征: {type(e).__name__}: {e}")
        return None


def _load_v9b():
    """惰性加载 v9b_timeseries_features 模块 (文件不存在时返回 None, 不报错)。"""
    path = os.path.join(HERE, "v9b_timeseries_features.py")
    if not os.path.exists(path):
        return None
    try:
        spec = importlib.util.spec_from_file_location("v9b_timeseries_features", path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    except Exception as e:
        print(f"⚠️ v9b_timeseries_features 加载失败, 跳过 v9b 时序特征: {type(e).__name__}: {e}")
        return None


def build_v8_features(df, bl, fsv6, v8, registry=None):
    """唯一特征装配入口。

    参数
    ----
    df : pandas.DataFrame
        原始样本表 (训练时从 CSV 读, 预测时由调用方传入)。
    bl, fsv6, v8 : module
        已加载的 baseline_lgbm / feat_select_v6 / v8b_filled_events 模块。
    registry : FeatureRegistry, 可选
        特征注册表。None 或空表时等价于基线 89 维契约 (零行为变更)。

    返回
    ----
    (df_v8, feat_v8) : (DataFrame, list[str])
    """
    df = df.copy()
    extra_raw = registry.raw_cols() if registry and not registry.is_empty() else None
    event_specs = registry.event_specs() if registry and not registry.is_empty() else []
    derived_specs = registry.derived_specs() if registry and not registry.is_empty() else []

    # ---- 1) 问询历史 + 行业映射 (与原 build_features 一致) ----
    inq_by_code = bl.load_inquiry_history()
    df["_c"] = df["code"].astype(str).str.zfill(6)
    code2industry = (df.groupby("_c")["industry"]
                     .agg(lambda x: x.value_counts().index[0] if len(x) else None).to_dict())

    # ---- 2) v6 基础特征 (白名单 + 注册的 raw 列) ----
    df_v6, feat_v6 = fsv6.build_v6_features(df, inq_by_code=inq_by_code,
                                            extra_raw_cols=extra_raw)
    # 注册的 raw 列若已在 feat_v6 里 (白名单命中或 build_features 产出), 不重复加;
    # 若没在 feat_v6 里但 df_v6 有该列, 追加进 feat 列表。
    if extra_raw:
        for c in extra_raw:
            if c not in feat_v6 and c in df_v6.columns:
                feat_v6 = feat_v6 + [c]

    # ---- 3) P0-2 问询记忆 ----
    df_v8, p02 = v8.compute_inquiry_memory_features(df_v6, inq_by_code, code2industry)

    # ---- 4) P0-3 公告事件 (含注册的扩展子类型) ----
    annc = pd.read_csv(v8.ANNC_CSV, encoding="utf-8")
    extra_events = [{"name": s.name, "from_col": s.from_col, "windows": s.windows}
                    for s in event_specs] if event_specs else None
    df_v8, p03 = v8.compute_event_features_v8(df_v8, annc, extra_events=extra_events)

    feat_v8 = feat_v6 + p02 + p03

    # ---- 5) P0-4 披露时点异常 disc_* (v8d 模块内部读披露宽表, 不需要外部传参) ----
    v8d = _load_v8d()
    if v8d is not None:
        try:
            df_v8, p04 = v8d.compute_disclosure_timing_features(df_v8)
            feat_v8 = feat_v8 + p04
        except Exception as e:
            print(f"⚠️ disc_* 特征计算失败, 已跳过: {type(e).__name__}: {e}")

    # ---- 6) P0-5 新增时序特征 v9b_* (市场回撤 + 事件衰减 + 财务斜率, 共 13 个) ----
    # 零侵入: 任一步失败都跳过, 绝不影响基线契约。
    # ★默认禁用: 经 5-seed 验证 (v9b_multiseed_check.py) 三组特征均未达标
    #   (ΔF1@opt≤+0.0023, ΔF1(部署)≤-0.0055), 按"达标即入"原则证伪, 不进部署。
    #   设环境变量 V9B_ENABLED=1 可启用 (仅供实验复现, 见 results/v9b_时序特征_实验报告.md)。
    if os.environ.get("V9B_ENABLED", "0") == "1":
        v9b = _load_v9b()
        if v9b is not None:
            try:
                df_v8, p05 = v9b.compute_all_timeseries_features(df_v8)
                feat_v8 = feat_v8 + p05
            except Exception as e:
                print(f"⚠️ v9b 时序特征计算失败, 已跳过: {type(e).__name__}: {e}")

    # ---- 6) 注册的 derived 列 (调 derive_fn 生成) ----
    for spec in derived_specs:
        try:
            df_v8[spec.name] = spec.derive_fn(df_v8)
            feat_v8.append(spec.name)
        except Exception as e:
            print(f"⚠️ 派生特征 {spec.name} 计算失败, 已跳过: {type(e).__name__}: {e}")

    return df_v8, feat_v8
