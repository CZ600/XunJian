# -*- coding: utf-8 -*-
"""v9b_timeseries_features.py —— 新增时序特征（Tier 1 + Tier 2）
=====================================================
在 v8b 89 维基线（v6 白名单 + P0-2 问询记忆 + P0-3 公告事件 + P0-4 披露时点）
基础上，新增 13 个时序特征，直击"半年报/三季报事件驱动型正例"瓶颈。

== 设计依据（与历史证伪项的区别）==
- mkt2_*（12个价量背离，已弃用）: 与 mkt_ret_*/mkt_vol_* 高度共线, 信息冗余。
  本模块的回撤是全新"路径形态"维度, 正交于现有 mkt_*。
- roll_*（3期均值，已弃用）: 均值不携带方向, 与当前值共线, 且证伪为 LGB 行序噪声。
  本模块用最小二乘斜率, 只含方向+速率, 信息量远高于均值。
- inq_acceleration（已删, gain=39）: 问询极稀疏(均1.3次/公司), 差分噪声大。
  本模块的事件衰减和用连续值, 事件密度高一个数量级(均8+次), 稳健得多。

== 三类 13 个特征 ==
P0-5a 市场回撤（4个, 复用 compute_market_features.py 的 PIT 切片范式）:
  mkt_dd_60d         近60日最大回撤 (min of close/cummax(close)-1)
  mkt_dd_20d         近20日最大回撤
  mkt_dist_high_60d  (close[t]-max(high)[60d]) / max(high)[60d]  距高点
  mkt_dist_low_60d   (close[t]-min(low)[60d])  / min(low)[60d]   距低点

P0-5b 事件衰减（5个, 复用 v8b 的 (type,code)->dates 索引 + hist_recency_weighted 衰减算法）:
  evt_recency_weighted        跨所有事件 Σ exp(-Δt/180)
  evt_recency_investigation   仅 investigation 事件衰减和
  evt_recency_restruct        仅 restruct
  evt_recency_price_anomaly   仅 price_anomaly
  evt_recency_risk            investigation+lawsuit+correction+preloss 合并

P0-5c 财务斜率（4个, 复用 v8i 的 (code,report_type) 分组 + 按 t 排序骨架）:
  trend_gm_slope          d_gross_margin 3期斜率
  trend_ar_to_rev_slope   ak_accounts_receivable/total_revenue 3期斜率
  trend_inv_to_rev_slope  ak_inventory/total_revenue 3期斜率
  trend_np_cf_gap_slope   (net_profit - operating_cash_flow) 3期斜率

== 防穿越（PIT 安全）==
- 市场回撤: 只用 date <= t 的日线 (与 compute_market_features.py 一致)
- 事件衰减: np.searchsorted(arr, t, side="left"), 只用 < t 的事件
- 财务斜率: 分组内按 t 升序后, 取 <= 当前 t 的历史期 (含当前期, 与 roll_* 一致)

接入: build_pipeline.build_v8_features 在 P0-4 之后依次调用本模块 3 个 compute_* 函数。
"""
import os
import numpy as np
import pandas as pd
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))          # model_v8/code
BASE_V8 = os.path.dirname(HERE)                              # model_v8
PROJ_BASE = os.path.dirname(BASE_V8)                         # FinanceCompetition
PRICE_DIR = os.path.join(PROJ_BASE, "market_output", "price_daily")
ANNC_CSV = os.path.join(BASE_V8, "data", "announcements_events_filled.csv")

# 事件衰减半衰期常数, 与 baseline_lgbm.py 的 hist_recency_weighted 保持一致
DECAY_DAYS = 180.0

# 各计算函数返回的固定特征列名
MKT_DD_FEAT_COLS = ["mkt_dd_60d", "mkt_dd_20d", "mkt_dist_high_60d", "mkt_dist_low_60d"]
EVT_RECENCY_FEAT_COLS = ["evt_recency_weighted", "evt_recency_investigation",
                         "evt_recency_restruct", "evt_recency_price_anomaly",
                         "evt_recency_risk"]
TREND_FEAT_COLS = ["trend_gm_slope", "trend_ar_to_rev_slope",
                   "trend_inv_to_rev_slope", "trend_np_cf_gap_slope"]


# ============================================================
# P0-5a: 市场回撤特征
# ============================================================
def compute_market_drawdown_features(df_v8):
    """为每个样本计算 4 个市场回撤特征。PIT 安全 (date <= t)。

    复用 compute_market_features.py 的逐公司加载 + PIT 切片范式, 共线脏数据过滤同款。
    """
    df = df_v8.copy()
    for c in MKT_DD_FEAT_COLS:
        df[c] = np.nan

    if not os.path.isdir(PRICE_DIR):
        print(f"⚠️ v9b: 价格目录不存在 {PRICE_DIR}, 市场回撤特征全缺失")
        return df, list(MKT_DD_FEAT_COLS)

    df["_c"] = df["code"].astype(str).str.zfill(6)
    df["t_dt"] = pd.to_datetime(df["t"])

    codes = df["_c"].unique()
    n_done = 0
    n_no_price = 0

    # 按 code 分组, 逐公司处理 (省内存, 同 compute_market_features.main)
    for code in codes:
        price_path = os.path.join(PRICE_DIR, f"{code}.csv")
        if not os.path.exists(price_path) or os.path.getsize(price_path) < 50:
            n_no_price += 1
            continue
        try:
            pdf = pd.read_csv(price_path, encoding="utf-8-sig")
            pdf["date"] = pd.to_datetime(pdf["date"])
        except Exception:
            n_no_price += 1
            continue

        # 脏数据过滤: close<=0 的前复权异常 (同 compute_market_features.py:158)
        pdf = pdf[(pdf["close"] > 0) & (pdf["high"] > 0) & (pdf["low"] > 0)].copy()
        if len(pdf) == 0:
            continue
        pdf = pdf.sort_values("date").reset_index(drop=True)
        date_idx = pd.DatetimeIndex(pdf["date"]).astype(np.int64).values

        close = pdf["close"].values
        high = pdf["high"].values
        low = pdf["low"].values

        sub_mask = df["_c"] == code
        sub_idx = df.index[sub_mask].values
        for idx in sub_idx:
            t = df.loc[idx, "t_dt"]
            # PIT 切片: date <= t
            t_int = np.int64(pd.Timestamp(t).value)
            hi = np.searchsorted(date_idx, t_int, side="right")  # 含 t 当天
            if hi < 20:
                continue  # 样本不足

            close_t = close[hi - 1]
            # --- mkt_dd_60d / mkt_dd_20d: 窗口内最大回撤 ---
            for window, col in [(60, "mkt_dd_60d"), (20, "mkt_dd_20d")]:
                if hi >= window:
                    seg = close[hi - window:hi]
                    cummax = np.maximum.accumulate(seg)
                    dd = seg / cummax - 1.0   # 各点相对历史最高的回撤 (<=0)
                    df.iloc[df.index.get_loc(idx), df.columns.get_loc(col)] = float(np.min(dd))

            # --- mkt_dist_high_60d / mkt_dist_low_60d ---
            if hi >= 60:
                max_high = float(np.max(high[hi - 60:hi]))
                min_low = float(np.min(low[hi - 60:hi]))
                if max_high > 0:
                    df.iloc[df.index.get_loc(idx), df.columns.get_loc("mkt_dist_high_60d")] = \
                        (close_t - max_high) / max_high
                if min_low > 0:
                    df.iloc[df.index.get_loc(idx), df.columns.get_loc("mkt_dist_low_60d")] = \
                        (close_t - min_low) / min_low

        n_done += 1
        if n_done % 300 == 0:
            print(f"  [v9b mkt_dd] 已处理 {n_done}/{len(codes)} 公司")

    df = df.drop(columns=["_c", "t_dt"])
    print(f"  [v9b mkt_dd] 完成: 有价格 {n_done} 家, 无价格 {n_no_price} 家")
    return df, list(MKT_DD_FEAT_COLS)


# ============================================================
# P0-5b: 事件衰减特征
# ============================================================
def compute_event_recency_features(df_v8):
    """为每个样本计算 5 个事件衰减和特征。PIT 安全 (event_date < t)。

    复用 v8b_filled_events.compute_event_features_v8 的 (type,code)->sorted_dates 索引范式,
    衰减算法与 baseline_lgbm.hist_recency_weighted 同款: Σ exp(-Δt/180)。
    """
    df = df_v8.copy()
    for c in EVT_RECENCY_FEAT_COLS:
        df[c] = 0.0

    if not os.path.exists(ANNC_CSV):
        print(f"⚠️ v9b: 事件表不存在 {ANNC_CSV}, 事件衰减特征全为 0")
        return df, list(EVT_RECENCY_FEAT_COLS)

    ev = pd.read_csv(ANNC_CSV, encoding="utf-8")
    ev["dt"] = pd.to_datetime(ev["announcement_date"], errors="coerce")
    ev = ev[ev["dt"].notna()].copy()
    ev["code"] = ev["secucode"].astype(str).str.split(".").str[0].str.zfill(6)

    # 建索引: type -> {code: sorted_dates}, 以及 code -> all_events sorted_dates
    # (与 v8b_filled_events.compute_event_features_v8 第 156-158 行同款)
    print("  [v9b evt_recency] 建立事件索引...")
    type_code_dates = {}
    code_all_dates = {}
    for (code, typ), g in ev.groupby(["code", "event_type"]):
        arr = g["dt"].values.astype("datetime64[D]")
        type_code_dates[(typ, code)] = arr
        code_all_dates.setdefault(code, []).extend(arr)
    # ★ price_anomaly 在 event_subtype 列 (v8b SCHEME1_SUBTYPES), 不在 event_type,
    #   需单独从 event_subtype 建 (type, code) -> dates 索引补齐
    for (code, sub), g in ev[ev["event_subtype"].notna()].groupby(["code", "event_subtype"]):
        type_code_dates[(sub, code)] = g["dt"].values.astype("datetime64[D]")
    # code 级全事件排序去重 (同一天多事件保留, 衰减和会自然加权)
    for code in code_all_dates:
        code_all_dates[code] = np.array(sorted(code_all_dates[code]), dtype="datetime64[D]")

    df["_c"] = df["code"].astype(str).str.zfill(6)
    codes = df["_c"].values
    ts = pd.to_datetime(df["t"]).values.astype("datetime64[D]")

    # 预定义的事件分组
    RISK_TYPES = ["investigation", "lawsuit", "correction", "preloss"]
    # (列名, 取数方式: "all"=code全事件 / 单type / 多type合并)
    GROUPS = [
        ("evt_recency_weighted", "all", None),
        ("evt_recency_investigation", "single", "investigation"),
        ("evt_recency_restruct", "single", "restruct"),
        ("evt_recency_price_anomaly", "single", "price_anomaly"),
        ("evt_recency_risk", "multi", RISK_TYPES),
    ]

    def decay_sum(arr, t):
        """Σ exp(-(t - event_date)/DECAY_DAYS), 只用 event_date < t (PIT)."""
        if arr is None or len(arr) == 0:
            return 0.0
        # PIT: 只用 < t 的事件
        hi = np.searchsorted(arr, t, side="left")
        if hi == 0:
            return 0.0
        past = arr[:hi]
        delta_days = (t - past).astype("timedelta64[D]").astype(np.float64)
        w = np.exp(-delta_days / DECAY_DAYS)
        return float(np.sum(w))

    n = len(df)
    for col, mode, type_arg in GROUPS:
        vals = np.zeros(n, dtype=np.float64)
        for i in range(n):
            code = codes[i]
            t = ts[i]
            if mode == "all":
                arr = code_all_dates.get(code)
            elif mode == "single":
                arr = type_code_dates.get((type_arg, code))
            elif mode == "multi":
                # 合并多个 type 的日期并排序
                merged = []
                for ty in type_arg:
                    a = type_code_dates.get((ty, code))
                    if a is not None:
                        merged.extend(a)
                arr = np.array(sorted(merged), dtype="datetime64[D]") if merged else None
            vals[i] = decay_sum(arr, t)
        df[col] = vals
        # 信号诊断
        if "label" in df.columns:
            pos = df.loc[df.label == 1, col].mean()
            neg = df.loc[df.label == 0, col].mean()
            print(f"    {col:<30} 正例均={pos:.3f} 负例均={neg:.3f} 比值={pos/(neg+0.001):.2f}")

    df = df.drop(columns=["_c"])
    return df, list(EVT_RECENCY_FEAT_COLS)


# ============================================================
# P0-5c: 财务斜率特征
# ============================================================
def _slope(y):
    """3期最小二乘斜率。y 长度>=2 才算, 否则 NaN。"""
    y = np.asarray(y, dtype=np.float64)
    mask = ~np.isnan(y)
    if mask.sum() < 2:
        return np.nan
    x = np.where(mask)[0].astype(np.float64)
    # 用最小二乘斜率, 期序号 x=[0,1,2] (不含缺失的实际位置)
    return float(np.polyfit(x, y[mask], 1)[0])


def compute_finance_trend_features(df_v8):
    """为每个样本计算 4 个财务 3 期斜率特征。PIT 安全 (分组内 <= 当前 t 的历史期)。

    复用 v8i_quarter_merge.py 的 (code, report_type) 分组 + 按 t 排序骨架,
    用斜率替代均值 (roll_3 均值已被证伪为 LGB 行序噪声)。
    """
    df = df_v8.copy()
    for c in TREND_FEAT_COLS:
        df[c] = np.nan

    # 校验输入列齐全
    required = ["code", "report_type", "t", "d_gross_margin",
                "ak_accounts_receivable", "ak_inventory", "total_revenue",
                "net_profit", "operating_cash_flow"]
    miss = [c for c in required if c not in df.columns]
    if miss:
        print(f"⚠️ v9b: 样本表缺列 {miss}, 财务斜率特征全缺失")
        return df, list(TREND_FEAT_COLS)

    df["_c"] = df["code"].astype(str).str.zfill(6)
    df["_t"] = pd.to_datetime(df["t"])

    # 派生比率列 (滚动计算用)。盈利质量用 (净利润-经营CF)/营收 标准化,
    # 避免绝对金额量纲导致斜率跨公司不可比 (原绝对值斜率达 1e8 量级)。
    rev = df["total_revenue"].replace(0, np.nan)
    df["_ar_to_rev"] = df["ak_accounts_receivable"] / rev
    df["_inv_to_rev"] = df["ak_inventory"] / rev
    df["_np_cf_gap"] = (df["net_profit"] - df["operating_cash_flow"]) / rev

    field_map = {
        "trend_gm_slope": "d_gross_margin",
        "trend_ar_to_rev_slope": "_ar_to_rev",
        "trend_inv_to_rev_slope": "_inv_to_rev",
        "trend_np_cf_gap_slope": "_np_cf_gap",
    }

    n = len(df)
    # 按 (code, report_type) 分组, 组内按 t 升序, 取每个样本的最近3期(含当前期)算斜率
    # 用排序后的位置索引实现 PIT: 当前样本只用其之前(含自身)的同组样本
    df["_orig_idx"] = np.arange(n)
    # 稳定排序: 先 t 再 orig_idx (同 t 时保留原顺序)
    sorted_df = df.sort_values(["_c", "report_type", "_t", "_orig_idx"]).reset_index(drop=True)

    # 各特征列的斜率结果容器
    slope_results = {col: np.full(n, np.nan) for col in TREND_FEAT_COLS}

    for (code, rt), g in sorted_df.groupby(["_c", "report_type"], sort=False):
        if len(g) < 2:
            continue
        orig_indices = g["_orig_idx"].values
        # 对每个特征, 用 .rolling(3) 取最近3期 (含当前) 算斜率
        for out_col, src_col in field_map.items():
            series = g[src_col].reset_index(drop=True)
            # rolling(3, min_periods=2).apply(_slope) — 注意 apply 对每个窗口传该窗口的值
            rolled = series.rolling(window=3, min_periods=2).apply(_slope, raw=True)
            # 写回原始行索引位置
            valid = rolled.notna().values
            if valid.any():
                slope_results[out_col][orig_indices[valid]] = rolled.values[valid]

    for col in TREND_FEAT_COLS:
        df[col] = slope_results[col]
        if "label" in df.columns:
            pos = df.loc[df.label == 1, col].mean()
            neg = df.loc[df.label == 0, col].mean()
            print(f"    {col:<28} 正例均={pos:.3f} 负例均={neg:.3f} 差值={pos-neg:+.3f}")

    df = df.drop(columns=["_c", "_t", "_ar_to_rev", "_inv_to_rev", "_np_cf_gap", "_orig_idx"])
    return df, list(TREND_FEAT_COLS)


# ============================================================
# 一站式入口（供 build_pipeline 调用）
# ============================================================
def compute_all_timeseries_features(df_v8):
    """依次计算 P0-5a/5b/5c 三类特征, 返回 (df, feat_cols 合并列表)。"""
    df, cols_a = compute_market_drawdown_features(df_v8)
    df, cols_b = compute_event_recency_features(df)
    df, cols_c = compute_finance_trend_features(df)
    return df, cols_a + cols_b + cols_c


if __name__ == "__main__":
    # 自测: 对 v5 样本跑一遍, 检查分布与信号 (参照 v8d_disclosure_timing.py:219-237)
    SAMPLES = os.path.join(BASE_V8, "data", "train_samples_v5.csv")
    print(f"加载样本: {SAMPLES}")
    df = pd.read_csv(SAMPLES, encoding="utf-8-sig")
    print(f"样本: {len(df)} 行")

    print("\n[P0-5a] 市场回撤特征...")
    df_a, cols_a = compute_market_drawdown_features(df.copy())

    print("\n[P0-5b] 事件衰减特征...")
    df_b, cols_b = compute_event_recency_features(df_a)

    print("\n[P0-5c] 财务斜率特征...")
    df_c, cols_c = compute_finance_trend_features(df_b)

    all_cols = cols_a + cols_b + cols_c
    print(f"\n新增 {len(all_cols)} 个特征: {all_cols}")

    # 覆盖率 + 信号验证 (Test 集)
    print("\n[覆盖率 + 信号验证 (Test集)]")
    test = df_c[df_c["split"] == "Test"]
    pos = test[test["label"] == 1]
    neg = test[test["label"] == 0]
    print(f"{'特征':<28} {'非空率':>8} {'正例均':>10} {'负例均':>10} {'差值':>9}")
    print("-" * 70)
    for c in all_cols:
        s = test[c]
        non_nan = s.notna().mean() * 100
        pv = pos[c].mean()
        nv = neg[c].mean()
        diff = pv - nv if (pv == pv and nv == nv) else float("nan")
        print(f"{c:<28} {non_nan:>7.1f}% {pv:>10.3f} {nv:>10.3f} {diff:>+9.3f}")
