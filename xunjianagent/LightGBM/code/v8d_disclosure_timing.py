# -*- coding: utf-8 -*-
"""v8d_disclosure_timing.py —— P0 披露时点异常特征
=====================================================
直击"披露质量存疑"这一问询触发点。从 sz_disclosure_output/all_periodic_disclosure_wide.csv
(每家每年每类报告的实际披露日) 派生 5 个 disc_* 特征:

  disc_days_to_deadline   : 披露日 t - 法定最后期限日 (负=提前, 正=踩点/延期)
  disc_is_last_minute     : abs(days_to_deadline) <= 7 (0/1, 最后时刻披露)
  disc_gap_days           : 本次 t - 上次同类报告 t (同类报告披露间隔)
  disc_gap_vs_industry    : gap - 同行业同类型中位数间隔 (行业标准化)
  disc_gap_vs_history     : gap - 该公司历史同类均值 (自身标准化, 5年序列短故行业兜底)

防穿越 (PIT 安全):
  - 历史披露日只用 fy <= 当前样本 fy 的记录 (不能用未来财年的披露日)
  - "上次同类报告"严格指 fy < 当前 fy 的最近一次同类报告披露日

接入: build_pipeline.build_v8_features 在 P0-3 之后调用 compute_disclosure_timing_features(df_v8)。
"""
import os
import numpy as np
import pandas as pd
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))      # model_v8/code
BASE_V8 = os.path.dirname(HERE)                          # model_v8
PROJ_BASE = os.path.dirname(BASE_V8)                     # FinanceCompetition
DISC_CSV = os.path.join(PROJ_BASE, "sz_disclosure_output",
                        "all_periodic_disclosure_wide.csv")

# 法定披露期限最后日 (month, day)。年报 4/30、半年报 8/31、一季报 4/30、三季报 10/31。
# 注意: 一季报和年报的法定截止都是 4/30, 但年报的 fy 对应当年, 一季报 fy 也对应当年。
DEADLINE = {
    "年报": (4, 30),
    "半年报": (8, 31),
    "一季报": (4, 30),
    "三季报": (10, 31),
}

# report_type → 披露宽表中的列名
RT_TO_COL = {"年报": "年报", "半年报": "半年报", "一季报": "一季报", "三季报": "三季报"}

DISC_FEAT_COLS = [
    "disc_days_to_deadline",
    "disc_is_last_minute",
    "disc_gap_days",
    "disc_gap_vs_industry",
    "disc_gap_vs_history",
]


def _parse_date_safe(x):
    """安全解析日期字符串, 失败返回 NaT。"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return pd.NaT
    s = str(x).strip()
    if not s or s.lower() == "nan":
        return pd.NaT
    try:
        return pd.to_datetime(s, errors="coerce")
    except Exception:
        return pd.NaT


def load_disclosure_history():
    """加载披露日宽表, 构建历史查询结构。

    返回:
        hist_by_code_rt : {(code, report_type): [(fy, disclosure_date), ...] 按 fy 升序}
            用于 PIT 安全地查"上次同类报告"和"历史同类均值"。
    """
    if not os.path.exists(DISC_CSV):
        print(f"⚠️ v8d: 披露宽表不存在: {DISC_CSV}, disc_* 特征将全为缺失值")
        return {}

    df = pd.read_csv(DISC_CSV, encoding="utf-8-sig")
    df["code"] = df["secCode"].astype(str).str.split(".").str[0].str.zfill(6)

    hist_by_code_rt = {}
    for _, row in df.iterrows():
        code = row["code"]
        fy = row.get("fiscal_year")
        if fy is None or (isinstance(fy, float) and np.isnan(fy)):
            continue
        try:
            fy = int(fy)
        except (ValueError, TypeError):
            continue
        for rt, col in RT_TO_COL.items():
            d = _parse_date_safe(row.get(col))
            if pd.isna(d):
                continue
            key = (code, rt)
            hist_by_code_rt.setdefault(key, []).append((fy, d))

    # 每个 (code, rt) 按 fy 升序
    for key in hist_by_code_rt:
        hist_by_code_rt[key].sort(key=lambda x: x[0])

    return hist_by_code_rt


def compute_disclosure_timing_features(df_v8):
    """为 df_v8 的每个样本计算 disc_* 披露时点特征。

    参数
    ----
    df_v8 : pandas.DataFrame
        已含 code, t, fy, report_type, industry 列 (baseline/v6/P0-2/P0-3 装配后的表)。

    返回
    ----
    (df_v8, DISC_FEAT_COLS) : (DataFrame, list[str])
        在 df_v8 上追加 5 个 disc_* 列, 返回特征名列表 (顺序固定)。
    """
    df = df_v8.copy()
    # 初始化为缺失
    for c in DISC_FEAT_COLS:
        df[c] = np.nan

    hist_by_code_rt = load_disclosure_history()
    if not hist_by_code_rt:
        return df, list(DISC_FEAT_COLS)

    # ---- 预计算: 同行业同类型的间隔中位数 (用于行业兜底) ----
    # 先算每个样本自身的 gap, 再聚合行业中位数 (两遍)
    n = len(df)
    codes = df["code"].astype(str).str.zfill(6).values
    ts = pd.to_datetime(df["t"]).values
    fys = df["fy"].values
    rts = df["report_type"].values
    industries = df["industry"].values if "industry" in df.columns else np.array([None] * n)

    # 第一遍: 算每个样本的 days_to_deadline, is_last_minute, gap_days
    gaps = np.full(n, np.nan)
    for i in range(n):
        code = codes[i]
        t = pd.Timestamp(ts[i])
        fy = int(fys[i])
        rt = rts[i]

        # --- days_to_deadline ---
        dl = DEADLINE.get(rt)
        if dl is not None:
            try:
                # 法定最后日: 用 t 所在年份? 不对, 应该用报告期对应的截止年。
                # 年报 fy 对应的截止日是 (fy+1) 年的 4/30 (如 2021 年报在 2022/4/30 前披露)
                # 一季报/半年报/三季报 fy 当年截止 (2021 一季报在 2021/4/30 前)
                if rt == "年报":
                    deadline_year = fy + 1
                else:
                    deadline_year = fy
                deadline_date = pd.Timestamp(year=deadline_year, month=dl[0], day=dl[1])
                df.iloc[i, df.columns.get_loc("disc_days_to_deadline")] = (t - deadline_date).days
                d2d = (t - deadline_date).days
                df.iloc[i, df.columns.get_loc("disc_is_last_minute")] = int(abs(d2d) <= 7)
            except Exception:
                pass

        # --- gap_days: 本次 t - 上次同类报告 t (PIT: 只用 fy < 当前 fy 的历史) ---
        key = (code, rt)
        hist = hist_by_code_rt.get(key, [])
        # PIT 安全: 只保留 fy < 当前 fy 的记录
        past = [(h_fy, h_d) for h_fy, h_d in hist if h_fy < fy]
        if past:
            # 上次同类报告 = fy 最大的那个 (已升序)
            last_fy, last_d = past[-1]
            gap = (t - last_d).days
            gaps[i] = gap
            df.iloc[i, df.columns.get_loc("disc_gap_days")] = gap

    # 第二遍: 行业中位数 + 历史均值 (向量化, 用第一遍的 gaps)
    # 构造 (industry, rt) → gap 中位数
    ind_rt_medians = {}
    valid = ~np.isnan(gaps)
    for i in range(n):
        if not valid[i]:
            continue
        kr = (industries[i], rts[i])
        ind_rt_medians.setdefault(kr, []).append(gaps[i])
    for kr in ind_rt_medians:
        arr = np.array(ind_rt_medians[kr])
        ind_rt_medians[kr] = float(np.median(arr)) if len(arr) > 0 else np.nan

    # 第三遍: 算 gap_vs_industry 和 gap_vs_history
    for i in range(n):
        code = codes[i]
        fy = int(fys[i])
        rt = rts[i]
        ind = industries[i]
        gap = gaps[i]

        if np.isnan(gap):
            continue

        # gap_vs_industry: gap - 同行业同类型中位数
        med = ind_rt_medians.get((ind, rt), np.nan)
        if not np.isnan(med):
            df.iloc[i, df.columns.get_loc("disc_gap_vs_industry")] = gap - med

        # gap_vs_history: gap - 该公司历史同类间隔均值
        # 历史同类间隔: 用该公司 (fy-1 vs fy-2), (fy-2 vs fy-3) ... 的连续披露日差
        key = (code, rt)
        hist = hist_by_code_rt.get(key, [])
        past = [(h_fy, h_d) for h_fy, h_d in hist if h_fy < fy]
        if len(past) >= 2:
            # 历史间隔天数序列
            hist_gaps = []
            for j in range(1, len(past)):
                dg = (past[j][1] - past[j - 1][1]).days
                if dg == dg:  # 非 NaT
                    hist_gaps.append(dg)
            if hist_gaps:
                hist_mean = float(np.mean(hist_gaps))
                df.iloc[i, df.columns.get_loc("disc_gap_vs_history")] = gap - hist_mean

    return df, list(DISC_FEAT_COLS)


if __name__ == "__main__":
    # 自测: 对 v5 样本表跑一遍, 检查 disc_* 分布
    SAMPLES = os.path.join(BASE_V8, "data", "train_samples_v5.csv")
    df = pd.read_csv(SAMPLES, encoding="utf-8-sig")
    print(f"样本: {len(df)} 行")
    df_out, cols = compute_disclosure_timing_features(df)
    print(f"\ndisc_* 特征: {cols}")
    for c in cols:
        s = df_out[c]
        print(f"  {c}: 非空 {s.notna().sum()}/{len(s)} ({s.notna().mean()*100:.1f}%), "
              f"mean={s.mean():.2f}, median={s.median():.2f}")
    # 信号验证: 正例 vs 负例
    print("\n[信号验证] 正例 vs 负例均值 (Test集):")
    test = df_out[df_out["split"] == "Test"]
    pos = test[test["label"] == 1]
    neg = test[test["label"] == 0]
    for c in cols:
        pv, nv = pos[c].mean(), neg[c].mean()
        print(f"  {c}: 正例={pv:.3f} 负例={nv:.3f} 差值={pv-nv:+.3f}")
