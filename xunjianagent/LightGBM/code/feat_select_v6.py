# -*- coding: utf-8 -*-
"""v6 特征精简实验
=================
基于 v5_数据来源对照表.md 诊断 + feature_importance_v5.csv gain 排名,
从 ~130 训练特征精简到 ~70, 验证 F1 是否回到 / 超过 v4 (0.524) 水平.

设计原则:
  1. 官方 Wind 11 数值列 + industry 全留 (数据契约, 且 market_cap/pe/roe 在 Top20)
  2. 强信号全留: 历史问询/TE 前 10 个占 gain 60%+
  3. akshare 只留 8 个高 gain 科目 + 4 个有业务解释力的衍生比率
  4. mkt 只留 4 个真有信号的 (lhb_last_days/amplitude/ret_1d/turnover_20d)
  5. 删共线/噪声/冗余哑变量

对比基准 (baseline_output/ 已有结果):
  v4 (81 列, 105 训练矩阵): AUC=0.8941, F1=0.5246, Top10%=58.5%
  v5 (105 列, 130 训练矩阵): AUC=0.8929, F1=0.5147, Top10%=58.7%
  v5opt (v4+Top3 mkt):       AUC=0.8972, F1=0.5179, Top10%=59.8%
"""
import os, importlib.util, json
import pandas as pd, numpy as np
import warnings
warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve, average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))      # model_v8/code
BASE = os.path.dirname(HERE)                            # model_v8
DATA = os.path.join(BASE, "data")

# 复用 baseline_lgbm.py 的 build_features / train_lgbm
spec = importlib.util.spec_from_file_location("baseline_lgbm", os.path.join(HERE, "baseline_lgbm.py"))
bl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bl)
bl.SAMPLES_CSV = os.path.join(DATA, "train_samples_v5.csv")
OUT_DIR = os.path.join(bl.OUT_DIR)


# ============================================================
# v6 白名单: 精简后的训练特征 (不含 _te / _missing / P2 派生, 那些由 build_features 动态生成)
# ============================================================
V6_WHITELIST = [
    # --- Wind 原值 (官方, 全留) ---
    "market_cap", "pe_ratio", "pb_ratio", "total_revenue", "net_profit",
    "operating_cash_flow", "roe", "roa", "debt_to_assets_ratio",
    "revenue_yoy_growth", "net_profit_yoy_growth",

    # --- Wind 衍生 (6 个 Top45, 删 profit_decline gain=0) ---
    "net_profit_yoy", "net_profit_qoq", "total_revenue_yoy", "total_revenue_qoq",
    "operating_cash_flow_yoy", "profit_cf_gap",

    # --- 历史问询 (强信号, 全留) ---
    "days_since_last_inq", "hist_inquiry_count",
    "hist_type_annual", "hist_type_attention",
    # 删: has_hist_inquiry(与 count=0 等价), hist_type_semi/quarterly/restruct/related (gain<53)

    # --- akshare 高 gain 科目 (8 个) ---
    "ak_operating_profit",   # Top7
    "ak_fin_expense",        # Top20
    "ak_credit_impairment_loss",  # Top21
    "ak_rd_expense",         # Top27
    "ak_selling_expense",    # Top29
    "ak_contract_liability", # Top38
    "ak_short_term_loan",    # Top40
    "ak_monetary_cap",       # Top42

    # --- 衍生比率 (7 个有业务解释力, gain>400) ---
    "d_cash_to_stl",         # Top26 偿债
    "d_rd_intensity",        # Top44
    "d_gross_margin",        # Top48
    "d_inv_turnover",        # Top51
    "d_goodwill_to_equity",  # Top57
    "d_total_impairment",    # Top60
    "d_int_debt_ratio",      # Top64
    # 删: d_ar_turnover/d_ar_to_revenue/d_3fees_ratio/d_goodwill_to_assets/d_debt_ratio_precise

    # --- akshare 同比 (4 个异动信号) ---
    "ak_monetary_cap_yoy",   # Top70
    "ak_total_assets_yoy",   # Top82
    "ak_inventory_yoy",      # Top85
    "ak_goodwill_yoy",       # Top87
    # 删: ak_accounts_receivable_yoy / ak_short_term_loan_yoy (gain<100)

    # --- mkt 精选 (4 个真有信号) ---
    "mkt_lhb_last_days",        # Top13 龙虎榜距今天数 (游资炒作→关注函)
    "mkt_amplitude_max_5d",     # Top14 5日最大振幅 (异动)
    "mkt_ret_1d",               # Top16 单日收益 (事件驱动)
    "mkt_turnover_20d",         # Top18 20日换手率
    # 删: 其余 20 个 mkt_ 全是共线或噪声

    # 注: mkt2_* (P1 行情背离) 经多种子验证(部分数据+完整数据两次)确认过拟合:
    #   - 完整数据 F1(部署): +disc=0.5312 → +disc+mkt2=0.5202 (降 0.011)
    #   - F1@opt 微升但 F1(部署)反降, 阈值不稳定
    # 代码保留在 compute_market_features.py, 但不进白名单。详见 P0P1时序特征_实验报告.md。
    #
    # 注: v9b_* (P0-5 时序特征: 市场回撤4+事件衰减5+财务斜率4) 经 5-seed 验证确认证伪:
    #   - B_+mkt_dd : ΔF1@opt=-0.0050, ΔF1(部署)=-0.0147
    #   - C_+evt_rec: ΔF1@opt=-0.0038, ΔF1(部署)=-0.0072
    #   - D_+trend  : ΔF1@opt=+0.0023(半年报+0.0090 有正向信号), ΔF1(部署)=-0.0055(阈值塌缩)
    #   - E_all     : ΔF1@opt=-0.0017, ΔF1(部署)=-0.0153
    # 结论: 在 89 维强基线上纯结构化时序已触及天花板, 进一步提升需文本语义特征。
    # 代码保留在 v9b_timeseries_features.py (经 build_pipeline 的 V9B_ENABLED 开关),
    # 但不进白名单。详见 results/v9b_时序特征_实验报告.md。
]


def build_v6_features(df, inq_by_code, extra_raw_cols=None):
    """复用 baseline_lgbm.build_features, 然后白名单过滤 + 保留必要的 TE/missing 派生列.

    extra_raw_cols : list[str], 可选
        FeatureRegistry 注册的原始列 (不在 V6_WHITELIST 里但要让模型用上的列)。
        这些列会并入白名单过滤, 若 build_features 没产出会告警。
    """
    df_full, feat_full = bl.build_features(df, inq_by_code=inq_by_code)

    # build_features 会动态生成:
    #   _te: industry_te, fy_te, report_type_te, hist_cnt_bucket_te, days_bucket_te (5 个, 全留)
    #   P2 高阶: hist_recency_weighted, inq_acceleration (留前者, 删后者 gain=39)
    #   _missing: pe/pb/market_cap_missing (3 个留) + 高缺失 ak_*_missing (~17 个删)
    te_keep = ["industry_te", "fy_te", "report_type_te",
               "hist_cnt_bucket_te", "days_bucket_te", "hist_recency_weighted"]
    miss_keep = ["pe_ratio_missing", "pb_ratio_missing", "market_cap_missing"]

    allow = set(V6_WHITELIST) | set(te_keep) | set(miss_keep)
    if extra_raw_cols:
        allow |= set(extra_raw_cols)

    # 过滤白名单: 只保留白名单 + 必要 TE + 必要 missing + 注册的额外原始列
    v6_feats = [c for c in feat_full if c in allow]

    # 校验: 白名单 + 额外列里如果有 build_features 没产出的列, 报警告
    required = list(V6_WHITELIST) + (list(extra_raw_cols) if extra_raw_cols else [])
    missing = [c for c in required if c not in feat_full]
    if missing:
        print(f"⚠️ 白名单/注册列中有 {len(missing)} 列不在 feat_full: {missing}")

    return df_full, v6_feats


def run_experiment(df, feat_cols, tag, save=False):
    """跑一次实验, 返回指标. save=True 时保存特征重要性."""
    model, pred_te, pred_val, (X_tr, y_tr, X_val, y_val, X_te, y_te) = bl.train_lgbm(
        df, feat_cols, mode="native")
    prec, rec, thr = precision_recall_curve(y_val, pred_val)
    f1s = 2 * prec * rec / (prec + rec + 1e-9)
    best_idx = np.argmax(f1s)
    best_thr = thr[best_idx] if best_idx < len(thr) else 0.5
    auc_test = roc_auc_score(y_te, pred_te)
    ap_test = average_precision_score(y_te, pred_te)
    f1 = f1_score(y_te, (pred_te >= best_thr).astype(int))
    n_top10 = int(np.ceil(len(y_te) * 0.1))
    top10_cov = y_te.iloc[np.argsort(-pred_te)[:n_top10]].sum() / y_te.sum() * 100

    print(f"  [{tag}] 特征数={len(feat_cols):>3}, AUC={auc_test:.4f}, "
          f"PR-AUC={ap_test:.4f}, F1={f1:.4f}, Top10%={top10_cov:.1f}%, thr={best_thr:.3f}")

    if save:
        imp = pd.DataFrame({
            "feature": feat_cols,
            "gain": model.feature_importance(importance_type="gain"),
            "split": model.feature_importance(importance_type="split"),
        }).sort_values("gain", ascending=False)
        imp.to_csv(os.path.join(OUT_DIR, "feature_importance_v6.csv"),
                   index=False, encoding="utf-8-sig")
        # 保存预测结果和模型
        pd.DataFrame({"y_true": y_te.values, "y_pred": pred_te}).to_csv(
            os.path.join(OUT_DIR, "test_predictions_v6.csv"),
            index=False, encoding="utf-8-sig")
        model.save_model(os.path.join(OUT_DIR, "model_v6.txt"))
        with open(os.path.join(OUT_DIR, "results_v6.json"), "w", encoding="utf-8") as f:
            json.dump({"tag": tag, "n_feat": len(feat_cols), "auc_test": auc_test,
                       "ap_test": ap_test, "f1_test": f1, "best_thr": best_thr,
                       "top10_coverage": top10_cov, "features": feat_cols},
                      f, ensure_ascii=False, indent=2)
    return {"tag": tag, "n_feat": len(feat_cols), "auc": auc_test, "ap": ap_test,
            "f1": f1, "top10": top10_cov, "thr": best_thr}


def main():
    print("=" * 72)
    print("v6 特征精简实验")
    print("=" * 72)

    # 1. 加载 v5 样本 + 问询历史
    df = pd.read_csv(bl.SAMPLES_CSV, encoding="utf-8")
    inq_by_code = bl.load_inquiry_history()
    print(f"v5 样本: {len(df)} 行, {len(df.columns)} 列")

    # 2. 对照组 A: v5 全量特征 (~130)
    print("\n[对照组 A] v5 全量特征:")
    df_a, feat_a = bl.build_features(df.copy(), inq_by_code=inq_by_code)
    r_a = run_experiment(df_a, feat_a, "v5_full")

    # 3. 对照组 B: 无 mkt_ (v4 等价)
    print("\n[对照组 B] v4 等价 (无 mkt_):")
    feat_b = [c for c in feat_a if not c.startswith("mkt_")]
    r_b = run_experiment(df_a, feat_b, "v4_equiv")

    # 4. 实验组: v6 精简
    print("\n[实验组] v6 精简白名单:")
    df_v6, feat_v6 = build_v6_features(df.copy(), inq_by_code=inq_by_code)
    print(f"  v6 特征数: {len(feat_v6)}")
    print(f"  v6 特征清单: {feat_v6}")
    r_v6 = run_experiment(df_v6, feat_v6, "v6_slim", save=True)

    # 5. 汇总对比
    print("\n" + "=" * 72)
    print("【汇总对比】")
    print("=" * 72)
    print(f"{'方案':<16} {'特征数':<8} {'AUC':<8} {'PR-AUC':<9} {'F1':<8} {'Top10%':<8} {'thr':<6}")
    print("-" * 64)
    for r in [r_a, r_b, r_v6]:
        print(f"{r['tag']:<16} {r['n_feat']:<8} {r['auc']:.4f}  "
              f"{r['ap']:.4f}   {r['f1']:.4f}  {r['top10']:.1f}%  {r['thr']:.3f}")

    print(f"\n历史基准:")
    print(f"  v4 (历史)        ~105     0.8941  0.5190   0.5246  58.5%   —")
    print(f"  v5 (历史)        ~130     0.8929  0.5239   0.5147  58.7%   —")

    # 6. 判定
    print("\n" + "=" * 72)
    print("【判定】")
    print("=" * 72)
    if r_v6["f1"] >= r_a["f1"]:
        print(f"✅ v6 精简成功: F1 {r_v6['f1']:.4f} ≥ v5 全量 {r_a['f1']:.4f} "
              f"(+{r_v6['f1']-r_a['f1']:+.4f}), 特征数 {r_a['n_feat']}→{r_v6['n_feat']}")
    else:
        print(f"⚠️ v6 精简后 F1 {r_v6['f1']:.4f} < v5 {r_a['f1']:.4f}, 需复检白名单")

    if r_v6["f1"] >= 0.524:
        print(f"✅ v6 达到/超过 v4 历史水平 (0.524)")
    else:
        print(f"⚠️ v6 未达 v4 历史水平 (差 {0.524-r_v6['f1']:+.4f})")


if __name__ == "__main__":
    main()
