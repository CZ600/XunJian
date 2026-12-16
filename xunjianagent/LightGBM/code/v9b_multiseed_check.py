# -*- coding: utf-8 -*-
"""v9b_multiseed_check.py —— P0-5 新时序特征的多种子稳定性验证
================================================================
目的: 验证 v9b 新增的 13 个时序特征（市场回撤 4 + 事件衰减 5 + 财务斜率 4）
相对 89 维基线是否带来稳定的 F1 提升, 避免重蹈 v8h/mkt2_ 的覆辙
(单 seed +0.005 落在 ±0.01 噪声带)。

方法: 用 5 个 seed 跑 HybridB 方案, 对比五组特征:
  A. baseline   : 89 维 (v6 + p02 + p03 + disc), 剔除所有 v9b_* 前缀
  B. +mkt_dd    : baseline + 4 个市场回撤 (mkt_dd_*/mkt_dist_*)
  C. +evt_rec   : baseline + 5 个事件衰减 (evt_recency_*)
  D. +trend     : baseline + 4 个财务斜率 (trend_*_slope)
  E. all        : baseline + 全部 13 个

判定标准 (严格, 防 v8h/mkt2_ 假象):
  - 5 seed 平均 ΔF1@opt >= +0.01  AND  ΔF1(可部署) >= +0.005 → 有效 ✅
  - 否则视为噪声, 记录证伪结论 ❌

评估口径:
  - F1@opt      : Test 集自选最优阈值 (乐观, 横向对比)
  - F1(可部署)  : Val 派生阈值 apply Test (真实上线预期)
  - AUC         : 阈值无关排序能力
  - 分报告类型  : 重点看半年报/三季报 (事件驱动型正例, 当前 F1=0.22/0.33 瓶颈)

运行: cd model_v8/code && python v9b_multiseed_check.py
"""
import os, sys, json, time, importlib.util
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import (roc_auc_score, f1_score, precision_recall_curve,
                             average_precision_score)

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
DATA = os.path.join(BASE, "data")
PROJ_BASE = os.path.dirname(BASE)
BL_OUT = os.path.join(PROJ_BASE, "baseline_output")
os.makedirs(BL_OUT, exist_ok=True)

SEEDS = [42, 2024, 7, 123, 999]
RTS = ["年报", "一季报", "半年报", "三季报"]

V5_CSV = os.path.join(DATA, "train_samples_v5.csv")

# 各组特征的前缀定义 (从全量 feat_v8 里过滤)
MKT_DD_PREFIXES = ["mkt_dd_", "mkt_dist_"]
EVT_REC_PREFIX = "evt_recency_"
TREND_PREFIX = "trend_"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


bl = _load("baseline_lgbm", os.path.join(HERE, "baseline_lgbm.py"))
fsv6 = _load("feat_select_v6", os.path.join(HERE, "feat_select_v6.py"))
v8 = _load("v8b", os.path.join(HERE, "v8b_filled_events.py"))
v8c = _load("v8c_per_report_type", os.path.join(HERE, "v8c_per_report_type.py"))
pipeline = _load("build_pipeline", os.path.join(HERE, "build_pipeline.py"))


def _train_model_seeded(X_tr, y_tr, X_val, y_val, n_tr=None, seed=42):
    """复用 v8c.train_model 但允许覆盖 seed."""
    params = {"objective": "binary", "metric": ["auc", "binary_logloss"], "boosting_type": "gbdt",
              "learning_rate": 0.03, "num_leaves": 31, "max_depth": 6,
              "min_child_samples": max(15, int((n_tr or len(X_tr)) * 0.005)),
              "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5,
              "reg_alpha": 0.1, "reg_lambda": 1.0, "verbose": -1, "seed": seed}
    dtr = lgb.Dataset(X_tr, label=y_tr)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtr)
    return lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dtr, dval],
                     valid_names=["train", "val"],
                     callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])


def _f1_at_opt(y, p):
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    prec, rec, thr = precision_recall_curve(y, p)
    f1s = 2 * prec * rec / (prec + rec + 1e-9)
    t = thr[int(np.argmax(f1s[:-1]))] if len(thr) > 0 else 0.5
    return float(f1_score(y, (p >= t).astype(int)))


def _subset_metrics(y, p, thr=None):
    out = {}
    out["auc"] = float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")
    out["ap"] = float(average_precision_score(y, p)) if y.sum() > 0 else float("nan")
    out["f1_opt"] = _f1_at_opt(y, p)
    if thr is not None:
        yb = (p >= thr).astype(int)
        out["f1"] = float(f1_score(y, yb, zero_division=0))
    n10 = int(np.ceil(len(y) * 0.1))
    out["top10_cov"] = float(y[np.argsort(-p)[:n10]].sum() / y.sum() * 100) if y.sum() > 0 else 0.0
    out["n"] = int(len(y)); out["pos"] = int(y.sum())
    return out


def run_hybridb(df_v8, feat_v8, seed=42):
    """跑一次 HybridB, 返回各子集 + 全样本的指标 dict (同 v8d_multiseed_check.run_hybridb)."""
    tr = df_v8[df_v8.split == "Train"].reset_index(drop=True)
    va = df_v8[df_v8.split == "Validation"].reset_index(drop=True)
    te = df_v8[df_v8.split == "Test"].reset_index(drop=True)

    # 单模型
    m_single = _train_model_seeded(tr[feat_v8], tr["label"], va[feat_v8], va["label"], len(tr), seed)
    p_va_s = m_single.predict(va[feat_v8]); p_te_s = m_single.predict(te[feat_v8])
    thr_global = v8c.find_best_thr(va["label"].values, p_va_s)

    # 年报/一季报子模型
    sub_models, sub_thrs = {}, {}
    for rt in ["年报", "一季报"]:
        trt = tr[tr.report_type == rt]; vrt = va[va.report_type == rt]
        m = _train_model_seeded(trt[feat_v8], trt["label"], vrt[feat_v8], vrt["label"], len(trt), seed)
        sub_models[rt] = m
        sub_thrs[rt] = v8c.find_best_thr(vrt["label"].values, m.predict(vrt[feat_v8]))

    # HybridB 拼接
    prob_comb = np.zeros(len(te))
    pred_comb = np.zeros(len(te))
    rows = {}
    for rt in RTS:
        mte = (te["report_type"] == rt).values
        if mte.sum() == 0:
            continue
        if rt in sub_models:
            p = sub_models[rt].predict(te[feat_v8][mte])
            thr = sub_thrs[rt]
        else:
            p = p_te_s[mte]
            thr = thr_global
        rows[rt] = _subset_metrics(te["label"].values[mte], p, thr)
        prob_comb[mte] = p
        pred_comb[mte] = (p >= thr).astype(int)

    overall = _subset_metrics(te["label"].values, prob_comb, None)
    overall["f1"] = float(f1_score(te["label"].values, pred_comb))
    rows["全样本"] = overall
    return rows


def _is_v9b_feat(c):
    """判断是否为 v9b 新增特征 (mkt_dd_*/mkt_dist_*/evt_recency_*/trend_*)."""
    if c.startswith(EVT_REC_PREFIX) or c.startswith(TREND_PREFIX):
        return True
    for pre in MKT_DD_PREFIXES:
        if c.startswith(pre):
            return True
    return False


def _is_mkt_dd(c):
    return any(c.startswith(p) for p in MKT_DD_PREFIXES)


def _is_evt_rec(c):
    return c.startswith(EVT_REC_PREFIX)


def _is_trend(c):
    return c.startswith(TREND_PREFIX)


def main():
    t0 = time.time()
    print("=" * 78)
    print("v9b 多种子稳定性验证: 市场回撤 + 事件衰减 + 财务斜率 (P0-5, 13 个特征)")
    print("=" * 78)

    bl.SAMPLES_CSV = V5_CSV
    print(f"样本表: {os.path.basename(V5_CSV)}")

    # 特征工程 (经 build_pipeline, 自动接入 disc_* + v9b_*)
    df = pd.read_csv(V5_CSV, encoding="utf-8")
    df_v8, feat_v8 = pipeline.build_v8_features(df, bl, fsv6, v8, registry=None)
    print(f"总特征数: {len(feat_v8)}")

    # 诊断: 各组特征命中情况
    v9b_all = [c for c in feat_v8 if _is_v9b_feat(c)]
    mkt_dd = [c for c in feat_v8 if _is_mkt_dd(c)]
    evt_rec = [c for c in feat_v8 if _is_evt_rec(c)]
    trend = [c for c in feat_v8 if _is_trend(c)]
    print(f"  v9b 新增命中: {len(v9b_all)} 个")
    print(f"    市场回撤: {mkt_dd}")
    print(f"    事件衰减: {evt_rec}")
    print(f"    财务斜率: {trend}")

    if len(v9b_all) == 0:
        print("⚠️ 未检测到任何 v9b 特征, 请检查 build_pipeline 是否正确接入 v9b 模块")
        return

    # 五组特征定义 (渐进隔离验证)
    baseline_feats = [c for c in feat_v8 if not _is_v9b_feat(c)]
    groups = {
        "A_baseline": baseline_feats,
        "B_+mkt_dd": baseline_feats + mkt_dd,
        "C_+evt_rec": baseline_feats + evt_rec,
        "D_+trend": baseline_feats + trend,
        "E_all": list(feat_v8),
    }

    # 多种子跑
    results = {}
    for gname, gfeats in groups.items():
        print(f"\n[{gname}] 特征数={len(gfeats)}")
        seed_results = []
        for seed in SEEDS:
            rows = run_hybridb(df_v8, gfeats, seed=seed)
            ov = rows["全样本"]
            print(f"  seed={seed:>5}: AUC={ov['auc']:.4f} F1@opt={ov['f1_opt']:.4f} "
                  f"F1(部署)={ov['f1']:.4f} Top10%={ov['top10_cov']:.1f}%")
            seed_results.append({"seed": seed, "rows": rows})
        results[gname] = seed_results

    # ============== 汇总: 各组 5 seed 平均 (全样本) ==============
    print("\n" + "=" * 78)
    print("【5 seed 平均对比 (全样本)】")
    print("=" * 78)
    print(f"{'组':<14}{'特征数':>6}{'AUC':>9}{'F1@opt':>9}{'F1(部署)':>10}{'Top10%':>9}")
    print("-" * 60)
    agg = {}
    for gname, seed_results in results.items():
        nf = len(groups[gname])
        aucs = [r["rows"]["全样本"]["auc"] for r in seed_results]
        f1opts = [r["rows"]["全样本"]["f1_opt"] for r in seed_results]
        f1s = [r["rows"]["全样本"]["f1"] for r in seed_results]
        t10s = [r["rows"]["全样本"]["top10_cov"] for r in seed_results]
        agg[gname] = {"n_feat": nf, "auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs)),
                      "f1opt_mean": float(np.mean(f1opts)), "f1opt_std": float(np.std(f1opts)),
                      "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)),
                      "top10_mean": float(np.mean(t10s))}
        print(f"{gname:<14}{nf:>6}{np.mean(aucs):>9.4f}{np.mean(f1opts):>9.4f}"
              f"{np.mean(f1s):>10.4f}{np.mean(t10s):>9.1f}")

    # ============== Δ 对比 (相对 baseline) + 判定 ==============
    print("\n【Δ 相对 baseline (5 seed 平均) + 判定】")
    print("  判定标准: ΔF1@opt >= +0.01 且 ΔF1(部署) >= +0.005 → 有效")
    base = agg.get("A_baseline")
    verdicts = {}
    if base:
        for gname in groups:
            if gname == "A_baseline":
                continue
            a = agg[gname]
            d_f1opt = a["f1opt_mean"] - base["f1opt_mean"]
            d_f1 = a["f1_mean"] - base["f1_mean"]
            d_auc = a["auc_mean"] - base["auc_mean"]
            ok = (d_f1opt >= 0.01 and d_f1 >= 0.005)
            verdicts[gname] = "✅有效" if ok else "❌噪声/无效"
            print(f"  {gname:<12}: ΔF1@opt={d_f1opt:+.4f} ΔF1(部署)={d_f1:+.4f} "
                  f"ΔAUC={d_auc:+.4f} → {verdicts[gname]}")

    # ============== 分报告类型 ΔF1@opt (重点看半年报/三季报) ==============
    print("\n【分报告类型 ΔF1@opt (各组 vs A_baseline, 5 seed 平均)】")
    print(f"{'报告类型':<10}", end="")
    for gname in groups:
        if gname == "A_baseline":
            continue
        print(f"{gname:>14}", end="")
    print()
    for rt in RTS + ["全样本"]:
        print(f"{rt:<10}", end="")
        a_vals = [r["rows"][rt]["f1_opt"] for r in results["A_baseline"] if rt in r["rows"]]
        a_mean = np.mean(a_vals) if a_vals else float("nan")
        for gname in groups:
            if gname == "A_baseline":
                continue
            b_vals = [r["rows"][rt]["f1_opt"] for r in results[gname] if rt in r["rows"]]
            b_mean = np.mean(b_vals) if b_vals else float("nan")
            d = b_mean - a_mean
            print(f"{d:>+14.4f}", end="")
        print(f"   (A基线={a_mean:.4f})")

    # ============== 保存 ==============
    out_path = os.path.join(BL_OUT, "v9b_multiseed_results.json")
    save_obj = {
        "samples_csv": os.path.basename(V5_CSV),
        "seeds": SEEDS,
        "groups": {k: len(v) for k, v in groups.items()},
        "group_feats": {k: v for k, v in groups.items()},
        "agg": agg,
        "verdicts": verdicts,
        "detail": {gname: [{"seed": r["seed"],
                            "subsets": {rt: {k: (float(v) if isinstance(v, (int, float, np.floating))
                                                  and not isinstance(v, bool) else v)
                                             for k, v in m.items()}
                                             for rt, m in r["rows"].items()}}
                           for r in seed_results]
                   for gname, seed_results in results.items()},
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(save_obj, f, ensure_ascii=False, indent=2, default=float)
    print(f"\n结果已保存: {out_path}")
    print(f"耗时: {(time.time()-t0)/60:.1f}min")


if __name__ == "__main__":
    main()
