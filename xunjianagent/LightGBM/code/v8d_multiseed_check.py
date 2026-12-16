# -*- coding: utf-8 -*-
"""v8d_multiseed_check.py —— P0/P1 新特征的多种子稳定性验证
================================================================
目的: 验证 disc_* (P0 披露时点) + mkt2_* (P1 行情背离) 特征相对 84 维基线
是否带来稳定的 F1 提升, 避免重蹈 v8h 的覆辙 (单 seed +0.005 落在 ±0.01 噪声带)。

方法: 用 5 个 seed 跑 HybridB 方案, 对比三组特征:
  A. baseline  : 84 维 (v6 + p02 + p03)
  B. +disc     : 84 + disc_* (P0)
  C. +disc+mkt2: 84 + disc_* + mkt2_* (P0 + P1, 需 v5b 样本表)

判定标准 (严格, 防 v8h 假象):
  - 5 seed 平均 ΔF1@opt >= +0.01  AND  ΔF1(可部署) >= +0.005 → 有效
  - 否则视为噪声, 记录证伪结论

评估口径:
  - F1@opt      : Test 集自选最优阈值 (乐观, 横向对比)
  - F1(可部署)  : Val 派生阈值 apply Test (真实上线预期)
  - AUC         : 阈值无关排序能力
  - 分报告类型  : 重点看年报/一季报 (正例充足), 半年报/三季报 (小样本)

运行: cd model_v8/code && python v8d_multiseed_check.py
依赖: 先跑 compute_market_features.py 生成 train_samples_v5b.csv (含 mkt2_*)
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

# v5b (含 mkt2_*) 路径, 不存在则回退 v5
V5B_CSV = os.path.join(PROJ_BASE, "train_samples_v5b.csv")
V5_CSV = os.path.join(DATA, "train_samples_v5.csv")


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
    """跑一次 HybridB, 返回各子集 + 全样本的指标 dict。

    HybridB: 年报/一季报用各自子模型+各自Val阈值, 半年报/三季报用单模型+全局阈值。
    返回: {"全样本": {...}, "年报": {...}, ...}, 每个含 auc/f1(可部署)/f1_opt/top10。
    """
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


def main():
    t0 = time.time()
    print("=" * 78)
    print("v8d 多种子稳定性验证: disc_* (P0) + mkt2_* (P1)")
    print("=" * 78)

    # 决定用哪个样本表
    use_v5b = os.path.exists(V5B_CSV)
    samples_csv = V5B_CSV if use_v5b else V5_CSV
    bl.SAMPLES_CSV = samples_csv
    print(f"样本表: {os.path.basename(samples_csv)}"
          + (" (含 mkt2_*)" if use_v5b else " (无 mkt2_*, 需先跑 compute_market_features.py)"))

    # 特征工程 (经 build_pipeline, 自动接入 disc_*)
    df = pd.read_csv(samples_csv, encoding="utf-8")
    df_v8, feat_v8 = pipeline.build_v8_features(df, bl, fsv6, v8, registry=None)
    print(f"总特征数: {len(feat_v8)}")
    has_disc = any(c.startswith("disc_") for c in feat_v8)
    has_mkt2 = any(c.startswith("mkt2_") for c in feat_v8)
    print(f"  含 disc_*: {has_disc}, 含 mkt2_*: {has_mkt2}")

    # 三组特征定义
    groups = {
        "A_baseline84": [c for c in feat_v8 if not c.startswith("disc_") and not c.startswith("mkt2_")],
        "B_+disc": [c for c in feat_v8 if not c.startswith("mkt2_")],  # baseline + disc
    }
    if has_mkt2:
        groups["C_+disc+mkt2"] = list(feat_v8)  # 全量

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

    # 汇总: 各组 5 seed 平均
    print("\n" + "=" * 78)
    print("【5 seed 平均对比 (全样本)】")
    print("=" * 78)
    print(f"{'组':<16}{'特征数':>6}{'AUC':>9}{'F1@opt':>9}{'F1(部署)':>10}{'Top10%':>9}")
    print("-" * 60)
    agg = {}
    for gname, seed_results in results.items():
        nf = len(groups[gname])
        aucs = [r["rows"]["全样本"]["auc"] for r in seed_results]
        f1opts = [r["rows"]["全样本"]["f1_opt"] for r in seed_results]
        f1s = [r["rows"]["全样本"]["f1"] for r in seed_results]
        t10s = [r["rows"]["全样本"]["top10_cov"] for r in seed_results]
        agg[gname] = {"n_feat": nf, "auc_mean": np.mean(aucs), "auc_std": np.std(aucs),
                      "f1opt_mean": np.mean(f1opts), "f1opt_std": np.std(f1opts),
                      "f1_mean": np.mean(f1s), "f1_std": np.std(f1s),
                      "top10_mean": np.mean(t10s)}
        print(f"{gname:<16}{nf:>6}{np.mean(aucs):>9.4f}{np.mean(f1opts):>9.4f}"
              f"{np.mean(f1s):>10.4f}{np.mean(t10s):>9.1f}")

    # Δ 对比 (相对 baseline)
    print("\n【Δ 相对 baseline (5 seed 平均)】")
    base = agg.get("A_baseline84")
    if base:
        for gname in groups:
            if gname == "A_baseline84":
                continue
            a = agg[gname]
            d_f1opt = a["f1opt_mean"] - base["f1opt_mean"]
            d_f1 = a["f1_mean"] - base["f1_mean"]
            d_auc = a["auc_mean"] - base["auc_mean"]
            verdict = "✅有效" if (d_f1opt >= 0.01 and d_f1 >= 0.005) else "❌噪声/无效"
            print(f"  {gname}: ΔF1@opt={d_f1opt:+.4f} ΔF1(部署)={d_f1:+.4f} "
                  f"ΔAUC={d_auc:+.4f} → {verdict}")

    # 分报告类型 (B vs A, 看 disc_* 在哪类报告有效)
    if "B_+disc" in results and "A_baseline84" in results:
        print("\n【分报告类型 ΔF1@opt (B_+disc vs A_baseline, 5 seed 平均)】")
        for rt in RTS + ["全样本"]:
            a_vals = [r["rows"][rt]["f1_opt"] for r in results["A_baseline84"] if rt in r["rows"]]
            b_vals = [r["rows"][rt]["f1_opt"] for r in results["B_+disc"] if rt in r["rows"]]
            if a_vals and b_vals:
                d = np.mean(b_vals) - np.mean(a_vals)
                print(f"  {rt:<8}: A={np.mean(a_vals):.4f} B={np.mean(b_vals):.4f} Δ={d:+.4f}")

    # 保存
    out_path = os.path.join(BL_OUT, "v8d_multiseed_results.json")
    save_obj = {
        "samples_csv": os.path.basename(samples_csv),
        "has_mkt2": has_mkt2, "has_disc": has_disc,
        "seeds": SEEDS, "groups": {k: len(v) for k, v in groups.items()},
        "agg": agg,
        "detail": {gname: [{"seed": r["seed"],
                            "全样本": {k: (float(v) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else v)
                                       for k, v in r["rows"]["全样本"].items()}}
                           for r in seed_results]
                   for gname, seed_results in results.items()},
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(save_obj, f, ensure_ascii=False, indent=2, default=float)
    print(f"\n结果已保存: {out_path}")
    print(f"耗时: {(time.time()-t0)/60:.1f}min")


if __name__ == "__main__":
    main()
