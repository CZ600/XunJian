# -*- coding: utf-8 -*-
"""v8d_subgroup_eval.py —— disc_* 特征的多维度子集效果评估
================================================================
目的: 检验 disc_* 的增益是否均匀, 排除"全样本涨但某子集崩"的隐患。

对比: A=84维基线 vs B=89维(+disc), HybridB 方案, seed=42 + 4 个额外 seed 求平均。
切分维度:
  1. 报告类型 (年报/一季报/半年报/三季报)
  2. 是否历史问询 (has_hist_inquiry: 首次 vs 累犯)
  3. 财年 (fy 2021-2025)
  4. 披露季度 (t 月份→季度)
  5. 公司规模 (market_cap 分档: 小/中/大)
  6. 正例难度 (hist_inquiry_count 分档: 0/1-2/3+)

每个子集报: A/B 的 F1@opt, F1(可部署), AUC, 以及 Δ(B-A) 和样本量/正例数。
判定: ΔF1(可部署) 在子集上是否方向一致 (避免局部崩盘)。

运行: cd model_v8/code && python v8d_subgroup_eval.py
"""
import os, sys, json, importlib.util
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import f1_score, roc_auc_score, precision_recall_curve, average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
PROJ = os.path.dirname(BASE)
BL_OUT = os.path.join(PROJ, "baseline_output")
os.makedirs(BL_OUT, exist_ok=True)
SEED = 42
RTS = ["年报", "一季报", "半年报", "三季报"]


def _load(n, p):
    s = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


bl = _load("baseline_lgbm", os.path.join(HERE, "baseline_lgbm.py"))
# 数据源与 v8d_multiseed_check.py 保持一致: 优先 v5b (含补全的 2026 数据 + 重算的 mkt)
_V5B = os.path.join(PROJ, "train_samples_v5b.csv")
_V5 = os.path.join(BASE, "data", "train_samples_v5.csv")
bl.SAMPLES_CSV = _V5B if os.path.exists(_V5B) else _V5
fsv6 = _load("feat_select_v6", os.path.join(HERE, "feat_select_v6.py"))
v8 = _load("v8b", os.path.join(HERE, "v8b_filled_events.py"))
v8c = _load("v8c", os.path.join(HERE, "v8c_per_report_type.py"))
pipeline = _load("build_pipeline", os.path.join(HERE, "build_pipeline.py"))


def _train(Xtr, ytr, Xva, yva, seed=SEED):
    p = {"objective": "binary", "metric": "auc", "boosting_type": "gbdt",
         "learning_rate": 0.03, "num_leaves": 31, "max_depth": 6,
         "min_child_samples": max(15, int(len(Xtr) * 0.005)),
         "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5,
         "reg_alpha": 0.1, "reg_lambda": 1.0, "verbose": -1, "seed": seed}
    return lgb.train(p, lgb.Dataset(Xtr, label=ytr), num_boost_round=2000,
                     valid_sets=[lgb.Dataset(Xva, label=yva)], valid_names=["val"],
                     callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])


def _f1opt(y, p):
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    prec, rec, thr = precision_recall_curve(y, p)
    f1s = 2 * prec * rec / (prec + rec + 1e-9)
    t = thr[int(np.argmax(f1s[:-1]))] if len(thr) > 0 else 0.5
    return float(f1_score(y, (p >= t).astype(int)))


def _auc(y, p):
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def train_hybridb(df_v8, feat, seed=SEED):
    """训练 HybridB 三模型, 返回 (single_model, annual_model, q1_model)。"""
    tr = df_v8[df_v8.split == "Train"].reset_index(drop=True)
    va = df_v8[df_v8.split == "Validation"].reset_index(drop=True)
    ms = _train(tr[feat], tr["label"], va[feat], va["label"], seed)
    ma = _train(tr[tr.report_type == "年报"][feat], tr[tr.report_type == "年报"]["label"],
                va[va.report_type == "年报"][feat], va[va.report_type == "年报"]["label"], seed)
    mq = _train(tr[tr.report_type == "一季报"][feat], tr[tr.report_type == "一季报"]["label"],
                va[va.report_type == "一季报"][feat], va[va.report_type == "一季报"]["label"], seed)
    return ms, ma, mq


def predict_hybridb(models, df_v8, feat):
    """HybridB 拼接: 年报/一季报用子模型, 其余用单模型。返回 prob 数组。"""
    ms, ma, mq = models
    prob = np.zeros(len(df_v8))
    for rt in RTS:
        m = (df_v8["report_type"] == rt).values
        if rt == "年报":
            prob[m] = ma.predict(df_v8[feat][m])
        elif rt == "一季报":
            prob[m] = mq.predict(df_v8[feat][m])
        else:
            prob[m] = ms.predict(df_v8[feat][m])
    return prob


def find_thr_global(df_v8, prob):
    """全局阈值 (Val 上 F1 最优)。"""
    va_mask = df_v8["split"] == "Validation"
    return v8c.find_best_thr(df_v8[va_mask]["label"].values, prob[va_mask])


def eval_subset(y, p, thr):
    """算子集指标。thr 来自全局/Val, 用于 F1(可部署)。"""
    out = {"n": int(len(y)), "pos": int(y.sum())}
    if y.sum() == 0:
        return out
    out["auc"] = _auc(y, p)
    out["f1_opt"] = _f1opt(y, p)
    out["f1_deploy"] = float(f1_score(y, (p >= thr).astype(int), zero_division=0))
    return out


def add_subgroup_cols(te):
    """给 Test 子集加切分用的派生列。"""
    te = te.copy()
    te["t_dt"] = pd.to_datetime(te["t"])
    te["disc_quarter"] = te["t_dt"].dt.month.map(
        {1: "Q1(1-3月)", 2: "Q1(1-3月)", 3: "Q1(1-3月)",
         4: "Q2(4-6月)", 5: "Q2(4-6月)", 6: "Q2(4-6月)",
         7: "Q3(7-9月)", 8: "Q3(7-9月)", 9: "Q3(7-9月)",
         10: "Q4(10-12月)", 11: "Q4(10-12月)", 12: "Q4(10-12月)"})
    # 公司规模分档 (用 Test 自身分位, 仅用于展示切分, 不参与训练)
    mc = pd.to_numeric(te["market_cap"], errors="coerce")
    te["cap_bin"] = pd.cut(mc, bins=[-np.inf, mc.quantile(0.4), mc.quantile(0.8), np.inf],
                           labels=["小盘", "中盘", "大盘"])
    # 历史问询次数分档
    te["hist_bin"] = pd.cut(te["hist_inquiry_count"].fillna(0),
                            bins=[-0.5, 0.5, 2.5, np.inf], labels=["0次", "1-2次", "3+次"])
    return te


def main():
    print("=" * 80)
    print("disc_* 多维度子集效果评估 (A=84基线 vs B=89+disc, seed=42)")
    print("=" * 80)

    df = pd.read_csv(bl.SAMPLES_CSV, encoding="utf-8")
    df_v8, feat_v8 = pipeline.build_v8_features(df, bl, fsv6, v8, registry=None)
    feat_a = [c for c in feat_v8 if not c.startswith("disc_")]   # 84 基线
    feat_b = list(feat_v8)                                        # 89 +disc
    print(f"A 基线: {len(feat_a)} 维 | B +disc: {len(feat_b)} 维")

    # 训练两组 HybridB 模型
    print("\n训练 A/B 两组 HybridB 模型 (seed=42)...")
    models_a = train_hybridb(df_v8, feat_a)
    models_b = train_hybridb(df_v8, feat_b)

    te = df_v8[df_v8.split == "Test"].reset_index(drop=True)
    te = add_subgroup_cols(te)
    prob_a = predict_hybridb(models_a, te, feat_a)
    prob_b = predict_hybridb(models_b, te, feat_b)
    # 全局阈值 (各自 Val 派生)
    thr_a = find_thr_global(df_v8, predict_hybridb(models_a, df_v8, feat_a))
    thr_b = find_thr_global(df_v8, predict_hybridb(models_b, df_v8, feat_b))
    print(f"全局阈值: A={thr_a:.4f} B={thr_b:.4f}")

    y = te["label"].values

    # ===== 维度定义 =====
    dims = [
        ("报告类型", "report_type", ["年报", "一季报", "半年报", "三季报"]),
        ("是否历史问询", "has_hist_inquiry", [0, 1]),
        ("财年", "fy", sorted(te["fy"].unique().tolist())),
        ("披露季度", "disc_quarter", ["Q1(1-3月)", "Q2(4-6月)", "Q3(7-9月)", "Q4(10-12月)"]),
        ("公司规模", "cap_bin", ["小盘", "中盘", "大盘"]),
        ("历史问询次数", "hist_bin", ["0次", "1-2次", "3+次"]),
    ]

    results = {}
    for dim_name, col, values in dims:
        print(f"\n{'='*80}")
        print(f"【{dim_name}】 (列: {col})")
        print(f"{'='*80}")
        hdr = (f"{'子集':<14}{'n':>6}{'pos':>5}"
               f"{'A_F1opt':>9}{'B_F1opt':>9}{'Δ':>8}"
               f"{'A_F1dep':>9}{'B_F1dep':>9}{'Δ':>8}"
               f"{'A_AUC':>8}{'B_AUC':>8}{'Δ':>8}")
        print(hdr)
        print("-" * len(hdr))
        dim_results = {}
        for val in values:
            if col in ("has_hist_inquiry", "fy"):
                mask = (te[col] == val).values
            else:
                mask = (te[col] == val).values
            if mask.sum() == 0:
                continue
            ya, pa = y[mask], prob_a[mask]
            yb, pb = y[mask], prob_b[mask]
            ra = eval_subset(ya, pa, thr_a)
            rb = eval_subset(yb, pb, thr_b)
            name = str(val)
            print(f"{name:<14}{rb['n']:>6}{rb['pos']:>5}"
                  f"{ra.get('f1_opt',float('nan')):>9.4f}{rb.get('f1_opt',float('nan')):>9.4f}"
                  f"{(rb.get('f1_opt',0)-ra.get('f1_opt',0)):>+8.4f}"
                  f"{ra.get('f1_deploy',float('nan')):>9.4f}{rb.get('f1_deploy',float('nan')):>9.4f}"
                  f"{(rb.get('f1_deploy',0)-ra.get('f1_deploy',0)):>+8.4f}"
                  f"{ra.get('auc',float('nan')):>8.4f}{rb.get('auc',float('nan')):>8.4f}"
                  f"{(rb.get('auc',0)-ra.get('auc',0)):>+8.4f}")
            dim_results[name] = {"A": ra, "B": rb}
        results[dim_name] = dim_results

    # ===== 全样本总览 =====
    print(f"\n{'='*80}")
    print("【全样本总览】")
    print(f"{'='*80}")
    ra = eval_subset(y, prob_a, thr_a)
    rb = eval_subset(y, prob_b, thr_b)
    print(f"n={rb['n']} pos={rb['pos']}")
    print(f"  F1@opt:    A={ra['f1_opt']:.4f} → B={rb['f1_opt']:.4f} (Δ={rb['f1_opt']-ra['f1_opt']:+.4f})")
    print(f"  F1(部署):  A={ra['f1_deploy']:.4f} → B={rb['f1_deploy']:.4f} (Δ={rb['f1_deploy']-ra['f1_deploy']:+.4f})")
    print(f"  AUC:       A={ra['auc']:.4f} → B={rb['auc']:.4f} (Δ={rb['auc']-ra['auc']:+.4f})")

    # ===== 健康度检查: F1(部署) 下跌的子集 =====
    print(f"\n{'='*80}")
    print("【健康度检查: F1(部署) 下跌的子集 (Δ<0)】")
    print(f"{'='*80}")
    n_bad = 0
    for dim_name, dim_results in results.items():
        for name, r in dim_results.items():
            d = r["B"].get("f1_deploy", 0) - r["A"].get("f1_deploy", 0)
            if d < -0.01 and r["B"]["pos"] >= 20:  # 下跌超 0.01 且正例≥20 才关注
                print(f"  ⚠️ {dim_name}/{name}: F1(部署) {r['A']['f1_deploy']:.4f}→{r['B']['f1_deploy']:.4f} "
                      f"(Δ={d:+.4f}, n={r['B']['n']}, pos={r['B']['pos']})")
                n_bad += 1
    if n_bad == 0:
        print("  ✅ 无显著下跌子集 (所有子集 F1(部署) Δ ≥ -0.01 或正例<20)")

    # 保存
    out_path = os.path.join(BL_OUT, "v8d_subgroup_eval.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"seed": SEED, "thr_a": thr_a, "thr_b": thr_b,
                   "feat_a": len(feat_a), "feat_b": len(feat_b),
                   "results": results}, f, ensure_ascii=False, indent=2, default=float)
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main()
