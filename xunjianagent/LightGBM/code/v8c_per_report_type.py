# -*- coding: utf-8 -*-
"""
v8c: 分报告类型独立建模 + 集成 与 per-report-type 阈值 (基于 v8 特征)
=========================================================================
复用 v8b 的特征工程 (v6 + P0-2 问询记忆 + P0-3 扩展公告事件, 事件日期已补全),
唯一变量 = 建模/阈值策略. 样本仍为 train_samples_v5.csv (与 v8/v8b 严格对照).

对比三种方案 (隔离"分模型" vs "分阈值" 两个变量):
  M1 monolithic_global : 单模型 + 全局阈值  (== v8b baseline)
  M2 monolithic_per_thr: 单模型 + 每报告类型各自阈值
  M3 per_type_models   : 4 个独立子模型, 各自在所属 report_type 的 Val 上选阈值

评估口径对齐任务:
  - 全样本 / 各 report_type 的 AUC / F1(应用阈值) / F1@opt(测试集最优阈值, 与用户历史表一致) / Top10% 覆盖率
  - 全样本 F1 由 per-type 二值预测拼合得到 (真实可部署口径)
"""
import os, importlib.util, json, time
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
import lightgbm as lgb
from sklearn.metrics import (roc_auc_score, f1_score, precision_recall_curve,
                             average_precision_score, precision_score, recall_score)

HERE = os.path.dirname(os.path.abspath(__file__))      # model_v8/code
BASE = os.path.dirname(HERE)                            # model_v8
DATA = os.path.join(BASE, "data")
bl_spec = importlib.util.spec_from_file_location("baseline_lgbm", os.path.join(HERE, "baseline_lgbm.py"))
bl = importlib.util.module_from_spec(bl_spec); bl_spec.loader.exec_module(bl)
bl.SAMPLES_CSV = os.path.join(DATA, "train_samples_v5.csv")
fs_spec = importlib.util.spec_from_file_location("feat_select_v6", os.path.join(HERE, "feat_select_v6.py"))
fsv6 = importlib.util.module_from_spec(fs_spec); fs_spec.loader.exec_module(fsv6)

# 复用 v8b 的特征工程函数
v8_spec = importlib.util.spec_from_file_location("v8b", os.path.join(HERE, "v8b_filled_events.py"))
v8 = importlib.util.module_from_spec(v8_spec); v8_spec.loader.exec_module(v8)

RTS = ["年报", "一季报", "半年报", "三季报"]
SEED = 42


def find_best_thr(y_val, pred_val, min_pos=10, fallback=0.5):
    """在 Val 上找 F1 最优阈值; 若 Val 正例过少则回退到 fallback."""
    if int(y_val.sum()) < min_pos:
        return fallback
    prec, rec, thr = precision_recall_curve(y_val, pred_val)
    f1s = 2 * prec * rec / (prec + rec + 1e-9)
    return float(thr[int(np.argmax(f1s[:-1]))]) if len(thr) > 0 else 0.5


def f1_at_opt_thr(y, p):
    """F1@opt: 在 测试集 上找最优阈值 (与用户历史表 F1@opt 口径一致, 仅用于对比展示)."""
    if y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    prec, rec, thr = precision_recall_curve(y, p)
    f1s = 2 * prec * rec / (prec + rec + 1e-9)
    t = thr[int(np.argmax(f1s[:-1]))] if len(thr) > 0 else 0.5
    return float(f1_score(y, (p >= t).astype(int)))


def subset_metrics(y, p, thr=None):
    """返回 AUC / F1(应用thr) / F1@opt / Top10% / P / R. p 为概率."""
    out = {}
    out["auc"] = float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")
    out["ap"] = float(average_precision_score(y, p)) if y.sum() > 0 else float("nan")
    out["f1_opt"] = f1_at_opt_thr(y, p)
    if thr is not None:
        yb = (p >= thr).astype(int)
        out["thr"] = float(thr)
        out["f1"] = float(f1_score(y, yb, zero_division=0))
        out["precision"] = float(precision_score(y, yb, zero_division=0))
        out["recall"] = float(recall_score(y, yb, zero_division=0))
    n10 = int(np.ceil(len(y) * 0.1))
    out["top10_cov"] = float(y[np.argsort(-p)[:n10]].sum() / y.sum() * 100) if y.sum() > 0 else 0.0
    out["n"] = int(len(y)); out["pos"] = int(y.sum())
    return out


def train_model(X_tr, y_tr, X_val, y_val, n_tr=None):
    params = {"objective": "binary", "metric": ["auc", "binary_logloss"], "boosting_type": "gbdt",
              "learning_rate": 0.03, "num_leaves": 31, "max_depth": 6,
              "min_child_samples": max(15, int((n_tr or len(X_tr)) * 0.005)),
              "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5,
              "reg_alpha": 0.1, "reg_lambda": 1.0, "verbose": -1, "seed": SEED}
    dtr = lgb.Dataset(X_tr, label=y_tr)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtr)
    m = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dtr, dval],
                  valid_names=["train", "val"],
                  callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
    return m


def main():
    t0 = time.time()
    print("=" * 78)
    print("v8c: 分报告类型独立建模 + 集成 与 per-report-type 阈值 (基于 v8 特征)")
    print("=" * 78)

    # ---- 1. 复用 v8b 特征工程 (事件日期补全版) ----
    df = pd.read_csv(bl.SAMPLES_CSV, encoding="utf-8")
    inq_by_code = bl.load_inquiry_history()
    df["_c"] = df["code"].astype(str).str.zfill(6)
    code2industry = (df.groupby("_c")["industry"].agg(
        lambda x: x.value_counts().index[0] if len(x) else None).to_dict())
    df_v6, feat_v6 = fsv6.build_v6_features(df.copy(), inq_by_code=inq_by_code)
    df_v8, p02 = v8.compute_inquiry_memory_features(df_v6, inq_by_code, code2industry)
    annc = pd.read_csv(v8.ANNC_CSV, encoding="utf-8")
    df_v8, p03 = v8.compute_event_features_v8(df_v8, annc)
    feat_v8 = feat_v6 + p02 + p03
    print(f"v8 总特征: {len(feat_v8)}")

    tr = df_v8[df_v8.split == "Train"].reset_index(drop=True)
    va = df_v8[df_v8.split == "Validation"].reset_index(drop=True)
    te = df_v8[df_v8.split == "Test"].reset_index(drop=True)
    print(f"样本: Train={len(tr)} Val={len(va)} Test={len(te)}")

    # ===== M1: 单模型 + 全局阈值 (复现 v8b) =====
    print("\n" + "-" * 78 + "\nM1: 单模型 (全局阈值)\n" + "-" * 78)
    m1 = train_model(tr[feat_v8], tr["label"], va[feat_v8], va["label"], len(tr))
    p_va_m1 = m1.predict(va[feat_v8]); p_te_m1 = m1.predict(te[feat_v8])
    thr_global = find_best_thr(va["label"], p_va_m1)
    print(f"  全局最优阈值: {thr_global:.4f}")

    # ===== M2: 单模型 + per-type 阈值 =====
    print("\n" + "-" * 78 + "\nM2: 单模型 (per-report-type 阈值)\n" + "-" * 78)
    m2_thr = {}
    for rt in RTS:
        mva = va["report_type"] == rt
        if mva.sum() == 0:
            continue
        t2 = find_best_thr(va["label"][mva], p_va_m1[mva.values], fallback=thr_global)
        m2_thr[rt] = t2
        print(f"  {rt:<6} 阈值={t2:.4f} (Val正例={int(va['label'][mva].sum())})")

    # ===== M3: 每类型独立子模型 + per-type 阈值 =====
    print("\n" + "-" * 78 + "\nM3: 分报告类型独立建模 + 各自阈值\n" + "-" * 78)
    m3_models, m3_thr, m3_pred_va = {}, {}, {}
    for rt in RTS:
        tr_rt = tr[tr["report_type"] == rt]
        va_rt = va[va["report_type"] == rt]
        n_pos = int(tr_rt["label"].sum())
        if n_pos < 30:
            print(f"  [{rt}] 跳过: Train 正例不足 ({n_pos})")
            continue
        m_rt = train_model(tr_rt[feat_v8], tr_rt["label"], va_rt[feat_v8], va_rt["label"], len(tr_rt))
        p_va_rt = m_rt.predict(va_rt[feat_v8])
        t_rt = find_best_thr(va_rt["label"], p_va_rt, fallback=thr_global)
        m3_models[rt] = m_rt; m3_thr[rt] = t_rt; m3_pred_va[rt] = p_va_rt
        print(f"  [{rt}] Train={len(tr_rt)}(pos={n_pos}) iter={m_rt.best_iteration} thr={t_rt:.4f}")

    # ================= 评估 =================
    def eval_scheme(pred_te_fn, thr_fn, tag):
        """pred_te_fn(rt) -> 全长度 test prob array; thr_fn(rt) -> threshold."""
        rows = {}
        pred_comb = np.zeros(len(te))
        prob_comb = np.zeros(len(te))
        for rt in RTS:
            mte = (te["report_type"] == rt).values
            if mte.sum() == 0:
                continue
            p = pred_te_fn(rt)[mte]  # 切到本报告类型子集
            thr = thr_fn(rt)
            rows[rt] = subset_metrics(te["label"].values[mte], p, thr)
            pred_comb[mte] = (p >= thr).astype(int)
            prob_comb[mte] = p
        # 全样本
        overall = subset_metrics(te["label"].values, prob_comb, None)
        overall["f1"] = float(f1_score(te["label"].values, pred_comb))
        overall["thr"] = "per-type"
        rows["全样本"] = overall
        return rows

    m1_rows = eval_scheme(lambda rt: p_te_m1, lambda rt: thr_global, "M1")
    m2_rows = eval_scheme(lambda rt: p_te_m1, lambda rt: m2_thr.get(rt, thr_global), "M2")

    def m3_pred(rt):
        p = np.zeros(len(te))
        mte = (te["report_type"] == rt).values
        if rt in m3_models:
            p[mte] = m3_models[rt].predict(te[feat_v8][mte])
        else:
            p[mte] = p_te_m1[mte]  # 回退单模型
        return p
    def m3_thr_fn(rt):
        return m3_thr.get(rt, thr_global)
    m3_rows = eval_scheme(m3_pred, m3_thr_fn, "M3")

    # M3b: 分报告建模 + 阈值地板 (罕见类型阈值不低于全局阈值, 防崩溃)
    FLOOR = thr_global
    m3b_thr = {rt: max(m3_thr.get(rt, FLOOR), FLOOR) for rt in RTS}
    print(f"\n[M3b] 阈值地板={FLOOR:.4f}: " +
          ", ".join(f"{rt}={m3b_thr[rt]:.4f}" for rt in RTS if rt in m3_models))
    def m3b_thr_fn(rt):
        return m3b_thr.get(rt, thr_global)
    m3b_rows = eval_scheme(m3_pred, m3b_thr_fn, "M3b")

    # Hybrid: 年报/一季报用分型模型, 半年报/三季报回退单模型(数据少, 分型反而更差)
    def hybrid_pred(rt, use_1q=False):
        if rt in m3_models and (rt == "年报" or (use_1q and rt == "一季报")):
            p = np.zeros(len(te)); mte = (te["report_type"] == rt).values
            p[mte] = m3_models[rt].predict(te[feat_v8][mte]); return p
        return p_te_m1
    def hybrid_thr(rt, use_1q=False):
        if rt in m3_thr and (rt == "年报" or (use_1q and rt == "一季报")):
            return m3_thr[rt]
        return thr_global
    hybridA_rows = eval_scheme(lambda rt: hybrid_pred(rt, False), lambda rt: hybrid_thr(rt, False), "HybridA(年报)")
    hybridB_rows = eval_scheme(lambda rt: hybrid_pred(rt, True), lambda rt: hybrid_thr(rt, True), "HybridB(年报+一季报)")

    # ================= 输出 =================
    print("\n" + "=" * 78)
    print("结果对比 (应用阈值口径: F1 = 真实可部署二值 F1)")
    print("=" * 78)
    hdr = f"{'方案':<14}{'子集':<12}{'n':>7}{'pos':>6}{'AUC':>8}{'F1':>8}{'F1@opt':>9}{'Top10%':>8}"
    print(hdr)
    for tag, rows in [("M1", m1_rows), ("M2", m2_rows), ("M3", m3_rows), ("M3b", m3b_rows),
                      ("HybridA", hybridA_rows), ("HybridB", hybridB_rows)]:
        for name in ["全样本", "年报", "一季报", "半年报", "三季报"]:
            if name not in rows:
                continue
            r = rows[name]
            print(f"{tag:<14}{name:<12}{r['n']:>7}{r['pos']:>6}{r['auc']:>8.3f}"
                  f"{r.get('f1', float('nan')):>8.4f}{r['f1_opt']:>9.4f}{r['top10_cov']:>8.1f}")

    # 分报告类型 F1@opt 对比 (对齐用户历史表)
    print("\n分报告类型 F1@opt 对比 (测试集最优阈值):")
    print(f"{'子集':<12}{'M1':>10}{'M2':>10}{'M3':>10}{'M3b':>10}{'HybridA':>10}{'HybridB':>10}")
    for name in ["全样本", "年报", "一季报", "半年报", "三季报"]:
        if name not in m1_rows:
            continue
        print(f"{name:<12}{m1_rows[name]['f1_opt']:>10.4f}{m2_rows[name]['f1_opt']:>10.4f}"
              f"{m3_rows[name]['f1_opt']:>10.4f}{m3b_rows[name]['f1_opt']:>10.4f}"
              f"{hybridA_rows[name]['f1_opt']:>10.4f}{hybridB_rows[name]['f1_opt']:>10.4f}")

    out = {
        "thr_global": thr_global, "m2_thr": m2_thr, "m3_thr": m3_thr, "m3b_thr": m3b_thr,
        "M1": m1_rows, "M2": m2_rows, "M3": m3_rows, "M3b": m3b_rows,
        "HybridA": hybridA_rows, "HybridB": hybridB_rows,
        "feature_n": len(feat_v8), "elapsed_sec": round(time.time() - t0, 1),
    }
    path = os.path.join(bl.OUT_DIR, f"per_report_type_v8c_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print(f"\n输出: {path}")
    print(f"耗时: {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
