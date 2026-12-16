# -*- coding: utf-8 -*-
"""
任务2 Baseline: LightGBM 监管问询概率预测
=========================================
仅用现有数据(Wind财务特征 + 年报披露日 + 问询函列表), 不额外提取财报PDF
基准日 t = 年报披露日, 标签 y = [t, t+60天] 内是否有问询函

版本演进 (2026-07-20):
  - P0: 撑开概率尺度, 去掉 scale_pos_weight (mode="native")
  - P2: 高阶历史问询特征 (hist_recency_weighted, hist_cnt_bucket_te, days_bucket_te)
        详见 feat_eng_experiment.py 和 模型改进方向分析.md
"""
import os
import csv
import json
from datetime import datetime
from collections import defaultdict
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_recall_curve,
    classification_report, confusion_matrix, average_precision_score
)

# ---------- 路径（自包含：相对 model_v8/ 目录，可整体拷贝到任意位置）----------
HERE = os.path.dirname(os.path.abspath(__file__))      # model_v8/code
BASE = os.path.dirname(HERE)                            # model_v8
DATA = os.path.join(BASE, "data")                      # 数据集目录
SAMPLES_CSV = os.path.join(DATA, "train_samples_v4.csv")
INQ_CSV = os.path.join(DATA, "问询函列表.csv")
OUT_DIR = os.path.join(BASE, "models")                 # 训练产物（模型/阈值/指标）输出目录
os.makedirs(OUT_DIR, exist_ok=True)


def load_data():
    """加载样本表"""
    df = pd.read_csv(SAMPLES_CSV, encoding="utf-8")
    print("=" * 70)
    print("【数据加载】")
    print("=" * 70)
    print(f"总样本: {len(df)}")
    print(f"\n各split分布:")
    print(df.groupby("split")["label"].agg(["count", "sum", "mean"])
          .rename(columns={"count": "样本数", "sum": "正例数", "mean": "正例率"}))
    return df


def load_inquiry_history():
    """加载问询函列表, 返回 {code: [(date, type, weight), ...]} 升序."""
    type_weight = {  # 不同问询类型的风险权重 (年报问询>关注函>季报问询)
        "年报": 1.5, "半年报": 1.2, "季报": 1.0,
        "关注": 1.3, "重组": 1.4, "关联": 1.3,
    }
    inq_by_code = defaultdict(list)
    with open(INQ_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            code = r["证券代码"].split(".")[0]
            try:
                d = datetime.strptime(r["发函日期"], "%Y-%m-%d")
            except Exception:
                continue
            typ = r.get("问询函类型", "")
            w = 1.0
            for k, ww in type_weight.items():
                if k in typ:
                    w = ww
                    break
            inq_by_code[code].append((d, typ, w))
    for code in inq_by_code:
        inq_by_code[code].sort(key=lambda x: x[0])
    return inq_by_code


def _adv_hist_features(t, hist_list):
    """P2: 高阶历史问询特征 (单条样本, 基于基准日 t 严格之前的历史).

    返回的 4 个特征 (same_type_* 经验证 gain=0 已删, 见 feat_eng_experiment.py):
      - hist_recency_weighted : Σ w_i * exp(-Δt_i/180), 近期问询权重高
      - inq_acceleration      : 近 90 天问询数 - 90~180 天问询数 (加速信号)
      - (分桶 TE 在 build_features 里基于 hist_inquiry_count/days_since_last_inq 派生)
    """
    if not hist_list:
        return {"hist_recency_weighted": 0.0, "inq_acceleration": 0}
    recency = sum(w * np.exp(-(t - d).days / 180.0) for d, _, w in hist_list)
    n_90 = sum(1 for d, _, _ in hist_list if (t - d).days <= 90)
    n_90_180 = sum(1 for d, _, _ in hist_list if 90 < (t - d).days <= 180)
    return {"hist_recency_weighted": float(recency), "inq_acceleration": int(n_90 - n_90_180)}


def build_features(df, inq_by_code=None):
    """特征工程.

    包含 P0/P2/P3 的所有改进:
      - target encoding: industry, fy, report_type (Train only, 防穿越)
      - P2 高阶历史问询特征: hist_recency_weighted, inq_acceleration
      - P2 分桶 target encoding: hist_cnt_bucket_te, days_bucket_te
        (捕捉 hist_inquiry_count 和 days_since_last_inq 的非单调关系:
         被问 1 次反而最安全, >10 次升到 30%; 30 天内 33.6%, >730 天 1.1%)
      - P3: 删除 _log 冗余 (LightGBM 原生处理偏态), 给高缺失 akshare 加 _missing
      - 衍生比率 d_* 做 P1-P99 分位数裁剪
    """
    df = df.copy()

    drop_cols = {"code", "split", "fy", "t", "label", "industry", "report_type", "report_period"}
    for c in df.columns:
        if c not in drop_cols and c not in ("secName",):
            df[c] = pd.to_numeric(df[c], errors="coerce")

    train_mean = df.loc[df.split == "Train", "label"].mean()

    # 1. target encoding (industry / fy / report_type, Train only)
    print("\n[特征工程] target encoding...")
    for col in ["industry", "fy", "report_type"]:
        if col not in df.columns:
            continue
        stats = df[df.split == "Train"].groupby(col)["label"].agg(["mean", "count"])
        smooth_n = 10
        stats["smoothed"] = (stats["count"] * stats["mean"] + smooth_n * train_mean) / (stats["count"] + smooth_n)
        df[f"{col}_te"] = df[col].map(stats["smoothed"].to_dict()).fillna(train_mean)
    if "report_type" in df.columns:
        print(f"  report_type问询率: {dict(df[df.split=='Train'].groupby('report_type')['label'].mean().round(3))}")

    # 2. 衍生比率 d_* 分位数裁剪
    d_clip = [c for c in df.columns if c.startswith("d_") and pd.api.types.is_numeric_dtype(df[c])]
    for c in d_clip:
        lo, hi = df[c].quantile([0.01, 0.99])
        df[c] = df[c].clip(lo, hi)

    # 3. 缺失标记 (Wind 关键 3 个 + akshare 高缺失科目)
    miss_wind = ["pe_ratio", "pb_ratio", "market_cap"]
    ak_cols = [c for c in df.columns if c.startswith("ak_") and not c.endswith("_yoy")
               and pd.api.types.is_numeric_dtype(df[c])]
    ak_miss_cols = [c for c in ak_cols if df[c].isna().mean() > 0.15]
    for c in miss_wind + ak_miss_cols:
        df[f"{c}_missing"] = df[c].isna().astype(int)

    # 4. P2: 高阶历史问询特征
    if inq_by_code is not None:
        print("  [P2] 计算高阶历史问询特征...")
        adv_rows = []
        n_matched = 0
        for _, row in df.iterrows():
            # ★关键: v4 样本表 code 是 int (如 4), 但问询函列表 code 是 6 位 str ("000004").
            # 必须用 zfill(6) 转换, 否则查不到任何历史问询 (P2 特征会全部失效).
            code = str(int(row["code"])).zfill(6)
            t = pd.to_datetime(row["t"]).to_pydatetime()
            hist_full = inq_by_code.get(code, [])
            if hist_full:
                n_matched += 1
            hist = [(d, typ, w) for d, typ, w in hist_full if d < t]
            adv_rows.append(_adv_hist_features(t, hist))
        adv_df = pd.DataFrame(adv_rows)
        for c in adv_df.columns:
            df[c] = adv_df[c].values
        print(f"  [P2] 公司匹配率: {n_matched}/{len(df)} = {n_matched/len(df):.1%}")

        # P2 分桶 target encoding (非单调关系的显式建模)
        def cnt_bucket(x):
            if pd.isna(x) or x == 0: return "0"
            if x == 1: return "1"
            if x == 2: return "2"
            if x <= 5: return "3-5"
            if x <= 10: return "6-10"
            return "10+"
        def days_bucket(x):
            if pd.isna(x) or x >= 9000: return "never"
            if x <= 30: return "<=30"
            if x <= 90: return "30-90"
            if x <= 180: return "90-180"
            if x <= 365: return "180-365"
            if x <= 730: return "365-730"
            return ">730"
        df["_hist_cnt_b"] = df["hist_inquiry_count"].apply(cnt_bucket)
        df["_days_b"] = df["days_since_last_inq"].apply(days_bucket)
        for tmp_col in ["_hist_cnt_b", "_days_b"]:
            stats = df[df.split == "Train"].groupby(tmp_col)["label"].agg(["mean", "count"])
            smooth_n = 20
            stats["smoothed"] = (stats["count"] * stats["mean"] + smooth_n * train_mean) / (stats["count"] + smooth_n)
            te_name = "hist_cnt_bucket_te" if tmp_col == "_hist_cnt_b" else "days_bucket_te"
            df[te_name] = df[tmp_col].map(stats["smoothed"].to_dict()).fillna(train_mean)
            print(f"  [P2] {te_name}: {dict(stats['smoothed'].round(3))}")
            df.drop(columns=[tmp_col], inplace=True)

    # 最终特征清单
    drop_cols.update({"industry", "report_type"})
    feat_cols = [c for c in df.columns if c not in drop_cols]
    print(f"\n最终特征数: {len(feat_cols)}")
    return df, feat_cols


def train_lgbm(df, feat_cols, mode="native"):
    """训练LightGBM, 用Validation做早停, 在Test上评估.

    mode:
      - "spw"    : 旧配置 (scale_pos_weight + 浅树). 预测被压缩在 [0.05, 0.29].
                   已知 F1 卡 0.49, 仅用于对照.
      - "native" : 新主配置 (无加权, 让树自己学). 预测分布健康 [0, 0.9].
                   F1=0.527, AUC=0.894, Top10%=59.8%. 来自 expand_prob_experiment.py C2.
    """
    print("\n" + "=" * 70)
    print(f"【模型训练】LightGBM (mode={mode})")
    print("=" * 70)

    train_df = df[df.split == "Train"].reset_index(drop=True)
    val_df = df[df.split == "Validation"].reset_index(drop=True)
    test_df = df[df.split == "Test"].reset_index(drop=True)

    X_tr, y_tr = train_df[feat_cols], train_df["label"]
    X_val, y_val = val_df[feat_cols], val_df["label"]
    X_te, y_te = test_df[feat_cols], test_df["label"]

    spw = (len(y_tr) - y_tr.sum()) / y_tr.sum()
    print(f"Train样本: {len(y_tr)}, 正例: {y_tr.sum()}, spw(参考)={spw:.2f}, mode={mode}")

    if mode == "spw":
        # === 旧配置 (对照) ===
        params = {
            "objective": "binary",
            "metric": ["auc", "binary_logloss"],
            "boosting_type": "gbdt",
            "learning_rate": 0.03,
            "num_leaves": 31,
            "max_depth": 6,
            "min_child_samples": 25,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "scale_pos_weight": spw,
            "verbose": -1,
            "seed": 42,
        }
        early_stop = 50
    else:
        # === 新主配置 (native, 撑开概率尺度) ===
        # 诊断结论: scale_pos_weight + 浅树会把预测压缩在 [0.05, 0.29], 导致 F1 卡死.
        # 去掉加权让 sigmoid 输出落在自然尺度, 树用默认深度充分学习.
        params = {
            "objective": "binary",
            "metric": ["auc", "binary_logloss"],
            "boosting_type": "gbdt",
            "learning_rate": 0.03,
            "num_leaves": 31,
            "max_depth": 6,
            "min_child_samples": 25,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            # 不设 scale_pos_weight
            "verbose": -1,
            "seed": 42,
        }
        early_stop = 50

    dtr = lgb.Dataset(X_tr, label=y_tr)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtr)

    model = lgb.train(
        params, dtr,
        num_boost_round=2000,
        valid_sets=[dtr, dval],
        valid_names=["train", "val"],
        callbacks=[
            lgb.early_stopping(stopping_rounds=early_stop, verbose=True),
            lgb.log_evaluation(period=100),
        ],
    )

    # 在Test上预测
    pred_te = model.predict(X_te)
    pred_val = model.predict(X_val)
    return model, pred_te, pred_val, (X_tr, y_tr, X_val, y_val, X_te, y_te)


def evaluate(pred_te, y_te, pred_val, y_val):
    """对齐任务的三个核心指标评估"""
    print("\n" + "=" * 70)
    print("【评估结果】对齐任务核心指标")
    print("=" * 70)

    results = {}

    # === Validation集(调阈值用) ===
    auc_val = roc_auc_score(y_val, pred_val)
    ap_val = average_precision_score(y_val, pred_val)
    print(f"\n[Validation]")
    print(f"  AUC = {auc_val:.4f}")
    print(f"  PR-AUC (AP) = {ap_val:.4f}")

    # 用Validation找最优F1阈值
    prec, rec, thr = precision_recall_curve(y_val, pred_val)
    f1s = 2 * prec * rec / (prec + rec + 1e-9)
    best_idx = np.argmax(f1s)
    best_thr = thr[best_idx] if best_idx < len(thr) else 0.5
    print(f"  Validation最优F1阈值: {best_thr:.4f} (F1={f1s[best_idx]:.4f}, P={prec[best_idx]:.3f}, R={rec[best_idx]:.3f})")

    # === Test集(最终评估) ===
    auc = roc_auc_score(y_te, pred_te)
    ap = average_precision_score(y_te, pred_te)
    print(f"\n[Test集 - 最终评估]")
    print(f"  AUC = {auc:.4f}   (任务要求 ≥ 0.75)  {'✅ 达标' if auc>=0.75 else '❌ 未达标'}")

    # F1 @ 最优阈值
    y_pred_bin = (pred_te >= best_thr).astype(int)
    f1 = f1_score(y_te, y_pred_bin)
    print(f"  F1 = {f1:.4f}   (阈值={best_thr:.3f}, 任务要求 ≥ 0.65)  {'✅ 达标' if f1>=0.65 else '❌ 未达标'}")
    print(f"\n  分类报告 (Test):")
    print(classification_report(y_te, y_pred_bin, digits=3))

    # Top 10% 覆盖率
    n_test = len(y_te)
    n_top10 = int(np.ceil(n_test * 0.1))
    top10_idx = np.argsort(-pred_te)[:n_top10]
    top10_labels = y_te.iloc[top10_idx].values if hasattr(y_te, 'iloc') else y_te[top10_idx]
    coverage = top10_labels.sum() / y_te.sum() * 100
    top10_precision = top10_labels.mean() * 100
    print(f"\n  Top 10% 覆盖率:")
    print(f"    Top{n_top10}家中命中正例: {top10_labels.sum()}/{y_te.sum()} = {coverage:.1f}%")
    print(f"    Top10%的精确率: {top10_precision:.1f}%")
    print(f"    (任务要求覆盖率≥35%)  {'✅ 达标' if coverage>=35 else '❌ 未达标'}")

    # 多个Top K对比
    print(f"\n  不同Top K的覆盖率(看扫雷准度):")
    for pct in [0.05, 0.10, 0.20, 0.30, 0.50]:
        n_k = int(np.ceil(n_test * pct))
        idx = np.argsort(-pred_te)[:n_k]
        labs = y_te.iloc[idx].values if hasattr(y_te, 'iloc') else y_te[idx]
        cov = labs.sum() / y_te.sum() * 100
        prec_k = labs.mean() * 100
        print(f"    Top {pct*100:.0f}% (n={n_k}): 覆盖率={cov:.1f}%, 精确率={prec_k:.1f}%")

    results.update({
        "auc_val": auc_val, "ap_val": ap_val,
        "auc_test": auc, "ap_test": ap,
        "f1_test": f1, "best_thr": best_thr,
        "top10_coverage": coverage, "top10_precision": top10_precision,
    })
    return results, best_thr


def analyze_features(model, feat_cols):
    """特征重要性分析"""
    print("\n" + "=" * 70)
    print("【特征重要性】(LightGBM gain)")
    print("=" * 70)
    imp = pd.DataFrame({
        "feature": feat_cols,
        "gain": model.feature_importance(importance_type="gain"),
        "split": model.feature_importance(importance_type="split"),
    }).sort_values("gain", ascending=False)
    print(imp.head(25).to_string(index=False))
    return imp


def main():
    df = load_data()
    inq_by_code = load_inquiry_history()
    print(f"\n问询函历史: 覆盖 {len(inq_by_code)} 家公司")
    df, feat_cols = build_features(df, inq_by_code=inq_by_code)
    # mode="native" 为新主配置 (撑开概率尺度, F1 0.49→0.55).
    # 详见 expand_prob_experiment.py (P0) 和 feat_eng_experiment.py (P2/P3).
    model, pred_te, pred_val, (X_tr, y_tr, X_val, y_val, X_te, y_te) = train_lgbm(df, feat_cols, mode="native")
    results, best_thr = evaluate(pred_te, y_te, pred_val, y_val)
    imp = analyze_features(model, feat_cols)

    # 保存
    imp.to_csv(os.path.join(OUT_DIR, "feature_importance.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame({"y_true": y_te.values, "y_pred": pred_te}).to_csv(
        os.path.join(OUT_DIR, "test_predictions.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    model.save_model(os.path.join(OUT_DIR, "model_lgbm.txt"))

    print("\n" + "=" * 70)
    print("【输出文件】")
    print("=" * 70)
    print(f"  {OUT_DIR}\\feature_importance.csv")
    print(f"  {OUT_DIR}\\test_predictions.csv")
    print(f"  {OUT_DIR}\\results.json")
    print(f"  {OUT_DIR}\\model_lgbm.txt")
    return results


if __name__ == "__main__":
    main()
