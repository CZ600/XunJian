# -*- coding: utf-8 -*-
"""
v8b + HybridB 模型 F1 问题诊断工具
依赖: 已生成的 predictions_demo.csv (predict.py 输出) + train_samples_v5.csv (含 label/split)
仅消费预测结果, 不需要重新训练 / LightGBM。

用法:
    python diagnose.py
产物:
    ../results/f1_diagnosis_full.png          (全样本 3 面板诊断图)
    ../results/f1_diagnosis_by_report_type.png (分报告类型诊断图)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (precision_recall_curve, classification_report,
                             roc_curve, confusion_matrix, roc_auc_score,
                             average_precision_score, f1_score,
                             precision_score, recall_score)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
RES = os.path.join(HERE, "..", "results")
os.makedirs(RES, exist_ok=True)


def load_test():
    pred = pd.read_csv(os.path.join(RES, "predictions_demo.csv"))
    samp = pd.read_csv(os.path.join(DATA, "train_samples_v5.csv"),
                       usecols=["code", "t", "report_type", "split", "label"])
    df = samp.merge(pred, on=["code", "t", "report_type"], how="inner")
    return df


def diagnose(y_val, y_prob, dataset_name, ax=None):
    """参照用户给出的诊断函数; 返回 (best_threshold, best_f1) 并就地绘制(若 ax 给定)。"""
    print(f"\n{'='*64}")
    print(f"  F1 问题诊断报告 - {dataset_name}")
    print(f"{'='*64}")

    auc = roc_auc_score(y_val, y_prob)
    ap = average_precision_score(y_val, y_prob)
    print(f"\nAUC        : {auc:.3f}")
    print(f"PR-AUC     : {ap:.3f}  (正例率={y_val.mean():.3f}, 随机基线={y_val.mean():.3f})")

    # 默认 0.5 阈值
    y_def = (y_prob >= 0.5).astype(int)
    print(f"\n--- 默认阈值 0.5 的表现 ---")
    print(classification_report(y_val, y_def, target_names=["未问询", "被问询"], digits=3))

    # 最优 F1 阈值 (PR 曲线)
    prec, rec, thr = precision_recall_curve(y_val, y_prob)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    best_idx = int(np.nanargmax(f1[:-1]))  # 最后一点是 (0,1) 哨兵
    best_thr = float(thr[best_idx])
    best_f1 = float(f1[best_idx])
    p_at = float(prec[best_idx]); r_at = float(rec[best_idx])

    print(f"\n--- 最优 F1 阈值分析 ---")
    print(f"最优阈值   : {best_thr:.4f} (默认是 0.5)")
    print(f"最优 F1    : {best_f1:.3f}")
    print(f"此时 Precision: {p_at:.3f}")
    print(f"此时 Recall   : {r_at:.3f}")

    # 诊断结论
    print(f"\n--- 诊断结论 ---")
    if r_at < 0.5:
        print("🔴 召回率偏低 (漏报): 模型能识别高风险公司, 但整体阈值偏高/排序上限受限, 漏掉较多中等风险正例")
    elif p_at < 0.4:
        print("🔴 精确率偏低 (误报): 模型排序能力尚可但绝对概率校准差, 抓出的公司多数其实不会被问询")
    else:
        print("🟡 Precision 与 Recall 都不高 -> 模型区分能力问题")

    if ax is not None:
        # 图1: PR 曲线
        ax.plot(rec, prec, "b-", lw=2)
        ax.scatter([r_at], [p_at], color="red", s=100, zorder=5, label=f"最优F1={best_f1:.3f}")
        ax.set_xlabel("Recall (召回率)")
        ax.set_ylabel("Precision (精确率)")
        ax.set_title(f"PR 曲线 - {dataset_name}")
        ax.legend(); ax.grid(True, alpha=0.3)

    return best_thr, best_f1, p_at, r_at, auc, ap


def main():
    df = load_test()
    test = df[df.split == "Test"].copy().reset_index(drop=True)
    print(f"\n载入 Test 子集: n={len(test)}, 正例={int(test.label.sum())}, 正例率={test.label.mean():.4f}")

    # ---------- 全样本诊断 (单一全局阈值视角, 即模型排序能力上限) ----------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    best_thr, best_f1, p_at, r_at, auc, ap = diagnose(
        test.label.values, test.prob.values, "全样本 (Test)", ax=axes[0])

    # 概率分布直方图
    axes[1].hist(test.prob.values[test.label == 0], bins=50, alpha=0.6,
                 label="未问询", color="blue")
    axes[1].hist(test.prob.values[test.label == 1], bins=50, alpha=0.6,
                 label="被问询", color="red")
    axes[1].axvline(x=best_thr, color="green", ls="--", label=f"最优阈值={best_thr:.3f}")
    axes[1].set_xlabel("预测概率"); axes[1].set_ylabel("样本数")
    axes[1].set_title("概率分布 (看两类重叠)")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    # 阈值-F1 曲线
    prec, rec, thr = precision_recall_curve(test.label.values, test.prob.values)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    axes[2].plot(thr, f1[:-1], "g-", lw=2)
    axes[2].axvline(x=best_thr, color="red", ls="--", label=f"最优={best_thr:.3f}")
    axes[2].axvline(x=0.5, color="gray", ls=":", label="默认0.5")
    axes[2].axhline(y=0.65, color="orange", ls="--", label="任务要求0.65")
    axes[2].set_xlabel("决策阈值"); axes[2].set_ylabel("F1 Score")
    axes[2].set_title("阈值 vs F1 (找最优点)")
    axes[2].legend(); axes[2].grid(True, alpha=0.3)
    plt.tight_layout()
    p1 = os.path.join(RES, "f1_diagnosis_full.png")
    plt.savefig(p1, dpi=150, bbox_inches="tight"); plt.close()
    print(f"\n📊 全样本诊断图已保存: {p1}")

    # ---------- 分报告类型诊断 ----------
    rts = ["年报", "一季报", "半年报", "三季报"]
    fig2, axes2 = plt.subplots(1, 2, figsize=(16, 6))
    for rt in rts:
        sub = test[test.report_type == rt]
        if sub.label.sum() == 0:
            continue
        prec, rec, thr = precision_recall_curve(sub.label.values, sub.prob.values)
        f1 = 2 * prec * rec / (prec + rec + 1e-8)
        axes2[0].plot(thr, f1[:-1], lw=2, label=f"{rt}(pos={int(sub.label.sum())})")
        ap_rt = average_precision_score(sub.label.values, sub.prob.values)
        axes2[1].plot(rec, prec, lw=2, label=f"{rt}(AP={ap_rt:.3f})")
    axes2[0].axvline(x=0.5, color="gray", ls=":", label="默认0.5")
    axes2[0].axhline(y=0.65, color="orange", ls="--", label="任务0.65")
    axes2[0].set_xlabel("决策阈值"); axes2[0].set_ylabel("F1 Score")
    axes2[0].set_title("各报告类型 阈值-F1 曲线"); axes2[0].legend(); axes2[0].grid(True, alpha=0.3)
    axes2[1].set_xlabel("Recall"); axes2[1].set_ylabel("Precision")
    axes2[1].set_title("各报告类型 PR 曲线"); axes2[1].legend(); axes2[1].grid(True, alpha=0.3)
    plt.tight_layout()
    p2 = os.path.join(RES, "f1_diagnosis_by_report_type.png")
    plt.savefig(p2, dpi=150, bbox_inches="tight"); plt.close()
    print(f"📊 分类型诊断图已保存: {p2}")

    # ---------- 逐类型文字诊断 ----------
    print(f"\n\n{'#'*64}\n#  分报告类型逐类诊断 (Test)\n{'#'*64}")
    for rt in rts:
        sub = test[test.report_type == rt]
        diagnose(sub.label.values, sub.prob.values, rt)

    # ---------- 部署版 HybridB (per-type 阈值) 实测对照 ----------
    print(f"\n\n{'#'*64}\n#  部署版 HybridB (per-type 阈值) 在 Test 上的实测\n{'#'*64}")
    print("(pred 列已是按 HybridB 策略: 年报/一季报独立子模型阈值, 其余用全局阈值)\n")
    rows = []
    for rt in rts + ["全样本"]:
        sub = test if rt == "全样本" else test[test.report_type == rt]
        y, p = sub.label.values, sub.pred.values
        rows.append({
            "subset": rt, "n": len(sub), "pos": int(y.sum()),
            "auc": roc_auc_score(y, sub.prob.values),
            "f1": f1_score(y, p), "p": precision_score(y, p), "r": recall_score(y, p),
        })
    print(f"{'子集':<8}{'n':>6}{'pos':>5}{'AUC':>8}{'F1':>8}{'P':>8}{'R':>8}")
    for r in rows:
        print(f"{r['subset']:<8}{r['n']:>6}{r['pos']:>5}{r['auc']:>8.3f}{r['f1']:>8.3f}{r['p']:>8.3f}{r['r']:>8.3f}")
    print("\n(对照: 全样本 AUC=0.902 / F1(可部署)=0.528 / P=0.584 / R=0.483 来自精度评估报告)")


if __name__ == "__main__":
    main()
