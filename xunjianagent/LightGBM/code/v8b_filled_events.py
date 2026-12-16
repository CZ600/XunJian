# -*- coding: utf-8 -*-
"""v8: v6 白名单 + P0-2 问询记忆特征 + P0-3 扩展公告事件子类型
================================================================
针对漏报分析 (baseline_output/fn_inquiry_reasons_report.md) 的 P0 补救:

P0-2 历史问询记忆 (纯问询函列表.csv, PIT安全):
  - is_first_inquiry          : hist_inquiry_count==0 哑变量 (命中31%首次被问询群体)
  - ind_inq_30d / ind_inq_90d : 同行业近30/90天被问询公司数 (监管潮效应)
  - ind_inq_count_180d        : 同行业近180天被问询公司数

P0-3 扩展公告事件子类型 (announcements_events.csv 的 event_type, 已抽取无需重跑):
  原 v7 6 子类型 (event_subtype): preloss/correction/st_removed/st_imposed/turnaround/price_anomaly
  新增 5 子类型 (event_type, 对应漏报原因):
  - related_trade  → 关联交易 (9%)
  - restruct       → 重组并购 (12%)
  - guarantee      → 违规担保 (7.4%)
  - investigation  → 信披违规/立案调查 (7.8%)
  - lawsuit        → 诉讼仲裁 (4.9%)
  每个子类型: 180天计数 + ever哑变量; investigation/restruct 额外加 90天敏感窗口.

v8 = v6(53) + P0-2(4) + P0-3(原12 + 新12) ≈ 81 特征.
"""
import os, importlib.util, json, time
import pandas as pd, numpy as np
import warnings
warnings.filterwarnings("ignore")
from sklearn.metrics import (roc_auc_score, f1_score, precision_recall_curve,
                             average_precision_score, precision_score,
                             recall_score, accuracy_score, matthews_corrcoef,
                             confusion_matrix, brier_score_loss)

HERE = os.path.dirname(os.path.abspath(__file__))      # model_v8/code
BASE = os.path.dirname(HERE)                            # model_v8
DATA = os.path.join(BASE, "data")

spec = importlib.util.spec_from_file_location("baseline_lgbm", os.path.join(HERE, "baseline_lgbm.py"))
bl = importlib.util.module_from_spec(spec); spec.loader.exec_module(bl)
bl.SAMPLES_CSV = os.path.join(DATA, "train_samples_v5.csv")

spec2 = importlib.util.spec_from_file_location("feat_select_v6", os.path.join(HERE, "feat_select_v6.py"))
fsv6 = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(fsv6)

ANNC_CSV = os.path.join(DATA, "announcements_events_filled.csv")  # v8b: 补全后的事件表
INQ_CSV = os.path.join(DATA, "问询函列表.csv")

# 原 v7 6 子类型 (来自 event_subtype 列)
SCHEME1_SUBTYPES = ["preloss", "correction", "st_removed",
                    "st_imposed", "turnaround", "price_anomaly"]
SCHEME2_SUBTYPES = ["st_imposed", "correction", "price_anomaly"]  # 90天
# P0-3 新增 5 子类型 (来自 event_type 列)
NEW_TYPE_SUBTYPES = ["related_trade", "restruct", "guarantee", "investigation", "lawsuit"]
NEW_90D = ["investigation", "restruct"]  # 额外90天敏感窗口


# ============================================================
# P0-2: 问询记忆特征
# ============================================================
def compute_inquiry_memory_features(samples_df, inq_by_code, code2industry):
    """计算 4 个问询记忆特征 (PIT安全: 只用 发函日期 < t 的问询).

    ind_inq_* : 同行业(不含本公司)近N天被问询的公司数 (监管潮效应).
    """
    samples = samples_df.copy()
    samples["code"] = samples["code"].astype(str).str.zfill(6)
    samples["t"] = pd.to_datetime(samples["t"])

    # 1. is_first_inquiry: 直接从 hist_inquiry_count 派生
    if "hist_inquiry_count" in samples.columns:
        samples["is_first_inquiry"] = (samples["hist_inquiry_count"].fillna(0) == 0).astype(int)
    else:
        samples["is_first_inquiry"] = 0

    # 2. 同行业问询潮: 按 industry 聚合所有问询 (code, date)
    #    建 {industry: sorted array of (date)} 跨公司
    ind_inq_dates = {}   # industry -> list of (date,)  (公司去重在同一天只算一次? 这里按问询事件计)
    ind_inq_by_code = {} # industry -> {code: sorted dates}
    for code, hist in inq_by_code.items():
        ind = code2industry.get(code)
        if ind is None:
            continue
        dates = [d for d, _, _ in hist]
        ind_inq_dates.setdefault(ind, []).extend(dates)
        ind_inq_by_code.setdefault(ind, {}).setdefault(code, []).extend(dates)
    # 排序
    for ind in ind_inq_dates:
        ind_inq_dates[ind] = np.array(sorted(ind_inq_dates[ind]), dtype="datetime64[D]")
    for ind in ind_inq_by_code:
        for code in ind_inq_by_code[ind]:
            ind_inq_by_code[ind][code] = np.array(sorted(ind_inq_by_code[ind][code]), dtype="datetime64[D]")

    codes = samples["code"].values
    inds = samples["industry"].values if "industry" in samples.columns else np.array([None]*len(samples))
    ts = samples["t"].values.astype("datetime64[D]")

    ind_inq_30d = np.zeros(len(samples), dtype=np.int32)
    ind_inq_90d = np.zeros(len(samples), dtype=np.int32)
    ind_inq_180d = np.zeros(len(samples), dtype=np.int32)
    for i in range(len(samples)):
        ind = inds[i]
        if ind is None or (isinstance(ind, float) and pd.isna(ind)):
            continue
        arr_all = ind_inq_dates.get(ind)
        if arr_all is None or len(arr_all) == 0:
            continue
        t = ts[i]
        # 同行业 (含本公司) 在 [t-N, t) 的问询事件数
        lo30 = np.searchsorted(arr_all, t - np.timedelta64(30, "D"), side="left")
        lo90 = np.searchsorted(arr_all, t - np.timedelta64(90, "D"), side="left")
        lo180 = np.searchsorted(arr_all, t - np.timedelta64(180, "D"), side="left")
        hi = np.searchsorted(arr_all, t, side="left")
        ind_inq_30d[i] = hi - lo30
        ind_inq_90d[i] = hi - lo90
        ind_inq_180d[i] = hi - lo180

    samples["ind_inq_30d"] = ind_inq_30d
    samples["ind_inq_90d"] = ind_inq_90d
    samples["ind_inq_180d"] = ind_inq_180d
    feat_cols = ["is_first_inquiry", "ind_inq_30d", "ind_inq_90d", "ind_inq_180d"]
    # 判别力
    for c in feat_cols:
        if samples["label"].nunique() == 2:
            pos = samples.loc[samples.label == 1, c].mean()
            neg = samples.loc[samples.label == 0, c].mean()
            print(f"    {c:<20} 正例均={pos:.3f} 负例均={neg:.3f} 比值={pos/(neg+0.001):.2f}")
    return samples, feat_cols


# ============================================================
# P0-3: 扩展公告事件特征 (原6 + 新5)
# ============================================================
def compute_event_features_v8(samples_df, annc_df, extra_events=None):
    """原 v7 的 6 子类型 + P0-3 新增 5 子类型 (event_type). PIT安全.

    extra_events : list[dict], 可选
        FeatureRegistry 注册的事件子类型, 每项形如::
            {"name": "dividend", "from_col": "event_type", "windows": ("180d","ever")}
        from_col 为 "event_subtype" 时查 sub_code_dates, "event_type" 时查 type_code_dates。
        这些会在基线 11 类事件之外额外生成列, 并并入 feat_cols。
    """
    ev = annc_df.copy()
    ev["dt"] = pd.to_datetime(ev["announcement_date"], errors="coerce")
    ev = ev[ev["dt"].notna()].copy()
    ev["code"] = ev["secucode"].astype(str).str.split(".").str[0]

    samples = samples_df.copy()
    samples["code"] = samples["code"].astype(str).str.zfill(6)
    samples["t"] = pd.to_datetime(samples["t"])

    # 索引1: (subtype, code) -> dates  (原6, 用 event_subtype 列)
    # 索引2: (event_type, code) -> dates (新5, 用 event_type 列)
    print("  建立事件索引...")
    sub_code_dates = {}
    for (code, sub), g in ev[ev["event_subtype"].notna()].groupby(["code", "event_subtype"]):
        sub_code_dates[(sub, code)] = g["dt"].values.astype("datetime64[D]")
    type_code_dates = {}
    for (code, typ), g in ev.groupby(["code", "event_type"]):
        type_code_dates[(typ, code)] = g["dt"].values.astype("datetime64[D]")
    print(f"    subtype组={len(sub_code_dates)} type组={len(type_code_dates)}")

    codes = samples["code"].values
    ts = samples["t"].values.astype("datetime64[D]")

    def count_window(idx_dict, key, days):
        out = np.zeros(len(samples), dtype=np.int32)
        ws = ts - np.timedelta64(days, "D")
        for i in range(len(samples)):
            arr = idx_dict.get((key, codes[i]))
            if arr is None or len(arr) == 0:
                continue
            lo = np.searchsorted(arr, ws[i], side="left")
            hi = np.searchsorted(arr, ts[i], side="left")
            out[i] = hi - lo
        return out

    def count_ever(idx_dict, key):
        out = np.zeros(len(samples), dtype=np.int32)
        for i in range(len(samples)):
            arr = idx_dict.get((key, codes[i]))
            if arr is None or len(arr) == 0:
                continue
            out[i] = np.searchsorted(arr, ts[i], side="left")
        return out

    def _resolve_idx(from_col):
        return sub_code_dates if from_col == "event_subtype" else type_code_dates

    feat_cols = []
    print("  [P0-3] 原6子类型 (event_subtype, 180d+ever)...")
    for sub in SCHEME1_SUBTYPES:
        c180 = f"evt_{sub}_180d"; cever = f"evt_{sub}_ever"
        samples[c180] = count_window(sub_code_dates, sub, 180)
        samples[cever] = (count_ever(sub_code_dates, sub) > 0).astype(int)
        feat_cols += [c180, cever]
    print("  [P0-3] 原3子类型 90天窗口...")
    for sub in SCHEME2_SUBTYPES:
        c90 = f"evt_{sub}_90d"
        samples[c90] = count_window(sub_code_dates, sub, 90)
        feat_cols.append(c90)

    print("  [P0-3] 新增5子类型 (event_type, 180d+ever)...")
    for typ in NEW_TYPE_SUBTYPES:
        c180 = f"evt_{typ}_180d"; cever = f"evt_{typ}_ever"
        samples[c180] = count_window(type_code_dates, typ, 180)
        samples[cever] = (count_ever(type_code_dates, typ) > 0).astype(int)
        feat_cols += [c180, cever]
        pos = samples.loc[samples.label == 1, c180].mean()
        neg = samples.loc[samples.label == 0, c180].mean()
        print(f"    {c180:<26} 正例均={pos:.3f} 负例均={neg:.3f} 比值={pos/(neg+0.001):.2f}")
    print("  [P0-3] 新增2子类型 90天窗口 (investigation/restruct)...")
    for typ in NEW_90D:
        c90 = f"evt_{typ}_90d"
        samples[c90] = count_window(type_code_dates, typ, 90)
        feat_cols.append(c90)
        pos = samples.loc[samples.label == 1, c90].mean()
        neg = samples.loc[samples.label == 0, c90].mean()
        print(f"    {c90:<26} 正例均={pos:.3f} 负例均={neg:.3f} 比值={pos/(neg+0.001):.2f}")

    # ---- 注册表扩展的事件子类型 ----
    if extra_events:
        print(f"  [P0-3] 注册表扩展 {len(extra_events)} 个事件子类型...")
        for spec in extra_events:
            name = spec["name"]
            from_col = spec.get("from_col", "event_subtype")
            windows = spec.get("windows", ("180d", "ever"))
            idx = _resolve_idx(from_col)
            has_label = "label" in samples.columns
            for w in windows:
                col = f"evt_{name}_{w}"
                if w == "ever":
                    samples[col] = (count_ever(idx, name) > 0).astype(int)
                else:
                    days = int(str(w).rstrip("d")) if str(w).endswith("d") else int(w)
                    samples[col] = count_window(idx, name, days)
                feat_cols.append(col)
                if has_label:
                    pos = samples.loc[samples.label == 1, col].mean()
                    neg = samples.loc[samples.label == 0, col].mean()
                    print(f"    {col:<26} 正例均={pos:.3f} 负例均={neg:.3f} 比值={pos/(neg+0.001):.2f}")
    return samples, feat_cols


def calc_metrics(y_true, y_pred_prob, thr):
    y_bin = (y_pred_prob >= thr).astype(int)
    cm = confusion_matrix(y_true, y_bin); tn, fp, fn, tp = cm.ravel()
    return {"n": len(y_true), "pos": int(y_true.sum()),
        "precision": precision_score(y_true, y_bin, zero_division=0),
        "recall": recall_score(y_true, y_bin, zero_division=0),
        "f1": f1_score(y_true, y_bin, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_bin)}


def train_v8(df, feat_cols):
    import lightgbm as _lgb
    tr = df[df.split == "Train"]; val = df[df.split == "Validation"]; te = df[df.split == "Test"]
    params = {"objective": "binary", "metric": ["auc", "binary_logloss"], "boosting_type": "gbdt",
              "learning_rate": 0.03, "num_leaves": 31, "max_depth": 6, "min_child_samples": 25,
              "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5,
              "reg_alpha": 0.1, "reg_lambda": 1.0, "verbose": -1, "seed": 42}
    dtr = _lgb.Dataset(tr[feat_cols], label=tr["label"])
    dval = _lgb.Dataset(val[feat_cols], label=val["label"], reference=dtr)
    model = _lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dtr, dval],
                       valid_names=["train", "val"],
                       callbacks=[_lgb.early_stopping(100, verbose=True), _lgb.log_evaluation(100)])
    return model, model.predict(te[feat_cols]), model.predict(val[feat_cols])


def main():
    print("=" * 72)
    print("v8: v6 + P0-2 问询记忆 + P0-3 扩展公告事件")
    print("=" * 72)
    df = pd.read_csv(bl.SAMPLES_CSV, encoding="utf-8")
    inq_by_code = bl.load_inquiry_history()

    # code -> industry 映射 (取每家公司最常见 industry)
    df["_c"] = df["code"].astype(str).str.zfill(6)
    code2industry = (df.groupby("_c")["industry"].agg(lambda x: x.value_counts().index[0] if len(x) else None).to_dict())

    df_v6, feat_v6 = fsv6.build_v6_features(df.copy(), inq_by_code=inq_by_code)
    print(f"\nv6 基础特征: {len(feat_v6)}")

    print("\n[P0-2] 问询记忆特征...")
    df_v8, p02_feats = compute_inquiry_memory_features(df_v6, inq_by_code, code2industry)
    print(f"  P0-2 特征: {p02_feats}")

    print("\n[P0-3] 扩展公告事件特征...")
    annc = pd.read_csv(ANNC_CSV, encoding="utf-8")
    df_v8, p03_feats = compute_event_features_v8(df_v8, annc)
    print(f"  P0-3 特征: {len(p03_feats)}")

    feat_v8 = feat_v6 + p02_feats + p03_feats
    print(f"\nv8 总特征: {len(feat_v8)}")

    print("\n[训练 v8]")
    model, pred_te, pred_val = train_v8(df_v8, feat_v8)

    # 阈值
    val = df_v8[df_v8.split == "Validation"].reset_index(drop=True)
    test = df_v8[df_v8.split == "Test"].reset_index(drop=True)
    pv, rv, tv = precision_recall_curve(val["label"].values, pred_val)
    f1v = 2*pv*rv/(pv+rv+1e-9)
    thr_full = tv[np.argmax(f1v)] if np.argmax(f1v) < len(tv) else 0.5
    val_a = val[val.report_type == "年报"]
    pa, ra, ta = precision_recall_curve(val_a["label"].values, model.predict(val_a[feat_v8]))
    f1a = 2*pa*ra/(pa+ra+1e-9)
    thr_annual = ta[np.argmax(f1a)] if np.argmax(f1a) < len(ta) else 0.5
    print(f"全Val阈值={thr_full:.4f} 年报Val阈值={thr_annual:.4f}")

    print("\n" + "=" * 72)
    print("【v8 各子集指标】(v6=0.5337, v7见results_v7.json)")
    print("=" * 72)
    print(f"{'子集':<14} {'n':<6} {'阈值':<6} {'P':<6} {'R':<6} {'F1':<6} {'AUC':<6} {'PR-AUC':<7} {'Top10%':<6} {'F1@opt':<7}")
    subsets = {"全样本": pd.Series([True]*len(test)),
               "年报": (test.report_type == "年报"),
               "一季报": (test.report_type == "一季报"),
               "半年报+三季报": test.report_type.isin(["半年报", "三季报"])}
    results = {}
    for name, mask in subsets.items():
        idx = mask.values if hasattr(mask, "values") else mask
        y = test.loc[idx, "label"].values
        p = model.predict(test.loc[idx, feat_v8])
        auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else float("nan")
        ap = average_precision_score(y, p) if y.sum() > 0 else float("nan")
        thr_use = thr_annual if name in ("年报", "一季报") else thr_full
        m = calc_metrics(y, p, thr_use)
        n10 = int(np.ceil(len(y)*0.1))
        top10 = y[np.argsort(-p)[:n10]].sum() / y.sum() * 100 if y.sum() > 0 else 0
        pp, rr, tt = precision_recall_curve(y, p)
        f1s = 2*pp*rr/(pp+rr+1e-9)
        f1opt = f1_score(y, (p >= (tt[np.argmax(f1s)] if np.argmax(f1s) < len(tt) else 0.5)).astype(int)) if len(tt) > 0 else 0
        print(f"{name:<14} {m['n']:<6} {thr_use:<6.3f} {m['precision']:.3f} {m['recall']:.3f} {m['f1']:.3f} {auc:.3f} {ap:.3f}   {top10:.1f}%  {f1opt:.4f}")
        results[name] = {"auc": auc, "ap": ap, "f1": m["f1"], "f1_opt": f1opt, "top10": top10, **m}

    print("\n【v8 vs v6 对比】")
    print(f"  全样本 F1: 0.5337 → {results['全样本']['f1']:.4f} (Δ{results['全样本']['f1']-0.5337:+.4f})  F1@opt: {results['全样本']['f1_opt']:.4f}")
    print(f"  年报 F1:   0.6123 → {results['年报']['f1']:.4f} (Δ{results['年报']['f1']-0.6123:+.4f})  F1@opt: {results['年报']['f1_opt']:.4f}")
    print(f"  一季报 F1: → {results['一季报']['f1']:.4f}  F1@opt: {results['一季报']['f1_opt']:.4f}")

    # 新特征重要性
    imp = pd.DataFrame({"feature": feat_v8, "gain": model.feature_importance("gain"),
                        "split": model.feature_importance("split")}).sort_values("gain", ascending=False).reset_index(drop=True)
    imp["rank"] = np.arange(1, len(imp)+1)
    print("\n【P0-2/P0-3 新特征重要性】")
    new_feats = p02_feats + p03_feats
    print(imp[imp.feature.isin(new_feats)][["rank","feature","gain","split"]].to_string(index=False))
    print("\n【v8 Top20】")
    print(imp.head(20)[["rank","feature","gain"]].to_string(index=False))

    imp.to_csv(os.path.join(bl.OUT_DIR, "feature_importance_v8b.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame({"y_true": test["label"].values, "y_pred": model.predict(test[feat_v8]),
                  "code": test["code"].values, "t": test["t"].values,
                  "report_type": test["report_type"].values}).to_csv(
        os.path.join(bl.OUT_DIR, "test_predictions_v8b.csv"), index=False, encoding="utf-8-sig")
    model.save_model(os.path.join(bl.OUT_DIR, "model_v8b.txt"))
    with open(os.path.join(bl.OUT_DIR, "results_v8b.json"), "w", encoding="utf-8") as f:
        json.dump({"results": results, "feat_v8": feat_v8, "p02": p02_feats, "p03": p03_feats,
                   "thr_full": thr_full, "thr_annual": thr_annual}, f, ensure_ascii=False, indent=2, default=float)
    print(f"\n已保存: feature_importance_v8b.csv / model_v8b.txt / results_v8b.json / test_predictions_v8b.csv")


if __name__ == "__main__":
    main()
