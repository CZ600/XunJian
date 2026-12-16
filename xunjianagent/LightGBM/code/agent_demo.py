# -*- coding: utf-8 -*-
"""agent_demo.py —— ModelV8 包装类用法演示
==============================================
展示 agent / tool-use 场景下如何调用 model_v8。所有方法返回结构化 dict,
不抛业务异常, 可直接 json.dumps 传给上游。

运行:
    cd model_v8/code
    python agent_demo.py
"""
import os
import json
import importlib.util

import pandas as pd
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)  # model_v8/


def _load_api():
    spec = importlib.util.spec_from_file_location("agent_api", os.path.join(HERE, "agent_api.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    api = _load_api()
    # 实例化一次, 重复调用 (模型/meta 缓存在实例上)
    model = api.ModelV8(BASE)
    df = pd.read_csv(os.path.join(BASE, "data", "train_samples_v5.csv")).head(500)

    # ---- 1) 仅校验 ----
    print("=" * 60)
    print("1) validate() —— 结构化校验, 返回 {ok, errors, ...}")
    print("=" * 60)
    res = model.validate(df)
    print(f"ok={res['ok']}  n_rows={res['n_rows']}  feat_dim={res['feat_dim']}  "
          f"raw_required={res['raw_feat_required']}")

    # ---- 2) 预测 + 顺便算 top-10 贡献度 ----
    print("\n" + "=" * 60)
    print("2) predict(return_contrib=10) —— 预测 + 特征贡献度一次拿")
    print("=" * 60)
    res = model.predict(df, return_contrib=10)
    if res["ok"]:
        print(f"ok={res['ok']}  n={res['n']}  n_pos={res['n_pos']}  pos_rate={res['pos_rate']}")
        print(f"第一条预测: {res['predictions'][0]}")
        print("top5 特征:", [f"{f['feature']}({f['gain']:.2f})"
                             for f in res["top_features"][:5]])
    else:
        print("预测失败:", res["errors"])

    # ---- 3) 单独取贡献度榜 (不需要预测) ----
    print("\n" + "=" * 60)
    print("3) top_features(n=8) —— 不预测, 只算特征贡献度")
    print("=" * 60)
    res = model.top_features(n=8)
    for f in res["summary"]:
        print(f"  #{f['rank']:<2} {f['feature']:<28} gain={f['gain']:.3f}  split={f['split']:.1f}")

    # ---- 4) 坏数据: 校验失败, 拿结构化错误做分支 ----
    print("\n" + "=" * 60)
    print("4) 坏数据 validate() —— ok=False, errors 含 type 供 switch")
    print("=" * 60)
    df_bad = df.copy().drop(columns=["industry"])
    df_bad.loc[:100, "report_type"] = "年报X"
    df_bad.loc[:300, "roe"] = np.nan
    res = model.validate(df_bad, max_nan_ratio=0.3)
    print(f"ok={res['ok']}  n_errors={len(res['errors'])}")
    for e in res["errors"]:
        detail = ""
        if e["type"] == "missing_meta_col":
            detail = f"cols={e['cols']}"
        elif e["type"] == "nan_ratio":
            detail = f"{len(e['cols'])} 列超标, e.g. {e['cols'][0]}"
        elif e["type"] == "bad_report_type":
            detail = f"bad_values={e['bad_values']}"
        print(f"  type={e['type']:<20} {detail}")

    # ---- 5) json.dumps 可序列化 (agent 透传) ----
    print("\n" + "=" * 60)
    print("5) json.dumps 可序列化 —— 整个结果可原样传给上游")
    print("=" * 60)
    res = model.predict(df.head(50), return_contrib=5)
    s = json.dumps(res, ensure_ascii=False)
    print(f"predict 结果 json.dumps OK, 长度={len(s)} 字符")
    print("前 200 字符:", s[:200], "...")

    # ---- 6) 注册新特征 + 重训 + 看贡献度变化 ----
    print("\n" + "=" * 60)
    print("6) register_feature + retrain_and_refresh —— 扩展特征体系")
    print("=" * 60)
    # 注册一个 CSV 已有的原始列 (不在基线 89 维里)
    before_dim = len(model.feat_list)
    r = model.register_feature(raw=["ak_accounts_receivable"], source="demo")
    print(f"注册: {r['registered']}  (注册表共 {r['total_registered']} 项)")
    st = model.list_features()
    print(f"状态: contract_dim={st['contract_dim']} (重训前)  needs_retrain={st['needs_retrain']}")

    print("重训中 (~30s)...")
    r = model.retrain_and_refresh()
    if r["ok"]:
        print(f"重训完成: 特征数 {before_dim} -> {r['n_features']}, "
              f"Train={r['n_train']}")
        print(f"  新列 'ak_accounts_receivable' 在契约里: "
              f"{'ak_accounts_receivable' in model.feat_list}")
        # 重训后预测自动用新契约
        res = model.predict(df.head(100), return_contrib=10)
        if res["ok"]:
            in_top = "ak_accounts_receivable" in [f["feature"] for f in res["top_features"]]
            print(f"  预测正常 (ok={res['ok']}, n_pos={res['n_pos']}); 新列在 top10: {in_top}")
    else:
        print("重训失败:", r["errors"])

    # 清理: 注销 + 重训回基线 (保持 demo 可重复运行)
    print("\n清理: 注销测试特征, 重训回 89 维基线...")
    model.remove_feature("ak_accounts_receivable")
    model.retrain_and_refresh()
    print(f"  恢复后特征数: {len(model.feat_list)}")


if __name__ == "__main__":
    main()
