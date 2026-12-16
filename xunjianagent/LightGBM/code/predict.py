# -*- coding: utf-8 -*-
"""predict.py —— 用已训练的 HybridB 模型对新样本打分 / 二分类
==========================================================
加载 model_v8/models/ 下保存的 3 个模型 + meta.json, 对输入样本表
执行与训练完全一致的 v8b 特征工程, 并按 HybridB 策略输出概率与预测。

输入 (--input):
  一个样本 CSV, 列 schema 与 train_samples_v5.csv 一致, 至少包含:
    code           公司代码(整数或字符串均可, 内部 zfill(6))
    t              基准日(披露日), 如 2022-04-30
    report_type    报告类型: 年报 / 一季报 / 半年报 / 三季报
    industry       行业名称
    fy             财务年份(整数)
    report_period  报告期(如 20211231)
    + 其余基础财务/市场特征列(同 train_samples_v5.csv, 缺失列会按训练逻辑处理)
  label 列可选(预测时忽略)。

输出 (--output):
  code, t, report_type, prob(问询概率), pred(0/1), threshold(所用阈值)

可选:
  --contrib-out PATH   预测后额外输出特征贡献度榜 (top-N) 到该 CSV
  --top-n N            贡献度榜保留前 N 个特征 (默认 20)
  --validate-only      仅校验输入数据, 不做预测 (用于外部导入数据预检)
  --max-nan-ratio R    单列 NaN 比例上限, 超过判为缺失过多 (默认 0.30)
  --max-bad-ratio R    数值列非数值比例上限, 超过判为格式不匹配 (默认 0.10)

用法:
  cd model_v8/code
  python predict.py --input ../data/train_samples_v5.csv --output ../results/predictions.csv
  python predict.py --input bad.csv --validate-only            # 仅校验
  python predict.py --input x.csv --contrib-out ../results/contrib.csv --top-n 30
依赖: numpy pandas lightgbm scikit-learn
"""
import os, sys, json, argparse, importlib.util
import numpy as np, pandas as pd
import lightgbm as lgb

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
DATA = os.path.join(BASE, "data")
OUT  = os.path.join(BASE, "models")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


bl  = _load("baseline_lgbm", os.path.join(HERE, "baseline_lgbm.py"))
fsv6 = _load("feat_select_v6", os.path.join(HERE, "feat_select_v6.py"))
v8  = _load("v8b", os.path.join(HERE, "v8b_filled_events.py"))
contrib  = _load("contribution", os.path.join(HERE, "contribution.py"))
validate = _load("validate_input", os.path.join(HERE, "validate_input.py"))
agent_api = _load("agent_api", os.path.join(HERE, "agent_api.py"))
pipeline = _load("build_pipeline", os.path.join(HERE, "build_pipeline.py"))
bl.SAMPLES_CSV = os.path.join(DATA, "train_samples_v6_clean.csv")


def build_features(df, registry=None):
    """与训练一致的 v8b 特征工程 (经 build_pipeline 统一入口, 应用 registry 扩展)。

    保留此函数是为向后兼容 (外部脚本可能 ``from predict import build_features``)。
    CLI 主路径走 agent_api.ModelV8.predict()。
    """
    return pipeline.build_v8_features(df, bl, fsv6, v8, registry=registry)


def main():
    """CLI 入口 —— agent_api.ModelV8 的薄壳, 供人类/脚本使用。

    退出码: 0=成功, 1=校验或预测失败 (便于 agent 子进程模式判断)。
    编程式调用请直接用 ``agent_api.ModelV8``, 拿结构化 dict。
    """
    ap = argparse.ArgumentParser(description="v8b + HybridB 问询概率预测")
    ap.add_argument("--input", required=True, help="样本CSV, schema同 train_samples_v5.csv")
    ap.add_argument("--output", default=os.path.join(BASE, "results", "predictions.csv"))
    ap.add_argument("--contrib-out", default=None,
                    help="预测后额外输出特征贡献度榜 CSV (留空则不输出)")
    ap.add_argument("--top-n", type=int, default=20, help="贡献度榜保留前 N 个特征 (默认 20)")
    ap.add_argument("--validate-only", action="store_true",
                    help="仅校验输入数据, 不做预测 (外部导入数据预检)")
    ap.add_argument("--max-nan-ratio", type=float, default=validate.DEFAULT_MAX_NAN_RATIO,
                    help=f"单列 NaN 比例上限 (默认 {validate.DEFAULT_MAX_NAN_RATIO}, "
                         "放宽因数据集部分财务列天然高缺失; 需严格传 0.3)")
    ap.add_argument("--max-bad-ratio", type=float, default=validate.DEFAULT_MAX_BAD_RATIO,
                    help=f"数值列非数值比例上限 (默认 {validate.DEFAULT_MAX_BAD_RATIO})")
    args = ap.parse_args()

    df = pd.read_csv(args.input, encoding="utf-8")
    model = agent_api.ModelV8(BASE, verbose=True)

    # ---- 仅校验模式 ----
    if args.validate_only:
        res = model.validate(df, max_nan_ratio=args.max_nan_ratio,
                             max_bad_ratio=args.max_bad_ratio)
        if res["ok"]:
            print(f"✅ 输入校验通过: {res['n_rows']} 行, {res['n_cols']} 列 "
                  f"(特征契约 {res['feat_dim']} 维, 外部须提供 {res['raw_feat_required']} 个原始列)")
            return 0
        _print_errors(res)
        return 1

    # ---- 预测模式 ----
    res = model.predict(
        df, validate=True,
        max_nan_ratio=args.max_nan_ratio, max_bad_ratio=args.max_bad_ratio,
        return_contrib=args.top_n if args.contrib_out else None)

    if not res["ok"]:
        _print_errors(res)
        return 1

    # 写预测 CSV
    out = pd.DataFrame(res["predictions"])
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"已写入: {args.output}")
    print(f"样本数={res['n']}  预测为正例={res['n_pos']} ({res['pos_rate']*100:.2f}%)")

    # 写贡献度 CSV
    if args.contrib_out and res.get("top_features"):
        top_df = pd.DataFrame(res["top_features"])
        os.makedirs(os.path.dirname(os.path.abspath(args.contrib_out)), exist_ok=True)
        top_df.to_csv(args.contrib_out, index=False, encoding="utf-8-sig")
        print(f"已写入贡献度榜: {args.contrib_out} (top {len(top_df)})")
        print("\n" + "=" * 60)
        print("【贡献度 top 特征】")
        print("=" * 60)
        print(top_df.to_string(index=False))
    return 0


def _print_errors(res):
    """把结构化 errors 打印成人类可读的多行消息 (CLI 友好)。"""
    errs = res.get("errors", [])
    print(f"❌ 校验/预测失败, 共 {len(errs)} 类问题:", file=sys.stderr)
    for e in errs:
        # 优先用预拼接的人话 msg (validate 类错误都有), 否则退回 type+msg
        print("\n" + e.get("msg", f"[{e.get('type', 'unknown')}] {e}"), file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
