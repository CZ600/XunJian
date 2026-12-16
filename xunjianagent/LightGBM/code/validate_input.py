# -*- coding: utf-8 -*-
"""validate_input.py —— 外部样本数据导入的清洗与校验
========================================================
对外部传入的待预测样本 DataFrame 做严格校验 + 清洗:
  1) 必需元数据列存在 (code/t/report_type/industry/fy/report_period)
  2) 原始输入特征列存在 (从 feat_list 中筛除"派生特征", 只校验外部需提供的原始列)
  3) NaN 缺失率检查 (逐列, 超阈值即报错)
  4) 类型/格式校验 (code 可 zfill, t 可转日期, report_type 在白名单内,
     数值特征列非数值比例超阈值即报错)
  5) 清洗: 返回 copy, 统一 code/t/数值类型

注意: feat_list (89 维) 是 build_features() 内部派生后的最终契约, 其中大量列
(_te 目标编码 / _missing 缺失指示 / evt_* 事件 / ind_inq_* 问询记忆) 是工程
产物, 不应出现在外部输入 CSV 里。本模块只校验"外部必须提供的原始列", 派生列
由特征工程流程内部生成, 其契约由 predict.py 的 feat_v8==feat_list 检查兜底。

错误以**结构化 dict** 形式返回 (raise_on_error=False 时挂在 df.attrs["errors"]):
  {"type": "nan_ratio", "cols": [{"col":"pe_ratio","ratio":0.45,"threshold":0.3}], "msg":"..."}
agent 可按 error["type"] 做分支; CLI 路径 (raise_on_error=True) 仍拼成人话 ValueError。
"""
import numpy as np
import pandas as pd

# 元数据列 (非特征, 但建模流程必需)
REQUIRED_META_COLS = ["code", "t", "report_type", "industry", "fy", "report_period"]

# report_type 合法取值 (与 README/训练一致)
VALID_REPORT_TYPES = {"年报", "一季报", "半年报", "三季报"}

# 数值特征列的"非数值比例"上限: 超过则认为是格式不匹配
DEFAULT_MAX_BAD_RATIO = 0.10

# 任意列 NaN 比例上限: 超过则报错。
# 注意: 本数据集部分财务/同比特征天然高缺失 (如 ak_*_yoy 系列 ~80%, d_goodwill_to_equity ~54%),
# LightGBM 原生支持 NaN, baseline_lgbm 还会为缺失>15% 的列生成 _missing 指示符。
# 因此默认阈值放宽到 0.95, 仅拦截"几乎全空"的列 (说明该列数据源没接入);
# 若需更严格的质量门槛, 调用方可显式传 max_nan_ratio=0.3 等。
DEFAULT_MAX_NAN_RATIO = 0.95

# ---- 错误类型常量 (与 agent_api 共用, agent 按这些值 switch) ----
ERR_MISSING_META = "missing_meta_col"   # 缺 code/t/industry 等元数据列
ERR_MISSING_FEAT = "missing_feat_col"   # 缺原始特征列 (如 roe)
ERR_NAN_RATIO    = "nan_ratio"          # 单列 NaN 超阈值
ERR_BAD_RT       = "bad_report_type"    # report_type 取值非法
ERR_BAD_NUMERIC  = "bad_numeric"        # 数值列格式不匹配
ERR_BAD_DATE     = "bad_date"           # t 列无法转日期
ERR_BAD_CODE     = "bad_code"           # code 列有空值
ERR_EMPTY        = "empty_df"           # 空 DataFrame
ERR_NOT_DF       = "not_dataframe"      # 输入不是 DataFrame

# build_features() 内部派生出的特征 (不出现在外部输入 CSV 里), 校验时跳过。
# 命名规则:
#   - *_te            目标编码 (industry_te / fy_te / report_type_te / *_bucket_te)
#   - *_missing       缺失指示符 (pe_ratio_missing ...)
#   - evt_*           公告事件计数 (P0-3, v8b 内部 join announcements 表生成)
#   - ind_inq_*       同行业问询记忆 (P0-2, 内部 searchsorted 生成)
#   - is_first_inquiry 问询记忆布尔 (P0-2)
#   - hist_recency_weighted / inq_acceleration  P2 高阶历史特征
def _is_derived_feature(name, extra_derived=None):
    """判断 feat_list 中的某个特征名是否是 build_features 内部派生的 (非外部输入)。

    extra_derived : set, 可选
        FeatureRegistry 注册的 derived/event 列名集合, 这些也视为"非外部必需"。
    """
    if extra_derived and name in extra_derived:
        return True
    return (
        name.endswith("_te")
        or name.endswith("_missing")
        or name.startswith("evt_")
        or name.startswith("ind_inq_")
        or name.startswith("disc_")     # P0-4 披露时点异常 (v8d 内部读披露宽表派生)
        or name in {"is_first_inquiry", "hist_recency_weighted", "inq_acceleration"}
    )


def raw_input_features(feat_list, extra_derived=None):
    """从完整 feat_list 中筛出外部输入 CSV 必须提供的原始特征列。

    派生特征 (_te / _missing / evt_* / ind_inq_* / is_first_inquiry /
    hist_recency_weighted, 以及注册表里的 derived/event 列) 由特征工程内部生成,
    不要求外部提供。
    """
    return [c for c in feat_list if not _is_derived_feature(c, extra_derived)]


def _fmt_pairs(pairs):
    """把 [(col, val), ...] 格式化成多行字符串, 便于塞进报错信息。"""
    if not pairs:
        return "  (无)"
    width = max(len(str(p[0])) for p in pairs)
    return "\n".join(f"  - {str(p[0]):<{width}}  {p[1]}" for p in pairs)


def _fail(df, errors, raise_on_error):
    """统一的失败处理: 把结构化 errors 挂到 df.attrs, 或拼成人话抛 ValueError。"""
    msg = (
        f"样本数据校验失败, 共 {len(errors)} 类问题"
        + (f" (输入 {len(df)} 行 {len(df.columns)} 列)" if isinstance(df, pd.DataFrame) else "")
        + ":\n\n"
        + "\n\n".join(e.get("msg", e.get("type", "")) for e in errors)
    )
    if isinstance(df, pd.DataFrame):
        df.attrs["errors"] = errors
        df.attrs["error_summary"] = msg
    if raise_on_error:
        raise ValueError(msg)
    return df


def validate_sample_df(df, feat_list=None,
                       required_cols=None,
                       valid_report_types=None,
                       max_nan_ratio=DEFAULT_MAX_NAN_RATIO,
                       max_bad_ratio=DEFAULT_MAX_BAD_RATIO,
                       raise_on_error=True,
                       extra_derived=None):
    """校验并清洗外部导入的样本表。

    参数
    ----
    df : pandas.DataFrame
        外部导入的原始样本表。
    feat_list : list[str], 可选
        训练特征契约 (来自 meta.json["feature_list"])。给定则做列存在性检查。
    required_cols : list[str], 可选
        必需的元数据列, 默认 REQUIRED_META_COLS。
    valid_report_types : set, 可选
        report_type 合法取值, 默认 VALID_REPORT_TYPES。
    max_nan_ratio : float
        单列 NaN 比例上限, 超过判为"缺失过多"。默认 0.30。
    max_bad_ratio : float
        数值特征列中无法转为数值的格子比例上限, 超过判为"格式不匹配"。默认 0.10。
    raise_on_error : bool
        True: 发现硬错误抛 ValueError (消息含具体列名 + 比例, 给 CLI/人类用)。
        False (推荐给 agent): 不抛, 把**结构化错误 dict 列表**挂到返回值的
        ``df.attrs["errors"]``，每项形如
        ``{"type": "nan_ratio", "cols": [...], "threshold": 0.3, "msg": "..."}``，
        agent 可按 ``error["type"]`` 分支。``df.attrs["error_summary"]`` 是拼好的人话。

    返回
    ----
    df_clean : pandas.DataFrame
        校验通过时: 清洗后的副本 (code 已 zfill(6), t 已 to_datetime, 数值特征列已
        to_numeric), ``.attrs["errors"] == []``。
        校验失败且 raise_on_error=False 时: 返回 (半)原始 df, errors 挂在 attrs 上。

    抛出
    ----
    ValueError : raise_on_error=True 且任一硬校验失败时。
    """
    errors = []

    if not isinstance(df, pd.DataFrame):
        err = {"type": ERR_NOT_DF, "got_type": type(df).__name__,
               "msg": f"df 必须是 pandas.DataFrame, 实际类型: {type(df).__name__}"}
        errors.append(err)
        return _fail(df, errors, raise_on_error)
    if len(df) == 0:
        err = {"type": ERR_EMPTY, "msg": "df 为空 (0 行), 无法校验"}
        errors.append(err)
        return _fail(df, errors, raise_on_error)

    required_cols = list(required_cols) if required_cols else list(REQUIRED_META_COLS)
    valid_report_types = (set(valid_report_types) if valid_report_types
                          else set(VALID_REPORT_TYPES))

    # ---- 1) 元数据列存在性 ----
    missing_meta = [c for c in required_cols if c not in df.columns]
    if missing_meta:
        errors.append({
            "type": ERR_MISSING_META,
            "cols": missing_meta,
            "msg": f"[必需列缺失] 以下元数据列不存在, 共 {len(missing_meta)} 个:\n"
                   + _fmt_pairs([(c, "缺失") for c in missing_meta]),
        })

    # ---- 2) 原始输入特征列存在性 ----
    # feat_list 中的派生列 (_te/_missing/evt_*/ind_inq_*/...) 由 build_features 内部
    # 生成, 不要求外部提供。这里只校验外部必须提供的原始列。
    if feat_list is not None:
        raw_feats = raw_input_features(feat_list, extra_derived=extra_derived)
        missing_feat = [c for c in raw_feats if c not in df.columns]
        if missing_feat:
            errors.append({
                "type": ERR_MISSING_FEAT,
                "cols": missing_feat,
                "raw_required": len(raw_feats),
                "msg": f"[原始特征缺失] 外部输入必须提供 {len(raw_feats)} 个原始特征列, "
                       f"其中 {len(missing_feat)} 列缺失 (派生列如 _te/_missing/evt_*/ind_inq_* "
                       f"由特征工程内部生成, 无需提供)。请补齐:\n"
                       + _fmt_pairs([(c, "缺失") for c in missing_feat[:30]])
                       + (f"\n  ... 等 {len(missing_feat)} 列" if len(missing_feat) > 30 else ""),
            })
        check_cols = [c for c in raw_feats if c in df.columns]
    else:
        check_cols = [c for c in df.columns if c not in required_cols]

    df_clean = df.copy()

    # ---- 3) NaN 缺失率 (仅对实际存在的原始特征列) ----
    nan_over = []
    nan_cols_struct = []
    for c in check_cols:
        if c not in df_clean.columns:
            continue
        ratio = float(df_clean[c].isna().mean())
        if ratio > max_nan_ratio:
            nan_over.append((c, f"NaN={ratio*100:.1f}% > {max_nan_ratio*100:.0f}%"))
            nan_cols_struct.append({"col": c, "ratio": round(ratio, 4), "threshold": max_nan_ratio})
    if nan_over:
        errors.append({
            "type": ERR_NAN_RATIO,
            "cols": nan_cols_struct,
            "threshold": max_nan_ratio,
            "msg": f"[缺失率过高] 以下 {len(nan_over)} 列 NaN 比例超过阈值 {max_nan_ratio*100:.0f}%, "
                   f"数据质量不足, 请补全或删除这些列:\n" + _fmt_pairs(nan_over),
        })

    # ---- 4) 元数据格式校验 (仅对存在的列) ----
    if "code" in df_clean.columns:
        bad_code = int(df_clean["code"].apply(lambda x: pd.isna(x)).sum())
        if bad_code > 0:
            errors.append({
                "type": ERR_BAD_CODE,
                "col": "code", "count": bad_code,
                "msg": f"[code 格式] code 列有 {bad_code} 个空值, 无法 zfill(6)",
            })
    if "t" in df_clean.columns:
        t_parsed = pd.to_datetime(df_clean["t"], errors="coerce")
        bad_t = int(t_parsed.isna().sum())
        ratio_t = bad_t / len(df_clean)
        if ratio_t > max_bad_ratio:
            errors.append({
                "type": ERR_BAD_DATE,
                "col": "t", "ratio": round(float(ratio_t), 4),
                "threshold": max_bad_ratio,
                "msg": f"[t 格式] t(基准日) 列无法解析为日期的比例 "
                       f"{ratio_t*100:.1f}% > {max_bad_ratio*100:.0f}%, "
                       f"请使用如 2022-04-30 的日期格式",
            })
    if "report_type" in df_clean.columns:
        invalid_rt = df_clean.loc[~df_clean["report_type"].isin(valid_report_types),
                                  "report_type"].value_counts()
        if len(invalid_rt) > 0:
            bad_values = [{"value": str(k), "count": int(v)} for k, v in invalid_rt.items()]
            errors.append({
                "type": ERR_BAD_RT,
                "col": "report_type",
                "valid": sorted(valid_report_types),
                "bad_values": bad_values,
                "msg": f"[report_type 格式] 出现 {len(invalid_rt)} 种非法取值, "
                       f"合法值为 {sorted(valid_report_types)}:\n"
                       + _fmt_pairs([(str(k), f"出现{v}次") for k, v in invalid_rt.items()]),
            })

    # ---- 5) 数值特征列格式 (非数值比例, 仅对原始特征列) ----
    bad_numeric = []
    bad_num_struct = []
    for c in check_cols:
        if c not in df_clean.columns:
            continue
        s = df_clean[c]
        if not pd.api.types.is_numeric_dtype(s):
            coerced = pd.to_numeric(s, errors="coerce")
            bad = coerced.isna() & s.notna()  # 原本非空但转不了数值
            ratio = float(bad.sum()) / len(df_clean)
            if ratio > max_bad_ratio:
                bad_numeric.append((c, f"非数值={ratio*100:.1f}% > {max_bad_ratio*100:.0f}%"))
                bad_num_struct.append({"col": c, "ratio": round(ratio, 4), "threshold": max_bad_ratio})
    if bad_numeric:
        errors.append({
            "type": ERR_BAD_NUMERIC,
            "cols": bad_num_struct,
            "threshold": max_bad_ratio,
            "msg": f"[数值格式不匹配] 以下 {len(bad_numeric)} 个特征列无法转为数值的比例超阈值, "
                   f"格式与训练时不一致:\n" + _fmt_pairs(bad_numeric),
        })

    # ---- 汇总错误 ----
    if errors:
        return _fail(df_clean, errors, raise_on_error)

    # ---- 清洗 (仅在无硬错误时) ----
    if "code" in df_clean.columns:
        df_clean["code"] = df_clean["code"].astype(str).str.split(".").str[0].str.zfill(6)
    if "t" in df_clean.columns:
        df_clean["t"] = pd.to_datetime(df_clean["t"], errors="coerce")
    if feat_list is not None:
        for c in check_cols:
            if c in df_clean.columns:
                df_clean[c] = pd.to_numeric(df_clean[c], errors="coerce")
    df_clean.attrs["errors"] = []
    return df_clean


def load_and_validate(csv_path, feat_list=None, encoding="utf-8", **kwargs):
    """从 CSV 读取样本表并校验。封装 read_csv + validate_sample_df。

    返回清洗后的 DataFrame。校验失败抛 ValueError。
    """
    df = pd.read_csv(csv_path, encoding=encoding)
    return validate_sample_df(df, feat_list=feat_list, **kwargs)
