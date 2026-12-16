# -*- coding: utf-8 -*-
"""agent_api.py —— Agent 友好的 ModelV8 包装类
=================================================
为 agent / tool-use 场景提供的薄包装层。设计目标:

  1. **实例化一次, 重复调用**: 模型/meta/特征契约在 __init__ 加载并缓存。
  2. **结构化 dict 返回**: 所有方法返回可 ``json.dumps`` 的 dict, 含 ``ok`` 字段。
  3. **不抛业务异常**: 成功返回 ``{ok: True, ...}``; 失败返回
     ``{ok: False, errors: [...]}``。错误是结构化 dict, 含 ``type`` 常量供 switch。
  4. **CLI 兼容**: predict.py 的 CLI 仍是这层的薄壳, 人类用法不变。

典型用法::

    from agent_api import ModelV8
    m = ModelV8("model_v8/")
    res = m.predict(df, return_contrib=10)
    if res["ok"]:
        print(res["n_pos"], "条预测为正")
        print("top3:", [f["feature"] for f in res["top_features"][:3]])
    else:
        for e in res["errors"]:
            if e["type"] == "missing_feat_col":
                ...  # 补列后重试

加载机制: 本模块用 importlib 按文件路径加载兄弟模块 (与 predict.py 一致),
因此可被任意目录的脚本 ``import`` 使用, 无需改 sys.path。
"""
import os
import importlib.util

import numpy as np
import pandas as pd
import lightgbm as lgb

# ---- 错误类型常量 (与 validate_input 共用) ----
ERR_MISSING_META = "missing_meta_col"   # 缺 code/t/industry 等元数据列
ERR_MISSING_FEAT = "missing_feat_col"   # 缺原始特征列 (如 roe)
ERR_NAN_RATIO    = "nan_ratio"          # 单列 NaN 超阈值
ERR_BAD_RT       = "bad_report_type"    # report_type 取值非法
ERR_BAD_NUMERIC  = "bad_numeric"        # 数值列格式不匹配
ERR_BAD_DATE     = "bad_date"           # t 列无法转日期
ERR_BAD_CODE     = "bad_code"           # code 列有空值
ERR_EMPTY        = "empty_df"           # 空 DataFrame
ERR_NOT_DF       = "not_dataframe"      # 输入不是 DataFrame
ERR_PREDICT      = "predict_error"      # 预测内部异常 (兜底)
ERR_LOAD         = "load_error"         # 模型/meta 加载失败


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# 当前文件所在目录 (model_v8/code/)
_HERE = os.path.dirname(os.path.abspath(__file__))


def _jsonable(v):
    """把 numpy 标量 / pandas Timestamp / numpy datetime64 转成原生类型, 便于 json.dumps。"""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (np.datetime64,)):
        ts = pd.Timestamp(v)
        return ts.isoformat() if not pd.isna(ts) else None
    if isinstance(v, pd.Timestamp):
        return v.isoformat() if not pd.isna(v) else None
    if v is pd.NaT:
        return None
    return v


class ModelV8:
    """加载一次 HybridB 模型 + meta, 提供 validate / predict / top_features。

    参数
    ----
    model_dir : str
        ``model_v8/`` 目录路径 (包含 code/ data/ models/ 子目录)。默认按本文件
        位置推断为上一级目录。
    verbose : bool
        打印内部进度 (默认 False, agent 场景建议关闭)。

    属性
    ----
    feat_list : list[str]            89 维特征契约 (v8b: v6白名单 + 问询记忆 + 公告事件 + 披露时点)
    thresholds : dict[str, float]    {"global", "annual", "q1"} 三类阈值
    meta : dict                       meta.json 原始内容
    """

    def __init__(self, model_dir=None, verbose=False):
        if model_dir is None:
            model_dir = os.path.dirname(_HERE)  # model_v8/
        self.model_dir = os.path.abspath(model_dir)
        self.code_dir = os.path.join(self.model_dir, "code")
        self.models_dir = os.path.join(self.model_dir, "models")
        self.data_dir = os.path.join(self.model_dir, "data")
        self.verbose = verbose

        # 加载兄弟模块 (按文件路径, 与 predict.py 一致)
        self._bl  = _load("baseline_lgbm", os.path.join(self.code_dir, "baseline_lgbm.py"))
        self._fsv6 = _load("feat_select_v6", os.path.join(self.code_dir, "feat_select_v6.py"))
        self._v8  = _load("v8b", os.path.join(self.code_dir, "v8b_filled_events.py"))
        self._contrib  = _load("contribution", os.path.join(self.code_dir, "contribution.py"))
        self._validate = _load("validate_input", os.path.join(self.code_dir, "validate_input.py"))
        self._pipeline = _load("build_pipeline", os.path.join(self.code_dir, "build_pipeline.py"))
        self._registry_mod = _load("feature_registry", os.path.join(self.code_dir, "feature_registry.py"))
        self._te_maps_mod = _load("te_maps", os.path.join(self.code_dir, "te_maps.py"))
        # v6 部署协议: 标签可信版样本表 (schema 同 v5, 行集剔除 t>2024-10-04)
        self._bl.SAMPLES_CSV = os.path.join(self.data_dir, "train_samples_v6_clean.csv")

        self._loaded = False
        self.meta = None
        self.feat_list = None
        self.thresholds = None
        self._models = None  # {"single","annual","q1"} -> lgb.Booster
        self._te_maps = None  # 训练期持久化 TE 映射 (models/te_maps.json), 不存在则 None
        # 特征注册表 (持久化到 models/feature_registry.json)
        self.registry = self._registry_mod.FeatureRegistry(
            os.path.join(self.models_dir, "feature_registry.json"))

    # ------------------------------------------------------------------ #
    #  加载模型 + meta (惰性: 首次 predict/top_features 时触发)
    # ------------------------------------------------------------------ #
    def load(self):
        """加载 meta.json + 3 个 booster。重复调用幂等。失败抛 RuntimeError。"""
        if self._loaded:
            return
        import json
        meta_path = os.path.join(self.models_dir, "meta.json")
        if not os.path.exists(meta_path):
            raise RuntimeError(f"找不到 meta.json: {meta_path}, 请先运行 train.py")
        with open(meta_path, encoding="utf-8") as f:
            self.meta = json.load(f)
        self.feat_list = self.meta["feature_list"]
        self.thresholds = {
            "global": float(self.meta["thr_global"]),
            "annual": float(self.meta["thr_annual"]),
            "q1":     float(self.meta["thr_q1"]),
        }
        self._models = {
            "single": lgb.Booster(model_file=os.path.join(self.models_dir, "model_single.txt")),
            "annual": lgb.Booster(model_file=os.path.join(self.models_dir, "model_annual.txt")),
            "q1":     lgb.Booster(model_file=os.path.join(self.models_dir, "model_q1.txt")),
        }
        # 训练期持久化 TE 映射; 缺失 (旧版模型) 时为 None, 预测保持旧口径
        self._te_maps = self._te_maps_mod.load_te_maps(
            os.path.join(self.models_dir, "te_maps.json"))
        self._loaded = True
        if self.verbose:
            print(f"[ModelV8] 已加载 {len(self.feat_list)} 维特征 + 3 个子模型")

    # ------------------------------------------------------------------ #
    #  内部: 特征工程 (经 build_pipeline 统一入口, 应用 registry 扩展)
    # ------------------------------------------------------------------ #
    def _build_features(self, df):
        """特征工程, 经 build_pipeline.build_v8_features 统一入口。

        会应用 self.registry 注册的扩展特征 (raw/event/derived)。
        """
        return self._pipeline.build_v8_features(df, self._bl, self._fsv6, self._v8,
                                                registry=self.registry)

    # ------------------------------------------------------------------ #
    #  1) validate
    # ------------------------------------------------------------------ #
    def validate(self, df, max_nan_ratio=None, max_bad_ratio=None):
        """校验外部样本 DataFrame, 返回结构化 dict。

        返回
        ----
        {
          "ok": bool,
          "n_rows": int, "n_cols": int,
          "feat_dim": int,            # 89
          "raw_feat_required": int,   # 外部须提供的原始列数 (~44)
          "errors": [ {type, col/ratio/..., msg}, ... ],   # ok=False 时
          "df": <cleaned DataFrame | None>,                # ok=True 时
        }
        """
        kw = {}
        if max_nan_ratio is not None:
            kw["max_nan_ratio"] = max_nan_ratio
        if max_bad_ratio is not None:
            kw["max_bad_ratio"] = max_bad_ratio

        # 先确保 feat_list 可用 (validate 不需要模型, 只需 meta)
        if self.feat_list is None:
            try:
                self.load()
            except Exception as e:
                return {"ok": False, "errors": [{"type": ERR_LOAD, "msg": str(e)}],
                        "n_rows": 0, "n_cols": 0, "feat_dim": 0, "raw_feat_required": 0, "df": None}

        # 注册表的 derived + event 展开列名, 这些不要求外部 CSV 提供
        extra_derived = self.registry.derived_names() | self.registry.event_column_names()
        raw_required = len(self._validate.raw_input_features(self.feat_list, extra_derived))
        base = {
            "feat_dim": len(self.feat_list),
            "raw_feat_required": raw_required,
        }

        try:
            df_clean = self._validate.validate_sample_df(
                df, feat_list=self.feat_list, raise_on_error=False,
                extra_derived=extra_derived, **kw)
        except Exception as e:  # 极端情况 (如 df 不是 DataFrame 且 _fail 也出错)
            return {**base, "ok": False,
                    "n_rows": 0, "n_cols": 0,
                    "errors": [{"type": ERR_NOT_DF, "msg": str(e)}], "df": None}

        errors = list(df_clean.attrs.get("errors", []))
        n_rows = int(len(df_clean)) if isinstance(df_clean, pd.DataFrame) else 0
        n_cols = int(len(df_clean.columns)) if isinstance(df_clean, pd.DataFrame) else 0
        if errors:
            return {**base, "ok": False, "n_rows": n_rows, "n_cols": n_cols,
                    "errors": errors, "df": None}
        return {**base, "ok": True, "n_rows": n_rows, "n_cols": n_cols,
                "errors": [], "df": df_clean}

    # ------------------------------------------------------------------ #
    #  2) predict
    # ------------------------------------------------------------------ #
    def predict(self, df, validate=True, max_nan_ratio=None, max_bad_ratio=None,
                return_contrib=None):
        """对样本打分, 返回结构化 dict。

        参数
        ----
        df : pandas.DataFrame
            原始样本表 (schema 同 train_samples_v6_clean.csv)。
        validate : bool
            预测前是否先校验 (默认 True)。校验失败直接返回 {ok:False}。
        max_nan_ratio / max_bad_ratio : float, 可选
            透传给 validate。
        return_contrib : int 或 None
            给定 N 时, 预测成功后顺便算 top-N 特征贡献度, 塞进 ``top_features``。

        返回
        ----
        成功: {"ok": True, "n", "n_pos", "pos_rate", "predictions": [...],
               "top_features": [...] (可选)}
        失败: {"ok": False, "errors": [...]}   # 校验失败或预测内部异常
        """
        # 加载模型
        try:
            self.load()
        except Exception as e:
            return {"ok": False, "errors": [{"type": ERR_LOAD, "msg": str(e)}]}

        # 可选校验
        if validate:
            vres = self.validate(df, max_nan_ratio=max_nan_ratio, max_bad_ratio=max_bad_ratio)
            if not vres["ok"]:
                return {"ok": False, "errors": vres["errors"]}
            df_use = vres["df"]
        else:
            df_use = df.copy()

        # 预测 (包一层 try, 把任何内部异常转成结构化错误)
        try:
            # TE 安全回退: 无 Train 行时全批拟合 (与 predict.py 一致)
            if "split" not in df_use.columns or int((df_use["split"] == "Train").sum()) == 0:
                df_use["split"] = "Train"
            df_v8, feat_v8 = self._build_features(df_use)
            # 用训练期持久化 TE 映射覆盖 TE 列: 单行/小批预测时批内重算的 TE 会
            # 退化为样本自身标签 (等于泄露答案), 冻结映射是推理期的正确口径
            df_v8 = self._te_maps_mod.apply_te_maps(df_v8, self._te_maps)

            # 契约校验 (超集语义, 比严格列表相等更可操作):
            #   - 模型需要的列 (self.feat_list) 必须都在 feat_v8 里, 否则致命错误
            #   - feat_v8 多出的列 (注册表扩展但未重训) 仅 warning, 不阻断
            model_cols = set(self.feat_list)
            produced = set(feat_v8)
            missing = model_cols - produced
            if missing:
                return {"ok": False, "errors": [{
                    "type": ERR_PREDICT,
                    "missing_cols": sorted(missing),
                    "msg": f"特征工程缺少模型需要的 {len(missing)} 列: {sorted(missing)[:10]}"
                           f"{'...' if len(missing) > 10 else ''}",
                }]}
            extra = produced - model_cols
            if extra and self.verbose:
                print(f"[ModelV8] ⚠️ 特征工程多出 {len(extra)} 列 (注册表扩展未重训?), "
                      f"预测仍用 meta.json 的 {len(model_cols)} 维: {sorted(extra)[:5]}")

            # 预测严格用模型训练时的特征顺序 (self.feat_list)
            p_single = self._models["single"].predict(df_v8[self.feat_list])
            p_annual = self._models["annual"].predict(df_v8[self.feat_list])
            p_q1     = self._models["q1"].predict(df_v8[self.feat_list])

            rt = df_v8["report_type"].values
            thr_g, thr_a, thr_q = (self.thresholds["global"], self.thresholds["annual"],
                                    self.thresholds["q1"])
            prob = np.where(rt == "年报", p_annual, np.where(rt == "一季报", p_q1, p_single))
            thr  = np.where(rt == "年报", thr_a,    np.where(rt == "一季报", thr_q, thr_g))
            pred = (prob >= thr).astype(int)

            predictions = [
                {
                    "code": _jsonable(c),
                    "t": _jsonable(t),
                    "report_type": _jsonable(rt_i),
                    "prob": round(float(p), 6),
                    "pred": int(pd_i),
                    "threshold": round(float(th_i), 6),
                }
                for c, t, rt_i, p, pd_i, th_i in zip(
                    df_v8["code"].values, df_v8["t"].values, rt, prob, pred, thr)
            ]
            n = len(predictions)
            n_pos = int(pred.sum())
            result = {
                "ok": True,
                "n": n,
                "n_pos": n_pos,
                "pos_rate": round(n_pos / n, 4) if n else 0.0,
                "predictions": predictions,
            }

            if return_contrib:
                # 贡献度按模型实际使用的特征 (self.feat_list) 算
                cres = self.top_features(n=int(return_contrib), _df_v8=df_v8, _feat_v8=self.feat_list)
                result["top_features"] = cres.get("summary", []) if cres["ok"] else []
            return result

        except Exception as e:
            return {"ok": False, "errors": [{"type": ERR_PREDICT, "msg": f"{type(e).__name__}: {e}"}]}

    # ------------------------------------------------------------------ #
    #  3) top_features
    # ------------------------------------------------------------------ #
    def top_features(self, n=20, method="gain", weights=None,
                     _df_v8=None, _feat_v8=None):
        """输出贡献度最高的前 N 个特征。

        参数
        ----
        n : int            综合榜保留前 N 个 (默认 20)。
        method : str       "gain" (默认, 零依赖) 或 "shap" (需 pip install shap + 传样本)。
        weights : dict, 可选
            各子模型权重, 默认 {"single":半年报+三季报样本量, "annual":年报, "q1":一季报}。
            若 _df_v8 未给且 weights 为 None, 退化为等权。

        返回
        ----
        成功: {"ok": True, "method", "n", "summary": [...], "per_model": {single/annual/q1}}
        失败: {"ok": False, "errors": [...]}
        """
        try:
            self.load()
        except Exception as e:
            return {"ok": False, "errors": [{"type": ERR_LOAD, "msg": str(e)}]}

        try:
            # 默认权重: 优先用预测批次的报告类型分布, 否则等权
            if weights is None:
                if _df_v8 is not None and "report_type" in _df_v8.columns:
                    rc = _df_v8["report_type"].value_counts().to_dict()
                    weights = {
                        "annual": float(rc.get("年报", 0)),
                        "q1":     float(rc.get("一季报", 0)),
                        "single": float(rc.get("半年报", 0) + rc.get("三季报", 0)),
                    }
                else:
                    weights = {"single": 1.0, "annual": 1.0, "q1": 1.0}

            feat = _feat_v8 if _feat_v8 is not None else self.feat_list
            summary, per_model = self._contrib.compute_contribution(
                self._models, feat, weights=weights, method=method, top_n=n)

            return {
                "ok": True,
                "method": method,
                "n": int(n),
                "summary": [
                    {"rank": int(r["rank"]), "feature": r["feature"],
                     "gain": float(r["gain"]), "split": float(r["split"])}
                    for _, r in summary.iterrows()
                ],
                "per_model": {
                    name: [
                        {"feature": row["feature"],
                         "gain": float(row["gain"]), "split": float(row["split"])}
                        for _, row in df_imp.head(n).iterrows()
                    ]
                    for name, df_imp in per_model.items()
                },
            }
        except Exception as e:
            return {"ok": False, "errors": [{"type": ERR_PREDICT, "msg": f"{type(e).__name__}: {e}"}]}

    # ------------------------------------------------------------------ #
    #  4) register_feature —— 注册新特征 (不立即重训)
    # ------------------------------------------------------------------ #
    def register_feature(self, raw=None, event=None, derived=None,
                         from_col="event_subtype", windows=("180d", "ever"),
                         source="user", save=True):
        """注册新特征到 registry。**只登记, 不重训**; 之后调 retrain_and_refresh() 生效。

        参数
        ----
        raw : str 或 list[str], 可选
            CSV 里已有的原始列名 (最常见, 如新增 ar_bad_debt_ratio)。
        event : str 或 list[str], 可选
            事件子类型名 (须存在于 annc 表的 from_col 列), 自动展开成 evt_<sub>_<window>。
        derived : dict, 可选
            {列名: derive_fn}, derive_fn(df)->pd.Series。不持久化, 重启需重注册。
        from_col : str
            event 的来源列: "event_subtype" 或 "event_type"。
        windows : tuple
            event 的窗口: ("180d","ever") / ("90d",) 等。
        source : str
            来源说明 (给 agent/人看)。
        save : bool
            是否立即持久化到 feature_registry.json。

        返回
        ----
        {"ok": True, "registered": [...], "total_registered": int}
        """
        registered = []
        try:
            if raw:
                registered += self.registry.register_raw(raw, source=source)
            if event:
                registered += self.registry.register_event(
                    event, from_col=from_col, windows=windows, source=source)
            if derived:
                for name, fn in derived.items():
                    registered += self.registry.register_derived(name, fn, source=source)
            if save:
                self.registry.save()
        except ValueError as e:
            return {"ok": False, "errors": [{"type": "register_error", "msg": str(e)}]}
        return {"ok": True, "registered": registered,
                "total_registered": len(self.registry)}

    def list_features(self):
        """列出当前模型契约 + 注册表状态。

        返回
        ----
        {"ok": True,
         "contract_dim": int,            # meta.json 里模型用的特征数
         "registered": [...],            # registry 里登记的 spec
         "registered_dim": int,          # registry 展开后的列数
         "needs_retrain": bool}          # 注册表非空但未重训时为 True
        """
        try:
            self.load()
            contract_dim = len(self.feat_list)
        except Exception as e:
            return {"ok": False, "errors": [{"type": ERR_LOAD, "msg": str(e)}]}
        return {
            "ok": True,
            "contract_dim": contract_dim,
            "registered": self.registry.list_registered(),
            "registered_dim": len(self.registry.all_extra_columns()),
            "needs_retrain": not self.registry.is_empty(),
        }

    def remove_feature(self, name, save=True):
        """从 registry 注销一个特征 (按 name)。返回 {ok, removed: bool}。"""
        removed = self.registry.remove(name)
        if removed and save:
            self.registry.save()
        return {"ok": True, "removed": removed, "total_registered": len(self.registry)}

    # ------------------------------------------------------------------ #
    #  5) retrain_and_refresh —— 用当前 registry 重训 + 刷新契约 + 重算贡献度
    # ------------------------------------------------------------------ #
    def retrain_and_refresh(self):
        """用当前 registry + train_samples_v6_clean.csv 重训 3 模型, 刷新 meta/特征契约/贡献度。

        典型流程::
            m.register_feature(raw=["ar_bad_debt_ratio"])
            res = m.retrain_and_refresh()   # 重训, 特征数 89 -> 90
            if res["ok"]:
                # 之后 m.predict() 自动用新契约

        返回
        ----
        成功: {"ok": True, "n_features", "n_train", "thresholds", "contribution_file"}
        失败: {"ok": False, "errors": [...]}
        """
        import json
        try:
            # 复用 train.py 的训练函数 (避免重复逻辑)
            train_mod = _load("train", os.path.join(self.code_dir, "train.py"))
            df_v8, feat_v8 = train_mod.build_features(registry=self.registry)
            result = train_mod.train_models(df_v8, feat_v8, save=True, verbose=self.verbose)

            # 刷新本实例缓存, 使后续 predict/top_features 用新契约;
            # te_maps.json 已在 train_models(save=True) 中重写, 同步重载
            self.meta = result["meta"]
            self.feat_list = result["meta"]["feature_list"]
            self.thresholds = result["thresholds"]
            self._models = result["models"]
            self._te_maps = self._te_maps_mod.load_te_maps(
                os.path.join(self.models_dir, "te_maps.json"))
            self._loaded = True

            return {
                "ok": True,
                "n_features": len(self.feat_list),
                "n_train": result["n_train"],
                "n_val": result["n_val"],
                "n_test": result["n_test"],
                "thresholds": self.thresholds,
                "contribution_file": os.path.join(self.models_dir, "feature_contribution.csv"),
            }
        except Exception as e:
            return {"ok": False, "errors": [
                {"type": "retrain_error", "msg": f"{type(e).__name__}: {e}"}]}


# ---------------------------------------------------------------------- #
#  便捷函数: 一次性调用 (内部每次新建实例, 适合偶尔调用; 高频请复用实例)
# ---------------------------------------------------------------------- #
def predict(df, model_dir=None, **kwargs):
    """一次性预测便捷函数。等价于 ModelV8(model_dir).predict(df, **kwargs)。"""
    return ModelV8(model_dir).predict(df, **kwargs)


def validate(df, model_dir=None, **kwargs):
    """一次性校验便捷函数。"""
    return ModelV8(model_dir).validate(df, **kwargs)


def top_features(model_dir=None, n=20, **kwargs):
    """一次性贡献度便捷函数。"""
    return ModelV8(model_dir).top_features(n=n, **kwargs)
