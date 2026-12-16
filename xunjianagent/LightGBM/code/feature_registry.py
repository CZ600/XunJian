# -*- coding: utf-8 -*-
"""feature_registry.py —— 可扩展特征注册表
====================================================
管理"哪些特征列进模型"的单一事实来源 (single source of truth)。

支持三类特征:
  - **raw**          : 外部 CSV 里已有的原始列 (最常见, 如新增 ar_bad_debt_ratio)。
  - **event_subtype**: 新的事件子类型, 自动展开成 evt_<sub>_<window> 列。
                       需指明从 event_subtype 还是 event_type 列取值。
  - **derived**      : 需要计算逻辑生成的派生列 (derive_fn, 不持久化, 重启需重注册)。

持久化: 注册内容存 ``model_v8/models/feature_registry.json`` (derive_fn 除外)。
向后兼容: 首次加载若 json 不存在, 返回空注册表 (不改动基线 89 维契约)。

典型流程::

    reg = FeatureRegistry("model_v8/models/feature_registry.json")
    reg.register_raw(["ar_bad_debt_ratio", "ar_inv_to_rev"], source="年报附注")
    reg.register_event(["dividend"], from_col="event_type", windows=("180d","ever"))
    reg.save()
    # 之后调 ModelV8.retrain_and_refresh() 用新契约重训
"""
import os
import json
from dataclasses import dataclass, field, asdict
from typing import Callable, Optional


@dataclass
class FeatureSpec:
    """单个特征的注册描述。"""
    name: str                            # 列名 (raw/derived) 或子类型名 (event)
    kind: str                            # "raw" | "event_subtype" | "derived"
    source: str = ""                     # 来源说明, 给 agent/人看
    # 仅 event_subtype 用:
    from_col: str = ""                   # "event_subtype" 或 "event_type"
    windows: tuple = ()                  # ("180d","ever") / ("90d",) 等
    # 仅 derived 用 (不持久化):
    derive_fn: Optional[Callable] = field(default=None, repr=False)

    def column_names(self):
        """该 spec 展开成的实际列名列表。"""
        if self.kind == "event_subtype":
            return [f"evt_{self.name}_{w}" for w in self.windows]
        return [self.name]

    def to_json(self):
        """可序列化形式 (丢掉 derive_fn)。"""
        d = asdict(self)
        d.pop("derive_fn", None)
        d["windows"] = list(self.windows)
        return d


class FeatureRegistry:
    """特征注册表。线程不安全 (假设单进程 agent 场景)。"""

    def __init__(self, registry_path):
        self.path = registry_path
        self._specs: dict[str, FeatureSpec] = {}  # key = name
        self.load()

    # ----------------------------- 持久化 ----------------------------- #
    def load(self):
        """从 JSON 加载。文件不存在视为空表 (不报错)。"""
        self._specs = {}
        if not self.path or not os.path.exists(self.path):
            return
        with open(self.path, encoding="utf-8") as f:
            data = json.load(f)
        for item in data.get("features", []):
            try:
                spec = FeatureSpec(
                    name=item["name"], kind=item["kind"],
                    source=item.get("source", ""),
                    from_col=item.get("from_col", ""),
                    windows=tuple(item.get("windows", [])),
                )
                self._specs[spec.name] = spec
            except (KeyError, TypeError) as e:
                print(f"⚠️ feature_registry.json 条目非法, 跳过: {item} ({e})")

    def save(self):
        """持久化到 JSON (derive_fn 不存)。"""
        if not self.path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        data = {"features": [s.to_json() for s in self._specs.values()]}
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    # ----------------------------- 注册 API ----------------------------- #
    def register_raw(self, cols, source="user"):
        """注册 CSV 里已有的原始列。cols 可单个 str 或 list。"""
        if isinstance(cols, str):
            cols = [cols]
        added = []
        for c in cols:
            if not isinstance(c, str) or not c:
                raise ValueError(f"原始列名非法: {c!r}")
            self._specs[c] = FeatureSpec(name=c, kind="raw", source=source)
            added.append(c)
        return added

    def register_event(self, subtypes, from_col="event_subtype",
                       windows=("180d", "ever"), source="user"):
        """注册事件子类型, 自动展开成 evt_<sub>_<window>。

        参数
        ----
        subtypes : str 或 list[str]   事件子类型名 (须存在于 annc 表的 from_col 列)。
        from_col : str                "event_subtype" 或 "event_type", 决定查哪个列。
        windows  : tuple              ("180d","ever") / ("90d",) 等, 决定生成哪些窗口列。
        """
        if from_col not in ("event_subtype", "event_type"):
            raise ValueError(f"from_col 必须是 'event_subtype' 或 'event_type', 实际: {from_col!r}")
        if isinstance(subtypes, str):
            subtypes = [subtypes]
        windows = tuple(windows)
        if not windows:
            raise ValueError("windows 不能为空")
        added = []
        for s in subtypes:
            if not isinstance(s, str) or not s:
                raise ValueError(f"事件子类型名非法: {s!r}")
            self._specs[s] = FeatureSpec(
                name=s, kind="event_subtype", source=source,
                from_col=from_col, windows=windows)
            added.append(s)
        return added

    def register_derived(self, name, derive_fn, source="user"):
        """注册需计算的派生列。derive_fn(df)->pd.Series, 不持久化。"""
        if not callable(derive_fn):
            raise ValueError("derive_fn 必须是可调用对象")
        if not isinstance(name, str) or not name:
            raise ValueError(f"派生列名非法: {name!r}")
        self._specs[name] = FeatureSpec(
            name=name, kind="derived", source=source, derive_fn=derive_fn)
        return [name]

    def remove(self, name):
        """注销一个特征 (按 name)。返回是否删除成功。"""
        return self._specs.pop(name, None) is not None

    # ----------------------------- 查询 ----------------------------- #
    def list_registered(self):
        """返回所有已注册 spec 的可读 dict 列表 (给 agent 看)。"""
        return [s.to_json() for s in self._specs.values()]

    def raw_cols(self):
        """所有 raw 类型的列名 (供 build_v6_features 并入白名单)。"""
        return [s.name for s in self._specs.values() if s.kind == "raw"]

    def event_specs(self):
        """所有 event_subtype 类型的 spec 列表 (供 compute_event_features_v8 扩展)。"""
        return [s for s in self._specs.values() if s.kind == "event_subtype"]

    def derived_specs(self):
        """所有 derived 类型的 spec (含 derive_fn)。"""
        return [s for s in self._specs.values() if s.kind == "derived"]

    def all_extra_columns(self):
        """注册表展开后的全部列名 (raw + event 展开 + derived), 去重保序。"""
        cols = []
        for s in self._specs.values():
            for c in s.column_names():
                if c not in cols:
                    cols.append(c)
        return cols

    def derived_names(self):
        """derived 列名集合 (供 validate_input 识别为"非外部必需")。"""
        return {s.name for s in self._specs.values() if s.kind == "derived"}

    def event_column_names(self):
        """event 展开后的列名集合 (供 validate_input 识别为"非外部必需")。"""
        out = set()
        for s in self.event_specs():
            out.update(s.column_names())
        return out

    def __len__(self):
        return len(self._specs)

    def is_empty(self):
        return len(self._specs) == 0
