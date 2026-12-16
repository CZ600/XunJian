from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from pydantic import SecretStr


class ConfigurationError(ValueError):
    """运行配置缺失或无效。"""


# 模型调用相关可选项的环境变量名与默认值。缺失时走默认，不视为配置错误。
_OPTIONAL_FLOAT_VARIABLES = {
    "model_timeout": ("XUNJIAN_MODEL_TIMEOUT", 60.0),
    "model_retry_delay": ("XUNJIAN_MODEL_RETRY_DELAY", 1.0),
    # 429 对该 key 的惩罚时长（秒）；期间池化模式换用其他 key。
    "key_deferral_seconds": ("XUNJIAN_MODEL_429_DEFERRAL_SECONDS", 60.0),
    # 额度耗尽型 429 的惩罚时长（秒）；这类状态分钟级不会恢复，长惩罚
    # 让池稳定使用其余 key，避免每分钟回头撞已耗尽的 key。
    "key_quota_deferral_seconds": ("XUNJIAN_MODEL_QUOTA_DEFERRAL_SECONDS", 3600.0),
}
_OPTIONAL_INT_VARIABLES = {
    "model_max_retries": ("XUNJIAN_MODEL_MAX_RETRIES", 3),
    # 模型端点真实上下文容量；AgentScope 默认 128K 会在恢复长会话现场后
    # 过早触发上下文压缩（阈值 0.8 倍），压缩失败会终止整个阶段。
    "model_context_size": ("XUNJIAN_MODEL_CONTEXT_SIZE", 256_000),
    # 客户端侧限流（60 秒滑动窗口，按进程内单 key 语义；0 表示不限）。
    # 一个 key 挂多路并行进程时，每路额度 = key 额度 ÷ 该 key 的路数。
    "rate_limit_rpm": ("XUNJIAN_MODEL_RATE_LIMIT_RPM", 0),
    "rate_limit_tpm": ("XUNJIAN_MODEL_RATE_LIMIT_TPM", 0),
    # 动态 key 池：主 key + 编号附加 key 轮换、429 惩罚、按路数均分额度。
    # 配置了附加 key 或任一 key 额度时启用（优先于单 key 限流）。
    "key_rpm": ("XUNJIAN_MODEL_KEY_RPM", 0),
    "key_tpm": ("XUNJIAN_MODEL_KEY_TPM", 0),
    "key_lanes": ("XUNJIAN_MODEL_KEY_LANES", 1),
}

# LightGBM 问询概率预测工具的可选路径环境变量。缺失时为 None（工具不挂载）。
_LGBM_MODEL_DIR_VAR = "XUNJIAN_LGBM_MODEL_DIR"
_LGBM_FEATURE_CSV_VAR = "XUNJIAN_LGBM_FEATURE_CSV"
_RISK_VERIFICATION_PARALLEL_VAR = "XUNJIAN_RISK_VERIFICATION_PARALLEL"
_AGENT_MAX_IDLE_ATTEMPTS_VAR = "XUNJIAN_AGENT_MAX_IDLE_ATTEMPTS"
_REMOVED_REPORT_ATTEMPTS_VAR = "XUNJIAN_REPORT_MAX_ATTEMPTS"
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})

# 附加 API key 的编号式环境变量前缀：XUNJIAN_OPENAI_API_KEY_2、_3、…
# （与主 key XUNJIAN_OPENAI_API_KEY 同一 URL 渠道）。非连续扫描（编号
# 之间可以有空洞），上限避免病态配置下的长循环。
_EXTRA_KEY_PREFIX = "XUNJIAN_OPENAI_API_KEY_"
_EXTRA_KEY_MAX_INDEX = 32

# 每 key 权重（相对额度倍数）：主 key 用 XUNJIAN_OPENAI_API_KEY_WEIGHT，
# 附加 key 用 XUNJIAN_OPENAI_API_KEY_WEIGHT_2…（与 key 编号对应）。
# 权重影响池内选 key 倾向并放大该 key 的每路限额；缺省 1.0。
_KEY_WEIGHT_MAIN_VAR = "XUNJIAN_OPENAI_API_KEY_WEIGHT"
_KEY_WEIGHT_EXTRA_PREFIX = "XUNJIAN_OPENAI_API_KEY_WEIGHT_"


def _default_lgbm_model_dir() -> str | None:
    """检测包内自带的 LightGBM 模型目录；存在则启用，否则返回 None。"""
    candidate = Path(__file__).resolve().parent / "LightGBM"
    if (candidate / "code" / "agent_api.py").is_file() and (
        candidate / "models" / "meta.json"
    ).is_file():
        return str(candidate)
    return None


def _default_lgbm_feature_csv(model_dir: str | None) -> str | None:
    """检测自带特征 CSV；仅在模型目录存在且 CSV 就位时启用。

    v6 部署协议使用标签可信版 train_samples_v6_clean.csv（t≤2024-10-04，
    2025+ 假 0 标签已剔除，见 LightGBM/data/train_samples_v6_clean.说明.md）。
    """
    if not model_dir:
        return None
    candidate = Path(model_dir) / "data" / "train_samples_v6_clean.csv"
    return str(candidate) if candidate.is_file() else None


def _parse_float(name: str, raw: str, default: float) -> float:
    text = raw.strip()
    if not text:
        return default
    try:
        return float(text)
    except ValueError as error:
        raise ConfigurationError(
            f"环境变量 {name} 必须是数值：{raw!r}",
        ) from error


def _require_positive_float(name: str, raw: str) -> float:
    """解析必须大于零的浮点配置（如 key 权重）；空值同样视为非法。"""
    value = _parse_float(name, raw, 0.0)
    if value <= 0:
        raise ConfigurationError(
            f"环境变量 {name} 必须是正数：{raw!r}",
        )
    return value


def _parse_positive_int(name: str, raw: str, default: int) -> int:
    text = raw.strip()
    if not text:
        return default
    try:
        value = int(text)
    except ValueError as error:
        raise ConfigurationError(
            f"环境变量 {name} 必须是整数：{raw!r}",
        ) from error
    if value < 0:
        raise ConfigurationError(
            f"环境变量 {name} 不能为负数：{value}",
        )
    return value


def _parse_strict_positive_int(
    name: str,
    raw: str | None,
    default: int,
) -> int:
    """解析必须大于零的整数配置；显式空值不是缺省值。"""

    if raw is None:
        return default
    if not raw.strip():
        raise ConfigurationError(
            f"环境变量 {name} 不能为空；必须是正整数",
        )
    value = _parse_positive_int(name, raw, default)
    if value < 1:
        raise ConfigurationError(
            f"环境变量 {name} 必须是正整数：{value}",
        )
    return value


def _parse_bool(name: str, raw: str | None, default: bool) -> bool:
    """解析只接受显式真值/假值的布尔环境配置。"""

    if raw is None:
        return default
    text = raw.strip().casefold()
    if not text:
        raise ConfigurationError(
            f"环境变量 {name} 不能为空；必须是布尔值（1/true/yes/on 或 0/false/no/off）",
        )
    if text in _TRUE_VALUES:
        return True
    if text in _FALSE_VALUES:
        return False
    raise ConfigurationError(
        f"环境变量 {name} 必须是布尔值（1/true/yes/on 或 0/false/no/off）：{raw!r}",
    )


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """OpenAI 兼容模型的类型化运行配置。"""

    base_url: str
    api_key: SecretStr
    model_name: str
    model_timeout: float = 60.0
    model_max_retries: int = 3
    model_retry_delay: float = 1.0
    model_context_size: int = 256_000
    # 所有阶段主 Agent 共用的连续无业务进展恢复上限。
    agent_max_idle_attempts: int = 3
    # 风险验证阶段是否按一级风险标签启动多个主 Agent；默认保持单 Agent。
    risk_verification_parallel: bool = False
    rate_limit_rpm: int = 0
    rate_limit_tpm: int = 0
    # 动态 key 池：主 key 之外的编号附加 key（_2、_3…，非连续）；为空且
    # 未配置 key 额度时不启用池化。
    extra_api_keys: tuple[str, ...] = ()
    key_rpm: int = 0
    key_tpm: int = 0
    key_lanes: int = 1
    key_deferral_seconds: float = 60.0
    key_quota_deferral_seconds: float = 3600.0
    # 每 key 权重（相对额度倍数），(key 明文, 权重) 对；未配置的 key
    # 由 key 池按 1.0 处理。
    api_key_weights: tuple[tuple[str, float], ...] = ()
    # LightGBM 问询概率预测工具（可选增强）；两者任一为 None 时工具不挂载。
    lgbm_model_dir: str | None = None
    lgbm_feature_csv_path: str | None = None

    @classmethod
    def from_env(
        cls,
        environment: Mapping[str, str] | None = None,
    ) -> RuntimeConfig:
        values = os.environ if environment is None else environment
        if _REMOVED_REPORT_ATTEMPTS_VAR in values:
            raise ConfigurationError(
                f"环境变量 {_REMOVED_REPORT_ATTEMPTS_VAR} 已移除；"
                f"请改用 {_AGENT_MAX_IDLE_ATTEMPTS_VAR}（连续无进展上限）",
            )
        variable_names = {
            "base_url": "XUNJIAN_OPENAI_BASE_URL",
            "api_key": "XUNJIAN_OPENAI_API_KEY",
            "model_name": "XUNJIAN_MODEL_NAME",
        }
        missing = [
            variable
            for variable in variable_names.values()
            if not values.get(variable, "").strip()
        ]
        if missing:
            joined = ", ".join(missing)
            raise ConfigurationError(f"缺少必要环境配置：{joined}")

        float_fields = {
            field: _parse_float(name, values.get(name, ""), default)
            for field, (name, default) in _OPTIONAL_FLOAT_VARIABLES.items()
        }
        int_fields = {
            field: _parse_positive_int(name, values.get(name, ""), default)
            for field, (name, default) in _OPTIONAL_INT_VARIABLES.items()
        }
        risk_verification_parallel = _parse_bool(
            _RISK_VERIFICATION_PARALLEL_VAR,
            values.get(_RISK_VERIFICATION_PARALLEL_VAR),
            False,
        )
        agent_max_idle_attempts = _parse_strict_positive_int(
            _AGENT_MAX_IDLE_ATTEMPTS_VAR,
            values.get(_AGENT_MAX_IDLE_ATTEMPTS_VAR),
            3,
        )

        # LightGBM 路径：环境变量优先；否则回落到包内自带目录（存在才启用）。
        lgbm_model_dir = values.get(_LGBM_MODEL_DIR_VAR, "").strip() or _default_lgbm_model_dir()
        lgbm_feature_csv = (
            values.get(_LGBM_FEATURE_CSV_VAR, "").strip()
            or _default_lgbm_feature_csv(lgbm_model_dir)
        )

        # 附加 key：XUNJIAN_OPENAI_API_KEY_2.._32 非连续扫描，存在即纳入。
        extra_api_keys = tuple(
            values[f"{_EXTRA_KEY_PREFIX}{index}"].strip()
            for index in range(2, _EXTRA_KEY_MAX_INDEX + 1)
            if values.get(f"{_EXTRA_KEY_PREFIX}{index}", "").strip()
        )

        # 每 key 权重：只收录对应 key 实际存在的权重项；必须为正数。
        main_api_key = values[variable_names["api_key"]].strip()
        weighted: list[tuple[str, str, str]] = []  # (key, 变量名, 原始值)
        if values.get(_KEY_WEIGHT_MAIN_VAR, "").strip():
            weighted.append(
                (main_api_key, _KEY_WEIGHT_MAIN_VAR, values[_KEY_WEIGHT_MAIN_VAR]),
            )
        for index in range(2, _EXTRA_KEY_MAX_INDEX + 1):
            key = values.get(f"{_EXTRA_KEY_PREFIX}{index}", "").strip()
            name = f"{_KEY_WEIGHT_EXTRA_PREFIX}{index}"
            if key and values.get(name, "").strip():
                weighted.append((key, name, values[name]))
        api_key_weights = tuple(
            (key, _require_positive_float(name, raw))
            for key, name, raw in weighted
        )

        return cls(
            base_url=values[variable_names["base_url"]].strip(),
            api_key=SecretStr(values[variable_names["api_key"]].strip()),
            model_name=values[variable_names["model_name"]].strip(),
            model_timeout=float_fields["model_timeout"],
            model_retry_delay=float_fields["model_retry_delay"],
            model_max_retries=int_fields["model_max_retries"],
            model_context_size=int_fields["model_context_size"],
            agent_max_idle_attempts=agent_max_idle_attempts,
            risk_verification_parallel=risk_verification_parallel,
            rate_limit_rpm=int_fields["rate_limit_rpm"],
            rate_limit_tpm=int_fields["rate_limit_tpm"],
            extra_api_keys=extra_api_keys,
            key_rpm=int_fields["key_rpm"],
            key_tpm=int_fields["key_tpm"],
            key_lanes=int_fields["key_lanes"],
            key_deferral_seconds=float_fields["key_deferral_seconds"],
            key_quota_deferral_seconds=float_fields["key_quota_deferral_seconds"],
            api_key_weights=api_key_weights,
            lgbm_model_dir=lgbm_model_dir or None,
            lgbm_feature_csv_path=lgbm_feature_csv or None,
        )
