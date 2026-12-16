from __future__ import annotations

import pytest

from xunjianagent.config import ConfigurationError, RuntimeConfig


def test_runtime_config_loads_openai_compatible_settings() -> None:
    config = RuntimeConfig.from_env(
        {
            "XUNJIAN_OPENAI_BASE_URL": "https://model.example/v1",
            "XUNJIAN_OPENAI_API_KEY": "top-secret-key",
            "XUNJIAN_MODEL_NAME": "deepseek-v4-flash",
        },
    )

    assert config.base_url == "https://model.example/v1"
    assert config.api_key.get_secret_value() == "top-secret-key"
    assert config.model_name == "deepseek-v4-flash"


def test_runtime_config_reports_all_missing_settings_without_values() -> None:
    visible_secret = "must-never-appear"

    with pytest.raises(ConfigurationError) as error:
        RuntimeConfig.from_env(
            {
                "XUNJIAN_OPENAI_API_KEY": visible_secret,
                "UNRELATED": "also-private",
            },
        )

    message = str(error.value)
    assert "XUNJIAN_OPENAI_BASE_URL" in message
    assert "XUNJIAN_MODEL_NAME" in message
    assert visible_secret not in message
    assert "also-private" not in message


@pytest.mark.parametrize(
    "variable",
    [
        "XUNJIAN_OPENAI_BASE_URL",
        "XUNJIAN_OPENAI_API_KEY",
        "XUNJIAN_MODEL_NAME",
    ],
)
def test_runtime_config_treats_blank_settings_as_missing(variable: str) -> None:
    environment = {
        "XUNJIAN_OPENAI_BASE_URL": "https://model.example/v1",
        "XUNJIAN_OPENAI_API_KEY": "secret",
        "XUNJIAN_MODEL_NAME": "deepseek-v4-flash",
    }
    environment[variable] = "  "

    with pytest.raises(ConfigurationError, match=variable):
        RuntimeConfig.from_env(environment)


def test_runtime_config_uses_defaults_for_optional_fields() -> None:
    config = RuntimeConfig.from_env(
        {
            "XUNJIAN_OPENAI_BASE_URL": "https://model.example/v1",
            "XUNJIAN_OPENAI_API_KEY": "secret",
            "XUNJIAN_MODEL_NAME": "deepseek-v4-flash",
        },
    )

    assert config.model_timeout == 60.0
    assert config.model_max_retries == 3
    assert config.model_retry_delay == 1.0
    assert config.model_context_size == 256_000
    assert config.agent_max_idle_attempts == 3
    assert config.risk_verification_parallel is False


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on", " On "])
def test_runtime_config_parses_risk_verification_parallel_true(value: str) -> None:
    config = RuntimeConfig.from_env(
        {
            "XUNJIAN_OPENAI_BASE_URL": "https://model.example/v1",
            "XUNJIAN_OPENAI_API_KEY": "secret",
            "XUNJIAN_MODEL_NAME": "deepseek-v4-flash",
            "XUNJIAN_RISK_VERIFICATION_PARALLEL": value,
        },
    )

    assert config.risk_verification_parallel is True


@pytest.mark.parametrize("value", ["0", "false", "FALSE", "no", "off", " off "])
def test_runtime_config_parses_risk_verification_parallel_false(value: str) -> None:
    config = RuntimeConfig.from_env(
        {
            "XUNJIAN_OPENAI_BASE_URL": "https://model.example/v1",
            "XUNJIAN_OPENAI_API_KEY": "secret",
            "XUNJIAN_MODEL_NAME": "deepseek-v4-flash",
            "XUNJIAN_RISK_VERIFICATION_PARALLEL": value,
        },
    )

    assert config.risk_verification_parallel is False


def test_runtime_config_rejects_invalid_risk_verification_parallel() -> None:
    with pytest.raises(ConfigurationError, match="XUNJIAN_RISK_VERIFICATION_PARALLEL"):
        RuntimeConfig.from_env(
            {
                "XUNJIAN_OPENAI_BASE_URL": "https://model.example/v1",
                "XUNJIAN_OPENAI_API_KEY": "secret",
                "XUNJIAN_MODEL_NAME": "deepseek-v4-flash",
                "XUNJIAN_RISK_VERIFICATION_PARALLEL": "maybe",
            },
        )


@pytest.mark.parametrize("value", ["", "  "])
def test_runtime_config_rejects_blank_risk_verification_parallel(value: str) -> None:
    with pytest.raises(ConfigurationError, match="XUNJIAN_RISK_VERIFICATION_PARALLEL"):
        RuntimeConfig.from_env(
            {
                "XUNJIAN_OPENAI_BASE_URL": "https://model.example/v1",
                "XUNJIAN_OPENAI_API_KEY": "secret",
                "XUNJIAN_MODEL_NAME": "deepseek-v4-flash",
                "XUNJIAN_RISK_VERIFICATION_PARALLEL": value,
            },
        )


def test_runtime_config_parses_optional_numeric_fields() -> None:
    config = RuntimeConfig.from_env(
        {
            "XUNJIAN_OPENAI_BASE_URL": "https://model.example/v1",
            "XUNJIAN_OPENAI_API_KEY": "secret",
            "XUNJIAN_MODEL_NAME": "deepseek-v4-flash",
            "XUNJIAN_MODEL_TIMEOUT": "30.5",
            "XUNJIAN_MODEL_MAX_RETRIES": "5",
            "XUNJIAN_MODEL_RETRY_DELAY": "2.0",
            "XUNJIAN_MODEL_CONTEXT_SIZE": "512000",
            "XUNJIAN_AGENT_MAX_IDLE_ATTEMPTS": "4",
        },
    )

    assert config.model_timeout == 30.5
    assert config.model_max_retries == 5
    assert config.model_retry_delay == 2.0
    assert config.model_context_size == 512_000
    assert config.agent_max_idle_attempts == 4


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("XUNJIAN_MODEL_TIMEOUT", "not-a-number"),
        ("XUNJIAN_MODEL_RETRY_DELAY", "abc"),
        ("XUNJIAN_MODEL_MAX_RETRIES", "1.5"),
        ("XUNJIAN_AGENT_MAX_IDLE_ATTEMPTS", "two"),
    ],
)
def test_runtime_config_rejects_invalid_optional_values(
    variable: str,
    value: str,
) -> None:
    environment = {
        "XUNJIAN_OPENAI_BASE_URL": "https://model.example/v1",
        "XUNJIAN_OPENAI_API_KEY": "secret",
        "XUNJIAN_MODEL_NAME": "deepseek-v4-flash",
        variable: value,
    }

    with pytest.raises(ConfigurationError, match=variable):
        RuntimeConfig.from_env(environment)


def test_runtime_config_rejects_negative_retry_count() -> None:
    with pytest.raises(ConfigurationError, match="不能为负数"):
        RuntimeConfig.from_env(
            {
                "XUNJIAN_OPENAI_BASE_URL": "https://model.example/v1",
                "XUNJIAN_OPENAI_API_KEY": "secret",
                "XUNJIAN_MODEL_NAME": "deepseek-v4-flash",
                "XUNJIAN_MODEL_MAX_RETRIES": "-1",
            },
        )


def test_runtime_config_treats_blank_optional_as_default() -> None:
    config = RuntimeConfig.from_env(
        {
            "XUNJIAN_OPENAI_BASE_URL": "https://model.example/v1",
            "XUNJIAN_OPENAI_API_KEY": "secret",
            "XUNJIAN_MODEL_NAME": "deepseek-v4-flash",
            "XUNJIAN_MODEL_TIMEOUT": "  ",
        },
    )

    assert config.model_timeout == 60.0


def test_runtime_config_parses_agent_idle_attempts() -> None:
    config = RuntimeConfig.from_env(
        {
            "XUNJIAN_OPENAI_BASE_URL": "https://model.example/v1",
            "XUNJIAN_OPENAI_API_KEY": "secret",
            "XUNJIAN_MODEL_NAME": "deepseek-v4-flash",
            "XUNJIAN_AGENT_MAX_IDLE_ATTEMPTS": "5",
        },
    )

    assert config.agent_max_idle_attempts == 5


@pytest.mark.parametrize("value", ["", "  ", "0", "-1", "not-an-int"])
def test_runtime_config_rejects_invalid_agent_idle_attempts(value: str) -> None:
    with pytest.raises(ConfigurationError, match="XUNJIAN_AGENT_MAX_IDLE_ATTEMPTS"):
        RuntimeConfig.from_env(
            {
                "XUNJIAN_OPENAI_BASE_URL": "https://model.example/v1",
                "XUNJIAN_OPENAI_API_KEY": "secret",
                "XUNJIAN_MODEL_NAME": "deepseek-v4-flash",
                "XUNJIAN_AGENT_MAX_IDLE_ATTEMPTS": value,
            },
        )


def test_runtime_config_rejects_removed_report_attempts_variable() -> None:
    with pytest.raises(ConfigurationError, match="XUNJIAN_REPORT_MAX_ATTEMPTS"):
        RuntimeConfig.from_env(
            {
                "XUNJIAN_OPENAI_BASE_URL": "https://model.example/v1",
                "XUNJIAN_OPENAI_API_KEY": "secret",
                "XUNJIAN_MODEL_NAME": "deepseek-v4-flash",
                "XUNJIAN_REPORT_MAX_ATTEMPTS": "4",
            },
        )
