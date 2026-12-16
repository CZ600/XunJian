from __future__ import annotations

import os
import runpy
import socket
from pathlib import Path

import pytest

import server


def _occupy_first_port_of_free_pair() -> tuple[socket.socket, int]:
    for port in range(10000, 60000):
        occupied = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        next_port = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            occupied.bind(("127.0.0.1", port))
            next_port.bind(("127.0.0.1", port + 1))
        except OSError:
            occupied.close()
            next_port.close()
            continue
        next_port.close()
        occupied.listen()
        return occupied, port
    raise RuntimeError("测试环境中找不到连续的两个可用端口")


def test_packaged_env_template_only_activates_model_configuration() -> None:
    template = (
        Path(__file__).parents[1] / "build" / ".env.example"
    )
    assert template.is_file(), "缺少便携版专用 .env 模板"
    active_keys = {
        line.split("=", 1)[0]
        for raw_line in template.read_text(encoding="utf-8").splitlines()
        if (line := raw_line.strip())
        and not line.startswith("#")
        and "=" in line
    }
    assert active_keys == {
        "XUNJIAN_OPENAI_BASE_URL",
        "XUNJIAN_OPENAI_API_KEY",
        "XUNJIAN_MODEL_NAME",
    }


def test_pyinstaller_spec_collects_lightgbm_python_modules() -> None:
    spec = (
        Path(__file__).parents[1] / "build" / "xunjian.spec"
    ).read_text(encoding="utf-8")

    assert 'collect_submodules("lightgbm")' in spec


def test_packager_runs_frozen_runtime_self_test(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module = runpy.run_path(
        str(Path(__file__).parents[1] / "build" / "build_exe.py")
    )
    distribution = tmp_path / "xunjian"
    distribution.mkdir()
    executable = distribution / "xunjian.exe"
    executable.touch()
    commands: list[tuple[list[str], Path | None]] = []
    module["validate_frozen_runtime"].__globals__["DIST_DIR"] = distribution
    module["validate_frozen_runtime"].__globals__["run"] = (
        lambda command, cwd=None: commands.append((command, cwd))
    )

    module["validate_frozen_runtime"]()

    assert commands == [
        ([str(executable), "--packaging-self-test"], distribution),
    ]


def test_load_dotenv_accepts_utf8_bom(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(server, "_is_frozen", lambda: True)
    monkeypatch.setattr(server, "data_root", lambda: tmp_path)
    monkeypatch.delenv("XUNJIAN_MODEL_NAME", raising=False)
    (tmp_path / ".env").write_bytes(
        b"\xef\xbb\xbfXUNJIAN_MODEL_NAME=package-model\r\n"
    )

    server._load_dotenv()

    assert os.environ["XUNJIAN_MODEL_NAME"] == "package-model"


def test_load_dotenv_also_active_in_source_mode(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """源码模式（Linux 服务器部署）同样从项目根加载 .env。"""

    monkeypatch.setattr(server, "_is_frozen", lambda: False)
    monkeypatch.setattr(server, "data_root", lambda: tmp_path)
    monkeypatch.delenv("XUNJIAN_MODEL_NAME", raising=False)
    (tmp_path / ".env").write_text(
        "XUNJIAN_MODEL_NAME=source-model\n", encoding="utf-8"
    )

    server._load_dotenv()

    assert os.environ["XUNJIAN_MODEL_NAME"] == "source-model"


def test_packager_refuses_to_clean_runtime_data(tmp_path: Path) -> None:
    module = runpy.run_path(
        str(Path(__file__).parents[1] / "build" / "build_exe.py")
    )
    distribution = tmp_path / "dist" / "xunjian"
    distribution.mkdir(parents=True)
    (distribution / ".env").write_text("key=value\n", encoding="utf-8")
    module["ensure_output_is_disposable"].__globals__["DIST_DIR"] = distribution

    with pytest.raises(SystemExit, match="检测到便携版运行数据"):
        module["ensure_output_is_disposable"](force=False)


def test_inject_runtime_paths_uses_external_package_data(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(server, "data_root", lambda: tmp_path)
    variables = (
        "XUNJIAN_API_STATE_DATABASE",
        "XUNJIAN_API_AUTH_DATABASE",
        "XUNJIAN_API_EVOLUTION_DATABASE",
        "XUNJIAN_API_REPORTS_DIRECTORY",
        "XUNJIAN_AGENT_CONVERSATION_LOG_DIRECTORY",
        "XUNJIAN_TRACE_EVENT_LOG_DIRECTORY",
        "XUNJIAN_API_COMPANY_INFO_DB",
    )
    for variable in variables:
        monkeypatch.delenv(variable, raising=False)

    server._inject_runtime_paths()

    package_data = tmp_path / "data"
    assert os.environ["XUNJIAN_API_STATE_DATABASE"] == str(
        package_data / "workflow-state.sqlite3"
    )
    assert os.environ["XUNJIAN_API_AUTH_DATABASE"] == str(
        package_data / "auth.sqlite3"
    )
    assert os.environ["XUNJIAN_API_EVOLUTION_DATABASE"] == str(
        package_data / "evolution.sqlite3"
    )
    assert os.environ["XUNJIAN_API_REPORTS_DIRECTORY"] == str(
        package_data / "reports"
    )
    assert os.environ["XUNJIAN_AGENT_CONVERSATION_LOG_DIRECTORY"] == str(
        package_data / "logs" / "agent-conversations"
    )
    assert os.environ["XUNJIAN_TRACE_EVENT_LOG_DIRECTORY"] == str(
        package_data / "logs" / "trace-events"
    )
    assert os.environ["XUNJIAN_API_COMPANY_INFO_DB"] == str(
        package_data / "company-info" / "mineru_testset_content.sqlite3"
    )


def test_inject_runtime_paths_preserves_explicit_override(
    tmp_path: Path,
    monkeypatch,
) -> None:
    custom_database = tmp_path / "custom.sqlite3"
    monkeypatch.setenv("XUNJIAN_API_COMPANY_INFO_DB", str(custom_database))
    monkeypatch.setattr(server, "data_root", lambda: tmp_path / "package")

    server._inject_runtime_paths()

    assert os.environ["XUNJIAN_API_COMPANY_INFO_DB"] == str(custom_database)


def test_inject_runtime_paths_migrates_legacy_packaged_company_db(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(server, "data_root", lambda: tmp_path)
    monkeypatch.setattr(server, "_is_frozen", lambda: True)
    monkeypatch.setenv(
        "XUNJIAN_API_COMPANY_INFO_DB",
        "var/mineru_testset/mineru_testset_content.sqlite3",
    )

    server._inject_runtime_paths()

    assert os.environ["XUNJIAN_API_COMPANY_INFO_DB"] == str(
        tmp_path / "data" / "company-info" / "mineru_testset_content.sqlite3"
    )


def test_bind_available_socket_skips_occupied_port() -> None:
    occupied, occupied_port = _occupy_first_port_of_free_pair()

    listener = None
    try:
        listener, selected_port = server._bind_available_socket(
            "127.0.0.1",
            occupied_port,
            occupied_port + 1,
        )
        assert selected_port == occupied_port + 1
        assert listener.getsockname()[1] == selected_port
    finally:
        occupied.close()
        if listener is not None:
            listener.close()


def test_bind_available_socket_reports_exhausted_range() -> None:
    occupied = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    occupied.bind(("127.0.0.1", 0))
    occupied.listen()
    occupied_port = occupied.getsockname()[1]

    try:
        with pytest.raises(RuntimeError, match="均不可用"):
            server._bind_available_socket(
                "127.0.0.1",
                occupied_port,
                occupied_port,
            )
    finally:
        occupied.close()


def test_browser_host_uses_loopback_for_wildcard_bindings() -> None:
    assert server._browser_host("0.0.0.0") == "127.0.0.1"
    assert server._browser_host("::") == "127.0.0.1"
    assert server._browser_host("127.0.0.1") == "127.0.0.1"
