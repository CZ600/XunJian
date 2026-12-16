"""询鉴唯一 CLI：默认服务最终用户，``--dev`` 提供开发 E2E。

用户模式接收公司、风险与数据存储位置参数，运行完整研判主线，并把报告
落盘到用户指定目录；开发模式只是正式系统的隔离入口，不实现 Agent 行为。

启动方式::

    uv run --env-file .env xunjian          # 交互式菜单
    uv run --env-file .env xunjian --dev    # 开发 E2E 完整工作流
    uv run --env-file .env python -m xunjianagent.user_cli --company-code ...  # 命令行模式
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from xunjianagent.config import ConfigurationError, RuntimeConfig
from xunjianagent.display import (
    banner,
    blue,
    bold,
    bold_blue,
    bold_cyan,
    bold_green,
    bold_magenta,
    bold_red,
    bold_yellow,
    cyan,
    dim,
    error,
    footer,
    gray,
    green,
    header,
    info,
    kv,
    magenta,
    red,
    section,
    separator,
    step,
    success,
    warn,
    yellow,
)
from xunjianagent.logging_config import configure_logging, get_logger
from xunjianagent.risk_verification import AgentRunEvent
from xunjianagent.runtime_observation import RuntimeObservation
from xunjianagent.scenario import run_assessment
from xunjianagent.sources import mineru_db
from xunjianagent.workflow import RiskHypothesisInput

_LOGGER = get_logger("user_cli")

# 项目根目录。
_PROJECT_ROOT = Path(__file__).parents[1]

# 数据存储位置的内置默认。
_DEFAULT_CASE_DATABASE = _PROJECT_ROOT / "results.sqlite3"
# 随示例信息库附带的示例公司名单（仅代码、名称、行业等公开信息）。
_DEFAULT_SAMPLE_COMPANIES = (
    _PROJECT_ROOT / "var" / "mineru_testset" / "sample_companies.csv"
)
# 公司信息库（MinerU 全文库）的内置默认路径。
_DEFAULT_INFO_DB = (
    _PROJECT_ROOT / "var" / "mineru_testset" / "mineru_testset_content.sqlite3"
)

# 交互输入的建议值，不构成预设运行模式。
_INTERACTIVE_DEFAULTS: dict[str, str] = {
    "company_code": "000036.SZ",
    "company_name": "华联控股股份有限公司",
    "risks_file": "",
    "output_dir": "./output",
}

# 退出码。
EXIT_OK = 0
EXIT_RUN_FAILURE = 1
EXIT_CONFIG_ERROR = 2


class InputError(ValueError):
    """用户输入（路径、文件格式等）无效。"""


# ---------------------------------------------------------------------------
# .env 自动加载
# ---------------------------------------------------------------------------


def _load_dotenv(dotenv_path: Path | None = None) -> None:
    """从项目根目录加载 .env 文件到环境变量（仅加载尚未设置的变量）。

    如果 .env 不存在则静默跳过。
    设置环境变量 XUNJIAN_SKIP_DOTENV=1 可跳过加载（供测试使用）。
    """

    if os.environ.get("XUNJIAN_SKIP_DOTENV"):
        return
    if dotenv_path is None:
        dotenv_path = _PROJECT_ROOT / ".env"
    if not dotenv_path.is_file():
        return
    for line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


# ---------------------------------------------------------------------------
# 控制台 / 参数解析
# ---------------------------------------------------------------------------


def _configure_console_output() -> None:
    """统一使用 UTF-8 输出，避免 Windows 控制台中文乱码。"""

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="backslashreplace")


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xunjian",
        description="运行上市公司监管问询前瞻研判主线，生成 Markdown 报告。",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="进入供代码 Agent 使用的隔离开发 E2E 模式。",
    )
    parser.add_argument(
        "--stage",
        choices=(
            "risk-hypothesis",
            "risk-verification",
            "evidence-tracing",
            "report-generation",
        ),
        default=None,
        help="开发模式的单独工作流阶段；缺省运行完整工作流。",
    )
    # 完整参数（命令行模式或自定义模式使用）。
    parser.add_argument(
        "--company-code",
        default=None,
        help="目标公司证券代码，例如 000038.SZ。",
    )
    parser.add_argument(
        "--company-name",
        default=None,
        help="目标公司全称。",
    )
    parser.add_argument(
        "--risks-file",
        type=Path,
        default=None,
        help="风险假设 JSON 文件路径；结构与 fixture risk_inputs.json 一致。"
             " 提供 --info-db 时可为空（由风险假设阶段自动生成）。",
    )
    parser.add_argument(
        "--info-db",
        type=Path,
        default=None,
        help="公司信息库（MinerU全文库 SQLite）路径；"
             " 提供时启用 RISK_HYPOTHESIS 阶段，risks-file 可为空。",
    )
    parser.add_argument(
        "--case-database",
        type=Path,
        default=None,
        help="历史案例库 SQLite 路径；缺省读环境变量 XUNJIAN_CASE_DATABASE。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="用户模式输出目录；开发模式下为独立运行目录的根目录。",
    )
    parser.add_argument(
        "--task-id",
        default=None,
        help="续跑指定任务号；缺省则新建任务。",
    )
    parser.add_argument(
        "--source-state-database",
        type=Path,
        default=None,
        help="开发单阶段案例的源状态库。",
    )
    parser.add_argument(
        "--benchmark-year",
        type=int,
        default=None,
        help="开发模式任务基准披露年；风险假设/完整工作流以该年年报为主锚、"
             "该年及前一年公告为补充窗口，缺省回退最新年报锚定。",
    )
    return parser


# ---------------------------------------------------------------------------
# 路径 / 输入解析
# ---------------------------------------------------------------------------


def _resolve_path(
    argument_value: Path | None,
    environment: Mapping[str, str],
    env_var: str,
    default: Path,
) -> Path:
    """按 CLI 参数 > 环境变量 > 内置默认的优先级解析路径。"""

    if argument_value is not None:
        return argument_value
    env_value = environment.get(env_var, "").strip()
    if env_value:
        return Path(env_value)
    return default


def _load_risks(risks_file: Path) -> list[RiskHypothesisInput]:
    if not risks_file.is_file():
        raise InputError(f"风险文件不存在：{risks_file}")
    try:
        payload = json.loads(risks_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise InputError(f"风险文件不是合法 JSON：{error}") from error
    records = payload.get("risks") if isinstance(payload, dict) else None
    if not isinstance(records, list) or not records:
        raise InputError("风险文件缺少非空的 risks 列表")
    risks: list[RiskHypothesisInput] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise InputError(f"第 {index + 1} 项风险不是对象")
        hypothesis_id = record.get("hypothesis_id")
        description = record.get("description")
        if not hypothesis_id or not description:
            raise InputError(
                f"第 {index + 1} 项风险假设缺少 hypothesis_id 或 description",
            )
        risks.append(
            RiskHypothesisInput(
                hypothesis_id=str(hypothesis_id),
                description=str(description),
            ),
        )
    return risks


def _validate_path(label: str, path: Path) -> None:
    if not path.exists():
        raise InputError(f"{label}不存在：{path}")


# ---------------------------------------------------------------------------
# 观察回调
# ---------------------------------------------------------------------------


def _print_observation(event: AgentRunEvent) -> None:
    observation: RuntimeObservation = event
    if observation.category in {"checkpoint", "recovery", "trace"}:
        return
    if observation.category == "agent":
        print(bold_blue(f"● {observation.name}"), flush=True)
        print(f"  {dim(observation.summary)}", flush=True)
        return
    if observation.category == "retry":
        print(f"  {yellow('↻ 重试')} {dim(observation.summary)}", flush=True)
        return
    if observation.category == "submission":
        print(f"  {green('✓ 提交')} {observation.summary}", flush=True)
        return
    label = {
        "skill": "✦ Skill",
        "subagent": "◆ Subagent",
        "tool": "▸ 工具",
    }.get(observation.category)
    if label is not None:
        print(f"  {blue(label)} {dim(observation.summary)}", flush=True)


# ---------------------------------------------------------------------------
# 交互式菜单
# ---------------------------------------------------------------------------


def _interactive_menu() -> dict[str, object] | None:
    """显示交互式菜单并收集用户输入。

    返回参数字典或 None（用户选择退出）。
    """

    from xunjianagent.display import menu

    # --- Banner ---
    print()
    print(banner("询鉴 Agent", "上市公司监管问询前瞻研判"))
    print()
    print(separator("─"))
    print()

    # --- 菜单 ---
    options = [
        (
            "1",
            "自定义模式",
            "逐项输入公司、风险文件等参数",
        ),
        ("2", "自主生成模式", "Agent 自主生成风险假设（需公司信息库索引）"),
    ]
    print(menu(options))
    print(f"  {bold_cyan('[0]')} {dim('退出')}")

    # --- 用户输入 ---
    while True:
        try:
            choice = input(f"\n  {bold('请输入选项')} {dim('[1/2/0]:')} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None

        if choice in ("", "1"):
            return _run_custom_mode()
        elif choice == "2":
            return _run_auto_mode()
        elif choice == "0":
            print(f"\n  {dim('已退出。')}\n")
            return None
        else:
            print(warn(f"无效选项 '{choice}'，请输入 1、2 或 0。"))


def _run_custom_mode() -> dict[str, object] | None:
    """自定义模式：逐项让用户输入参数。"""

    print()
    print(separator("─"))
    print()
    print(section("自定义模式 - 逐项设置"))
    print()
    print(info("按 Enter 使用方括号内的默认值，输入 q 返回主菜单。"))
    print()

    params: dict[str, object] = {}

    # 公司代码。
    code = _prompt("公司代码", _INTERACTIVE_DEFAULTS["company_code"])
    if code is None:
        return _interactive_menu()
    params["company_code"] = code

    # 公司名称。
    name = _prompt("公司名称", _INTERACTIVE_DEFAULTS["company_name"])
    if name is None:
        return _interactive_menu()
    params["company_name"] = name

    # 风险文件（可选：留空则由 Agent 自主生成）。
    risks_default = str(_INTERACTIVE_DEFAULTS["risks_file"])
    print()
    print(dim("  （风险文件留空时，需提供公司信息库索引启用自主生成模式）"))
    risks_raw = _prompt_optional("风险文件路径 (留空 = Agent 自主生成)", risks_default)
    if risks_raw is None:
        return _interactive_menu()
    params["risks_file"] = Path(risks_raw) if risks_raw else None

    # 公司信息库（可选）。
    info_db_raw = _prompt_optional(
        "公司信息库 SQLite 路径 (MinerU 全文库)",
        "",
    )
    if info_db_raw is None:
        return _interactive_menu()
    params["info_db"] = Path(info_db_raw) if info_db_raw else None

    # 案例库（可选）。
    case_db_default = str(_DEFAULT_CASE_DATABASE)
    case_db_raw = _prompt_optional("案例库 SQLite 路径", case_db_default)
    if case_db_raw is None:
        return _interactive_menu()
    params["case_database"] = Path(case_db_raw) if case_db_raw else None

    # 输出目录。
    output_raw = _prompt("输出目录", "./output")
    if output_raw is None:
        return _interactive_menu()
    params["output_dir"] = Path(output_raw)

    # 任务号（续跑）。
    task_raw = _prompt_optional("任务号 (续跑用，留空新建)", "")
    if task_raw is None:
        return _interactive_menu()
    params["task_id"] = task_raw if task_raw else None

    # 确认。
    print()
    print(separator("─"))
    print()
    print(section("参数确认"))
    print()
    print(kv("公司代码", bold(str(params["company_code"]))))
    print(kv("公司名称", bold(str(params["company_name"]))))
    if params.get("risks_file"):
        print(kv("风险文件", dim(str(params["risks_file"]))))
    else:
        print(kv("风险来源", bold_cyan("Agent 自主生成")))
    if params.get("info_db"):
        print(kv("公司信息库", dim(str(params["info_db"]))))
    print(
        kv(
            "案例库",
            dim(str(params["case_database"]) if params["case_database"] else "使用默认"),
        )
    )
    print(kv("输出目录", dim(str(params["output_dir"]))))
    if params["task_id"]:
        print(kv("任务号", bold(str(params["task_id"]))))
    print()

    try:
        confirm = input(f"  {bold('确认运行?')} {dim('[Y/n]:')} ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return None

    if confirm and confirm != "y" and confirm != "yes":
        print(f"\n  {dim('已取消，返回主菜单。')}\n")
        return _interactive_menu()

    return params


def _load_sample_companies() -> list[dict[str, str]]:
    """从示例公司名单加载可选公司列表（仅代码、名称、行业等公开信息）。"""
    import csv

    csv_path = _DEFAULT_SAMPLE_COMPANIES
    if not csv_path.is_file():
        return []
    companies: list[dict[str, str]] = []
    with open(csv_path, 'r', encoding='utf-8-sig') as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            companies.append({
                'code': row.get('证券代码', '').strip(),
                'name': row.get('公司名', '').strip(),
                'industry': row.get('行业', '').strip(),
            })
    return companies


def _auto_match_documents(
    company_code: str,
    info_db: Path,
) -> list[mineru_db.DocumentSelection]:
    """按公司代码从 MinerU 全文库匹配资料：主年报 + 窗口内补充报告。

    复用 :func:`mineru_db.select_documents` 的"年报为主"规则（最新年报锚定，
    补充 = 锚定年及前一年其他类型），库不存在或公司无年报时返回空列表。
    """
    if not info_db.is_file():
        return []
    try:
        connection = mineru_db.open_info_db(info_db)
    except mineru_db.MineruSchemaError:
        return []
    try:
        return mineru_db.select_documents(connection, company_code)
    finally:
        connection.close()


def _run_auto_mode() -> dict[str, object] | None:
    """自主生成模式：Agent 自主生成风险假设（需公司信息库索引）。

    先展示示例公司列表供用户选择，再收集其余参数。
    """
    import csv

    companies = _load_sample_companies()
    if not companies:
        print()
        print(
            warn("未找到示例公司名单，请确认 var/mineru_testset/sample_companies.csv 存在。"),
        )
        print()
        return _interactive_menu()

    # --- 公司选择 ---
    print()
    print(separator("─"))
    print()
    print(section("自主生成模式 - 选择目标公司"))
    print()
    print(info("从随示例信息库附带的示例公司中选择研判目标。"))
    print()

    # 表头
    header_fmt = f"  {'':>3s}  {'代码':<13s} {'公司名':<24s} {'行业':<18s}"
    print(dim(header_fmt))
    print(dim(f"  {'─'*3}  {'─'*13} {'─'*24} {'─'*18}"))

    for i, c in enumerate(companies, 1):
        print(
            f"  {bold_cyan(f'[{i}]'):>4s}"
            f"  {bold(c['code']):<13s}"
            f" {c['name']:<24s}"
            f" {dim(c['industry']):<18s}"
        )

    print()
    print(f"  {bold_cyan('[0]')} {dim('返回主菜单')}")

    # 选公司
    while True:
        try:
            choice = input(
                f"\n  {bold('请选择目标公司')} {dim(f'[1-{len(companies)}/0]:')} "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None

        if choice == "0":
            return _interactive_menu()
        try:
            idx = int(choice)
            if 1 <= idx <= len(companies):
                selected = companies[idx - 1]
                break
        except ValueError:
            pass
        print(warn(f"无效选项 '{choice}'，请输入 1-{len(companies)} 或 0。"))

    params: dict[str, object] = {}
    params["company_code"] = selected["code"]
    params["company_name"] = selected["name"]
    params["risks_file"] = None  # 自主生成不需风险文件

    # --- 索引导航确认 ---
    print()
    print(separator("─"))
    print()
    print(section(f"已选择：{selected['name']} ({selected['code']})"))
    print()
    print(kv("行业", selected["industry"]))
    print()

    # 公司信息库（MinerU 全文库，自动按公司代码匹配资料窗口）。
    info_db = _DEFAULT_INFO_DB
    matched = _auto_match_documents(selected["code"], info_db)
    if matched:
        main = matched[0]
        print(
            green("✓ 已在公司信息库中匹配到资料：")
            + f" {bold_green(main.relative_pdf.rsplit('/', 1)[-1])}"
            + dim(f"（主年报，共 {len(matched)} 份文档）"),
        )
        params["info_db"] = info_db
    else:
        print(
            warn(
                f"未在 {info_db} 中找到 {selected['code']} 的公司资料，"
                "本次将不启用信息库回源。",
            ),
        )
        print(
            dim(
                "  提示：请先向公司信息库补充该公司公告数据，"
                "或手动指定其他公司信息库路径。",
            ),
        )
        print()
        db_raw = _prompt_optional(
            "手动指定公司信息库 SQLite 路径 (留空 = 不启用)",
            "",
        )
        if db_raw is None:
            return _interactive_menu()
        params["info_db"] = Path(db_raw) if db_raw else None
    print()

    # 其余参数全部走内置默认，不向用户暴露。
    params["case_database"] = None  # 由 _resolve_path 回退到默认 results.sqlite3
    params["output_dir"] = Path("./output")
    params["task_id"] = None  # 新建任务

    # 确认。
    print()
    print(separator("─"))
    print()
    print(section("参数确认"))
    print()
    print(kv("公司代码", bold(str(params["company_code"]))))
    print(kv("公司名称", bold(str(params["company_name"]))))
    if params.get("info_db"):
        print(kv("信息库", dim(str(params["info_db"]))))
        print(kv("风险来源", bold_cyan("Agent 自主生成（风险标签体系 + 信息库回源）")))
    else:
        print(kv("风险来源", bold_yellow("Agent 自主生成（无信息库，仅凭风险标签体系工作）")))
    print(kv("输出目录", dim(str(params["output_dir"]))))
    print()
    print(dim("  公司材料、案例库等其余参数自动使用内置默认。"))
    print()

    try:
        confirm = input(f"  {bold('确认运行?')} {dim('[Y/n]:')} ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return None

    if confirm and confirm != "y" and confirm != "yes":
        print(f"\n  {dim('已取消，返回主菜单。')}\n")
        return _interactive_menu()

    return params


def _prompt(label: str, default: str) -> str | None:
    """提示用户输入必填参数。返回输入值或 None（用户退出）。"""

    prompt_text = f"  {label} {dim(f'[{default}]:')} "
    try:
        value = input(prompt_text).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    if value.lower() == "q":
        return None
    return value if value else default


def _prompt_optional(label: str, default: str) -> str | None:
    """提示用户输入可选参数。返回输入值或 None（用户退出）。"""

    prompt_text = f"  {label} {dim(f'[{default or "留空"}]:')} "
    try:
        value = input(prompt_text).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    if value.lower() == "q":
        return None
    return value


# ---------------------------------------------------------------------------
# 主运行逻辑
# ---------------------------------------------------------------------------


def _run_assessment_with_params(
    config: RuntimeConfig,
    environment: Mapping[str, str],
    params: dict[str, object],
) -> int:
    """根据参数字典运行研判主线。"""

    try:
        risks_file = params.get("risks_file")
        if risks_file is not None:
            risks = _load_risks(risks_file)  # type: ignore[arg-type]
        else:
            risks = []
        # 公司材料库已废弃；company_sources 参数不再解析/校验/使用。
        case_database = _resolve_path(
            params.get("case_database"),  # type: ignore[arg-type]
            environment,
            "XUNJIAN_CASE_DATABASE",
            _DEFAULT_CASE_DATABASE,
        )
        _validate_path("案例库", case_database)
    except InputError as error:
        print(bold_red(f"\n✗ 输入错误：{error}"), file=sys.stderr)
        return EXIT_CONFIG_ERROR

    output_dir = Path(cast(Path, params["output_dir"]))
    reports_directory = output_dir / "reports"
    state_database = output_dir / "workflow-state.sqlite3"

    info_db_param = params.get("info_db")
    if info_db_param is not None:
        info_db = Path(info_db_param)  # type: ignore[arg-type]
        if not info_db.is_file():  # type: ignore[union-attr]
            print(
                bold_red(f"\n✗ 输入错误：公司信息库文件不存在：{info_db}"),
                file=sys.stderr,
            )
            return EXIT_CONFIG_ERROR

    # 启动信息。
    print()
    print(separator("━"))
    print(header("研判启动"))
    print()
    print(
        kv("公司", f"{params['company_name']} {dim(str(params['company_code']))}"),
        flush=True,
    )
    if risks:
        print(
            kv("风险", f"{len(risks)} 项")
            + "    "
            + kv("模型", config.model_name),
            flush=True,
        )
    else:
        print(
            kv("风险", f"{bold_cyan('由 Agent 自主生成')}")
            + "    "
            + kv("模型", config.model_name),
            flush=True,
        )
        if info_db_param is not None:
            print(
                kv("公司信息库", str(info_db_param)),
                flush=True,
            )
    print(kv("报告", str(reports_directory)), flush=True)
    print(kv("状态库", str(state_database)), flush=True)
    print()

    try:
        task = run_assessment(
            config,
            company_code=str(params["company_code"]),
            company_name=str(params["company_name"]),
            risk_hypotheses=risks,
            case_database_path=case_database,
            state_database=state_database,
            reports_directory=reports_directory,
            info_db=cast(Path | None, info_db_param),
            observe=_print_observation,
            task_id=cast(str | None, params.get("task_id")),
        )
    except Exception as error:  # noqa: BLE001
        _LOGGER.error("研判主线运行失败", exc_info=True)
        print(
            bold_red(f"✗ 研判运行失败（{type(error).__name__}）：{error}"),
            file=sys.stderr,
        )
        return EXIT_RUN_FAILURE

    if task.workflow_phase.value != "completed" or task.comprehensive_judgment is None:
        print(bold_red("✗ 研判未生成报告。"), file=sys.stderr)
        return EXIT_RUN_FAILURE

    print()
    print(separator("━"))
    print(footer("研判完成"))
    print()
    for risk in task.risk_points:
        from xunjianagent.display import status_colored

        print(
            f"  {risk.risk_point_id}  {status_colored(risk.status.value)}",
            flush=True,
        )
    print()
    print(
        kv("报告", str(bold_green("已就绪，可在 Web 查看或下载 HTML"))),
        flush=True,
    )
    print(
        kv("任务号", task.task_id) + "    " + kv("修订号", str(task.revision)),
        flush=True,
    )
    print()
    return EXIT_OK


# ---------------------------------------------------------------------------
# 顶层入口
# ---------------------------------------------------------------------------


def run_cli(argv: list[str] | None = None) -> int:
    """解析参数、校验输入并运行研判主线。返回进程退出码。

    模式判断:
    1. ``--dev`` → 开发 E2E 模式
    2. 完整用户参数 → 用户命令行模式
    3. 否则 → 用户交互式菜单
    """

    _configure_console_output()
    _load_dotenv()
    configure_logging()

    environment = os.environ
    parser = _build_argument_parser()
    args = parser.parse_args(argv)

    if args.dev:
        from xunjianagent.dev.cli import DevCliOptions, run_development_cli

        stage = args.stage or "all"
        supplied = {
            "--company-code": args.company_code,
            "--company-name": args.company_name,
            "--risks-file": args.risks_file,
            "--task-id": args.task_id,
            "--source-state-database": args.source_state_database,
            "--info-db": args.info_db,
            "--case-database": args.case_database,
            "--benchmark-year": args.benchmark_year,
        }
        allowed_by_stage = {
            "all": {
                "--info-db",
                "--case-database",
                "--company-code",
                "--company-name",
                "--benchmark-year",
            },
            "risk-hypothesis": {
                "--info-db",
                "--company-code",
                "--company-name",
                "--benchmark-year",
            },
            "risk-verification": {
                "--source-state-database",
                "--task-id",
                "--risks-file",
            },
            "evidence-tracing": {
                "--source-state-database",
                "--task-id",
                "--case-database",
            },
            "report-generation": {
                "--source-state-database",
                "--task-id",
            },
        }
        allowed = allowed_by_stage[stage]
        incompatible = [
            name
            for name, value in supplied.items()
            if value is not None and name not in allowed
        ]
        if incompatible:
            parser.error(
                f"开发模式阶段 {stage} 不接受参数：{', '.join(incompatible)}",
            )
        return run_development_cli(
            DevCliOptions(
                stage=stage,
                output_dir=args.output_dir or Path("logs/agent-runs"),
                info_db=args.info_db,
                case_database=args.case_database,
                source_state_database=args.source_state_database,
                task_id=args.task_id,
                risks_file=args.risks_file,
                company_code=args.company_code,
                company_name=args.company_name,
                benchmark_year=args.benchmark_year,
            ),
            environment=environment,
        )

    if args.stage is not None or args.source_state_database is not None:
        parser.error("--stage 和 --source-state-database 只能与 --dev 一起使用")

    # 检查是否提供了完整的命令行参数（跳过交互式）。
    # 提供 --info-db 时 risks-file 可为空（风险由 Agent 自主生成）。
    has_cli_args = bool(
        args.company_code
        and args.company_name
        and (args.risks_file or args.info_db)
    )
    params: dict[str, object] | None

    if has_cli_args:
        # 完整的用户命令行参数。
        params = {
            "company_code": args.company_code,
            "company_name": args.company_name,
            "risks_file": args.risks_file,
            "output_dir": args.output_dir or Path("./output"),
            "case_database": args.case_database,
            "info_db": args.info_db,
            "task_id": args.task_id,
        }
    else:
        # 用户交互式菜单。
        params = _interactive_menu()
        if params is None:
            return EXIT_OK

    try:
        config = RuntimeConfig.from_env(environment)
    except ConfigurationError as error:
        print(bold_red(f"\n✗ 配置错误：{error}"), file=sys.stderr)
        print(
            dim("请确保 .env 文件中已设置 XUNJIAN_OPENAI_BASE_URL、XUNJIAN_OPENAI_API_KEY 等环境变量。"),
            file=sys.stderr,
        )
        return EXIT_CONFIG_ERROR

    return _run_assessment_with_params(config, environment, params)


def main() -> None:
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
