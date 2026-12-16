"""Skill 库路由：内置核查 Skill 的只读浏览接口。

数据源为 ``RISK_VERIFICATION_GROUPS`` 的静态绑定（skill 目录即各验证组的
``category_skill``），本路由只做读取与解析，不改变 Agent 挂载行为。
skill 名非法或未知时抛 ``KeyError``（全局 handler → 404）。
"""

from __future__ import annotations

import re
from pathlib import Path

import frontmatter
import yaml
from fastapi import APIRouter

from xunjianagent.api.schemas import (
    SkillDetailResponse,
    SkillGroupSummary,
    SkillLibraryResponse,
    SkillListItem,
    SkillReferenceItem,
)
from xunjianagent.risk_verification import (
    RISK_VERIFICATION_GROUPS,
    RiskVerificationGroupDefinition,
)

router = APIRouter(prefix="/skills", tags=["skills"])

# 目录名与 frontmatter name 同构；仅放行小写字母/数字/连字符，杜绝路径注入。
_SKILL_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def _display_name(skill_dir: Path, fallback: str) -> str:
    """读取 agents/openai.yaml 的界面显示名；文件缺失或解析失败时回退验证组名。"""

    config_path = skill_dir / "agents" / "openai.yaml"
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        display_name = str(payload["interface"]["display_name"]).strip()
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return fallback
    return display_name or fallback


def _reference_names(skill_dir: Path) -> list[str]:
    """references/ 下指导文件名清单（按文件名排序）。"""

    references_dir = skill_dir / "references"
    if not references_dir.is_dir():
        return []
    return sorted(path.name for path in references_dir.glob("*.md"))


def _list_item(group: RiskVerificationGroupDefinition) -> SkillListItem:
    skill_dir = group.category_skill
    if skill_dir is None or not skill_dir.is_dir():
        raise KeyError(group.key)
    post = frontmatter.load(skill_dir / "SKILL.md")
    return SkillListItem(
        name=skill_dir.name,
        display_name=_display_name(skill_dir, group.label),
        description=str(post.metadata.get("description") or ""),
        group_key=group.key,
        group_label=group.label,
        primary_categories=list(group.primary_categories),
        reference_names=_reference_names(skill_dir),
    )


def _find_group(skill_name: str) -> RiskVerificationGroupDefinition:
    """按 skill 目录名定位绑定验证组；非法名或未绑定均抛 KeyError。"""

    if not _SKILL_NAME_PATTERN.fullmatch(skill_name):
        raise KeyError(skill_name)
    for group in RISK_VERIFICATION_GROUPS:
        if (
            group.category_skill is not None
            and group.category_skill.name == skill_name
        ):
            return group
    raise KeyError(skill_name)


@router.get(
    "",
    response_model=SkillLibraryResponse,
    summary="Skill 库列表",
)
def list_skills() -> SkillLibraryResponse:
    """返回全部内置 Skill 的元数据与绑定关系，附未绑定 Skill 的验证组。"""

    skills = [
        _list_item(group)
        for group in RISK_VERIFICATION_GROUPS
        if group.category_skill is not None
    ]
    groups_without_skill = [
        SkillGroupSummary(
            key=group.key,
            label=group.label,
            primary_categories=list(group.primary_categories),
        )
        for group in RISK_VERIFICATION_GROUPS
        if group.category_skill is None
    ]
    return SkillLibraryResponse(
        skills=skills,
        groups_without_skill=groups_without_skill,
    )


@router.get(
    "/{skill_name}",
    response_model=SkillDetailResponse,
    summary="Skill 详情",
)
def get_skill(skill_name: str) -> SkillDetailResponse:
    """返回单个 Skill 的 SKILL.md 正文与全部 references 指导文件全文。"""

    group = _find_group(skill_name)
    skill_dir = group.category_skill
    assert skill_dir is not None  # _find_group 保证已绑定
    skill_md_path = skill_dir / "SKILL.md"
    if not skill_md_path.is_file():
        raise KeyError(skill_name)
    post = frontmatter.load(skill_md_path)
    references: list[SkillReferenceItem] = []
    for name in _reference_names(skill_dir):
        reference_path = skill_dir / "references" / name
        if reference_path.is_file():
            references.append(
                SkillReferenceItem(
                    filename=name,
                    markdown=reference_path.read_text(encoding="utf-8"),
                ),
            )
    return SkillDetailResponse(
        name=skill_dir.name,
        display_name=_display_name(skill_dir, group.label),
        description=str(post.metadata.get("description") or ""),
        group_key=group.key,
        group_label=group.label,
        primary_categories=list(group.primary_categories),
        skill_markdown=post.content,
        references=references,
    )
