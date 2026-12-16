"""ReferenceIncludingSkillLoader 的确定性测试（不访问网络、不调模型）。"""

from __future__ import annotations

import asyncio
from pathlib import Path

from agentscope.tool import Toolkit

from xunjianagent.tools.skill_loading import ReferenceIncludingSkillLoader

_SKILL_MD = """---
name: demo-skill
description: 演示用 Skill。
---

# 演示核查

先读取一个分支。
"""


def _make_skill_dir(tmp_path: Path, *, with_references: bool = True) -> Path:
    skill_dir = tmp_path / "demo-skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(_SKILL_MD, encoding="utf-8")
    if with_references:
        references = skill_dir / "references"
        references.mkdir()
        (references / "alpha.md").write_text(
            "# Alpha 方法论\n\n闭环判断要点。",
            encoding="utf-8",
        )
        (references / "beta.md").write_text(
            "# Beta 方法论\n\n反证清单。",
            encoding="utf-8",
        )
    return skill_dir


def test_合并references全文与正文(tmp_path: Path) -> None:
    skill_dir = _make_skill_dir(tmp_path)

    async def run() -> list:
        return await ReferenceIncludingSkillLoader(skill_dir).list_skills()

    skills = asyncio.run(run())
    assert len(skills) == 1
    skill = skills[0]
    assert skill.name == "demo-skill"
    assert skill.description == "演示用 Skill。"
    markdown = skill.markdown
    # 正文保留，references 按文件名分节追加且为全文。
    assert "# 演示核查" in markdown
    assert "## references/alpha.md" in markdown
    assert "## references/beta.md" in markdown
    assert markdown.index("alpha.md") < markdown.index("beta.md")
    assert "# Alpha 方法论" in markdown
    assert "反证清单" in markdown
    assert "无需另行读取" in markdown


def test_缓存命中返回同一对象(tmp_path: Path) -> None:
    skill_dir = _make_skill_dir(tmp_path)
    loader = ReferenceIncludingSkillLoader(skill_dir)

    async def run() -> list:
        return await loader.list_skills()

    first = asyncio.run(run())
    second = asyncio.run(run())
    assert first[0] is second[0]


def test_无references时降级为仅正文(tmp_path: Path) -> None:
    skill_dir = _make_skill_dir(tmp_path, with_references=False)

    async def run() -> list:
        return await ReferenceIncludingSkillLoader(skill_dir).list_skills()

    skills = asyncio.run(run())
    assert len(skills) == 1
    assert "# 演示核查" in skills[0].markdown
    assert "references/" not in skills[0].markdown


def test_真实内置skill含references全文() -> None:
    repo_skill = (
        Path(__file__).parents[1]
        / "xunjianagent"
        / "skills"
        / "business-capital-verification"
    )

    async def run() -> list:
        return await ReferenceIncludingSkillLoader(repo_skill).list_skills()

    skills = asyncio.run(run())
    assert len(skills) == 1
    markdown = skills[0].markdown
    assert "## references/business.md" in markdown
    assert "## references/capital.md" in markdown
    assert "业务闭环" in markdown
    assert "交易闭环" in markdown


def test_toolkit可见skill说明(tmp_path: Path) -> None:
    skill_dir = _make_skill_dir(tmp_path)

    async def run() -> str | None:
        toolkit = Toolkit(
            tools=[],
            skills_or_loaders=[ReferenceIncludingSkillLoader(skill_dir)],
        )
        return await toolkit.get_skill_instructions()

    instructions = asyncio.run(run())
    assert instructions is not None
    assert "demo-skill" in instructions
    assert "演示用 Skill" in instructions
