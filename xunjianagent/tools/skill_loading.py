"""把 references 指导文件合并进 Skill 正文的加载器。

SKILL.md 的分领域方法论写在 ``references/*.md`` 里，但 AgentScope 的
``LocalSkillLoader`` 只把 SKILL.md 正文放进 ``Skill.markdown``，而验证
Agent 的工具集没有通用文件读取能力——不合并的话 references 永远到不了
模型。本 loader 委托 ``LocalSkillLoader`` 解析 frontmatter，再把全部
references 分节追加到返回给模型的正文末尾；挂载集合与路由逻辑不变。
"""

from __future__ import annotations

from pathlib import Path

from agentscope.skill import LocalSkillLoader, Skill, SkillLoaderBase

_REFERENCES_DIR = "references"


class ReferenceIncludingSkillLoader(SkillLoaderBase):
    """单 skill 目录加载器：SKILL.md 正文 + references/*.md 全文。"""

    def __init__(self, skill_dir: str | Path) -> None:
        self._skill_dir = Path(skill_dir)
        self._inner = LocalSkillLoader(str(self._skill_dir))
        self._cached: Skill | None = None
        self._cached_signature: float | None = None

    async def list_skills(self) -> list[Skill]:
        """返回该目录下唯一 Skill；references 变化时重建缓存。"""

        signature = self._content_signature()
        if self._cached is not None and signature == self._cached_signature:
            return [self._cached]

        # 目录签名变化或首次加载：委托框架解析 SKILL.md frontmatter 与正文。
        skills = await self._inner.list_skills()
        if not skills:
            return []
        base = skills[0]
        skill = Skill(
            name=base.name,
            description=base.description,
            dir=base.dir,
            markdown=self._merge_markdown(base.markdown),
            updated_at=signature,
        )
        self._cached = skill
        self._cached_signature = signature
        return [skill]

    def _content_signature(self) -> float:
        """SKILL.md 与全部 references 的 mtime 最大值；缺失文件不参与。"""

        candidates = [self._skill_dir / "SKILL.md"]
        references_dir = self._skill_dir / _REFERENCES_DIR
        if references_dir.is_dir():
            candidates.extend(references_dir.glob("*.md"))
        return max(
            (path.stat().st_mtime for path in candidates if path.is_file()),
            default=0.0,
        )

    def _merge_markdown(self, body: str) -> str:
        """正文之后按文件名分节追加 references 全文；无文件时原样返回。"""

        names = self._reference_names()
        if not names:
            return body
        sections = [
            f"## references/{name}\n\n"
            + (self._skill_dir / _REFERENCES_DIR / name)
            .read_text(encoding="utf-8")
            .strip()
            for name in names
        ]
        return (
            f"{body.rstrip()}\n\n---\n\n"
            "以下指导文件全文已随本 Skill 附上，无需另行读取：\n\n"
            + "\n\n".join(sections)
            + "\n"
        )

    def _reference_names(self) -> list[str]:
        references_dir = self._skill_dir / _REFERENCES_DIR
        if not references_dir.is_dir():
            return []
        return sorted(path.name for path in references_dir.glob("*.md"))
