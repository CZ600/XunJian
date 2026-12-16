"""来源工具对 Agent 暴露的稳定领域对象。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import StrEnum


_EVIDENCE_SELECTION_TOKEN = object()


class SourceKind(StrEnum):
    COMPANY = "company"
    HISTORICAL_CASE = "historical_case"
    DATABASE = "database"


@dataclass(frozen=True, slots=True)
class SourceIdentity:
    kind: SourceKind
    source_id: str


@dataclass(frozen=True, slots=True)
class SourceLocator:
    document_reference: str
    page_numbers: tuple[int, ...]
    printed_pages: tuple[int, ...] = ()
    section: str | None = None
    passage_reference: str | None = None


@dataclass(frozen=True, slots=True, init=False)
class EvidenceSelection:
    source_identity: SourceIdentity
    title: str
    locator: SourceLocator
    quoted_text: str
    content_fingerprint: str

    def __init__(
        self,
        *,
        source_identity: SourceIdentity,
        title: str,
        locator: SourceLocator,
        quoted_text: str,
        content_fingerprint: str,
        _token: object,
    ) -> None:
        if _token is not _EVIDENCE_SELECTION_TOKEN:
            raise TypeError("证据选择只能由已读取来源创建")
        object.__setattr__(self, "source_identity", source_identity)
        object.__setattr__(self, "title", title)
        object.__setattr__(self, "locator", locator)
        object.__setattr__(self, "quoted_text", quoted_text)
        object.__setattr__(self, "content_fingerprint", content_fingerprint)


@dataclass(frozen=True, slots=True)
class SourceExcerpt:
    identity: SourceIdentity
    title: str
    quoted_text: str
    locator: SourceLocator
    content_fingerprint: str

    def select_quote(self, quoted_text: str | None = None) -> EvidenceSelection:
        """显式选择整段原文或其中一段连续原文作为证据。"""

        selected = self.quoted_text if quoted_text is None else quoted_text
        if selected and selected not in self.quoted_text:
            recovered = _recover_source_whitespace_span(
                self.quoted_text,
                selected,
            )
            if recovered is None:
                raise ValueError(
                    "实际引用必须是已读取来源中的非空连续原文",
                )
            selected = recovered
        if not selected:
            raise ValueError("实际引用必须是已读取来源中的非空连续原文")
        return EvidenceSelection(
            source_identity=self.identity,
            title=self.title,
            locator=self.locator,
            quoted_text=selected,
            content_fingerprint=fingerprint_text(selected),
            _token=_EVIDENCE_SELECTION_TOKEN,
        )


def fingerprint_text(text: str) -> str:
    """为实际引用文本生成可复算的内容指纹。"""

    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _recover_source_whitespace_span(
    source_text: str,
    submitted_text: str,
) -> str | None:
    """忽略 PDF 断行差异定位文本，并恢复来源中的精确连续跨度。"""

    normalized_source: list[str] = []
    source_indexes: list[int] = []
    for index, character in enumerate(source_text):
        if not character.isspace():
            normalized_source.append(character)
            source_indexes.append(index)
    normalized_submitted = "".join(
        character
        for character in submitted_text
        if not character.isspace()
    )
    if not normalized_submitted:
        return None
    start = "".join(normalized_source).find(normalized_submitted)
    if start < 0:
        return None
    end = start + len(normalized_submitted) - 1
    return source_text[source_indexes[start] : source_indexes[end] + 1]
