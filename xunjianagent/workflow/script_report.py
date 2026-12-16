"""根据收敛业务状态生成完整 HTML 报告。"""

from __future__ import annotations

from dataclasses import replace
from html import escape
import logging
from pathlib import Path
import re

from xunjianagent.sources import mineru_db
from xunjianagent.workflow.fusion import CompositeScore, compute_composite_score
from xunjianagent.workflow.judgment import matching_quantitative_assessment
from xunjianagent.workflow.report_tables import sanitize_table_html
from xunjianagent.workflow.types import (
    AssessmentTaskView,
    AuditRecord,
    ComprehensiveJudgmentView,
    SourceCitationView,
    FactClaimView,
    HistoricalCaseView,
    InquiryLikelihood,
    OverallRiskLevel,
    QuantitativeAssessmentView,
    ReportOutcome,
    RiskPointStatus,
    RiskPointView,
    WorkflowStateError,
)


_STATUS_LABELS = {
    RiskPointStatus.ACCEPTED: "已采信",
    RiskPointStatus.DISCARDED: "已丢弃",
}
_LEVEL_LABELS = {
    InquiryLikelihood.HIGH: "高",
    InquiryLikelihood.MEDIUM: "中",
    InquiryLikelihood.LOW: "低",
    OverallRiskLevel.HIGH: "高",
    OverallRiskLevel.MEDIUM: "中",
    OverallRiskLevel.LOW: "低",
}
_REPORT_PERIOD_PATTERN = re.compile(r"(20\d{2})\s*年\s*年?度?\s*报告")
REPORT_RENDER_VERSION = "2026-08-30-table-v2"
_LOGGER = logging.getLogger(__name__)


class _TableSourceResolver:
    """在一次报告渲染中按来源身份读取并缓存公司表格。"""

    def __init__(self, database: Path | None, company_code: str) -> None:
        self._database = database
        self._company_code = company_code
        self._cache: dict[str, mineru_db.TableSource | None] = {}

    def resolve(self, source_id: str) -> mineru_db.TableSource | None:
        reference = mineru_db.parse_company_table_source_id(source_id)
        if reference is None or reference.company_code != self._company_code:
            return None
        if source_id in self._cache:
            return self._cache[source_id]
        if self._database is None:
            self._cache[source_id] = None
            return None
        try:
            source = mineru_db.read_table_source(self._database, source_id)
        except Exception:
            # 表格是单来源增强；库故障不应使整份报告不可读。
            _LOGGER.warning(
                "报告表格来源读取失败，将降级为持久化纯文本（source_id=%s）",
                source_id,
                exc_info=True,
            )
            source = None
        self._cache[source_id] = source
        return source


class ScriptReportGenerationAdapter:
    """把收敛任务快照确定性渲染为 HTML（兼容旧调用方）。"""

    def __init__(self, company_info_db: Path | None = None) -> None:
        self._company_info_db = company_info_db

    def generate(self, task: AssessmentTaskView) -> ReportOutcome:
        return ReportOutcome(
            narrative="已根据收敛业务状态生成脚本报告。",
            content=render_report(task, company_info_db=self._company_info_db),
            actor="script_report_generation_adapter",
        )


def render_report(
    task: AssessmentTaskView,
    *,
    company_info_db: Path | None = None,
) -> str:
    """根据权威任务状态生成可独立打开的完整 HTML 报告。"""

    return _render_script_report(task, company_info_db=company_info_db)


def render_script_report(
    task: AssessmentTaskView,
    *,
    company_info_db: Path | None = None,
) -> str:
    """``render_report`` 的语义别名，供旧调用方迁移。"""

    return render_report(task, company_info_db=company_info_db)


def _render_script_report(
    task: AssessmentTaskView,
    *,
    company_info_db: Path | None = None,
) -> str:
    """把当前任务快照直接映射为可独立打开的 HTML。"""

    accepted = [
        risk for risk in task.risk_points if risk.status is RiskPointStatus.ACCEPTED
    ]
    discarded = [
        risk for risk in task.risk_points if risk.status is RiskPointStatus.DISCARDED
    ]
    period = _report_period(task)
    quantitative = _report_quantitative_assessment(task)
    judgment = task.comprehensive_judgment
    composite = compute_composite_score(
        replace(task, quantitative_assessments=(quantitative,))
        if quantitative is not None
        else task,
    )
    table_resolver = _TableSourceResolver(company_info_db, task.company_code)

    metadata = [
        f"<span><strong>证券代码</strong>　{_text(task.company_code)}</span>",
    ]
    if period:
        metadata.append(f"<span><strong>报告期</strong>　{_text(period)}</span>")
    if quantitative is not None:
        metadata.append(
            f"<span><strong>报告类型</strong>　{_text(quantitative.report_type)}</span>",
        )

    metrics = [
        _metric("风险点", str(len(task.risk_points))),
        _metric("已采信", str(len(accepted)), "accepted"),
        _metric("已丢弃", str(len(discarded))),
    ]
    if quantitative is not None:
        metrics.append(
            _metric("问询概率分数", str(quantitative.probability), "model"),
        )
    if composite.probability is not None:
        metrics.append(
            _metric(
                "融合问询概率", f"{composite.probability:.4f}", "model",
            ),
        )

    judgment_section = (
        _judgment_section(judgment, accepted)
        if judgment is not None
        else ""
    )
    sections = []
    sections.append(_overview_section(accepted))
    document_title = _document_title(task)
    sections.append(
        _risk_section(
            "三",
            "已采信风险",
            accepted,
            task.audit_records,
            document_title,
            table_resolver,
        ),
    )
    sections.append(
        _risk_section(
            "四",
            "已丢弃风险",
            discarded,
            task.audit_records,
            document_title,
            table_resolver,
        ),
    )
    if quantitative is not None:
        sections.append(_quantitative_section(quantitative))
    if composite.probability is not None or composite.components:
        sections.append(_fusion_section(composite))
    sections.append(_evidence_index(task))

    nav_items = []
    if judgment is not None:
        nav_items.append('<a href="#judgment">综合研判结论</a>')
    nav_items.extend(
        [
            '<a href="#summary">一、研判摘要</a>',
            '<a href="#overview">二、已采信风险总览</a>',
            '<a href="#accepted">三、已采信风险</a>',
            '<a href="#discarded">四、已丢弃风险</a>',
        ],
    )
    if quantitative is not None:
        nav_items.append('<a href="#quantitative">五、量化风险评估</a>')
    if composite.probability is not None or composite.components:
        nav_items.append('<a href="#fusion">六、综合量化融合</a>')
    nav_items.append('<a href="#evidence">附录：证据索引</a>')

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="xunjian-report-version" content="{REPORT_RENDER_VERSION}">
  <title>{_text(task.company_name)}监管问询前瞻研判报告</title>
  <style>{_STYLE}</style>
</head>
<body>
  <div class="shell">
    <nav class="toc">
      <strong>报告目录</strong>
      {''.join(nav_items)}
    </nav>
    <article class="paper">
      <header class="cover">
        <div class="brand-background"><span>询</span><span>鉴</span></div>
        <h1>{_text(task.company_name)}<br>监管问询前瞻研判报告</h1>
        <div class="cover-meta">{''.join(metadata)}</div>
      </header>
      <div class="body">
        {judgment_section}
        <section id="summary">
          <h2><span class="section-number">一</span>研判摘要</h2>
          <div class="metrics">{''.join(metrics)}</div>
        </section>
        {''.join(sections)}
      </div>
    </article>
  </div>
</body>
</html>
"""


def _judgment_section(
    judgment: ComprehensiveJudgmentView,
    accepted_risks: list[RiskPointView],
) -> str:
    """报告置顶的综合研判结论区块。"""

    likelihood_label = _LEVEL_LABELS.get(
        judgment.inquiry_likelihood,
        _text(judgment.inquiry_likelihood.value),
    )
    risk_label = _LEVEL_LABELS.get(
        judgment.overall_risk_level,
        _text(judgment.overall_risk_level.value),
    )
    # 两个等级独立映射语义色，避免一个等级覆盖另一个等级。
    likelihood_style = _level_style(judgment.inquiry_likelihood)
    risk_style = _level_style(judgment.overall_risk_level)
    core_risk_ids = set(judgment.core_risk_point_ids)
    core_risks = [
        (index, risk)
        for index, risk in enumerate(accepted_risks, start=1)
        if risk.risk_point_id in core_risk_ids
    ]
    core_risk_content = (
        "".join(
            f"<p>{index:02d}　{_text(risk.overview)}</p>"
            for index, risk in core_risks
        )
        if core_risks
        else "<p>无</p>"
    )
    return f"""
    <section id="judgment" class="judgment-section">
      <h2>综合研判结论</h2>
      <div class="judgment-headline">
        <div class="judgment-tags">
          <span class="metric-tag {likelihood_style}">模型风险等级　{likelihood_label}</span>
          <span class="metric-tag {risk_style}">综合风险等级　{risk_label}</span>
        </div>
        <p class="judgment-reasoning">{_text(judgment.reasoning)}</p>
      </div>
      <details class="judgment-detail">
        <summary>核心风险</summary>
        <div class="judgment-detail-content">{core_risk_content}</div>
      </details>
      <details class="judgment-detail">
        <summary>定量印证分析</summary>
        <p>{_text(judgment.quantitative_consistency)}</p>
      </details>
    </section>
    """


def _report_quantitative_assessment(
    task: AssessmentTaskView,
) -> QuantitativeAssessmentView | None:
    if not task.quantitative_assessments:
        return None
    if task.benchmark_year is None:
        return task.quantitative_assessments[0]
    try:
        return matching_quantitative_assessment(task)
    except WorkflowStateError:
        if task.comprehensive_judgment is None:
            raise
        # 存量报告沿用旧渲染口径，避免查看历史记录失败。
        return task.quantitative_assessments[0]


def _level_style(level: InquiryLikelihood | OverallRiskLevel) -> str:
    """风险等级到配色样式的映射。"""

    if level.value == "high":
        return "level-high"
    if level.value == "medium":
        return "level-medium"
    return "level-low"


def _overview_section(accepted_risks: list[RiskPointView]) -> str:
    rows: list[str] = []
    for index, risk in enumerate(accepted_risks, start=1):
        rows.append(
            f"""
            <tr>
              <td>{index:02d}</td>
              <td><strong>{_text(risk.overview)}</strong></td>
            </tr>
            """,
        )
    return f"""
    <section id="overview">
      <h2><span class="section-number">二</span>已采信风险总览</h2>
      <div class="table-scroll">
        <table>
          <thead><tr><th aria-label="序号"></th><th>风险点</th></tr></thead>
          <tbody>{''.join(rows) if rows else '<tr><td colspan="2" class="muted">无已采信风险</td></tr>'}</tbody>
        </table>
      </div>
    </section>
    """


def _risk_section(
    number: str,
    title: str,
    risks: list[RiskPointView],
    audit_records: tuple[AuditRecord, ...],
    document_title: str,
    table_resolver: _TableSourceResolver,
) -> str:
    section_id = "accepted" if title == "已采信风险" else "discarded"
    blocks = [
        _risk_block(
            index,
            risk,
            audit_records,
            document_title,
            table_resolver,
        )
        for index, risk in enumerate(risks, start=1)
    ]
    return f"""
    <section id="{section_id}">
      <h2><span class="section-number">{number}</span>{title}</h2>
      {''.join(blocks) if blocks else '<p class="muted">无</p>'}
    </section>
    """


def _risk_block(
    index: int,
    risk: RiskPointView,
    audit_records: tuple[AuditRecord, ...],
    document_title: str,
    table_resolver: _TableSourceResolver,
) -> str:
    current = risk.conclusions[-1] if risk.conclusions else None
    status_class = (
        "accepted" if risk.status is RiskPointStatus.ACCEPTED else "discarded"
    )
    summary = ""
    detail_groups = ""
    if current is not None:
        summary = f"""
        <div class="conclusion-box {status_class}">
          <strong>验证结论</strong>
          <p>{_text(current.conclusion)}</p>
        </div>
        """
        citations_by_claim: dict[str, list[SourceCitationView]] = {}
        for citation in current.citations:
            citations_by_claim.setdefault(citation.claim_id, []).append(citation)
        rendered_claims = "".join(
            _claim_block(
                claim,
                citations_by_claim.get(claim.claim_id, []),
                document_title,
                table_resolver,
            )
            for claim in current.claims
        )
        if rendered_claims:
            detail_groups = f"""
            <div class="claims">
              <h4>事实主张</h4>
              {rendered_claims}
            </div>
            """
        cases = "".join(
            _historical_case_block(case)
            for case in current.historical_cases
        )
        if cases:
            detail_groups += f"""
            <div class="claims">
              <h4>历史案例</h4>
              {cases}
            </div>
            """

    latest_reason = next(
        (
            record.reason
            for record in reversed(audit_records)
            if record.event_type == "risk_point_state_changed"
            and record.object_id == risk.risk_point_id
        ),
        "",
    )
    reason = (
        f'<div class="reason"><strong>研判理由</strong><p>{_text(latest_reason)}</p></div>'
        if latest_reason
        else ""
    )
    return f"""
    <div class="risk-block">
      <div class="risk-head">
        <h3>{index:02d}　{_text(risk.overview)}</h3>
      </div>
      {summary}
      {reason}
      {detail_groups}
    </div>
    """


def _claim_block(
    claim: FactClaimView,
    citations: list[SourceCitationView],
    document_title: str,
    table_resolver: _TableSourceResolver,
) -> str:
    sources = (
        "".join(
            _citation_block(citation, document_title, table_resolver)
            for citation in citations
        )
        or '<div class="citation muted">无已绑定来源</div>'
    )
    return f"""
    <details class="claim">
      <summary><strong>{_text(claim.statement)}</strong></summary>
      <div class="claim-sources">{sources}</div>
    </details>
    """


def _citation_block(
    citation: SourceCitationView,
    document_title: str,
    table_resolver: _TableSourceResolver,
) -> str:
    pages = _pages(citation.locator.page_numbers)
    source_location = (
        f" · {_text(pages)}"
        if pages
        else ""
    )
    section = (
        f"<strong>{_text(citation.locator.section)}</strong>"
        if citation.locator.section
        and citation.locator.section != citation.title
        else ""
    )
    table_source = table_resolver.resolve(citation.source_id)
    rendered_table = None
    if table_source is not None:
        try:
            rendered_table = _table_citation_block(table_source)
        except Exception:
            # 清理或序列化异常也只影响当前表格来源，保留状态库纯文本引用。
            _LOGGER.warning(
                "报告表格来源渲染失败，将降级为持久化纯文本（source_id=%s）",
                citation.source_id,
                exc_info=True,
            )
    source_content = rendered_table or (
        f"<blockquote>{_text(citation.quote)}</blockquote>"
    )
    return f"""
    <div class="citation">
      <div class="citation-meta">
        <span>公司材料{source_location}</span>
        <span>{_text(document_title)}</span>
      </div>
      {section}
      {source_content}
    </div>
    """


def _table_citation_block(
    source: mineru_db.TableSource,
) -> str | None:
    """渲染整张表；结构化回源失败时不会进入本函数。"""

    sanitized = sanitize_table_html(source.table_body)
    if sanitized is None:
        return None
    caption = (
        f'<div class="source-table-caption">{_text(source.table_caption)}</div>'
        if source.table_caption
        else ""
    )
    footnote = (
        f'<div class="source-table-footnote">{_text(source.table_footnote)}</div>'
        if source.table_footnote
        else ""
    )
    if sanitized.row_count <= 5:
        return f"""
        <div class="source-table">
          {caption}
          <div class="source-table-full table-scroll">
            {sanitized.full_html}
          </div>
          {footnote}
        </div>
        """
    # 把完整表格放在原生 details 内；无脚本即可在 iframe 与离线文件中展开。
    # compact/full 两份仅是同一权威表格的阅读投影，不是业务数据副本。
    return f"""
    <div class="source-table source-table-long">
      {caption}
      <div class="source-table-compact table-scroll">
        {sanitized.compact_html}
      </div>
      <details class="source-table-details">
        <summary>
          <span class="source-table-expand-label"><svg class="source-table-chevron source-table-chevron-down" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor"><path d="m6 9 6 6 6-6" /></svg>展开表格</span>
          <span class="source-table-collapse-label"><svg class="source-table-chevron source-table-chevron-up" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor"><path d="m18 15-6-6-6 6" /></svg>收起表格</span>
        </summary>
        <div class="source-table-full table-scroll">
          {sanitized.full_html}
        </div>
        {footnote}
      </details>
    </div>
    """


def _historical_case_block(case: HistoricalCaseView) -> str:
    pages = _pages(case.locator.page_numbers)
    note = (
        f'<p><strong>相似性说明：</strong>{_text(case.similarity_note)}</p>'
        if case.similarity_note
        else ""
    )
    return f"""
    <details class="historical-case">
      <summary><strong>{_text(case.title)}</strong></summary>
      <div class="citation">
      <div class="citation-meta"><span>历史案例</span><span>{pages}</span></div>
      <blockquote>{_text(case.quote)}</blockquote>
      {note}
      </div>
    </details>
    """


_FUSION_SOURCE_LABELS = {
    "model+risk": "模型 + 风险先验",
    "model": "仅模型",
    "risk": "仅风险先验",
    "none": "无可用信号",
}
_FUSION_TOP_ROWS = 8


def _fusion_section(score: CompositeScore) -> str:
    """综合量化融合节：概率、来源、风险贡献分解与口径说明。"""

    model_probability = (
        f"{score.model_probability:.4f}"
        if score.model_probability is not None
        else "—"
    )
    probability = (
        f"<strong>{score.probability:.4f}</strong>"
        if score.probability is not None
        else "—"
    )
    source_label = _FUSION_SOURCE_LABELS.get(score.source, _text(score.source))
    top = score.components[:_FUSION_TOP_ROWS]
    rows = "".join(
        f"""
        <tr>
          <td>{_text(item.overview)}</td>
          <td>{_text(item.risk_type or "未分类")}</td>
          <td>{item.beta:.3f}</td>
          <td>{item.quality:.2f}</td>
          <td>{item.delta:.3f}</td>
          <td><strong>{item.aggregated:.3f}</strong></td>
        </tr>
        """
        for item in top
    )
    hidden = len(score.components) - len(top)
    hidden_note = (
        f'<p class="muted">另有 {hidden} 条已采信风险因同分类贡献较低未列入分解（同分类仅计入贡献前二条）。</p>'
        if hidden > 0
        else ""
    )
    notes = "".join(
        f"<p>· {_text(note)}</p>" for note in score.notes
    )
    component_table = (
        f"""
      <h3>风险贡献分解</h3>
      <div class="table-scroll">
        <table>
          <thead><tr><th>风险点</th><th>风险类型</th><th>先验权重 β</th><th>证据质量</th><th>单条贡献</th><th>计入增量</th></tr></thead>
          <tbody>{rows if rows else '<tr><td colspan="6" class="muted">无已采信风险</td></tr>'}</tbody>
        </table>
      </div>
      {hidden_note}
        """
        if score.components
        else ""
    )
    return f"""
    <section id="fusion">
      <h2><span class="section-number">六</span>综合量化融合</h2>
      <div class="table-scroll">
        <table>
          <thead><tr><th>融合问询概率</th><th>模型基础概率</th><th>风险增量合计</th><th>信号来源</th></tr></thead>
          <tbody>
            <tr>
              <td>{probability}</td>
              <td>{model_probability}</td>
              <td>{score.risk_logit:.3f}</td>
              <td><span class="tag model">{source_label}</span></td>
            </tr>
          </tbody>
        </table>
      </div>
      {component_table}
      <div class="quant-note">{notes}</div>
      <p class="quant-note">融合分为系统确定性计算的参考值，不替代综合研判结论；先验权重基于历史问询函构成比统计（v1 口径），融合权重未经历史数据标定。</p>
    </section>
    """


def _quantitative_section(assessment: QuantitativeAssessmentView) -> str:
    prediction = "会被问询" if assessment.prediction == 1 else "暂未被判定为问询"
    feature_rows = "".join(
        f"""
        <tr>
          <td>{feature.rank}</td>
          <td>{_text(feature.cn_name)}</td>
          <td>{feature.gain}</td>
          <td>{_text(feature.meaning)}</td>
        </tr>
        """
        for feature in assessment.top_features
    )
    return f"""
    <section id="quantitative">
      <h2><span class="section-number">五</span>量化风险评估</h2>
      <div class="table-scroll">
        <table>
          <thead><tr><th>问询概率分数</th><th>判定阈值</th><th>预测结论</th><th>报告类型</th></tr></thead>
          <tbody>
            <tr>
              <td><strong>{assessment.probability}</strong></td>
              <td>{assessment.threshold}</td>
              <td><span class="tag model">{prediction}</span></td>
              <td>{_text(assessment.report_type)}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <h3>特征贡献度</h3>
      <div class="table-scroll">
        <table>
          <thead><tr><th>排名</th><th>特征</th><th>贡献度</th><th>含义</th></tr></thead>
          <tbody>{feature_rows}</tbody>
        </table>
      </div>
      <p class="quant-note">以上是量化模型的参考结果，仅为综合研判结论的参考资料之一，不构成最终定级；最终风险定级见本报告“综合研判结论”小节。</p>
    </section>
    """


def _evidence_index(task: AssessmentTaskView) -> str:
    citations: list[tuple[RiskPointView, SourceCitationView]] = []
    for risk in task.risk_points:
        current = risk.conclusions[-1] if risk.conclusions else None
        if current is None:
            continue
        for citation in current.citations:
            citations.append((risk, citation))
    rows = [
        f"""
        <tr>
          <td>{_text(risk.overview)}</td>
          <td>{_text(citation.title)}</td>
          <td>{_page_numbers(citation.locator.page_numbers)}</td>
        </tr>
        """
        for risk, citation in citations
    ]
    return f"""
    <section id="evidence">
      <details class="evidence-index">
        <summary><span class="evidence-index-title"><span class="section-number">附</span>证据索引</span></summary>
        <div class="table-scroll">
          <table>
            <thead><tr><th>风险事项</th><th>文档标题</th><th>页码</th></tr></thead>
            <tbody>{''.join(rows)}</tbody>
          </table>
        </div>
      </details>
    </section>
    """


def _report_period(task: AssessmentTaskView) -> str | None:
    for risk in task.risk_points:
        for conclusion in reversed(risk.conclusions):
            for citation in conclusion.citations:
                match = _REPORT_PERIOD_PATTERN.search(citation.title)
                if match:
                    return f"{match.group(1)} 年度"
    return None


def _document_title(task: AssessmentTaskView) -> str:
    """生成读者可识别的目标报告标题，避免把索引章节名冒充文档名。"""

    if task.benchmark_year is not None:
        year = (
            task.benchmark_year - 1
            if task.benchmark_report_type == "年报"
            else task.benchmark_year
        )
        return f"{task.company_name} {year} 年{task.benchmark_report_type}"
    period = _report_period(task)
    if period:
        return f"{task.company_name} {period}报告"
    return f"{task.company_name}{task.benchmark_report_type}"


def _metric(label: str, value: str, style: str = "") -> str:
    return f"""
    <div class="metric">
      <div class="metric-label">{label}</div>
      <div class="metric-value {style}">{_text(value)}</div>
    </div>
    """


def _status(status: RiskPointStatus) -> str:
    return _STATUS_LABELS.get(status, _text(status.value))


def _pages(page_numbers: tuple[int, ...]) -> str:
    if not page_numbers:
        return ""
    return "第 " + "、".join(str(page) for page in page_numbers) + " 页"


def _page_numbers(page_numbers: tuple[int, ...]) -> str:
    return "、".join(str(page) for page in page_numbers)


def _text(value: object) -> str:
    return escape(str(value), quote=True)


_STYLE = """
/* 浅色简约风（与前端 front/src/index.css 设计令牌同源）：
   纯白纸面 + 浅灰页面底分层，边框只做发丝线，层次靠柔和阴影；
   品牌蓝仅用于结构强调（章节号/目录/原文定位），语义色绿/琥珀/红唯一。 */
:root {
  --ink: #0f1115;
  --ink-soft: #3f4854;
  --muted: #61666b;
  --paper: #f5f6f7;
  --panel: #ffffff;
  --line: rgba(0, 0, 0, .08);
  --brand: #4176e6;
  --brand-soft: rgba(65, 118, 230, .08);
  --green: #15803d;
  --green-soft: #e9f5ee;
  --amber: #b45309;
  --amber-soft: #fbf1e2;
  --red: #dc2626;
  --red-soft: #fdecec;
  --shadow: 0 12px 32px rgba(0, 0, 0, .08);
  --shadow-lift: 0 4px 12px rgba(0, 0, 0, .04), 0 2px 8px rgba(0, 0, 0, .03);
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  color: var(--ink);
  background: var(--paper);
  font-family: "Microsoft YaHei", "PingFang SC", system-ui, sans-serif;
  line-height: 1.65;
}
h1, h2, h3, p { margin-top: 0; }
h1 { line-height: 1.2; letter-spacing: -.035em; }
h2 { line-height: 1.3; }
h3 { line-height: 1.35; }
.muted { color: var(--muted); }
.shell { position: relative; width: 100%; margin: 34px auto; }
.toc {
  position: fixed;
  z-index: 2;
  top: 24px;
  left: max(18px, calc(50% - 720px));
  width: 246px;
  padding: 22px;
  border-radius: 16px;
  background: rgba(255, 255, 255, .94);
  box-shadow: var(--shadow-lift);
}
.toc strong { display: block; margin-bottom: 12px; }
.toc a {
  display: block;
  padding: 7px 9px;
  border-radius: 8px;
  color: var(--muted);
  font-size: 13px;
  text-decoration: none;
}
.toc a:hover { color: var(--brand); background: var(--brand-soft); }
.paper {
  width: min(880px, calc(100% - 32px));
  margin: 0 auto;
  overflow: hidden;
  border-radius: 16px;
  background: var(--panel);
  box-shadow: var(--shadow);
}
.cover {
  position: relative;
  padding: 44px 64px;
  border-bottom: 1px solid var(--line);
  background:
    radial-gradient(circle at 92% 10%, rgba(65, 118, 230, .1), transparent 30%),
    linear-gradient(135deg, #ffffff 0%, #f6f8fc 100%);
}
.cover::before {
  content: "";
  position: absolute;
  top: 0;
  left: 0;
  width: 6px;
  height: 100%;
  background: var(--brand);
}
.brand-background {
  position: absolute;
  top: 50%;
  right: 76px;
  display: flex;
  flex-direction: column;
  color: var(--brand);
  font-family: "STKaiti", "KaiTi", "楷体", serif;
  font-size: 76px;
  font-weight: 900;
  line-height: 1;
  opacity: .07;
  text-align: center;
  transform: translateY(-50%);
  pointer-events: none;
}
.cover h1 {
  position: relative;
  max-width: 650px;
  margin: 0 0 19px;
  font-family: "SimSun", serif;
  font-size: 40px;
}
.cover-meta {
  position: relative;
  display: flex;
  flex-wrap: wrap;
  gap: 8px 22px;
  color: var(--muted);
  font-size: 14px;
}
.body { padding: 46px 64px 68px; }
.body section { scroll-margin-top: 28px; margin-bottom: 54px; }
.body section:last-child { margin-bottom: 0; }
.body h2 {
  margin-bottom: 20px;
  font-family: "SimSun", serif;
  font-size: 25px;
}
.body h3 { margin: 28px 0 12px; font-size: 18px; }
.section-number {
  display: inline-flex;
  width: 28px;
  height: 28px;
  align-items: center;
  justify-content: center;
  margin-right: 9px;
  border-radius: 9px;
  color: white;
  background: var(--brand);
  font: 13px "Microsoft YaHei", sans-serif;
  vertical-align: 2px;
}
.metrics {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
  gap: 10px;
}
.metric {
  min-width: 0;
  padding: 18px 20px;
  border-radius: 12px;
  background: var(--paper);
}
.metric-label { color: var(--muted); font-size: 12px; }
.metric-value { margin-top: 3px; font-size: 25px; font-weight: 850; line-height: 1.2; }
.metric-value.accepted { color: var(--green); }
.metric-value.model { color: var(--amber); }
.judgment-section {
  margin-bottom: 36px;
}
.judgment-section > h2 {
  margin: 0 0 16px;
  font-family: "SimSun", serif;
  font-size: 23px;
}
.judgment-headline { margin-bottom: 14px; }
.judgment-tags { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom:  12px; }
.metric-tag {
  display: inline-flex;
  align-items: center;
  padding: 6px 13px;
  border-radius: 999px;
  font-size: 13px;
  font-weight: 750;
}
.metric-tag.level-high { color: var(--red); background: var(--red-soft); }
.metric-tag.level-medium { color: var(--amber); background: var(--amber-soft); }
.metric-tag.level-low { color: var(--green); background: var(--green-soft); }
.judgment-reasoning {
  margin: 4px 0 0;
  color: var(--ink-soft);
  font-size: 14px;
  line-height: 1.7;
  text-indent: 2em;
  white-space: pre-wrap;
}
.judgment-detail {
  margin-top: 10px;
  border-radius: 12px;
  background: var(--paper);
}
.judgment-detail > summary {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 18px;
  padding: 12px 16px;
  cursor: pointer;
  list-style: none;
  font-size: 14px;
  font-weight: 700;
  color: var(--ink-soft);
}
.judgment-detail > summary::-webkit-details-marker { display: none; }
.judgment-detail[open] > summary {
  border-bottom: 1px solid var(--line);
}
.judgment-detail > p,
.judgment-detail-content > p {
  margin: 0;
  padding: 14px 16px;
  font-size: 14px;
  line-height: 1.7;
  color: var(--ink-soft);
  white-space: pre-wrap;
}
.tag {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 750;
  white-space: nowrap;
}
.tag.accepted { color: var(--green); background: var(--green-soft); }
.tag.discarded { color: #61666b; background: #f0f1f3; }
.tag.model { color: var(--amber); background: var(--amber-soft); }
.quant-note {
  margin: 14px 0 0;
  padding: 11px 14px;
  border-left: 3px solid var(--amber);
  border-radius: 0 10px 10px 0;
  background: var(--amber-soft);
  color: var(--amber);
  font-size: 12.5px;
  line-height: 1.6;
}
.dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
.table-scroll { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 14px; }
th {
  padding: 6px 12px;
  color: var(--muted);
  background: var(--paper);
  font-size: 12px;
  font-weight: 750;
  line-height: 1.2;
  text-align: left;
}
td { padding: 12px; border-bottom: 1px solid var(--line); vertical-align: top; }
tr:last-child td { border-bottom: 0; }
.risk-block { padding: 24px 0; border-top: 1px solid var(--line); }
.risk-block:first-of-type { border-top: 0; padding-top: 0; }
.risk-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 16px; }
.risk-head h3 { margin: 0; }
.conclusion-box {
  margin: 16px 0;
  padding: 17px 19px;
  border-left: 3px solid var(--line);
  border-radius: 0 12px 12px 0;
  background: var(--paper);
}
.conclusion-box.accepted { border-left-color: var(--green); }
.conclusion-box.discarded { border-left-color: #c3c8ce; }
.conclusion-box p, .reason p { margin: 5px 0 0; }
.reason { margin: 16px 0; color: var(--ink-soft); }
.claims { margin-top: 22px; }
.claims h4 {
  margin: 0 0 10px;
  font-size: 16px;
}
.claim, .historical-case {
  margin-top: 10px;
  border-radius: 12px;
  overflow: hidden;
  background: var(--paper);
}
.claim summary, .historical-case summary {
  position: relative;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 18px;
  padding: 15px 17px;
  cursor: pointer;
  list-style: none;
}
.claim > summary::-webkit-details-marker,
.historical-case > summary::-webkit-details-marker { display: none; }
.judgment-detail > summary::after,
.claim > summary::after,
.historical-case > summary::after,
.evidence-index > summary::after {
  content: "";
  flex: none;
  width: 7px;
  height: 7px;
  margin: -3px 3px 0 0;
  border-right: 1.5px solid #61666b;
  border-bottom: 1.5px solid #61666b;
  transform: rotate(45deg);
}
.judgment-detail[open] > summary::after,
.claim[open] > summary::after,
.historical-case[open] > summary::after,
.evidence-index[open] > summary::after {
  margin-top: 4px;
  transform: rotate(225deg);
}
.claim[open] > summary, .historical-case[open] > summary {
  background: #ffffff;
}
.citation { padding: 14px 17px; border-top: 1px solid var(--line); background: #ffffff; }
.citation-meta {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 6px;
  color: var(--brand);
  font-size: 12px;
}
blockquote {
  margin: 9px 0 0;
  padding: 10px 13px;
  border-left: 3px solid var(--brand);
  border-radius: 0 8px 8px 0;
  color: #47525e;
  background: var(--paper);
  font-family: "SimSun", serif;
  font-size: 13px;
}
.source-table {
  margin-top: 12px;
  color: var(--ink-soft);
}
.source-table-caption {
  margin-bottom: 8px;
  color: var(--ink);
  font-family: "SimSun", serif;
  font-size: 14px;
  font-weight: 700;
  white-space: pre-wrap;
}
.source-table table {
  min-width: 100%;
  font-size: 13px;
}
.source-table th,
.source-table td {
  border: 1px solid var(--line);
}
.source-table th {
  white-space: normal;
}
.source-table td {
  padding: 8px 10px;
}
.source-table-footnote {
  margin-top: 9px;
  color: var(--muted);
  font-size: 12px;
  line-height: 1.55;
  white-space: pre-wrap;
}
.source-table-details > summary {
  position: relative;
  z-index: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 9px 12px;
  margin-top: 0;
  color: var(--brand);
  background: var(--paper);
  cursor: pointer;
  font-size: 12px;
  font-weight: 750;
  list-style: none;
}
.source-table-details > summary::-webkit-details-marker { display: none; }
.source-table-details > summary::marker { content: ""; }
.source-table-compact tbody:last-of-type > tr:last-child > * {
  -webkit-mask-image: linear-gradient(to bottom, #000 0%, transparent 100%);
  mask-image: linear-gradient(to bottom, #000 0%, transparent 100%);
}
.source-table-expand-label,
.source-table-collapse-label {
  align-items: center;
  gap: 5px;
}
.source-table-expand-label { display: inline-flex; }
.source-table-chevron {
  width: 15px;
  height: 15px;
  flex: 0 0 auto;
  stroke-width: 2;
  stroke-linecap: round;
  stroke-linejoin: round;
}
.source-table-collapse-label { display: none; }
.source-table-details[open] {
  display: flex;
  flex-direction: column;
}
.source-table-details[open] > summary {
  order: 2;
  min-height: 0;
  align-items: center;
  padding: 8px 12px;
  margin-top: 8px;
  background: var(--paper);
}
.source-table-details[open] > .source-table-full { order: 1; }
.source-table-details[open] > .source-table-footnote { order: 3; }
.source-table-details[open] .source-table-expand-label { display: none; }
.source-table-details[open] .source-table-collapse-label { display: inline-flex; }
.source-table:has(.source-table-details[open]) .source-table-compact { display: none; }
.evidence-index > summary {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 18px;
  margin-bottom: 0;
  cursor: pointer;
  list-style: none;
}
.evidence-index > summary::-webkit-details-marker { display: none; }
.evidence-index[open] > summary {
  margin-bottom: 20px;
}
.evidence-index-title {
  font-family: "SimSun", serif;
  font-size: 25px;
  font-weight: 700;
}
@media (max-width: 1439px) {
  .toc { display: none; }
}
@media (max-width: 900px) {
  .cover, .body { padding-left: 28px; padding-right: 28px; }
  .cover h1 { max-width: 70%; font-size: 31px; }
}
@media (max-width: 620px) {
  .cover, .body { padding-left: 20px; padding-right: 20px; }
  .cover h1 { max-width: 100%; padding-right: 58px; font-size: 27px; }
  .brand-background { right: 20px; font-size: 48px; }
  .risk-head, .citation-meta { display: block; }
}
@media print {
  body { background: white; }
  .shell { margin: 0; }
  .toc { display: none !important; }
  .paper { width: 100%; border-radius: 0; box-shadow: none; }
  .cover, .body { padding-left: 36px; padding-right: 36px; }
  .source-table-compact { display: none !important; }
  .source-table-details { display: block !important; }
  .source-table-details > summary { display: none !important; }
  .source-table-details > .source-table-full,
  .source-table-details > .source-table-footnote { display: block !important; }
}
"""
