"""证据溯源注入 payload 的字段完整性测试。

对应 .scratch/evidence-db-source-link/issues/01：注入的 sources 必须携带
source_id，否则 db: 来源判定与 read_database_source 回源无从执行，
行业统计类主张会被误判无依据而打回。
"""

from __future__ import annotations

import json

from xunjianagent.evidence_tracing.prompts import workflow_message
from xunjianagent.sources import SourceLocator
from xunjianagent.workflow import (
    EvidencePurpose,
    FactClaimView,
    RiskPointStatus,
    RiskPointView,
    SourceCitationView,
    VerificationConclusionView,
)


def _payload(msg) -> dict:
    content = msg.content
    if isinstance(content, list):
        content = "".join(
            getattr(block, "text", "") for block in content
        )
    return json.loads(content)


def test_evidence_workflow_message_injects_source_id() -> None:
    citation = SourceCitationView(
        claim_id="C0",
        source_id="db:industry-benchmark:房地产:年报",
        purpose=EvidencePurpose.SUPPORT,
        title="行业统计基准（房地产·年报）",
        locator=SourceLocator("industry-benchmark", (1,)),
        quote="毛利率（d_gross_margin）：均值 0.29；中位数 0.31",
        content_fingerprint="sha256:test",
    )
    conclusion = VerificationConclusionView(
        version=1,
        overview="测试风险",
        conclusion="公司毛利率低于行业中位数。",
        claims=(FactClaimView("C0", "公司毛利率低于行业中位数 0.31。"),),
        citations=(citation,),
    )
    risk = RiskPointView(
        risk_point_id="RP-1",
        hypothesis_id=None,
        status=RiskPointStatus.PROVISIONALLY_CONFIRMED,
        risk_type="毛利率异动",
        conclusions=(conclusion,),
    )

    payload = _payload(workflow_message((risk,)))

    sources = payload["risks"][0]["current_conclusion"]["claims"][0][
        "sources"
    ]
    assert sources[0]["source_id"] == "db:industry-benchmark:房地产:年报"
    assert sources[0]["source_id"].startswith("db:")
    assert sources[0]["quote"]
    assert sources[0]["purpose"] == "support"
