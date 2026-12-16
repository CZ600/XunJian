"""过程归因器四出口与三维评分的确定性测试（不访问网络、不调真实模型）。"""

from __future__ import annotations

from scripts.evolution.postmortem import (
    EXIT_HYPOTHESIS_DISCARDED,
    EXIT_NEVER_HYPOTHESIZED,
    EXIT_OTHER,
    EXIT_RETURNED_DISCARDED,
    EXIT_RETURNED_OPEN,
    EXIT_VERIFICATION_DISCARDED,
    HypothesisFact,
    PointFact,
    attribute_miss,
)

_TAG = "存货异常"


def _hypothesis(
    hypothesis_id: str,
    *,
    status: str = "pending",
    discard_reason: str | None = None,
) -> HypothesisFact:
    return HypothesisFact(
        hypothesis_id=hypothesis_id,
        tag_key=_TAG,
        status=status,
        discard_reason=discard_reason,
    )


def _point(
    risk_point_id: str,
    *,
    status: str = "accepted",
    versions: int = 1,
    was_returned: bool = False,
) -> PointFact:
    return PointFact(
        risk_point_id=risk_point_id,
        tag_key=_TAG,
        status=status,
        conclusion_versions=versions,
        was_returned=was_returned,
    )


def test_从未假设() -> None:
    result = attribute_miss(_TAG, [], [])
    assert result["exit"] == EXIT_NEVER_HYPOTHESIZED
    assert result["evidence"] == {"hypotheses": [], "risk_points": []}


def test_假设被丢弃_附丢弃理由() -> None:
    hypotheses = [
        _hypothesis("H1", status="discarded", discard_reason="宏观资料不支持。"),
        _hypothesis("H2", status="skipped", discard_reason="跳过理由。"),
    ]
    result = attribute_miss(_TAG, hypotheses, [])
    assert result["exit"] == EXIT_HYPOTHESIS_DISCARDED
    evidence = result["evidence"]
    assert evidence["hypotheses"][0]["discard_reason"] == "宏观资料不支持。"


def test_验证后丢弃_单版本无打回() -> None:
    hypotheses = [_hypothesis("H1", status="processed")]
    points = [_point("P1", status="discarded", versions=1, was_returned=False)]
    result = attribute_miss(_TAG, hypotheses, points)
    assert result["exit"] == EXIT_VERIFICATION_DISCARDED


def test_溯源打回后丢弃_多版本() -> None:
    hypotheses = [_hypothesis("H1", status="processed")]
    points = [_point("P1", status="discarded", versions=2, was_returned=False)]
    assert attribute_miss(_TAG, hypotheses, points)["exit"] == EXIT_RETURNED_DISCARDED

    points_audited = [_point("P1", status="discarded", versions=1, was_returned=True)]
    assert (
        attribute_miss(_TAG, hypotheses, points_audited)["exit"]
        == EXIT_RETURNED_DISCARDED
    )


def test_打回未收敛() -> None:
    hypotheses = [_hypothesis("H1", status="processed")]
    points = [_point("P1", status="returned", versions=1, was_returned=True)]
    assert attribute_miss(_TAG, hypotheses, points)["exit"] == EXIT_RETURNED_OPEN


def test_其他开放态兜底() -> None:
    hypotheses = [_hypothesis("H1", status="pending")]
    points = [_point("P1", status="provisionally_confirmed", versions=1)]
    assert attribute_miss(_TAG, hypotheses, points)["exit"] == EXIT_OTHER


def test_不同标签不串扰() -> None:
    other = [
        HypothesisFact("H9", tag_key="毛利率异动", status="processed", discard_reason=None),
        PointFact(
            "P9",
            tag_key="毛利率异动",
            status="accepted",
            conclusion_versions=1,
            was_returned=False,
        ),
    ]
    assert attribute_miss(_TAG, other, other)["exit"] == EXIT_NEVER_HYPOTHESIZED
