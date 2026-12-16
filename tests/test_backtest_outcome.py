"""结局核验的确定性测试（不访问网络、不调真实模型）。"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from scripts.evolution.outcome import (
    InquiryLetterRecord,
    build_outcome_row,
    load_inquiry_letters,
    verify_outcome,
)
from scripts.evolution.samples import TrainSampleRow, load_train_samples
from scripts.evolution.store import WINDOW_CONSISTENT, WINDOW_MISMATCH


def _sample(
    *,
    label: int,
    disclosure: date = date(2022, 4, 30),
    secucode: str = "000038.SZ",
) -> TrainSampleRow:
    return TrainSampleRow(
        code="38",
        secucode=secucode,
        split="Train",
        fy=2021,
        report_type="年报",
        disclosure_date=disclosure,
        label=label,
        industry="房地产开发",
    )


def _letter(sent: date, *, secucode: str = "000038.SZ") -> InquiryLetterRecord:
    return InquiryLetterRecord(
        secucode=secucode,
        letter_type="年报问询函",
        sent_date=sent,
        reply_date=None,
        year="2022",
    )


def test_正例窗口内有函_核对一致() -> None:
    verification = verify_outcome(
        secucode="000038.SZ",
        fy=2021,
        samples=[_sample(label=1)],
        letters=[_letter(date(2022, 6, 28))],
    )
    assert verification is not None
    assert verification.window_check == WINDOW_CONSISTENT
    assert len(verification.letters_in_window) == 1


def test_窗口边界_第60天含内_第61天在外() -> None:
    # 披露日 2022-04-30，60 天窗口末 = 2022-06-29
    inside = verify_outcome(
        secucode="000038.SZ",
        fy=2021,
        samples=[_sample(label=1)],
        letters=[_letter(date(2022, 6, 29))],
    )
    assert inside is not None
    assert inside.window_check == WINDOW_CONSISTENT

    outside = verify_outcome(
        secucode="000038.SZ",
        fy=2021,
        samples=[_sample(label=1)],
        letters=[_letter(date(2022, 6, 30))],
    )
    assert outside is not None
    assert outside.window_check == WINDOW_MISMATCH


def test_正例标签但窗口内无函_记不一致告警不改结局() -> None:
    verification = verify_outcome(
        secucode="000038.SZ",
        fy=2021,
        samples=[_sample(label=1)],
        letters=[_letter(date(2023, 1, 10))],
    )
    assert verification is not None
    assert verification.window_check == WINDOW_MISMATCH
    row = build_outcome_row("TASK-OUTCOME-1", "backtest", verification)
    # 结局仍以样本 label 为准
    assert row.actual_inquired is True
    assert row.window_letters == []


def test_负例窗口内出现函_记不一致() -> None:
    verification = verify_outcome(
        secucode="000038.SZ",
        fy=2021,
        samples=[_sample(label=0)],
        letters=[_letter(date(2022, 5, 15))],
    )
    assert verification is not None
    assert verification.window_check == WINDOW_MISMATCH


def test_负例无函_一致且结局为False() -> None:
    verification = verify_outcome(
        secucode="000038.SZ",
        fy=2021,
        samples=[_sample(label=0)],
        letters=[_letter(date(2021, 6, 1))],
    )
    assert verification is not None
    assert verification.window_check == WINDOW_CONSISTENT
    row = build_outcome_row("TASK-OUTCOME-2", "backtest", verification)
    assert row.actual_inquired is False


def test_样本缺失返回None() -> None:
    verification = verify_outcome(
        secucode="600001.SH",
        fy=2021,
        samples=[_sample(label=1)],
        letters=[],
    )
    assert verification is None


def test_函列表读取_坏行跳过(tmp_path: Path) -> None:
    csv_path = tmp_path / "letters.csv"
    csv_path.write_text(
        "\ufeff证券代码,公司名,交易所,年份,问询函类型,发函日期,回复日期\n"
        "000038.SZ,深圳大通实业股份有限公司,SZ,2022,年报问询函,2022-05-20,2022-06-01\n"
        "000038.SZ,坏行,SZ,notayear,年报问询函,bad-date,\n",
        encoding="utf-8",
    )
    records = load_inquiry_letters(csv_path)
    assert len(records) == 1
    assert records[0].sent_date == date(2022, 5, 20)
    assert records[0].reply_date == date(2022, 6, 1)
