"""记忆条目（lessons）生命周期与注入的确定性测试（不访问网络、不调真实模型）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts.evolution.aggregate import (
    evaluate_lesson_retire_candidates,
    run_aggregation,
)
from scripts.evolution.export_lessons import export_lessons
from scripts.evolution.run_backtest import collect_version_fingerprint
from scripts.evolution.store import (
    LESSON_STATUS_ACTIVE,
    LESSON_STATUS_DRAFT,
    LESSON_STATUS_REJECTED,
    LESSON_STATUS_RETIRED,
    LessonRow,
    EvolutionStore,
    ExperiencePatternRow,
    REPO_ROOT,
)
from xunjianagent.evolution.injection import (
    INJECTION_STAGE_VERIFICATION,
    build_injection,
    load_lessons,
    select_lessons,
)
from scripts.evolution.summarize import (
    build_draft_prompt,
    candidate_patterns,
    draft_lessons,
    parse_drafts,
)


def _lesson(
    pattern_key: str = "coverage/miss/never_hypothesized/商誉减值",
    *,
    run_kind: str = "backtest",
    live_allowed: bool = False,
    stage: str = "risk_hypothesis",
    tag_key: str = "商誉减值",
) -> LessonRow:
    return LessonRow(
        pattern_key=pattern_key,
        dimension="coverage",
        stage=stage,
        tag_key=tag_key,
        statement="商誉减值类漏报多因假设阶段未覆盖，需在宏观阅读时关注高商誉公司。",
        evidence={
            "occurrence_count": 3,
            "evidence_task_ids": ["TASK-1", "TASK-2", "TASK-3"],
        },
        run_kind=run_kind,
        status=LESSON_STATUS_DRAFT,
        live_allowed=live_allowed,
    )


def test_创建与来源分档默认值(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        backtest_id = store.create_lesson(_lesson())
        live_id = store.create_lesson(
            _lesson(run_kind="live", live_allowed=False),
        )
        backtest = store.get_lesson(backtest_id)
        live = store.get_lesson(live_id)
        assert backtest is not None and live is not None
        # 来源分档在入库处强制：live 来源恒放行，backtest 来源恒不放行，
        # 传入的 live_allowed 不生效。
        assert backtest["live_allowed"] is False
        assert live["live_allowed"] is True
        assert backtest["status"] == LESSON_STATUS_DRAFT
        assert backtest["statement"]
        assert store.get_lesson(999) is None


def test_状态机全转移与非法转移(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        lesson_id = store.create_lesson(_lesson())

        # draft → active（批准时顺带放行回测来源）
        store.approve_lesson(lesson_id, note="证据充分", live_allowed=True)
        approved = store.get_lesson(lesson_id)
        assert approved is not None
        assert approved["status"] == LESSON_STATUS_ACTIVE
        assert approved["live_allowed"] is True
        assert approved["review_note"] == "证据充分"
        assert approved["approved_at"]
        # 批准基准计数取 evidence.occurrence_count
        assert approved["evidence"]["approved_occurrence_count"] == 3

        # active 不能再批准/驳回
        for illegal in (
            lambda: store.approve_lesson(lesson_id),
            lambda: store.reject_lesson(lesson_id, note="重复驳回"),
        ):
            try:
                illegal()
                raise AssertionError("active 条目不允许重复审查")
            except ValueError:
                pass

        # live 放行位可在 active 上收回
        store.set_lesson_live_allowed(lesson_id, allowed=False)
        assert store.get_lesson(lesson_id)["live_allowed"] is False

        # active → retired（原因必填）
        try:
            store.retire_lesson(lesson_id, reason="  ")
            raise AssertionError("空退休原因应抛 ValueError")
        except ValueError:
            pass
        store.retire_lesson(lesson_id, reason="注入后计数未改善")
        retired = store.get_lesson(lesson_id)
        assert retired["status"] == LESSON_STATUS_RETIRED
        assert retired["retire_reason"] == "注入后计数未改善"
        assert retired["retired_at"]

        # retired 不能改 live 放行
        try:
            store.set_lesson_live_allowed(lesson_id, allowed=True)
            raise AssertionError("retired 条目不允许改放行")
        except ValueError:
            pass

        # 驳回路径：draft → rejected（意见必填）
        second = store.create_lesson(
            _lesson(pattern_key="quality/citation_gap/-/accepted_risk_claims"),
        )
        try:
            store.reject_lesson(second, note="")
            raise AssertionError("空审查意见应抛 ValueError")
        except ValueError:
            pass
        store.reject_lesson(second, note="表述过于笼统")
        assert store.get_lesson(second)["status"] == LESSON_STATUS_REJECTED

        # 计数
        assert store.lesson_counts() == {
            LESSON_STATUS_RETIRED: 1,
            LESSON_STATUS_REJECTED: 1,
        }


def test_按模式键去重查询(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        key = "coverage/miss/never_hypothesized/商誉减值"
        store.create_lesson(_lesson(pattern_key=key))
        assert (
            len(store.find_lessons_by_pattern(key)) == 1
        )
        # 状态过滤：draft 存在时视为"未终态"，总结步据此跳过
        assert (
            store.find_lessons_by_pattern(
                key,
                statuses=(LESSON_STATUS_DRAFT, LESSON_STATUS_ACTIVE),
            )
            != []
        )
        assert (
            store.find_lessons_by_pattern("coverage/false_alarm/资金占用")
            == []
        )


def test_retire候选覆写与清除(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        first = store.create_lesson(_lesson())
        second = store.create_lesson(
            _lesson(pattern_key="quality/review_gap/risk_verification/accepted"),
        )
        third = store.create_lesson(
            _lesson(pattern_key="calibration/overprediction/report_generation/x"),
        )
        for lesson_id in (first, second, third):
            store.approve_lesson(lesson_id)

        # 覆写语义：给定集合标 1，其余 active 清 0
        store.mark_retire_candidates([first])
        assert store.get_lesson(first)["retire_candidate"] is True
        assert store.get_lesson(second)["retire_candidate"] is False

        # 计数回落后候选自动清除（覆写而非追加）
        store.mark_retire_candidates([])
        assert store.get_lesson(first)["retire_candidate"] is False

        # 退休时候选位清零；候选标志不作用于非 active 条目
        store.mark_retire_candidates([first, third])
        store.retire_lesson(third, reason="无效教训")
        assert store.get_lesson(third)["retire_candidate"] is False
        assert store.get_lesson(first)["retire_candidate"] is True


def test_lessons_json_往返可序列化(tmp_path: Path) -> None:
    """导出器消费的字段在 JSON 往返后保持类型正确（布尔/列表）。"""
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        lesson_id = store.create_lesson(_lesson(run_kind="live"))
        store.approve_lesson(lesson_id)
        lesson = store.get_lesson(lesson_id)
        encoded = json.dumps(lesson, ensure_ascii=False)
        decoded = json.loads(encoded)
        assert decoded["live_allowed"] is True
        assert decoded["evidence"]["occurrence_count"] == 3


# ---- 总结步（scripts/evolution/summarize.py） ----


def _pattern(
    pattern_key: str,
    *,
    dimension: str = "coverage",
    stage: str = "never_hypothesized",
    run_kind: str = "backtest",
    count: int = 3,
) -> ExperiencePatternRow:
    parts = pattern_key.split("/")
    return ExperiencePatternRow(
        pattern_key=pattern_key,
        dimension=dimension,
        stage=stage,
        run_kind=run_kind,
        occurrence_count=count,
        evidence_task_ids=tuple(f"TASK-{index}" for index in range(count)),
    )


def _seed_patterns(store: EvolutionStore) -> None:
    store.replace_patterns(
        [
            # 负向且可映射：miss → risk_hypothesis
            _pattern("coverage/miss/never_hypothesized/商誉减值"),
            # 负向且可映射：质量缺口 → evidence_tracing（scope 非标签 → 通配）
            _pattern(
                "quality/citation_gap/evidence_tracing/accepted_risk_claims",
                dimension="quality",
                stage="evidence_tracing",
                run_kind="live",
            ),
            # 正向不产教训
            _pattern("coverage/hit/-/商誉减值", stage="-"),
            # 漏报无法定位出口（other）不产教训
            _pattern("coverage/miss/other/资金占用", stage="other"),
        ],
    )


def _fake_drafting(output: str) -> Any:
    calls: list[str] = []

    def _draft(prompt: str) -> str:
        calls.append(prompt)
        return output

    _draft.calls = calls  # type: ignore[attr-defined]
    return _draft


def test_总结步候选筛选规则(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        _seed_patterns(store)
        keys = [pattern["pattern_key"] for pattern in candidate_patterns(store)]
        assert keys == [
            "coverage/miss/never_hypothesized/商誉减值",
            "quality/citation_gap/evidence_tracing/accepted_risk_claims",
        ]

        # 同键存在 draft lesson → 跳过
        store.create_lesson(
            _lesson(pattern_key="coverage/miss/never_hypothesized/商誉减值"),
        )
        assert [
            pattern["pattern_key"] for pattern in candidate_patterns(store)
        ] == ["quality/citation_gap/evidence_tracing/accepted_risk_claims"]

        # rejected 且计数未增长 → 跳过；计数增长 → 翻案
        rejected = store.create_lesson(
            _lesson(pattern_key="quality/citation_gap/evidence_tracing/accepted_risk_claims"),
        )
        store.reject_lesson(rejected, note="表述笼统")
        assert candidate_patterns(store) == []
        store.replace_patterns(
            [
                _pattern(
                    "quality/citation_gap/evidence_tracing/accepted_risk_claims",
                    dimension="quality",
                    stage="evidence_tracing",
                    run_kind="live",
                    count=5,
                ),
            ],
        )
        assert len(candidate_patterns(store)) == 1


def test_总结步起草入库与结构字段派生(tmp_path: Path) -> None:
    output = json.dumps(
        [
            {
                "pattern_key": "coverage/miss/never_hypothesized/商誉减值",
                "statement": "高商誉公司需在宏观阅读时关注减值迹象与业绩承诺到期节奏。",
            },
            {
                "pattern_key": "quality/citation_gap/evidence_tracing/accepted_risk_claims",
                "statement": "已采信风险主张须逐条落到年报原文引用，缺引用不提交。",
            },
            # 幻觉 pattern_key（不在候选集）与空 statement 都必须被忽略
            {
                "pattern_key": "coverage/hit/-/商誉减值",
                "statement": "正向模式不应起草。",
            },
            {
                "pattern_key": "coverage/miss/never_hypothesized/商誉减值",
                "statement": "   ",
            },
        ],
        ensure_ascii=False,
    )
    drafting = _fake_drafting(output)
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        _seed_patterns(store)
        report = draft_lessons(store, drafting=drafting)

        assert len(report["created"]) == 2
        assert report["candidates"] == 2
        assert drafting.calls, "起草器应被调用一次"

        first = store.get_lesson(report["created"][0]["lesson_id"])
        second = store.get_lesson(report["created"][1]["lesson_id"])
        assert first is not None and second is not None
        # 结构字段由代码派生：stage 映射、coverage 取真实标签、质量维度通配
        assert first["stage"] == "risk_hypothesis"
        assert first["tag_key"] == "商誉减值"
        assert first["status"] == LESSON_STATUS_DRAFT
        assert first["run_kind"] == "backtest"
        assert first["live_allowed"] is False
        assert first["evidence"]["occurrence_count"] == 3
        assert second["stage"] == "evidence_tracing"
        assert second["tag_key"] == "*"
        assert second["run_kind"] == "live"
        assert second["live_allowed"] is True

        # 幂等：同证据重复运行不再起草
        again = draft_lessons(store, drafting=drafting)
        assert again["created"] == []


def test_起草prompt包含候选与约束(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        _seed_patterns(store)
        patterns = candidate_patterns(store)
        prompt = build_draft_prompt(patterns)
        assert "coverage/miss/never_hypothesized/商誉减值" in prompt
        assert "60 字" in prompt
        assert "JSON" in prompt


def test_解析容错代码块与杂文本() -> None:
    fenced = "说明文字\n```json\n[{\"pattern_key\": \"k\", \"statement\": \"s\"}]\n```\n尾注"
    assert parse_drafts(fenced) == [{"pattern_key": "k", "statement": "s"}]
    bare = '[{"pattern_key": "k", "statement": "s"}]'
    assert parse_drafts(bare)[0]["statement"] == "s"
    for bad in ("没有数组", "not json [broken"):
        try:
            parse_drafts(bad)
            raise AssertionError("无法解析的输出应抛 ValueError")
        except (ValueError, json.JSONDecodeError):
            pass


# ---- 导出器与指纹（issues/03） ----


def test_导出幂等与退休后集合缩小(tmp_path: Path) -> None:
    database = tmp_path / "evolution.sqlite3"
    output = tmp_path / "lessons.json"
    with EvolutionStore(database) as store:
        first = store.create_lesson(_lesson(run_kind="live"))
        second = store.create_lesson(
            _lesson(
                pattern_key="quality/citation_gap/evidence_tracing/claims",
                stage="evidence_tracing",
                tag_key="*",
            ),
        )
        store.approve_lesson(first)
        store.approve_lesson(second)

        report = export_lessons(evolution_database=database, output_path=output)
        assert report["exported"] == 2
        once = output.read_text(encoding="utf-8")

        # 重复导出字节稳定（内容不含时间戳）
        export_lessons(evolution_database=database, output_path=output)
        assert output.read_text(encoding="utf-8") == once

        payload = json.loads(once)
        assert payload["version"] == 1
        # 排序：evidence_tracing 在 risk_hypothesis 之前
        assert [item["stage"] for item in payload["lessons"]] == [
            "evidence_tracing",
            "risk_hypothesis",
        ]

        # 退休后导出集缩小；draft 条目本来就不导出
        store.retire_lesson(second, reason="注入后未改善")
        export_lessons(evolution_database=database, output_path=output)
        payload = json.loads(output.read_text(encoding="utf-8"))
        assert [item["lesson_id"] for item in payload["lessons"]] == [first]


def test_版本指纹含skill文件与lessons(tmp_path: Path) -> None:
    fake_root = tmp_path / "repo"
    (fake_root / "xunjianagent" / "skills" / "demo" / "references").mkdir(
        parents=True,
    )
    skill_md = fake_root / "xunjianagent" / "skills" / "demo" / "SKILL.md"
    reference_md = (
        fake_root / "xunjianagent" / "skills" / "demo" / "references" / "guide.md"
    )
    skill_md.write_text("skill v1", encoding="utf-8")
    reference_md.write_text("guide v1", encoding="utf-8")

    fingerprint = collect_version_fingerprint(fake_root)
    skill_key = "skill:xunjianagent/skills/demo/SKILL.md"
    reference_key = "skill:xunjianagent/skills/demo/references/guide.md"
    assert skill_key in fingerprint
    assert reference_key in fingerprint
    # lessons.json 不存在时跳过（注入零行为）
    assert "lessons_json" not in fingerprint

    # Skill 内容变化 → 指纹变化
    before = fingerprint[skill_key]
    skill_md.write_text("skill v2", encoding="utf-8")
    assert collect_version_fingerprint(fake_root)[skill_key] != before

    # lessons.json 出现后纳入指纹
    lessons = fake_root / "xunjianagent" / "risk_hypothesis" / "data" / "lessons.json"
    lessons.parent.mkdir(parents=True)
    lessons.write_text("{}", encoding="utf-8")
    assert "lessons_json" in collect_version_fingerprint(fake_root)

    # 真实仓库：全部 5 个 Skill 的 SKILL.md 均已纳入
    real = collect_version_fingerprint(REPO_ROOT)
    assert sum(1 for key in real if key.endswith("/SKILL.md")) >= 5


# ---- 注入装配（issues/04） ----


def _lesson_item(
    lesson_id: int,
    *,
    stage: str = "risk_verification",
    tag_key: str = "*",
    count: int = 3,
    run_kind: str = "live",
    live_allowed: bool = True,
    statement: str | None = None,
) -> dict:
    return {
        "lesson_id": lesson_id,
        "stage": stage,
        "tag_key": tag_key,
        "statement": statement or f"教训 {lesson_id}：补充核查对应科目原文。",
        "occurrence_count": count,
        "run_kind": run_kind,
        "live_allowed": live_allowed,
    }


def _write_lessons(path: Path, items: list[dict]) -> None:
    path.write_text(
        json.dumps({"version": 1, "lessons": items}, ensure_ascii=False),
        encoding="utf-8",
    )


def test_注入文件缺失损坏为零行为(tmp_path: Path) -> None:
    missing = tmp_path / "absent.json"
    assert load_lessons(missing) == []
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert load_lessons(broken) == []
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"version": 1, "lessons": []}), encoding="utf-8")
    assert load_lessons(empty) == []

    result = build_injection(
        stage=INJECTION_STAGE_VERIFICATION,
        lessons_path=missing,
    )
    assert result.block == ""
    assert result.injected == ()


def test_注入筛选阶段标签与来源分档(tmp_path: Path) -> None:
    path = tmp_path / "lessons.json"
    _write_lessons(
        path,
        [
            # 阶段匹配 + 通配 + live 来源 → 注入
            _lesson_item(1),
            # 阶段不匹配 → 排除
            _lesson_item(2, stage="risk_hypothesis"),
            # 精确标签不在任务标签集 → 排除
            _lesson_item(3, tag_key="商誉减值"),
            # 回测来源未放行 → 排除（主线无从区分 run_kind，未放行一律不放行）
            _lesson_item(4, run_kind="backtest", live_allowed=False),
            # 回测来源已放行 → 注入
            _lesson_item(5, run_kind="backtest", live_allowed=True),
            # 精确标签命中任务标签集 → 注入
            _lesson_item(6, tag_key="资金占用"),
        ],
    )
    selected = select_lessons(
        load_lessons(path),
        stage=INJECTION_STAGE_VERIFICATION,
        tag_keys=frozenset({"资金占用"}),
    )
    assert [item["lesson_id"] for item in selected] == [1, 5, 6]


def test_注入上限条数与字数截断(tmp_path: Path) -> None:
    path = tmp_path / "lessons.json"
    # 8 条同阶段条目：条数上限 5，按计数降序取前 5
    items = [
        _lesson_item(index, count=10 - index)
        for index in range(1, 9)
    ]
    _write_lessons(path, items)
    result = build_injection(
        stage=INJECTION_STAGE_VERIFICATION,
        lessons_path=path,
    )
    assert [item["lesson_id"] for item in result.injected] == [1, 2, 3, 4, 5]
    assert "教训 1" in result.block
    assert "教训 6" not in result.block

    # 单条超长（>2000 字）→ 首条即超限，整体不注入（条目完整优先）
    huge = tmp_path / "huge.json"
    _write_lessons(
        huge,
        [_lesson_item(1, statement="长" * 2100)],
    )
    huge_result = build_injection(
        stage=INJECTION_STAGE_VERIFICATION,
        lessons_path=huge,
    )
    assert huge_result.block == ""
    assert huge_result.injected == ()


def test_注入块为只读参考段且清单一致(tmp_path: Path) -> None:
    path = tmp_path / "lessons.json"
    _write_lessons(
        path,
        [
            _lesson_item(7, tag_key="商誉减值", count=9),
            _lesson_item(8, tag_key="*", count=4),
        ],
    )
    result = build_injection(
        stage=INJECTION_STAGE_VERIFICATION,
        tag_keys=frozenset({"商誉减值"}),
        lessons_path=path,
    )
    assert result.block.startswith("【历史研判经验（只读参考）】")
    assert "目录「商誉减值」" in result.block
    assert "通用" in result.block
    assert len(result.injected) == 2
    # 清单表述截断到 120 字符
    assert all(
        len(item["statement"]) <= 120 for item in result.injected
    )


# ---- 生命周期：retire 候选判定（issues/06） ----


def test_retire候选判定与清除(tmp_path: Path) -> None:
    database = tmp_path / "evolution.sqlite3"
    key_stale = "coverage/miss/never_hypothesized/商誉减值"
    key_fresh = "coverage/miss/never_hypothesized/资金占用"
    with EvolutionStore(database) as store:
        # 两条 active lesson，批准基准计数均为 3
        stale = store.create_lesson(_lesson(pattern_key=key_stale))
        fresh = store.create_lesson(
            _lesson(pattern_key=key_fresh, tag_key="资金占用"),
        )
        store.approve_lesson(stale)
        store.approve_lesson(fresh)

        # 教训未起效：计数增长 ≥2 → 候选；增长 1 → 不候选
        store.replace_patterns(
            [
                _pattern(key_stale, count=5),
                _pattern(key_fresh, count=4),
            ],
        )
        assert evaluate_lesson_retire_candidates(store) == [stale]
        assert store.get_lesson(stale)["retire_candidate"] is True
        assert store.get_lesson(fresh)["retire_candidate"] is False

        # 教训起效：计数回落 → 候选自动清除（覆写语义）
        store.replace_patterns([_pattern(key_stale, count=4)])
        assert evaluate_lesson_retire_candidates(store) == []
        assert store.get_lesson(stale)["retire_candidate"] is False

        # 模式消失（聚合覆写后不存在）视为计数 0，同样清除
        store.replace_patterns([_pattern(key_stale, count=5)])
        evaluate_lesson_retire_candidates(store)
        store.replace_patterns([])
        assert evaluate_lesson_retire_candidates(store) == []


def test_聚合报告含retire候选计数(tmp_path: Path) -> None:
    database = tmp_path / "evolution.sqlite3"
    with EvolutionStore(database) as store:
        lesson = store.create_lesson(_lesson())
        store.approve_lesson(lesson)
        store.replace_patterns(
            [_pattern("coverage/miss/never_hypothesized/商誉减值", count=6)],
        )
        # 直接评估：计数增长 3 ≥ 阈值 → 候选 1 条
        assert evaluate_lesson_retire_candidates(store) == [lesson]

    # run_aggregation 全量重算后同样输出候选计数字段（空库无过程数据，
    # 模式被覆写清空 → 计数归零 → 候选清除，字段恒存在）
    report = run_aggregation(evolution_database=database)
    assert "lesson_retire_candidates" in report
    assert report["lesson_retire_candidates"] == 0
