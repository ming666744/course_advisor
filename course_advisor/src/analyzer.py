"""学习状态分析：进度偏差、成绩趋势、时间投入比、活跃度、状态分与四级分级。

对应报告 4.5：
    S = 100 * (0.35P + 0.30Q + 0.20T + 0.15E) - penalty
    P = clip(0.5 + pace, 0, 1)，Q = clip(avg/100, 0, 1)
    T = clip(1.5 - time_ratio, 0, 1)，E = clip(周活跃天数/7, 0, 1)
成绩趋势斜率小于 -5 时额外扣 5 分。另提供可选的 BKT 知识点掌握度估计。
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np

import config
from src import data_utils, planner


def bkt_update(
    mastery: float,
    correct: bool,
    transfer: float = config.BKT_TRANSFER,
    guess: float = config.BKT_GUESS,
    slip: float = config.BKT_SLIP,
) -> float:
    """一次贝叶斯知识追踪更新：先学习转移，再按答题结果做后验修正。"""
    learned = mastery + (1.0 - mastery) * transfer
    if correct:
        numerator = learned * (1.0 - slip)
        denominator = numerator + (1.0 - learned) * guess
    else:
        numerator = learned * slip
        denominator = numerator + (1.0 - learned) * (1.0 - guess)
    if denominator <= 1e-9:
        return learned
    return float(np.clip(numerator / denominator, 0.0, 1.0))


def estimate_knowledge_mastery(
    progress: list[dict], modules: list[dict]
) -> dict[str, float]:
    """按知识点聚合测验记录：数据充足用 BKT，不足退化为均值/先验混合。"""
    module_by_seq = {int(module["seq"]): module for module in modules}
    observations: dict[str, list[float]] = {}
    for record in progress:
        quiz = record.get("quiz")
        if quiz is None or not record.get("completed"):
            continue
        module = module_by_seq.get(int(record.get("module_seq", 0)))
        if not module:
            continue
        for tag in module.get("kp_tags") or []:
            observations.setdefault(tag, []).append(float(quiz))

    mastery: dict[str, float] = {}
    for tag, scores in observations.items():
        if len(scores) >= 2:
            value = config.BKT_PRIOR
            for score in scores:
                value = bkt_update(value, score >= config.PASS_SCORE)
        else:
            value = config.BKT_PRIOR * 0.4 + (float(np.mean(scores)) / 100.0) * 0.6
        mastery[tag] = round(float(np.clip(value, 0.0, 1.0)), 3)
    return dict(sorted(mastery.items(), key=lambda item: item[1]))


def level_for_score(score: float) -> str:
    for level in config.LEVEL_ORDER:
        if score >= config.LEVEL_META[level]["threshold"]:
            return level
    return "预警"


def level_meta(level: str) -> dict:
    return dict(config.LEVEL_META.get(level, config.LEVEL_META["预警"]))


def _planned_hours(plan: dict | None, modules: list[dict], done_set: set[int]) -> float:
    schedule = (plan or {}).get("schedule", [])
    if schedule:
        week_count = max(1, min(len(schedule), len(done_set) or 1))
        return sum(
            data_utils.to_float(week.get("hours"), 0.0)
            for week in schedule[:week_count]
        )
    return sum(
        data_utils.to_float(module.get("hours"), 0.0)
        for module in modules
        if int(module.get("seq", 0)) in done_set
    )


def _weak_points(
    progress: list[dict],
    modules: list[dict],
    mastery: dict[str, float],
    time_ratio: float,
) -> list[str]:
    module_by_seq = {int(module["seq"]): module for module in modules}
    points: list[str] = []
    for record in sorted(
        [item for item in progress if item.get("quiz") is not None],
        key=lambda item: float(item.get("quiz") or 0.0),
    ):
        if float(record["quiz"]) >= config.PASS_SCORE:
            continue
        module = module_by_seq.get(int(record.get("module_seq", 0)))
        title = module.get("title", "") if module else ""
        points.append(
            "模块 %s%s 测验 %.0f 分"
            % (
                record.get("module_seq"),
                f"（{title}）" if title else "",
                float(record["quiz"]),
            )
        )
        if len(points) >= 3:
            break
    for tag, value in list(mastery.items()):
        if value < 0.45:
            points.append("知识点“%s”掌握度约 %d%%" % (tag, round(value * 100)))
        if len(points) >= 5:
            break
    if time_ratio > 1.3:
        points.append("投入时间明显高于计划，学习效率有待提升")
    return points[:5]


def analyze(
    enrollment: dict,
    course: dict,
    progress: list[dict],
    plan: dict | None,
    modules: list[dict] | None = None,
    today: date | None = None,
) -> dict:
    """计算一次完整的学习状态报告。"""
    modules = modules or []
    today = today or date.today()
    start_date = data_utils.to_date(enrollment.get("start_date"))
    elapsed_days = max(1, (today - start_date).days)

    weeks = max(1, int(course.get("weeks") or enrollment.get("weeks") or 12))
    duration_days = max(1, weeks * 7)
    expected_progress = min(1.0, elapsed_days / duration_days)

    plan_seqs: set[int] = set()
    for week in (plan or {}).get("schedule", []):
        for item in week.get("modules", []):
            plan_seqs.add(int(item["seq"]))
    total_modules = len(modules) or len(plan_seqs)
    done_set = {
        int(record["module_seq"]) for record in progress if record.get("completed")
    }
    done_modules = len(done_set)
    progress_ratio = done_modules / total_modules if total_modules else 0.0
    pace = progress_ratio - expected_progress

    quiz_scores = [
        float(record["quiz"])
        for record in progress
        if record.get("quiz") is not None
    ]
    avg_score = float(np.mean(quiz_scores)) if quiz_scores else config.DEFAULT_AVG_SCORE
    trend = 0.0
    if len(quiz_scores) >= config.TREND_WINDOW:
        recent = np.array(quiz_scores[-config.TREND_WINDOW :], dtype=float)
        trend = float(np.polyfit(range(len(recent)), recent, 1)[0])

    actual_hours = sum(
        data_utils.to_float(record.get("hours"), 0.0) for record in progress
    )
    planned_hours = _planned_hours(plan, modules, done_set)
    if planned_hours > 1e-6:
        time_ratio = actual_hours / planned_hours
    else:
        time_ratio = 1.0 if actual_hours <= 1e-6 else 1.5

    active_dates = {
        data_utils.to_date(record.get("created_at")) for record in progress
    }
    active_days = len(active_dates)
    engagement = data_utils.clamp(
        active_days / elapsed_days * config.ENGAGEMENT_WINDOW_DAYS, 0.0, 1.0
    )

    self_difficulties = [
        int(record["self_difficulty"])
        for record in progress
        if record.get("self_difficulty") is not None
    ]
    self_difficulty_avg = (
        float(np.mean(self_difficulties)) if self_difficulties else None
    )
    difficulty_gap = (
        (self_difficulty_avg - float(course.get("difficulty", 3)))
        if self_difficulty_avg is not None
        else 0.0
    )

    progress_component = data_utils.clamp(0.5 + pace, 0.0, 1.0)
    quality_component = data_utils.clamp(avg_score / 100.0, 0.0, 1.0)
    time_component = data_utils.clamp(1.5 - time_ratio, 0.0, 1.0)
    engagement_component = data_utils.clamp(engagement, 0.0, 1.0)

    raw_score = 100.0 * (
        config.STATE_WEIGHTS["progress"] * progress_component
        + config.STATE_WEIGHTS["quality"] * quality_component
        + config.STATE_WEIGHTS["time"] * time_component
        + config.STATE_WEIGHTS["engagement"] * engagement_component
    )
    penalty = config.TREND_PENALTY if trend < config.TREND_DROP_THRESHOLD else 0.0
    state_score = round(float(np.clip(raw_score - penalty, 0.0, 100.0)), 1)
    level = level_for_score(state_score)

    mastery = estimate_knowledge_mastery(progress, modules)
    next_item = planner.next_module(plan, modules, done_set)
    quiz_series = [
        {
            "date": str(record.get("created_at", ""))[:10],
            "score": round(float(record["quiz"]), 1),
        }
        for record in progress
        if record.get("quiz") is not None
    ]

    report = {
        "enrollment_id": int(enrollment.get("enrollment_id", 0)),
        "course_id": int(course.get("course_id", 0)),
        "course_name": course.get("name", ""),
        "weeks": weeks,
        "elapsed_days": elapsed_days,
        "duration_days": duration_days,
        "progress": round(progress_ratio, 3),
        "done_modules": done_modules,
        "total_modules": total_modules,
        "expected_progress": round(expected_progress, 3),
        "pace": round(pace, 3),
        "avg_score": round(avg_score, 1),
        "quiz_count": len(quiz_scores),
        "trend": round(trend, 2),
        "actual_hours": round(actual_hours, 1),
        "planned_hours": round(planned_hours, 1),
        "time_ratio": round(time_ratio, 2),
        "active_days": active_days,
        "engagement": round(engagement, 3),
        "self_difficulty_avg": (
            round(self_difficulty_avg, 2)
            if self_difficulty_avg is not None
            else None
        ),
        "difficulty_gap": round(difficulty_gap, 2),
        "components": {
            "progress": round(progress_component, 3),
            "quality": round(quality_component, 3),
            "time": round(time_component, 3),
            "engagement": round(engagement_component, 3),
        },
        "penalty": penalty,
        "state_score": state_score,
        "level": level,
        "level_color": config.LEVEL_META[level]["color"],
        "level_advice": config.LEVEL_META[level]["advice"],
        "weak_points": _weak_points(progress, modules, mastery, time_ratio),
        "knowledge_mastery": mastery,
        "next_module": (
            {
                "seq": int(next_item["seq"]),
                "title": next_item.get("title", ""),
                "hours": data_utils.to_float(next_item.get("hours"), 0.0),
            }
            if next_item
            else None
        ),
        "quiz_series": quiz_series,
    }
    return report


def overall_level(reports: list[dict]) -> dict:
    """多门课程的综合状态：按进度加权平均状态分。"""
    if not reports:
        return {
            "state_score": 0.0,
            "level": "预警",
            "course_count": 0,
            "level_color": config.LEVEL_META["预警"]["color"],
        }
    weights = [max(0.05, data_utils.to_float(report.get("progress"), 0.0)) for report in reports]
    total_weight = sum(weights)
    score = sum(
        data_utils.to_float(report.get("state_score"), 0.0) * weight
        for report, weight in zip(reports, weights)
    ) / total_weight
    score = round(score, 1)
    level = level_for_score(score)
    return {
        "state_score": score,
        "level": level,
        "course_count": len(reports),
        "level_color": config.LEVEL_META[level]["color"],
    }
