"""18 题问卷的结构定义、默认答案与提交校验。

字段命名与报告 3.6.1 一致：
    base / math / coding / autonomy / extraversion / planning / resilience / teamwork
分别对应 Q4~Q7 与 Q12~Q15 的星级评分；其余字段对应单选、多选与数值题。
"""

from __future__ import annotations

from typing import Any

import config
from src.data_utils import to_float

# 8 道星级题：field 为内部字段名，no 为问卷题号
STAR_QUESTIONS: list[dict] = [
    {
        "field": "base",
        "no": 4,
        "title": "你对自己当前的专业基础如何评价？",
        "low": "基础薄弱",
        "high": "基础扎实",
    },
    {
        "field": "math",
        "no": 5,
        "title": "你的数学基础如何？",
        "low": "比较吃力",
        "high": "非常扎实",
    },
    {
        "field": "coding",
        "no": 6,
        "title": "你的编程基础如何？",
        "low": "没有写过代码",
        "high": "能独立完成项目",
    },
    {
        "field": "autonomy",
        "no": 7,
        "title": "你独立制定并执行学习计划的能力如何？",
        "low": "很少做计划",
        "high": "计划执行力强",
    },
    {
        "field": "extraversion",
        "no": 12,
        "title": "你更偏内向还是外向？",
        "low": "非常内向",
        "high": "非常外向",
    },
    {
        "field": "planning",
        "no": 13,
        "title": "你做事是否有计划？",
        "low": "比较随性",
        "high": "凡事有计划",
    },
    {
        "field": "resilience",
        "no": 14,
        "title": "面对压力时的自我调节能力如何？",
        "low": "容易焦虑",
        "high": "调节能力强",
    },
    {
        "field": "teamwork",
        "no": 15,
        "title": "你更喜欢独立学习还是小组协作？",
        "low": "偏好独立",
        "high": "偏好协作",
    },
]

STAR_FIELDS = [item["field"] for item in STAR_QUESTIONS]
STAR_META = {item["field"]: item for item in STAR_QUESTIONS}

QUESTION_TITLES = {
    "major": "1. 你是文科生还是理科生？",
    "grade": "2. 你目前所在年级？",
    "completed": "3. 已修过哪些相关课程？（可多选）",
    "base": "4. 你对自己当前的专业基础如何评价？",
    "math": "5. 你的数学基础如何？",
    "coding": "6. 你的编程基础如何？",
    "autonomy": "7. 你独立制定并执行学习计划的能力如何？",
    "weekly_hours": "8. 你每周可用于该课程的学习时间（1~20 小时）？",
    "likes": "9. 你更喜欢哪些方向的课程？（可多选）",
    "dislikes": "10. 你不希望选择哪些方向的课程？（可多选）",
    "skills": "11. 你希望提升哪些能力？（可多选）",
    "extraversion": "12. 你更偏内向还是外向？",
    "planning": "13. 你做事是否有计划？",
    "resilience": "14. 面对压力时的自我调节能力？",
    "teamwork": "15. 你更喜欢独立学习还是小组协作？",
    "format": "16. 你更喜欢哪种上课方式？",
    "assessment": "17. 你更喜欢哪种考核方式？",
    "study_time": "18. 你通常什么时间学习？",
}

MULTI_OPTIONS = {
    "completed": config.COMPLETED_COURSE_OPTIONS,
    "likes": config.DIRECTIONS,
    "dislikes": config.DIRECTIONS,
    "skills": config.SKILLS,
}

SINGLE_OPTIONS = {
    "major": config.MAJORS,
    "grade": config.GRADES,
    "format": config.FORMATS,
    "assessment": config.ASSESSMENTS,
    "study_time": config.STUDY_TIMES,
}


class QuestionnaireError(ValueError):
    """问卷校验错误；field 便于界面定位到具体题目。"""

    def __init__(self, message: str, field: str | None = None):
        super().__init__(message)
        self.message = message
        self.field = field


def default_answers() -> dict:
    """新用户打开问卷时的合理默认值（仍要求显式填写星级题）。"""
    return {
        "major": "理科",
        "grade": "大二",
        "completed": ["高数", "大学英语"],
        "base": None,
        "math": None,
        "coding": None,
        "autonomy": None,
        "weekly_hours": 6.0,
        "likes": ["人工智能", "编程开发"],
        "dislikes": [],
        "skills": ["编程实现", "算法与数学"],
        "extraversion": None,
        "planning": None,
        "resilience": None,
        "teamwork": None,
        "format": "项目实践",
        "assessment": "课程项目",
        "study_time": "晚上",
    }


def _as_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw] if raw.strip() else []
    if isinstance(raw, (list, tuple, set)):
        return [str(item).strip() for item in raw if str(item).strip()]
    return []


def validate_answers(raw: dict | None) -> dict:
    """校验并归一化问卷答案，返回可直接入库与计分的干净字典。"""
    if not isinstance(raw, dict):
        raise QuestionnaireError("问卷答案格式不正确")

    answers: dict[str, Any] = {}

    major = str(raw.get("major", "")).strip()
    if major not in config.MAJORS:
        raise QuestionnaireError("第 1 题请选择文科或理科", "major")
    answers["major"] = major

    grade = str(raw.get("grade", "")).strip()
    if grade not in config.GRADES:
        raise QuestionnaireError("第 2 题请选择当前年级", "grade")
    answers["grade"] = grade

    completed = _as_list(raw.get("completed"))
    invalid = [item for item in completed if item not in config.COMPLETED_COURSE_OPTIONS]
    if invalid:
        raise QuestionnaireError("第 3 题包含无效的已修课程选项", "completed")
    answers["completed"] = list(dict.fromkeys(completed))

    for field in STAR_FIELDS:
        meta = STAR_META[field]
        value = raw.get(field)
        if value is None or value == "":
            raise QuestionnaireError(
                f"请为第 {meta['no']} 题选择 1~5 星", field
            )
        try:
            score = int(float(value))
        except (TypeError, ValueError) as exc:
            raise QuestionnaireError(
                f"请为第 {meta['no']} 题选择 1~5 星", field
            ) from exc
        if score < 1 or score > 5:
            raise QuestionnaireError(
                f"请为第 {meta['no']} 题选择 1~5 星", field
            )
        answers[field] = score

    weekly = to_float(raw.get("weekly_hours"), -1.0)
    if weekly < config.MIN_WEEKLY_HOURS or weekly > config.MAX_WEEKLY_HOURS:
        raise QuestionnaireError("第 8 题每周学习时间需在 1~20 小时之间", "weekly_hours")
    answers["weekly_hours"] = weekly

    likes = _as_list(raw.get("likes"))
    if not likes:
        raise QuestionnaireError("第 9 题请至少选择一个喜欢的课程方向", "likes")
    if any(item not in config.DIRECTIONS for item in likes):
        raise QuestionnaireError("第 9 题包含无效的课程方向", "likes")
    answers["likes"] = list(dict.fromkeys(likes))

    dislikes = _as_list(raw.get("dislikes"))
    if any(item not in config.DIRECTIONS for item in dislikes):
        raise QuestionnaireError("第 10 题包含无效的课程方向", "dislikes")
    answers["dislikes"] = list(dict.fromkeys(dislikes))

    skills = _as_list(raw.get("skills"))
    if any(item not in config.SKILLS for item in skills):
        raise QuestionnaireError("第 11 题包含无效的能力选项", "skills")
    answers["skills"] = list(dict.fromkeys(skills))

    for field, question_no, options in (
        ("format", 16, config.FORMATS),
        ("assessment", 17, config.ASSESSMENTS),
        ("study_time", 18, config.STUDY_TIMES),
    ):
        value = str(raw.get(field, "")).strip()
        if value not in options:
            raise QuestionnaireError(f"第 {question_no} 题请选择一个有效选项", field)
        answers[field] = value

    return answers


def is_complete(raw: dict | None) -> bool:
    try:
        validate_answers(raw)
        return True
    except QuestionnaireError:
        return False
