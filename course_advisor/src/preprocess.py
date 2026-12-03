"""数据预处理与录入校验：课程/教师字段清洗、默认章节生成、特征表构建。

模拟数据生成后、管理端录入课程前都会经过这里，保证进入数据库的数据
取值合法、标签统一，避免后续算法因脏数据出错。
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import pandas as pd

import config
from src import data_utils


class ValidationError(ValueError):
    """课程/教师录入校验失败。"""


MODULE_TEMPLATES = {
    "编程开发": [
        "开发环境与工具链",
        "语言基础与编码规范",
        "核心语法与数据结构",
        "面向对象与模块化设计",
        "数据库与接口开发",
        "综合项目实战",
        "测试、调试与部署",
        "课程总结与项目答辩",
    ],
    "人工智能": [
        "课程导论与应用场景",
        "数学基础与数据准备",
        "经典模型与算法原理",
        "模型训练与调参",
        "典型任务实战",
        "综合项目设计",
        "结果分析与改进",
        "复习与项目答辩",
    ],
    "数据分析": [
        "数据分析流程与工具",
        "数据清洗与预处理",
        "描述统计与探索分析",
        "可视化与报告表达",
        "常用模型与特征工程",
        "业务案例实战",
        "综合项目设计",
        "复习与成果展示",
    ],
    "网络与安全": [
        "网络体系与协议基础",
        "核心机制与常见攻击面",
        "安全工具与实验环境",
        "典型攻防案例分析",
        "防护策略与工程实践",
        "综合实验设计",
        "结果分析与加固",
        "复习与实验答辩",
    ],
    "数学理论": [
        "基本概念与符号体系",
        "核心定理与推导",
        "典型方法与计算技巧",
        "例题精讲与习题课",
        "建模与近似方法",
        "综合应用案例",
        "拓展专题",
        "复习与考核",
    ],
    "产品设计": [
        "用户与场景分析",
        "需求梳理与优先级",
        "交互流程与原型",
        "视觉与信息设计",
        "可用性测试",
        "综合项目设计",
        "方案迭代与评审",
        "成果展示与复盘",
    ],
    "经济管理": [
        "基本概念与理论框架",
        "市场与组织分析",
        "核心模型与案例",
        "数据与决策方法",
        "商业实践案例",
        "综合项目设计",
        "成果汇报与互评",
        "复习与考核",
    ],
    "人文社科": [
        "课程导论与问题意识",
        "核心概念与思想脉络",
        "经典文本研读",
        "历史语境与案例分析",
        "研究方法与写作",
        "专题讨论与展示",
        "论文修改与互评",
        "复习与总结",
    ],
}


def normalize_tags(tags: Iterable[Any] | None) -> list[str]:
    cleaned: list[str] = []
    for tag in tags or []:
        text = str(tag).strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return cleaned


def validate_teacher_payload(payload: dict) -> dict:
    name = str(payload.get("name", "")).strip()
    if not (1 <= len(name) <= 20):
        raise ValidationError("教师姓名需为 1~20 个字符")
    title = str(payload.get("title", "讲师")).strip() or "讲师"
    if title not in config.TEACHER_TITLES:
        raise ValidationError("教师职称需为教授、副教授或讲师")
    rating = data_utils.to_float(payload.get("rating"), 4.0)
    if not (0.0 <= rating <= 5.0):
        raise ValidationError("教师评分需在 0~5 之间")
    rating_count = data_utils.to_int(payload.get("rating_count"), 0)
    if rating_count < 0:
        raise ValidationError("评价人数不能为负数")
    return {
        "name": name,
        "title": title,
        "style_tags": normalize_tags(payload.get("style_tags"))[:5],
        "rating": round(rating, 2),
        "rating_count": rating_count,
        "intro": str(payload.get("intro", "")).strip()[:300],
    }


def validate_modules(modules: Iterable[dict]) -> list[dict]:
    cleaned: list[dict] = []
    for index, module in enumerate(modules, start=1):
        title = str(module.get("title", "")).strip()
        if not title:
            raise ValidationError(f"第 {index} 个模块缺少标题")
        hours = data_utils.to_float(module.get("hours"), 0.0)
        if hours <= 0 or hours > 40:
            raise ValidationError(f"第 {index} 个模块学时需在 0~40 之间")
        cleaned.append(
            {
                "seq": index,
                "title": title[:40],
                "hours": round(hours, 2),
                "kp_tags": normalize_tags(module.get("kp_tags"))[:6],
            }
        )
    if not cleaned:
        raise ValidationError("课程至少需要 1 个模块")
    return cleaned


def generate_default_modules(
    course_name: str, direction: str, total_hours: float, module_count: int | None = 8
) -> list[dict]:
    """按方向模板生成章节目录，用于管理端快速录入。"""
    count = int(module_count or config.MODULES_PER_COURSE)
    count = max(3, min(16, count))
    templates = MODULE_TEMPLATES.get(direction, MODULE_TEMPLATES["人文社科"])
    topics = config.DIRECTION_TOPIC_TAGS.get(direction, [])
    per_hours = round(float(total_hours) / count, 2)
    modules: list[dict] = []
    for index in range(count):
        title = templates[index % len(templates)]
        kp = [direction] + topics[index % len(topics) : index % len(topics) + 2]
        modules.append(
            {
                "seq": index + 1,
                "title": f"第{index + 1}章 {title}",
                "hours": per_hours,
                "kp_tags": normalize_tags(kp),
            }
        )
    # 把舍入误差补到最后一个模块，保证总学时一致
    difference = round(float(total_hours) - sum(item["hours"] for item in modules), 2)
    modules[-1]["hours"] = round(modules[-1]["hours"] + difference, 2)
    return modules


def validate_course_payload(
    payload: dict,
    teacher_ids: set[int] | None = None,
    existing_names: set[str] | None = None,
) -> dict:
    name = str(payload.get("name", "")).strip()
    if not (2 <= len(name) <= 40):
        raise ValidationError("课程名称需为 2~40 个字符")
    if existing_names and name in existing_names:
        raise ValidationError("已存在同名课程，请换一个名称")

    direction = str(payload.get("direction", "")).strip()
    if direction not in config.DIRECTIONS:
        raise ValidationError("请选择有效的课程方向")

    format_name = str(payload.get("format", "混合式")).strip()
    if format_name not in config.FORMATS:
        raise ValidationError("请选择有效的上课形式")
    assessment = str(payload.get("assessment", "课程项目")).strip()
    if assessment not in config.ASSESSMENTS:
        raise ValidationError("请选择有效的考核方式")

    difficulty = data_utils.to_int(payload.get("difficulty"), 3)
    if not (1 <= difficulty <= 5):
        raise ValidationError("课程难度需在 1~5 之间")

    weekly_hours = data_utils.to_float(payload.get("weekly_hours"), 4.0)
    if not (0.5 <= weekly_hours <= 12.0):
        raise ValidationError("每周学时需在 0.5~12 小时之间")

    weeks = data_utils.to_int(payload.get("weeks"), 0)
    if weeks <= 0:
        weeks = max(6, int(math.ceil(32.0 / max(weekly_hours, 0.5))))
    if not (4 <= weeks <= 24):
        raise ValidationError("课程周数需在 4~24 周之间")

    total_hours = data_utils.to_float(payload.get("total_hours"), 0.0)
    if total_hours <= 0:
        total_hours = round(weekly_hours * weeks, 2)
    if not (4.0 <= total_hours <= 160.0):
        raise ValidationError("课程总学时需在 4~160 小时之间")

    capacity = data_utils.to_int(payload.get("capacity"), 50)
    if not (5 <= capacity <= 500):
        raise ValidationError("课程容量需在 5~500 人之间")

    teacher_id = payload.get("teacher_id")
    if teacher_id in ("", None):
        teacher_id = None
    else:
        teacher_id = data_utils.to_int(teacher_id, 0)
        if teacher_ids is not None and teacher_id not in teacher_ids:
            raise ValidationError("所选教师不存在")

    tags = normalize_tags(payload.get("tags"))
    if not tags:
        tags = [direction] + config.DIRECTION_TOPIC_TAGS.get(direction, [])[:2]
    if len(tags) > 8:
        tags = tags[:8]

    prereq = normalize_tags(payload.get("prereq"))
    invalid_prereq = [
        item for item in prereq if item not in config.COMPLETED_COURSE_OPTIONS
    ]
    if invalid_prereq:
        raise ValidationError("先修课程只能从已修课程选项中选择")

    intro = str(payload.get("intro", "")).strip()
    if len(intro) < 10:
        intro = (
            f"{name}是面向{config.GRADES[1]}及以上学生的{direction}方向选修课，"
            f"通过{format_name}方式组织教学，注重{assessment}与过程反馈。"
        )
    return {
        "name": name,
        "direction": direction,
        "tags": tags,
        "difficulty": difficulty,
        "total_hours": round(total_hours, 2),
        "weekly_hours": round(weekly_hours, 2),
        "weeks": weeks,
        "format": format_name,
        "assessment": assessment,
        "capacity": capacity,
        "teacher_id": teacher_id,
        "intro": intro[:400],
        "prereq": prereq,
    }


def build_feature_frame(courses: list[dict], teachers: list[dict] | None = None) -> pd.DataFrame:
    """构建课程特征表，供导出、检查与可视化使用。"""
    teacher_map = {int(item["teacher_id"]): item for item in (teachers or [])}
    rows: list[dict] = []
    for course in courses:
        teacher = teacher_map.get(int(course.get("teacher_id") or 0), {})
        rows.append(
            {
                "course_id": int(course["course_id"]),
                "name": course.get("name", ""),
                "direction": course.get("direction", ""),
                "difficulty": int(course.get("difficulty", 3)),
                "total_hours": data_utils.to_float(course.get("total_hours"), 0.0),
                "weekly_hours": data_utils.to_float(course.get("weekly_hours"), 0.0),
                "weeks": int(course.get("weeks", 12)),
                "format": course.get("format", ""),
                "assessment": course.get("assessment", ""),
                "tags": "、".join(course.get("tags") or []),
                "teacher": course.get("teacher_name") or teacher.get("name", ""),
                "teacher_rating": data_utils.to_float(
                    course.get("teacher_rating") or teacher.get("rating"), 0.0
                ),
                "capacity": int(course.get("capacity", 50)),
                "prereq": "、".join(course.get("prereq") or []),
            }
        )
    return pd.DataFrame(rows)


def check_dataset(frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """数据集完整性检查，返回规模与问题列表。"""
    issues: list[str] = []
    counts = {name: int(len(frame)) for name, frame in frames.items()}

    courses = frames.get("courses")
    if courses is not None and not courses.empty:
        duplicate_names = courses[courses.duplicated("name", keep=False)]
        if not duplicate_names.empty:
            issues.append(f"存在 {len(duplicate_names)} 行重复课程名称")
        invalid_direction = courses[~courses["direction"].isin(config.DIRECTIONS)]
        if not invalid_direction.empty:
            issues.append(f"存在 {len(invalid_direction)} 门课程方向非法")
        invalid_difficulty = courses[
            ~courses["difficulty"].between(1, 5)
        ]
        if not invalid_difficulty.empty:
            issues.append(f"存在 {len(invalid_difficulty)} 门课程难度越界")

    modules = frames.get("course_modules")
    if modules is not None and not modules.empty:
        missing = set(courses["course_id"]) - set(modules["course_id"]) if courses is not None else set()
        if missing:
            issues.append(f"{len(missing)} 门课程缺少章节")

    enrollments = frames.get("enrollments")
    if enrollments is not None and not enrollments.empty:
        invalid_status = enrollments[
            ~enrollments["status"].isin(["active", "completed", "dropped"])
        ]
        if not invalid_status.empty:
            issues.append(f"存在 {len(invalid_status)} 条非法选课状态")

    return {"counts": counts, "issues": issues}
