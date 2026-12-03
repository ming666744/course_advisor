"""全模拟数据生成：教师、课程、章节、用户、问卷、选课、进度与计划。

所有随机过程使用固定种子，并以固定基准日期（config.DATA_REFERENCE_DATE）推算
选课时间与进度日期，保证同一份代码重复运行得到完全一致的数据。
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

import config
from src import data_utils, db, planner, profile
from src.preprocess import MODULE_TEMPLATES, generate_default_modules

TEACHER_NAMES = [
    "陈立群",
    "王慧敏",
    "李国栋",
    "张雅琴",
    "刘志远",
    "赵晓峰",
    "周敏华",
    "吴天成",
    "徐静怡",
    "孙浩然",
    "马文博",
    "朱丽娜",
    "胡建国",
    "郭晓雨",
    "何俊杰",
    "高海燕",
    "林志强",
    "罗雪梅",
    "郑凯文",
    "梁文静",
    "谢东升",
    "宋佳琪",
    "唐国华",
    "韩雪松",
    "冯晓明",
    "曹文慧",
    "彭子轩",
    "董雅静",
    "袁宏伟",
    "蒋思远",
]

TEACHER_AREAS = [
    "人工智能",
    "数据分析",
    "软件工程",
    "网络安全",
    "应用数学",
    "交互设计",
    "经济管理",
    "人文社科",
]

COURSE_NAMES = {
    "编程开发": [
        "Python 程序设计基础",
        "Java 面向对象编程",
        "C++ 程序设计进阶",
        "Web 前端开发实战",
        "数据结构与算法实践",
        "数据库原理与应用",
        "软件工程与团队协作",
        "移动应用开发入门",
    ],
    "人工智能": [
        "机器学习入门（项目实践）",
        "深度学习与神经网络",
        "自然语言处理基础",
        "计算机视觉导论",
        "强化学习初步",
        "人工智能伦理与社会",
        "智能推荐系统",
        "大模型应用开发",
    ],
    "数据分析": [
        "Python 数据分析",
        "数据可视化与故事讲述",
        "统计学基础与应用",
        "数据挖掘与特征工程",
        "时间序列分析",
        "商业数据分析实战",
        "数据清洗与预处理",
        "A/B 测试与实验设计",
    ],
    "网络与安全": [
        "计算机网络原理",
        "网络安全基础",
        "密码学入门",
        "Web 安全攻防实践",
        "操作系统与系统编程",
        "云计算与虚拟化",
        "物联网技术导论",
    ],
    "数学理论": [
        "高等数学（下）",
        "线性代数与矩阵计算",
        "概率论与数理统计",
        "离散数学",
        "数值计算方法",
        "最优化方法",
        "数学建模竞赛实训",
    ],
    "产品设计": [
        "用户体验设计基础",
        "交互设计与原型制作",
        "产品经理入门",
        "服务设计与创新",
        "设计思维工作坊",
        "用户研究方法",
        "信息可视化设计",
    ],
    "经济管理": [
        "微观经济学",
        "管理学原理",
        "创新创业基础",
        "市场营销学",
        "金融学导论",
        "项目管理实务",
        "电子商务与数字经济",
    ],
    "人文社科": [
        "中国传统文化概论",
        "西方哲学史",
        "社会学导论",
        "心理学与生活",
        "科学技术史",
        "学术写作与论文规范",
        "沟通与演讲艺术",
        "媒介与社会",
    ],
}


# ---------------------------------------------------------------------------
# 教师与课程
# ---------------------------------------------------------------------------
def _build_teachers(rng: np.random.Generator) -> list[dict]:
    rows: list[dict] = []
    for index, name in enumerate(TEACHER_NAMES, start=1):
        title = str(rng.choice(config.TEACHER_TITLES, p=[0.25, 0.40, 0.35]))
        style_count = int(rng.integers(2, 4))
        style = list(
            rng.choice(config.TEACHER_STYLE_TAGS, size=style_count, replace=False)
        )
        rating = round(float(np.clip(rng.normal(4.2, 0.32), 3.2, 4.9)), 1)
        count = int(rng.integers(8, 120))
        area = TEACHER_AREAS[index % len(TEACHER_AREAS)]
        intro = (
            f"{name}，{title}，研究方向为{area}。教学风格{'、'.join(style)}，"
            f"累计指导 {int(rng.integers(30, 160))} 名学生完成课程项目。"
        )
        rows.append(
            {
                "teacher_id": index,
                "name": name,
                "title": title,
                "style_tags": data_utils.json_dumps(style),
                "rating": rating,
                "rating_count": count,
                "intro": intro,
            }
        )
    return rows


def _course_prereq(direction: str, difficulty: int) -> list[str]:
    if direction == "数学理论":
        return ["高数"]
    if direction == "人工智能":
        return ["高数"] + (["线代"] if difficulty >= 4 else [])
    if direction == "数据分析" and difficulty >= 5:
        return ["高数"]
    return []


def _build_courses(rng: np.random.Generator, teachers: list[dict]) -> list[dict]:
    teacher_by_id = {int(item["teacher_id"]): item for item in teachers}
    assignment = list(range(1, len(teachers) + 1)) * 2
    rng.shuffle(assignment)

    rows: list[dict] = []
    course_id = 0
    for direction, names in COURSE_NAMES.items():
        topics = config.DIRECTION_TOPIC_TAGS[direction]
        for offset, name in enumerate(names):
            course_id += 1
            difficulty = int(rng.choice([1, 2, 3, 4, 5], p=[0.08, 0.22, 0.36, 0.24, 0.10]))
            difficulty = int(np.clip(difficulty + (1 if offset >= len(names) - 2 else 0), 1, 5))
            weeks = int(rng.choice([8, 10, 12, 16], p=[0.2, 0.25, 0.4, 0.15]))
            weekly_hours = float(rng.choice([2.0, 2.5, 3.0, 3.5, 4.0, 5.0]))
            total_hours = round(weekly_hours * weeks, 1)
            tag_count = int(rng.integers(2, 4))
            tags = [direction] + list(
                rng.choice(topics, size=tag_count, replace=False)
            )
            format_name = str(
                rng.choice(config.FORMATS, p=[0.22, 0.10, 0.13, 0.38, 0.17])
            )
            assessment = str(
                rng.choice(config.ASSESSMENTS, p=[0.30, 0.12, 0.45, 0.13])
            )
            capacity = int(rng.integers(30, 81))
            teacher_id = int(assignment[course_id - 1])
            teacher = teacher_by_id[teacher_id]
            prereq = _course_prereq(direction, difficulty)
            intro = (
                f"《{name}》面向{config.GRADES[1]}及以上学生，围绕{'、'.join(tags[1:])}等内容展开，"
                f"采用{format_name}方式组织教学，考核方式为{assessment}。"
                f"课程共 {weeks} 周、约 {total_hours:g} 学时，每周投入约 {weekly_hours:g} 小时。"
            )
            rows.append(
                {
                    "course_id": course_id,
                    "name": name,
                    "direction": direction,
                    "tags": data_utils.json_dumps(tags),
                    "difficulty": difficulty,
                    "total_hours": total_hours,
                    "weekly_hours": weekly_hours,
                    "weeks": weeks,
                    "format": format_name,
                    "assessment": assessment,
                    "capacity": capacity,
                    "teacher_id": teacher_id,
                    "intro": intro,
                    "prereq": data_utils.json_dumps(prereq),
                    "created_at": config.COURSE_CREATED_AT,
                    "teacher_rating": teacher["rating"],
                    "teacher_style_tags": teacher["style_tags"],
                }
            )
    return rows


def _build_modules(courses: list[dict]) -> list[dict]:
    rows: list[dict] = []
    module_id = 0
    for course in courses:
        modules = generate_default_modules(
            course["name"],
            course["direction"],
            float(course["total_hours"]),
            config.MODULES_PER_COURSE,
        )
        for module in modules:
            module_id += 1
            rows.append(
                {
                    "module_id": module_id,
                    "course_id": course["course_id"],
                    "seq": module["seq"],
                    "title": f"{course['name']}：{module['title']}",
                    "hours": module["hours"],
                    "kp_tags": data_utils.json_dumps(module["kp_tags"]),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# 用户与问卷
# ---------------------------------------------------------------------------
def _star(value: float) -> int:
    return int(np.clip(round(value), 1, 5))


def _build_users(
    rng: np.random.Generator, reference: date
) -> tuple[list[dict], list[dict], dict[int, dict]]:
    users: list[dict] = []
    questionnaires: list[dict] = []
    meta: dict[int, dict] = {}

    admin_created = (reference - timedelta(days=420)).isoformat() + " 09:00:00"
    users.append(
        {
            "user_id": 1,
            "username": config.ADMIN_USERNAME,
            "password_hash": db.hash_password(
                config.ADMIN_PASSWORD,
                iterations=15000,
                salt="demo-admin-salt-0000000000000000",
            ),
            "major": "理科",
            "grade": "大四",
            "role": "teacher",
            "created_at": admin_created,
        }
    )

    for index in range(config.N_USERS):
        user_id = index + 2
        latent = float(np.clip(rng.beta(2.2, 2.2), 0.05, 0.95))
        major = "理科" if rng.random() < 0.72 else "文科"
        grade = str(rng.choice(config.GRADES, p=[0.20, 0.35, 0.30, 0.15]))
        created = reference - timedelta(days=int(rng.integers(60, 360)))
        users.append(
            {
                "user_id": user_id,
                "username": f"student{index + 1:03d}",
                "password_hash": db.hash_password(
                    config.DEMO_PASSWORD,
                    iterations=15000,
                    salt=f"demo-student-{user_id:019d}",
                ),
                "major": major,
                "grade": grade,
                "role": "student",
                "created_at": created.isoformat() + " 09:00:00",
            }
        )

        interest = rng.dirichlet(np.ones(len(config.DIRECTIONS)) * 0.9)
        like_count = int(rng.choice([2, 2, 3]))
        like_indices = rng.choice(
            len(config.DIRECTIONS),
            size=like_count,
            replace=False,
            p=interest / interest.sum(),
        )
        likes = [config.DIRECTIONS[int(i)] for i in like_indices]
        dislike_count = int(rng.choice([0, 0, 1, 1, 2]))
        remaining = [i for i in range(len(config.DIRECTIONS)) if i not in like_indices]
        dislikes: list[str] = []
        if dislike_count and remaining:
            weights = np.array([1.0 / (interest[i] + 0.08) for i in remaining])
            picked = rng.choice(
                len(remaining),
                size=min(dislike_count, len(remaining)),
                replace=False,
                p=weights / weights.sum(),
            )
            dislikes = [config.DIRECTIONS[remaining[int(i)]] for i in picked]

        skills = list(
            rng.choice(
                config.SKILLS,
                size=int(rng.integers(1, 4)),
                replace=False,
            )
        )

        base = _star(1.0 + 4.0 * (0.7 * latent + 0.3 * rng.random()))
        math = _star(base + (1 if major == "理科" else -2) + rng.integers(-1, 2))
        coding = _star(base + (1 if major == "理科" else -1) + rng.integers(-1, 2))
        autonomy = _star(base + rng.integers(-2, 2))
        planning = _star(1.0 + 4.0 * latent + rng.integers(-1, 2))
        extraversion = int(rng.integers(1, 6))
        resilience = int(rng.integers(2, 6))
        teamwork = int(rng.integers(1, 6))

        weekly = float(np.clip(rng.normal(8.0, 3.0), 3, 16))
        completed: list[str] = []
        probabilities = {
            "高数": 0.78 if major == "理科" else 0.42,
            "线代": 0.58 if major == "理科" else 0.30,
            "大学英语": 0.82,
            "毛概": 0.70,
            "其他": 0.30,
        }
        for option, probability in probabilities.items():
            if rng.random() < probability:
                completed.append(option)

        answers = {
            "major": major,
            "grade": grade,
            "completed": completed,
            "base": base,
            "math": math,
            "coding": coding,
            "autonomy": autonomy,
            "weekly_hours": round(weekly, 1),
            "likes": likes,
            "dislikes": dislikes,
            "skills": skills,
            "extraversion": extraversion,
            "planning": planning,
            "resilience": resilience,
            "teamwork": teamwork,
            "format": str(
                rng.choice(config.FORMATS, p=[0.20, 0.08, 0.12, 0.40, 0.20])
            ),
            "assessment": str(
                rng.choice(config.ASSESSMENTS, p=[0.28, 0.12, 0.45, 0.15])
            ),
            "study_time": str(
                rng.choice(config.STUDY_TIMES, p=[0.18, 0.22, 0.38, 0.14, 0.08])
            ),
        }

        user_profile = profile.build_profile(answers, user_id=user_id)
        user_profile.updated_at = (created + timedelta(days=1)).isoformat() + " 10:00:00"
        questionnaires.append(
            {
                "id": index + 1,
                "user_id": user_id,
                "answers_json": data_utils.json_dumps(answers),
                "ability": user_profile.ability,
                "profile_json": data_utils.json_dumps(user_profile.to_dict()),
                "created_at": (created + timedelta(days=1)).isoformat() + " 10:00:00",
            }
        )
        meta[user_id] = {
            "profile": user_profile,
            "latent": latent,
            "interests": set(likes),
            "dislikes": set(dislikes),
            "completed": set(completed),
            "format": answers["format"],
            "weekly": weekly,
        }

    return users, questionnaires, meta


# ---------------------------------------------------------------------------
# 选课与进度
# ---------------------------------------------------------------------------
def _enrollment_counts(rng: np.random.Generator) -> np.ndarray:
    counts = np.full(config.N_USERS, 4, dtype=int)
    for _ in range(160):
        first, second = rng.choice(config.N_USERS, size=2, replace=False)
        if counts[first] < 7 and counts[second] > 1:
            counts[first] += 1
            counts[second] -= 1
    return counts


def _course_affinity(
    course: dict, meta: dict, rng: np.random.Generator
) -> float:
    user_profile: profile.UserProfile = meta["profile"]
    score = 0.8
    if course["direction"] in meta["interests"]:
        score += 2.3
    if course["direction"] in meta["dislikes"]:
        score -= 3.2
    score += 1.3 * (1.0 - abs(float(course["difficulty"]) - user_profile.level) / 4.0)
    score += 0.18 * (float(course.get("teacher_rating", 4.0)) - 4.0)
    if course["format"] == meta["format"]:
        score += 0.55
    missing = {
        item for item in data_utils.safe_json_loads(course.get("prereq"), [])
        if item not in meta["completed"]
    }
    score -= 2.6 * len(missing)
    score += float(rng.random()) * 0.8
    return max(0.01, score)


def _build_enrollments(
    rng: np.random.Generator,
    reference: date,
    users: list[dict],
    courses: list[dict],
    meta: dict[int, dict],
) -> tuple[list[dict], dict[int, float]]:
    counts = _enrollment_counts(rng)
    enrolled_counts = {int(course["course_id"]): 0 for course in courses}
    rows: list[dict] = []
    diligence_map: dict[int, float] = {}
    enrollment_id = 0
    student_ids = [int(user["user_id"]) for user in users if user["role"] == "student"]

    for position, user_id in enumerate(student_ids):
        user_meta = meta[user_id]
        chosen: set[int] = set()
        for _ in range(int(counts[position])):
            available = [
                course
                for course in courses
                if int(course["course_id"]) not in chosen
                and enrolled_counts[int(course["course_id"])] < int(course["capacity"])
            ]
            if not available:
                break
            weights = np.array(
                [_course_affinity(course, user_meta, rng) for course in available],
                dtype=float,
            )
            weights = weights / weights.sum()
            course = available[int(rng.choice(len(available), p=weights))]
            course_id = int(course["course_id"])
            chosen.add(course_id)
            enrolled_counts[course_id] += 1

            enrollment_id += 1
            start = reference - timedelta(days=int(rng.integers(5, 100)))
            weeks = int(course["weeks"])
            elapsed_days = (reference - start).days
            diligence = float(
                np.clip(user_meta["latent"] * 0.6 + rng.random() * 0.5, 0.05, 0.98)
            )
            if elapsed_days >= weeks * 7 and diligence >= 0.30:
                status = "completed"
            elif diligence < 0.22 and elapsed_days > 21:
                status = "dropped"
            else:
                status = "active"
            diligence_map[enrollment_id] = diligence
            rows.append(
                {
                    "enrollment_id": enrollment_id,
                    "user_id": user_id,
                    "course_id": course_id,
                    "status": status,
                    "start_date": start.isoformat(),
                    "created_at": start.isoformat() + " 10:00:00",
                }
            )

    return rows, diligence_map


def _build_progress(
    rng: np.random.Generator,
    reference: date,
    enrollments: list[dict],
    courses: list[dict],
    modules: dict[int, list[dict]],
    meta: dict[int, dict],
    diligence_map: dict[int, float],
) -> list[dict]:
    course_by_id = {int(course["course_id"]): course for course in courses}
    rows: list[dict] = []
    progress_id = 0
    for enrollment in enrollments:
        course = course_by_id[int(enrollment["course_id"])]
        course_modules = modules[int(course["course_id"])]
        user_meta = meta[int(enrollment["user_id"])]
        diligence = diligence_map[int(enrollment["enrollment_id"])]
        start = data_utils.to_date(enrollment["start_date"])
        elapsed_days = max(1, (reference - start).days)
        weeks = int(course["weeks"])
        status = enrollment["status"]

        if status == "completed":
            target = len(course_modules)
        elif status == "dropped":
            target = int(rng.integers(1, 4))
        else:
            weeks_elapsed = min(weeks, max(1, elapsed_days // 7))
            target = int(round(weeks_elapsed * (0.55 + 0.8 * diligence)))
            target = int(np.clip(target, 0, len(course_modules)))

        for index in range(target):
            module = course_modules[index]
            offset = int(round((index + 1) * elapsed_days / (target + 1)))
            record_date = start + timedelta(days=min(offset, elapsed_days))
            quiz_base = (
                55.0
                + 22.0 * diligence
                + 12.0 * (user_meta["latent"] - 0.5) * 2.0
                - 4.0 * (float(course["difficulty"]) - 3.0)
                + float(rng.normal(0, 8))
            )
            quiz = (
                round(float(np.clip(quiz_base, 20, 100)), 1)
                if rng.random() < 0.78
                else None
            )
            hours = round(
                float(module["hours"]) * float(0.6 + rng.random() * 0.8), 2
            )
            progress_id += 1
            rows.append(
                {
                    "progress_id": progress_id,
                    "enrollment_id": int(enrollment["enrollment_id"]),
                    "module_seq": int(module["seq"]),
                    "completed": 1,
                    "hours": hours,
                    "quiz": quiz,
                    "self_difficulty": int(
                        np.clip(round(float(course["difficulty"]) + rng.normal(0, 0.8)), 1, 5)
                    ),
                    "note": "按计划完成本章学习" if rng.random() < 0.5 else "",
                    "created_at": record_date.isoformat() + " 19:00:00",
                }
            )
    return rows


def _resize_progress(
    rng: np.random.Generator,
    rows: list[dict],
    enrollments: list[dict],
    reference: date,
) -> list[dict]:
    """把进度记录规模调整到报告设定的 6000 条左右。"""
    target = config.TARGET_PROGRESS_RECORDS
    counts: dict[int, int] = {}
    for row in rows:
        counts[row["enrollment_id"]] = counts.get(row["enrollment_id"], 0) + 1

    while len(rows) > target:
        index = int(rng.integers(0, len(rows)))
        enrollment_id = rows[index]["enrollment_id"]
        if counts.get(enrollment_id, 0) > 1:
            counts[enrollment_id] -= 1
            rows.pop(index)
        elif len(rows) <= target + 5:
            break

    active = [
        item for item in enrollments if item["status"] in ("active", "completed")
    ]
    while len(rows) < target and active:
        enrollment = active[int(rng.integers(0, len(active)))]
        progress_id = len(rows) + 1
        day = reference - timedelta(days=int(rng.integers(0, 15)))
        rows.append(
            {
                "progress_id": progress_id,
                "enrollment_id": int(enrollment["enrollment_id"]),
                "module_seq": int(rng.integers(1, 9)),
                "completed": 0,
                "hours": round(float(rng.uniform(0.5, 2.0)), 2),
                "quiz": None,
                "self_difficulty": None,
                "note": "额外自习与复习",
                "created_at": day.isoformat() + " 21:00:00",
            }
        )

    for index, row in enumerate(rows, start=1):
        row["progress_id"] = index
    return rows


# ---------------------------------------------------------------------------
# 学习计划
# ---------------------------------------------------------------------------
def _build_plans(
    rng: np.random.Generator,
    reference: date,
    enrollments: list[dict],
    courses: list[dict],
    modules: dict[int, list[dict]],
    progress: list[dict],
    meta: dict[int, dict],
) -> list[dict]:
    course_by_id = {int(course["course_id"]): course for course in courses}
    progress_by_enrollment: dict[int, list[dict]] = {}
    for row in progress:
        progress_by_enrollment.setdefault(row["enrollment_id"], []).append(row)

    rows: list[dict] = []
    plan_id = 0
    plan_by_enrollment: dict[int, dict] = {}

    for enrollment in enrollments:
        course = course_by_id[int(enrollment["course_id"])]
        user_profile: profile.UserProfile = meta[int(enrollment["user_id"])]["profile"]
        plan = planner.build_plan(
            course, modules[int(course["course_id"])], user_profile, version=1
        )
        plan["created_at"] = enrollment["start_date"] + " 10:30:00"
        plan_id += 1
        plan_by_enrollment[int(enrollment["enrollment_id"])] = plan
        rows.append(
            {
                "plan_id": plan_id,
                "enrollment_id": int(enrollment["enrollment_id"]),
                "version": 1,
                "plan_json": data_utils.json_dumps(plan),
                "capacity": plan["capacity"],
                "created_at": enrollment["start_date"] + " 10:30:00",
            }
        )

    candidates = [
        item
        for item in enrollments
        if item["status"] in ("active", "completed")
    ]
    order = rng.permutation(len(candidates))
    replan_count = max(0, config.TARGET_PLANS - len(enrollments))
    selected = [candidates[int(index)] for index in order[:replan_count]]

    for enrollment in selected:
        enrollment_id = int(enrollment["enrollment_id"])
        course = course_by_id[int(enrollment["course_id"])]
        course_modules = modules[int(course["course_id"])]
        user_profile = meta[int(enrollment["user_id"])]["profile"]
        old_plan = plan_by_enrollment[enrollment_id]
        records = progress_by_enrollment.get(enrollment_id, [])
        done = {int(row["module_seq"]) for row in records if row["completed"]}
        start = data_utils.to_date(enrollment["start_date"])
        weeks_elapsed = max(0, (reference - start).days // 7)
        weeks_left = max(1, int(course["weeks"]) - weeks_elapsed)
        recent_cutoff = reference - timedelta(days=config.REPLAN_HISTORY_DAYS)
        recent_hours = sum(
            data_utils.to_float(row.get("hours"), 0.0)
            for row in records
            if data_utils.to_date(row["created_at"]) >= recent_cutoff
        )
        actual_weekly = recent_hours / 2.0
        capacity = (
            config.REPLAN_CAPACITY_OLD_WEIGHT * old_plan["capacity"]
            + config.REPLAN_CAPACITY_ACTUAL_WEIGHT * max(actual_weekly, 0.5)
        )
        remaining_hours = sum(
            float(module["hours"])
            for module in course_modules
            if int(module["seq"]) not in done
        )
        load = planner.load_ratio(remaining_hours, weeks_left, capacity)
        new_plan = planner.rebuild_plan(
            course,
            course_modules,
            done,
            weeks_left,
            capacity,
            version=2,
            start_week=weeks_elapsed + 1,
            old_schedule=old_plan["schedule"],
        )
        new_plan["load"] = round(load, 2)
        new_plan["strategy"] = planner.strategy_text(load)
        new_plan["created_at"] = reference.isoformat() + " 08:30:00"
        plan_id += 1
        rows.append(
            {
                "plan_id": plan_id,
                "enrollment_id": enrollment_id,
                "version": 2,
                "plan_json": data_utils.json_dumps(new_plan),
                "capacity": round(capacity, 2),
                "created_at": reference.isoformat() + " 08:30:00",
            }
        )

    return rows


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
def generate_all(
    seed: int = config.RANDOM_SEED, reference_date: str | None = None
) -> dict[str, pd.DataFrame]:
    """生成全部模拟数据表，返回 {表名: DataFrame}。"""
    reference = date.fromisoformat(reference_date or config.DATA_REFERENCE_DATE)
    rng = np.random.default_rng(seed)

    teachers = _build_teachers(rng)
    courses = _build_courses(rng, teachers)
    module_rows = _build_modules(courses)
    modules_by_course: dict[int, list[dict]] = {}
    for row in module_rows:
        modules_by_course.setdefault(int(row["course_id"]), []).append(
            {
                "seq": row["seq"],
                "title": row["title"],
                "hours": row["hours"],
                "kp_tags": data_utils.safe_json_loads(row["kp_tags"], []),
            }
        )

    users, questionnaires, meta = _build_users(rng, reference)
    enrollments, diligence_map = _build_enrollments(
        rng, reference, users, courses, meta
    )
    progress = _build_progress(
        rng, reference, enrollments, courses, modules_by_course, meta, diligence_map
    )
    progress = _resize_progress(rng, progress, enrollments, reference)
    plans = _build_plans(
        rng, reference, enrollments, courses, modules_by_course, progress, meta
    )

    frames = {
        "teachers": pd.DataFrame(teachers),
        "courses": pd.DataFrame(
            [
                {
                    key: course[key]
                    for key in (
                        "course_id",
                        "name",
                        "direction",
                        "tags",
                        "difficulty",
                        "total_hours",
                        "weekly_hours",
                        "weeks",
                        "format",
                        "assessment",
                        "capacity",
                        "teacher_id",
                        "intro",
                        "prereq",
                        "created_at",
                    )
                }
                for course in courses
            ]
        ),
        "course_modules": pd.DataFrame(module_rows),
        "users": pd.DataFrame(users),
        "questionnaires": pd.DataFrame(questionnaires),
        "enrollments": pd.DataFrame(enrollments),
        "progress_records": pd.DataFrame(progress),
        "study_plans": pd.DataFrame(plans),
    }
    return frames


def write_raw_csvs(frames: dict[str, pd.DataFrame]) -> None:
    """把各表写入 data/raw/*.csv，便于查看与复现。"""
    config.ensure_directories()
    for name, frame in frames.items():
        frame.to_csv(
            config.RAW_DATA_DIR / f"{name}.csv",
            index=False,
            encoding="utf-8-sig",
        )
