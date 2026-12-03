"""混合推荐：硬约束过滤、内容/协同/难度/质量/新鲜度打分、MMR 重排与理由生成。

打分公式（报告 4.3）：
    Score = 0.50*Content + 0.20*CF + 0.15*DifficultyFit + 0.10*Quality + 0.05*Novelty
协同过滤采用 item-based 余弦相似度；重排采用 MMR（λ=0.8），兼顾相关性与多样性。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

import config
from src import data_utils
from src.course_features import (
    CourseCatalog,
    content_similarity,
    course_tag_similarity,
)
from src.profile import UserProfile


@dataclass
class InteractionIndex:
    """用户-课程交互索引，供协同过滤使用。"""

    user_courses: dict[int, set[int]] = field(default_factory=dict)
    course_users: dict[int, set[int]] = field(default_factory=dict)

    def users_of(self, course_id: int) -> set[int]:
        return self.course_users.get(int(course_id), set())

    def courses_of(self, user_id: int) -> set[int]:
        return self.user_courses.get(int(user_id), set())


def build_interaction_index(
    enrollments: list[dict], statuses: tuple[str, ...] = ("active", "completed")
) -> InteractionIndex:
    """从选课记录构建交互索引；退课记录不参与协同过滤。"""
    index = InteractionIndex()
    for enrollment in enrollments:
        status = enrollment.get("status", "active")
        if statuses and status not in statuses:
            continue
        user_id = int(enrollment["user_id"])
        course_id = int(enrollment["course_id"])
        index.user_courses.setdefault(user_id, set()).add(course_id)
        index.course_users.setdefault(course_id, set()).add(user_id)
    return index


def item_similarity(index: InteractionIndex, first: int, second: int) -> float:
    """sim(i, j) = |N(i) ∩ N(j)| / sqrt(|N(i)| · |N(j)|)。"""
    users_i = index.users_of(first)
    users_j = index.users_of(second)
    if not users_i or not users_j:
        return 0.0
    return len(users_i & users_j) / math.sqrt(len(users_i) * len(users_j))


def cf_scores(
    user_id: int, candidate_ids: list[int], index: InteractionIndex
) -> np.ndarray:
    """score_cf(u, i) = Σ sim(i, j) / Σ |sim(i, j)|，j 为用户已选课程。"""
    user_courses = index.courses_of(user_id)
    scores = np.zeros(len(candidate_ids), dtype=float)
    if not user_courses:
        return scores
    for position, course_id in enumerate(candidate_ids):
        similarities = [
            item_similarity(index, course_id, history_id)
            for history_id in user_courses
            if int(history_id) != int(course_id)
        ]
        denominator = sum(abs(value) for value in similarities)
        if denominator > 1e-8:
            scores[position] = sum(similarities) / denominator
    return np.clip(scores, 0.0, 1.0)


def difficulty_fit(profile: UserProfile, course: dict) -> float:
    """1 - |d - level| / 4，完全匹配为 1，差距 4 为 0。"""
    difficulty = data_utils.to_float(course.get("difficulty"), 3.0)
    return data_utils.clamp(1.0 - abs(difficulty - profile.level) / 4.0, 0.0, 1.0)


def quality_score(course: dict) -> float:
    return data_utils.clamp(data_utils.to_float(course.get("quality"), 4.0) / 5.0, 0.0, 1.0)


def factor_matrix(
    profile: UserProfile,
    courses: list[dict],
    content_sims: np.ndarray,
    cf_sims: np.ndarray,
    history_ids: set[int] | None = None,
) -> dict[str, np.ndarray]:
    """把各打分因子整理成向量，便于加权、消融与理由解释。"""
    history_ids = history_ids or set()
    return {
        "content": np.clip(np.asarray(content_sims, dtype=float), 0.0, 1.0),
        "cf": np.clip(np.asarray(cf_sims, dtype=float), 0.0, 1.0),
        "difficulty": np.array(
            [difficulty_fit(profile, course) for course in courses], dtype=float
        ),
        "quality": np.array([quality_score(course) for course in courses], dtype=float),
        "novelty": np.array(
            [0.0 if int(course["course_id"]) in history_ids else 1.0 for course in courses],
            dtype=float,
        ),
    }


def weighted_scores(
    factors: dict[str, np.ndarray], weights: dict[str, float] | None = None
) -> np.ndarray:
    weights = weights or config.SCORE_WEIGHTS
    total = np.zeros(len(next(iter(factors.values()))), dtype=float)
    for name, values in factors.items():
        total += float(weights.get(name, 0.0)) * np.asarray(values, dtype=float)
    return np.clip(total, 0.0, 1.0)


def mmr_rerank(
    courses: list[dict],
    scores: np.ndarray,
    top_k: int,
    lam: float = config.MMR_LAMBDA,
) -> list[int]:
    """最大边际相关重排，返回按选择顺序排列的课程下标。"""
    remaining = list(range(len(courses)))
    selected: list[int] = []
    while remaining and len(selected) < top_k:
        best_index = remaining[0]
        best_value = -1e9
        for index in remaining:
            max_similarity = 0.0
            if selected:
                max_similarity = max(
                    course_tag_similarity(courses[index], courses[j]) for j in selected
                )
            value = lam * float(scores[index]) - (1.0 - lam) * max_similarity
            if value > best_value:
                best_value = value
                best_index = index
        selected.append(best_index)
        remaining.remove(best_index)
    return selected


def _matched_tags(profile: UserProfile, course: dict) -> list[str]:
    course_tags = set(course.get("tags") or []) | {course.get("direction", "")}
    return [tag for tag in profile.pref_tags if tag in course_tags]


def build_reasons(
    profile: UserProfile,
    course: dict,
    factors: dict[str, float],
    cold_start: bool,
    peer_rate: float | None = None,
) -> list[dict]:
    """按打分因子贡献度生成 1~2 条可核对的中文理由。"""
    contributions = {
        name: float(factors.get(name, 0.0)) * float(config.SCORE_WEIGHTS.get(name, 0.0))
        for name in ("content", "cf", "difficulty", "quality")
    }
    candidates: list[tuple[str, float, str]] = []

    matched = _matched_tags(profile, course)
    if matched:
        text = "覆盖你喜欢的“%s”" % "”“".join(matched[:2])
    else:
        text = "课程方向“%s”与你的偏好画像接近" % course.get("direction", "")
    candidates.append(("TAG_MATCH", contributions["content"], text))

    if peer_rate is not None and peer_rate >= 0.5:
        candidates.append(
            (
                "PEER",
                contributions["cf"],
                "与你画像相似的学生完成率 %d%%" % round(peer_rate * 100),
            )
        )

    candidates.append(
        (
            "DIF_MATCH",
            contributions["difficulty"],
            "课程难度 %d，适合你当前水平（约 %.1f 级）"
            % (int(course.get("difficulty", 3)), profile.level),
        )
    )

    styles = "、".join((course.get("teacher_style_tags") or [])[:2])
    if data_utils.to_float(course.get("teacher_rating"), 0.0) > 0:
        candidates.append(
            (
                "TEACHER",
                contributions["quality"],
                "教师评分 %.1f%s"
                % (
                    data_utils.to_float(course.get("teacher_rating")),
                    "，风格偏" + styles if styles else "",
                ),
            )
        )

    if data_utils.to_float(course.get("weekly_hours"), 0.0) <= profile.weekly_hours:
        candidates.append(
            (
                "TIME_OK",
                0.10,
                "预计每周 %s 小时，你可投入 %s 小时"
                % (
                    data_utils.format_hours(course.get("weekly_hours", 0)),
                    data_utils.format_hours(profile.weekly_hours),
                ),
            )
        )

    candidates.sort(key=lambda item: item[1], reverse=True)
    reasons: list[dict] = []
    if cold_start:
        reasons.append(
            {"code": "COLD_START", "text": "新用户：根据问卷偏好与先修条件推荐"}
        )
    for code, _value, text in candidates:
        if len(reasons) >= config.REASON_LIMIT:
            break
        if any(reason["code"] == code for reason in reasons):
            continue
        reasons.append({"code": code, "text": text})
    if not reasons:
        reasons.append(
            {"code": "COLD_START", "text": "根据问卷偏好与先修条件推荐"}
        )
    return reasons[: config.REASON_LIMIT]


def recommend_courses(
    profile: UserProfile,
    catalog: CourseCatalog,
    user_enrollments: list[dict],
    interaction_index: InteractionIndex | None = None,
    peer_rates: dict[int, float] | None = None,
    top_k: int = config.RECOMMEND_TOP_K,
    lam: float = config.MMR_LAMBDA,
) -> list[dict]:
    """生成 Top-K 推荐列表，每项包含课程、匹配度、因子与理由。"""
    if not catalog.courses:
        return []

    history_ids = {int(item["course_id"]) for item in user_enrollments}
    completed_ids = {
        int(item["course_id"])
        for item in user_enrollments
        if item.get("status") == "completed"
    }
    finished_names = set(profile.completed)
    cold_start = len(history_ids) == 0

    candidate_positions: list[int] = []
    for position, course in enumerate(catalog.courses):
        course_id = int(course["course_id"])
        if course_id in history_ids or course_id in completed_ids:
            continue
        if course.get("name") in finished_names:
            continue
        if not set(course.get("prereq") or []).issubset(set(profile.completed)):
            continue
        if data_utils.to_float(course.get("weekly_hours"), 0.0) > (
            profile.weekly_hours * config.MAX_WEEKLY_RATIO
        ):
            continue
        if int(course.get("enrolled", 0)) >= int(course.get("capacity", 50)):
            continue
        candidate_positions.append(position)

    if not candidate_positions:
        return []

    candidates = [catalog.courses[position] for position in candidate_positions]
    content_all = _content_for_candidates(profile, catalog, candidate_positions)
    index = interaction_index or InteractionIndex()
    cf_sims = cf_scores(
        profile.user_id or 0,
        [int(course["course_id"]) for course in candidates],
        index,
    )
    factors = factor_matrix(
        profile, candidates, content_all, cf_sims, history_ids=history_ids
    )
    scores = weighted_scores(factors)
    order = mmr_rerank(candidates, scores, min(top_k, len(candidates)), lam=lam)

    results: list[dict] = []
    for index_position in order:
        course = candidates[index_position]
        factor_values = {
            name: round(float(values[index_position]), 4)
            for name, values in factors.items()
        }
        score = round(float(scores[index_position]), 4)
        contributions = {
            name: round(
                factor_values[name] * float(config.SCORE_WEIGHTS.get(name, 0.0)), 4
            )
            for name in config.SCORE_WEIGHTS
        }
        course_id = int(course["course_id"])
        reasons = build_reasons(
            profile,
            course,
            factor_values,
            cold_start=cold_start,
            peer_rate=(peer_rates or {}).get(course_id),
        )
        results.append(
            {
                "course": course,
                "score": score,
                "match": round(score * 100.0, 1),
                "factors": factor_values,
                "contributions": contributions,
                "reasons": reasons,
            }
        )
    return results


def _content_for_candidates(
    profile: UserProfile, catalog: CourseCatalog, positions: list[int]
) -> np.ndarray:
    all_scores = content_similarity(
        profile, catalog.courses, catalog.tfidf, catalog.matrix
    )
    return np.array([all_scores[position] for position in positions], dtype=float)


def explain_score(result: dict) -> str:
    """把因子贡献展开成一句可读解释（评估脚本/调试用）。"""
    contributions = result.get("contributions", {})
    if not contributions:
        return "无可用打分因子"
    names = {
        "content": "内容匹配",
        "cf": "同伴行为",
        "difficulty": "难度适配",
        "quality": "教师质量",
        "novelty": "新鲜度",
    }
    parts = [
        "%s %.2f" % (names.get(name, name), value)
        for name, value in sorted(
            contributions.items(), key=lambda item: item[1], reverse=True
        )
    ]
    return "、".join(parts[:3])
