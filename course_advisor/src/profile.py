"""用户画像：问卷计分、画像向量构建、画像持久化与学习行为微调。

画像向量共 19 维：
    [能力, 周时长归一化] + 8 维方向偏好 + 4 维性格 + 5 维上课方式
偏好权重 2.0、性格权重 0.5，最后做 L2 归一化，向量点积即为余弦相似度。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

import config
from src import data_utils
from src.questionnaire_schema import validate_answers

PREF_DIM = len(config.DIRECTIONS)
PERSONALITY_DIM = 4
FORMAT_DIM = len(config.FORMATS)
PROFILE_DIM = 2 + PREF_DIM + PERSONALITY_DIM + FORMAT_DIM

PERSONALITY_FIELDS = ("extraversion", "planning", "resilience", "teamwork")


def norm_star(value: Any) -> float:
    """1~5 星归一化到 0~1。"""
    return (data_utils.to_float(value, 3.0) - 1.0) / 4.0


def level_from_ability(ability: float) -> float:
    """能力分映射到课程难度 1~5 的“用户水平”。"""
    return 1.0 + 4.0 * data_utils.clamp(float(ability), 0.0, 1.0)


def _fixed_array(value: Any, size: int) -> np.ndarray:
    if isinstance(value, str):
        return np.zeros(size, dtype=float)
    array = np.asarray(value if value is not None else [], dtype=float).flatten()
    if array.size < size:
        array = np.concatenate([array, np.zeros(size - array.size)])
    return array[:size]


def compose_vector(
    ability: float,
    weekly_hours: float,
    pref: np.ndarray,
    personality: np.ndarray,
    format_vec: np.ndarray,
) -> np.ndarray:
    """按报告 4.1 的公式拼接并归一化画像向量。"""
    weekly_norm = min(max(float(weekly_hours), 0.0), config.MAX_WEEKLY_HOURS) / config.MAX_WEEKLY_HOURS
    vector = np.concatenate(
        [
            np.array([ability, weekly_norm], dtype=float),
            _fixed_array(pref, PREF_DIM) * config.PREF_VECTOR_WEIGHT,
            _fixed_array(personality, PERSONALITY_DIM) * config.PERSONALITY_VECTOR_WEIGHT,
            _fixed_array(format_vec, FORMAT_DIM),
        ]
    )
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        return np.zeros(PROFILE_DIM, dtype=float)
    return vector / norm


@dataclass
class UserProfile:
    """问卷画像对象；既提供数组形式供算法使用，也能序列化入 SQLite。"""

    ability: float
    weekly_hours: float
    pref: np.ndarray = field(default_factory=lambda: np.zeros(PREF_DIM))
    personality: np.ndarray = field(default_factory=lambda: np.zeros(PERSONALITY_DIM))
    format_vec: np.ndarray = field(default_factory=lambda: np.zeros(FORMAT_DIM))
    vector: np.ndarray = field(default_factory=lambda: np.zeros(PROFILE_DIM))
    user_id: int | None = None
    major: str = "理科"
    grade: str = "大二"
    likes: list[str] = field(default_factory=list)
    dislikes: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    completed: list[str] = field(default_factory=list)
    format_name: str = "项目实践"
    assessment: str = "课程项目"
    study_time: str = "晚上"
    stars: dict[str, int] = field(default_factory=dict)
    updated_at: str = ""

    # -- 派生属性 ---------------------------------------------------------
    @property
    def level(self) -> float:
        return level_from_ability(self.ability)

    @property
    def pref_tags(self) -> list[str]:
        tags = list(self.likes) + list(self.skills)
        if not tags:
            tags = [
                direction
                for direction, score in zip(config.DIRECTIONS, self.pref)
                if score > 0
            ]
        return data_utils.unique_keep_order(tags)

    @property
    def like_directions(self) -> list[str]:
        return [
            direction
            for direction, score in zip(config.DIRECTIONS, self.pref)
            if score > 0
        ]

    @property
    def dislike_directions(self) -> list[str]:
        return [
            direction
            for direction, score in zip(config.DIRECTIONS, self.pref)
            if score < 0
        ]

    def direction_score(self, direction: str) -> float:
        try:
            return float(self.pref[config.DIRECTIONS.index(direction)])
        except (ValueError, IndexError):
            return 0.0

    def star(self, field_name: str, default: int = 3) -> int:
        return int(self.stars.get(field_name, default))

    # -- 序列化 -----------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "user_id": self.user_id,
            "ability": round(float(self.ability), 4),
            "weekly_hours": float(self.weekly_hours),
            "pref": [round(float(x), 4) for x in self.pref],
            "personality": [round(float(x), 4) for x in self.personality],
            "format_vector": [round(float(x), 4) for x in self.format_vec],
            "format_name": self.format_name,
            "vector": [round(float(x), 6) for x in self.vector],
            "major": self.major,
            "grade": self.grade,
            "likes": list(self.likes),
            "dislikes": list(self.dislikes),
            "skills": list(self.skills),
            "completed": list(self.completed),
            "assessment": self.assessment,
            "study_time": self.study_time,
            "stars": {k: int(v) for k, v in self.stars.items()},
            "updated_at": self.updated_at or data_utils.now_iso(),
        }

    @classmethod
    def from_dict(cls, payload: dict | None, user_id: int | None = None) -> "UserProfile | None":
        if not payload:
            return None
        pref = _fixed_array(payload.get("pref"), PREF_DIM)
        personality = _fixed_array(payload.get("personality"), PERSONALITY_DIM)
        format_vec = _fixed_array(
            payload.get("format_vector", payload.get("format")), FORMAT_DIM
        )
        format_name = payload.get("format_name")
        if not format_name and isinstance(payload.get("format"), str):
            format_name = payload.get("format")
        format_name = format_name or config.FORMATS[0]
        if not np.any(format_vec) and format_name in config.FORMATS:
            format_vec[config.FORMATS.index(format_name)] = 1.0
        vector = _fixed_array(payload.get("vector"), PROFILE_DIM)
        ability = data_utils.to_float(payload.get("ability"), 0.5)
        weekly_hours = data_utils.to_float(payload.get("weekly_hours"), 6.0)
        if not np.any(vector):
            vector = compose_vector(ability, weekly_hours, pref, personality, format_vec)
        stars = payload.get("stars") or {}
        return cls(
            ability=data_utils.clamp(ability, 0.0, 1.0),
            weekly_hours=weekly_hours,
            pref=pref,
            personality=personality,
            format_vec=format_vec,
            vector=vector,
            user_id=int(user_id) if user_id is not None else payload.get("user_id"),
            major=payload.get("major", "理科"),
            grade=payload.get("grade", "大二"),
            likes=list(payload.get("likes") or []),
            dislikes=list(payload.get("dislikes") or []),
            skills=list(payload.get("skills") or []),
            completed=list(payload.get("completed") or []),
            format_name=format_name,
            assessment=payload.get("assessment", config.ASSESSMENTS[0]),
            study_time=payload.get("study_time", config.STUDY_TIMES[0]),
            stars={
                key: int(value)
                for key, value in stars.items()
                if value is not None
            },
            updated_at=payload.get("updated_at", ""),
        )


def build_profile(answers: dict, user_id: int | None = None) -> UserProfile:
    """问卷答案 -> 画像对象（对应报告代码 5-1 的 build_profile）。"""
    answers = validate_answers(answers)

    base = norm_star(answers["base"])
    math = norm_star(answers["math"])
    coding = norm_star(answers["coding"])
    autonomy = norm_star(answers["autonomy"])
    ability = (
        config.ABILITY_WEIGHTS["base"] * base
        + config.ABILITY_WEIGHTS["math"] * math
        + config.ABILITY_WEIGHTS["coding"] * coding
        + config.ABILITY_WEIGHTS["autonomy"] * autonomy
    )

    pref = np.zeros(PREF_DIM, dtype=float)
    for direction in answers["likes"]:
        pref[config.DIRECTIONS.index(direction)] = config.PREF_LIKE_SCORE
    for direction in answers["dislikes"]:
        pref[config.DIRECTIONS.index(direction)] = config.PREF_DISLIKE_SCORE

    personality = np.array(
        [norm_star(answers[field_name]) for field_name in PERSONALITY_FIELDS],
        dtype=float,
    )

    format_vec = np.zeros(FORMAT_DIM, dtype=float)
    format_name = answers["format"]
    format_vec[config.FORMATS.index(format_name)] = 1.0

    weekly_hours = float(answers["weekly_hours"])
    vector = compose_vector(ability, weekly_hours, pref, personality, format_vec)

    return UserProfile(
        ability=round(float(ability), 4),
        weekly_hours=weekly_hours,
        pref=pref,
        personality=personality,
        format_vec=format_vec,
        vector=vector,
        user_id=user_id,
        major=answers["major"],
        grade=answers["grade"],
        likes=list(answers["likes"]),
        dislikes=list(answers["dislikes"]),
        skills=list(answers["skills"]),
        completed=list(answers["completed"]),
        format_name=format_name,
        assessment=answers["assessment"],
        study_time=answers["study_time"],
        stars={field_name: int(answers[field_name]) for field_name in PERSONALITY_FIELDS + ("base", "math", "coding", "autonomy")},
        updated_at=data_utils.now_iso(),
    )


def profile_from_questionnaire(row: dict | None) -> UserProfile | None:
    """从 questionnaires 行恢复画像；缺失时用 answers 重新计算。"""
    if not row:
        return None
    profile = UserProfile.from_dict(row.get("profile"), user_id=row.get("user_id"))
    if profile is not None:
        return profile
    answers = row.get("answers")
    if answers:
        return build_profile(answers, user_id=row.get("user_id"))
    return None


def course_affinity_vector(course: dict) -> np.ndarray:
    """把课程映射到与画像同维的 19 维向量，用于动态画像的指数滑动平均。"""
    direction = course.get("direction")
    pref = np.zeros(PREF_DIM, dtype=float)
    if direction in config.DIRECTIONS:
        pref[config.DIRECTIONS.index(direction)] = 1.0
    format_vec = np.zeros(FORMAT_DIM, dtype=float)
    if course.get("format") in config.FORMATS:
        format_vec[config.FORMATS.index(course["format"])] = 1.0
    vector = np.concatenate(
        [
            np.array(
                [
                    data_utils.to_float(course.get("difficulty"), 3.0) / 5.0,
                    min(data_utils.to_float(course.get("weekly_hours"), 4.0), 20.0) / 20.0,
                ]
            ),
            pref * config.PREF_VECTOR_WEIGHT,
            np.zeros(PERSONALITY_DIM),
            format_vec,
        ]
    )
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-8 else np.zeros(PROFILE_DIM)


def blend_profile_with_course(
    profile: UserProfile, course: dict, weight: float = 1.0
) -> UserProfile:
    """v_u(t) = (1-α)v_u(t-1) + αv_c，α 默认 0.2，weight 控制吸收强度。"""
    alpha = data_utils.clamp(config.PROFILE_EMA_ALPHA * float(weight), 0.0, 0.5)
    course_vector = course_affinity_vector(course)
    if not np.any(course_vector):
        return profile
    vector = (1.0 - alpha) * np.asarray(profile.vector, dtype=float) + alpha * course_vector
    norm = float(np.linalg.norm(vector))
    if norm > 1e-8:
        vector = vector / norm
    return replace(profile, vector=vector, updated_at=data_utils.now_iso())


def profile_summary(profile: UserProfile) -> dict:
    """界面展示用的画像摘要。"""
    return {
        "major": profile.major,
        "grade": profile.grade,
        "ability": profile.ability,
        "level": round(profile.level, 2),
        "weekly_hours": profile.weekly_hours,
        "likes": list(profile.likes),
        "dislikes": list(profile.dislikes),
        "skills": list(profile.skills),
        "format": profile.format_name,
        "assessment": profile.assessment,
        "study_time": profile.study_time,
        "completed": list(profile.completed),
    }
