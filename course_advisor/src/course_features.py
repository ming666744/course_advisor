"""课程特征表示：结构化特征、jieba + TF-IDF 文本特征、内容相似度与教师质量。

对应报告 4.2：
    sim(u, c) = 0.55 * 文本余弦 + 0.25 * 标签 Jaccard + 0.20 * 上课形式匹配
教师评分使用贝叶斯平均，避免评价人数少的教师被极端分数放大。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

import jieba
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config
from src import data_utils
from src.profile import UserProfile

jieba.setLogLevel(logging.ERROR)

STOPWORDS = {
    "的",
    "了",
    "和",
    "与",
    "及",
    "在",
    "是",
    "有",
    "为",
    "对",
    "等",
    "中",
    "本",
    "该",
    "通过",
    "进行",
    "以及",
    "一个",
    "我们",
    "你",
    "我",
    "他",
}

_WORD_PATTERN = re.compile(r"[\w\u4e00-\u9fa5]")


def tokenize(text: str) -> list[str]:
    """jieba 分词 + 停用词/标点过滤，供 TF-IDF 使用。"""
    tokens: list[str] = []
    for token in jieba.lcut(text or ""):
        token = token.strip()
        if not token or token in STOPWORDS:
            continue
        if not _WORD_PATTERN.search(token):
            continue
        tokens.append(token)
    return tokens


def course_text(course: dict) -> str:
    """把课程的结构化字段拼成可分词的中文文本。"""
    return " ".join(
        [
            str(course.get("name", "")),
            str(course.get("direction", "")),
            " ".join(course.get("tags") or []),
            str(course.get("format", "")),
            str(course.get("assessment", "")),
            str(course.get("intro", "")),
            str(course.get("teacher_intro", "")),
        ]
    )


def fit_course_vectors(courses: list[dict]) -> tuple[Any, Any]:
    """对课程库拟合 TF-IDF，返回 (vectorizer, 稀疏矩阵)。"""
    if not courses:
        return None, None
    corpus = [" ".join(tokenize(course_text(course))) for course in courses]
    vectorizer = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2),
        tokenizer=tokenize,
        token_pattern=None,
        lowercase=False,
    )
    matrix = vectorizer.fit_transform(corpus)
    return vectorizer, matrix


def global_quality_mean(courses: list[dict], default: float = 4.0) -> float:
    """全局教师平均分 C，按评价人数加权。"""
    numerator = 0.0
    denominator = 0.0
    for course in courses:
        count = int(course.get("teacher_rating_count") or 0)
        rating = data_utils.to_float(course.get("teacher_rating"), 0.0)
        if count > 0 and rating > 0:
            numerator += rating * count
            denominator += count
    if denominator <= 0:
        ratings = [
            data_utils.to_float(course.get("teacher_rating"), 0.0)
            for course in courses
            if data_utils.to_float(course.get("teacher_rating"), 0.0) > 0
        ]
        return float(np.mean(ratings)) if ratings else default
    return numerator / denominator


def teacher_quality(course: dict, global_mean: float, smooth: float | None = None) -> float:
    """教师质量贝叶斯平均 Q = (nR + mC) / (n + m)。"""
    m = config.BAYES_SMOOTH_M if smooth is None else float(smooth)
    rating = data_utils.to_float(course.get("teacher_rating"), 0.0)
    count = int(course.get("teacher_rating_count") or 0)
    if rating <= 0:
        return global_mean
    return (count * rating + m * global_mean) / (count + m)


def tag_jaccard(left: list[str] | set[str], right: list[str] | set[str]) -> float:
    left_set = set(left or [])
    right_set = set(right or [])
    if not left_set and not right_set:
        return 0.0
    return len(left_set & right_set) / (len(left_set | right_set) + 1e-8)


def course_tag_similarity(first: dict, second: dict) -> float:
    """两门课程的标签相似度，用于 MMR 去重。"""
    return tag_jaccard(first.get("tags") or [], second.get("tags") or [])


@dataclass
class CourseCatalog:
    """课程库的运行时视图：课程、模块、TF-IDF 与教师质量。"""

    courses: list[dict] = field(default_factory=list)
    by_id: dict[int, dict] = field(default_factory=dict)
    modules: dict[int, list[dict]] = field(default_factory=dict)
    tfidf: Any = None
    matrix: Any = None
    global_quality: float = 4.0

    def get(self, course_id: int) -> dict | None:
        return self.by_id.get(int(course_id))

    def modules_of(self, course_id: int) -> list[dict]:
        return list(self.modules.get(int(course_id), []))

    def __len__(self) -> int:
        return len(self.courses)


def build_catalog(courses: list[dict], modules: dict[int, list[dict]] | None = None) -> CourseCatalog:
    """构建课程库视图：补全教师质量、建立索引并拟合 TF-IDF。"""
    modules = modules or {}
    quality_mean = global_quality_mean(courses)
    normalized: list[dict] = []
    for course in courses:
        item = dict(course)
        item["tags"] = list(item.get("tags") or [])
        item["prereq"] = list(item.get("prereq") or [])
        item["teacher_style_tags"] = list(item.get("teacher_style_tags") or [])
        item["quality"] = teacher_quality(item, quality_mean)
        item["level"] = float(item.get("difficulty", 3))
        normalized.append(item)

    tfidf, matrix = fit_course_vectors(normalized)
    by_id = {int(course["course_id"]): course for course in normalized}
    return CourseCatalog(
        courses=normalized,
        by_id=by_id,
        modules={int(key): value for key, value in modules.items()},
        tfidf=tfidf,
        matrix=matrix,
        global_quality=quality_mean,
    )


def content_similarity(
    profile: UserProfile,
    courses: list[dict],
    tfidf: Any,
    matrix: Any,
) -> np.ndarray:
    """画像与课程的内容相似度（0~1），三个分量按 0.55/0.25/0.20 融合。"""
    if not courses:
        return np.zeros(0, dtype=float)

    if tfidf is None or matrix is None:
        text_sim = np.zeros(len(courses), dtype=float)
    else:
        query = " ".join(
            list(profile.pref_tags)
            + [profile.format_name, profile.major, profile.assessment]
        )
        tokens = " ".join(tokenize(query))
        if not tokens.strip():
            text_sim = np.zeros(len(courses), dtype=float)
        else:
            query_vector = tfidf.transform([tokens])
            text_sim = np.asarray(cosine_similarity(query_vector, matrix)).ravel()

    user_tags = set(profile.pref_tags)
    tag_sim = np.array(
        [tag_jaccard(user_tags, course.get("tags") or []) for course in courses],
        dtype=float,
    )
    format_sim = np.array(
        [1.0 if course.get("format") == profile.format_name else 0.0 for course in courses],
        dtype=float,
    )
    return (
        config.CONTENT_TEXT_WEIGHT * text_sim
        + config.CONTENT_TAG_WEIGHT * tag_sim
        + config.CONTENT_FORMAT_WEIGHT * format_sim
    )
