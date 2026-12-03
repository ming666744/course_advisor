"""离线评估：留一法 + 1:99 负采样，比较 Popular / Content / Hybrid 及消融版本。

指标：Precision@K、Recall@K、NDCG@K、覆盖率、列表内多样性；
同时报告冷启动用户（训练交互少于 5 条）与普通用户的分组结果。
"""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np

import config
from src import data_utils, db, recommender
from src.business_services import ProfileService, load_catalog
from src.course_features import content_similarity, course_tag_similarity

METHODS = ["Popular", "Content", "Hybrid", "Hybrid-CF", "Hybrid-MMR"]

NO_CF_WEIGHTS = {
    "content": 0.625,
    "cf": 0.0,
    "difficulty": 0.1875,
    "quality": 0.125,
    "novelty": 0.0625,
}


def _prepare_splits() -> tuple[dict[int, list[dict]], dict[int, list[dict]]]:
    """每个用户最后一次选课作为测试正样本，其余作为训练。"""
    grouped: dict[int, list[dict]] = defaultdict(list)
    for enrollment in db.list_enrollments():
        if enrollment.get("status") not in ("active", "completed"):
            continue
        grouped[int(enrollment["user_id"])].append(enrollment)

    train: dict[int, list[dict]] = {}
    test: dict[int, list[dict]] = {}
    for user_id, rows in grouped.items():
        rows.sort(key=lambda item: (item.get("created_at", ""), int(item["enrollment_id"])))
        train[user_id] = rows[:-1]
        test[user_id] = [rows[-1]]
    return train, test


def _ranking_metrics(ranked_ids: list[int], test_id: int, k: int) -> dict:
    top = [int(item) for item in ranked_ids[:k]]
    if test_id in top:
        rank = top.index(test_id)
        return {
            "precision": 1.0 / k,
            "recall": 1.0,
            "ndcg": 1.0 / math.log2(rank + 2),
            "hit": 1.0,
        }
    return {"precision": 0.0, "recall": 0.0, "ndcg": 0.0, "hit": 0.0}


def _diversity(course_ids: list[int], catalog) -> float:
    courses = [catalog.get(course_id) for course_id in course_ids]
    courses = [course for course in courses if course is not None]
    if len(courses) < 2:
        return 0.0
    values = []
    for i in range(len(courses)):
        for j in range(i + 1, len(courses)):
            values.append(1.0 - course_tag_similarity(courses[i], courses[j]))
    return float(np.mean(values)) if values else 0.0


def _rank_by_scores(scores: np.ndarray, course_ids: list[int], k: int) -> list[int]:
    order = np.argsort(-scores, kind="stable")[:k]
    return [course_ids[int(index)] for index in order]


def evaluate(
    repeats: int = 5,
    top_k: int = config.RECOMMEND_TOP_K,
    seed: int = config.RANDOM_SEED,
) -> dict:
    """运行完整离线评估，返回可直接打印/落盘的结构化结果。"""
    started_at = time.perf_counter()
    catalog = load_catalog()
    if not catalog.courses:
        raise RuntimeError("课程库为空，请先运行 scripts/build_dataset.py")

    train_splits, test_splits = _prepare_splits()
    profile_service = ProfileService()
    profiles: dict[int, Any] = {}
    for user_id in train_splits:
        user_profile = profile_service.get_profile(user_id)
        if user_profile is not None:
            user_profile.user_id = user_id
            profiles[user_id] = user_profile

    user_ids = sorted(user_id for user_id in profiles if user_id in test_splits)
    if not user_ids:
        raise RuntimeError("没有可用于评估的用户（缺少问卷或选课记录）")

    # 训练交互索引与热门度
    train_rows = [
        enrollment
        for user_id in user_ids
        for enrollment in train_splits[user_id]
    ]
    index = recommender.build_interaction_index(train_rows)
    popularity = Counter(
        int(enrollment["course_id"]) for enrollment in train_rows
    )

    all_course_ids = [int(course["course_id"]) for course in catalog.courses]
    position_by_id = {
        int(course["course_id"]): position
        for position, course in enumerate(catalog.courses)
    }
    quality_values = np.array(
        [recommender.quality_score(course) for course in catalog.courses], dtype=float
    )
    difficulty_values = np.array(
        [
            [
                1.0
                - abs(float(course["difficulty"]) - profiles[user_id].level) / 4.0
                for course in catalog.courses
            ]
            for user_id in user_ids
        ],
        dtype=float,
    )
    difficulty_by_user = {
        user_id: np.clip(difficulty_values[position], 0.0, 1.0)
        for position, user_id in enumerate(user_ids)
    }

    content_by_user: dict[int, np.ndarray] = {}
    cf_by_user: dict[int, np.ndarray] = {}
    for user_id in user_ids:
        content_by_user[user_id] = content_similarity(
            profiles[user_id], catalog.courses, catalog.tfidf, catalog.matrix
        )
        cf_by_user[user_id] = recommender.cf_scores(user_id, all_course_ids, index)

    rng = np.random.default_rng(seed)
    accum: dict[str, dict[str, list[float]]] = {
        method: {
            "precision": [],
            "recall": [],
            "ndcg": [],
            "coverage": [],
            "diversity": [],
        }
        for method in METHODS
    }
    group_accum = {
        "cold": {"precision": [], "recall": [], "ndcg": []},
        "warm": {"precision": [], "recall": [], "ndcg": []},
    }
    runtime = {method: 0.0 for method in METHODS}

    for _repeat in range(max(1, repeats)):
        recommended: dict[str, set[int]] = {method: set() for method in METHODS}
        diversity_values: dict[str, list[float]] = {method: [] for method in METHODS}
        method_metrics = {
            method: {"precision": [], "recall": [], "ndcg": []}
            for method in METHODS
        }

        for user_id in user_ids:
            user_profile = profiles[user_id]
            test_id = int(test_splits[user_id][0]["course_id"])
            train_ids = {
                int(item["course_id"]) for item in train_splits[user_id]
            }
            negative_pool = [
                course_id
                for course_id in all_course_ids
                if course_id not in train_ids and course_id != test_id
            ]
            sample_size = min(99, len(negative_pool))
            if sample_size <= 0:
                continue
            negatives = [
                int(value)
                for value in rng.choice(negative_pool, size=sample_size, replace=False)
            ]
            candidate_ids = [test_id] + negatives
            positions = [position_by_id[course_id] for course_id in candidate_ids]
            candidates = [catalog.courses[position] for position in positions]

            content = content_by_user[user_id][positions]
            cf = cf_by_user[user_id][positions]
            factors = {
                "content": np.clip(content, 0.0, 1.0),
                "cf": np.clip(cf, 0.0, 1.0),
                "difficulty": difficulty_by_user[user_id][positions],
                "quality": quality_values[positions],
                "novelty": np.ones(len(candidate_ids)),
            }
            scores = recommender.weighted_scores(factors)
            scores_no_cf = recommender.weighted_scores(factors, NO_CF_WEIGHTS)

            method_lists: dict[str, list[int]] = {}

            start = time.perf_counter()
            method_lists["Popular"] = [
                course_id
                for course_id, _count in sorted(
                    ((course_id, popularity.get(course_id, 0)) for course_id in candidate_ids),
                    key=lambda item: (-item[1], item[0]),
                )[:top_k]
            ]
            runtime["Popular"] += time.perf_counter() - start

            start = time.perf_counter()
            method_lists["Content"] = _rank_by_scores(content, candidate_ids, top_k)
            runtime["Content"] += time.perf_counter() - start

            start = time.perf_counter()
            selected = recommender.mmr_rerank(candidates, scores, top_k, config.MMR_LAMBDA)
            method_lists["Hybrid"] = [candidate_ids[index] for index in selected]
            runtime["Hybrid"] += time.perf_counter() - start

            start = time.perf_counter()
            selected_no_cf = recommender.mmr_rerank(
                candidates, scores_no_cf, top_k, config.MMR_LAMBDA
            )
            method_lists["Hybrid-CF"] = [
                candidate_ids[index] for index in selected_no_cf
            ]
            runtime["Hybrid-CF"] += time.perf_counter() - start

            start = time.perf_counter()
            method_lists["Hybrid-MMR"] = _rank_by_scores(
                scores, candidate_ids, top_k
            )
            runtime["Hybrid-MMR"] += time.perf_counter() - start

            for method, ranked in method_lists.items():
                metrics = _ranking_metrics(ranked, test_id, top_k)
                method_metrics[method]["precision"].append(metrics["precision"])
                method_metrics[method]["recall"].append(metrics["recall"])
                method_metrics[method]["ndcg"].append(metrics["ndcg"])
                recommended[method].update(ranked)
                diversity_values[method].append(_diversity(ranked, catalog))

            hybrid_metrics = _ranking_metrics(
                method_lists["Hybrid"], test_id, top_k
            )
            group = "cold" if len(train_ids) < 5 else "warm"
            group_accum[group]["precision"].append(hybrid_metrics["precision"])
            group_accum[group]["recall"].append(hybrid_metrics["recall"])
            group_accum[group]["ndcg"].append(hybrid_metrics["ndcg"])

        for method in METHODS:
            accum[method]["precision"].append(
                float(np.mean(method_metrics[method]["precision"]))
                if method_metrics[method]["precision"]
                else 0.0
            )
            accum[method]["recall"].append(
                float(np.mean(method_metrics[method]["recall"]))
                if method_metrics[method]["recall"]
                else 0.0
            )
            accum[method]["ndcg"].append(
                float(np.mean(method_metrics[method]["ndcg"]))
                if method_metrics[method]["ndcg"]
                else 0.0
            )
            accum[method]["coverage"].append(
                len(recommended[method]) / max(1, len(catalog.courses))
            )
            accum[method]["diversity"].append(
                float(np.mean(diversity_values[method]))
                if diversity_values[method]
                else 0.0
            )

    methods = {}
    for method in METHODS:
        methods[method] = {
            f"Precision@{top_k}": round(float(np.mean(accum[method]["precision"])), 4),
            f"Recall@{top_k}": round(float(np.mean(accum[method]["recall"])), 4),
            f"NDCG@{top_k}": round(float(np.mean(accum[method]["ndcg"])), 4),
            "Coverage": round(float(np.mean(accum[method]["coverage"])), 4),
            "Diversity": round(float(np.mean(accum[method]["diversity"])), 4),
        }

    groups = {}
    cold_users = sum(
        1 for user_id in user_ids if len(train_splits.get(user_id, [])) < 5
    )
    for group, values in group_accum.items():
        groups[group] = {
            "users": cold_users if group == "cold" else len(user_ids) - cold_users,
            f"Precision@{top_k}": round(
                float(np.mean(values["precision"])) if values["precision"] else 0.0, 4
            ),
            f"Recall@{top_k}": round(
                float(np.mean(values["recall"])) if values["recall"] else 0.0, 4
            ),
            f"NDCG@{top_k}": round(
                float(np.mean(values["ndcg"])) if values["ndcg"] else 0.0, 4
            ),
        }

    return {
        "meta": {
            "users": len(user_ids),
            "courses": len(catalog.courses),
            "repeats": max(1, repeats),
            "top_k": top_k,
            "seed": seed,
            "elapsed_seconds": round(time.perf_counter() - started_at, 2),
        },
        "methods": methods,
        "groups": groups,
        "runtime": {key: round(value, 4) for key, value in runtime.items()},
    }


def format_markdown(result: dict) -> str:
    """把评估结果转成 Markdown 表格，便于写入 outputs/eval_report.md。"""
    top_k = result["meta"]["top_k"]
    headers = [
        "方法",
        f"Precision@{top_k}",
        f"Recall@{top_k}",
        f"NDCG@{top_k}",
        "覆盖率",
        "多样性",
        "耗时(s)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for method, metrics in result["methods"].items():
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s |"
            % (
                method,
                metrics[f"Precision@{top_k}"],
                metrics[f"Recall@{top_k}"],
                metrics[f"NDCG@{top_k}"],
                metrics["Coverage"],
                metrics["Diversity"],
                result["runtime"].get(method, 0.0),
            )
        )
    lines.append("")
    lines.append("分组结果（Hybrid）：")
    for group, metrics in result["groups"].items():
        lines.append(
            "- %s：用户 %d，Precision@%d %.4f，Recall@%d %.4f，NDCG@%d %.4f"
            % (
                "冷启动" if group == "cold" else "普通用户",
                metrics["users"],
                top_k,
                metrics[f"Precision@{top_k}"],
                top_k,
                metrics[f"Recall@{top_k}"],
                top_k,
                metrics[f"NDCG@{top_k}"],
            )
        )
    return "\n".join(lines)
