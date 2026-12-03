"""离线评估脚本：留一法 + 负采样，输出推荐指标、基线与消融结果。

用法（在 course_advisor 目录下）：
    python scripts/train_eval.py
    python scripts/train_eval.py --repeats 5 --top-k 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from src import db, evaluator  # noqa: E402


def _setup_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def _save_outputs(result: dict, top_k: int) -> None:
    config.ensure_directories()
    metrics_rows = []
    for method, metrics in result["methods"].items():
        row = {"method": method}
        row.update(metrics)
        row["runtime_seconds"] = result["runtime"].get(method, 0.0)
        metrics_rows.append(row)
    frame = pd.DataFrame(metrics_rows)
    frame.to_csv(config.OUTPUT_DIR / "eval_results.csv", index=False, encoding="utf-8-sig")

    markdown = evaluator.format_markdown(result)
    (config.OUTPUT_DIR / "eval_report.md").write_text(
        "# 推荐模型离线评估\n\n" + markdown + "\n", encoding="utf-8"
    )

    _plot_metrics(result, top_k)


def _plot_metrics(result: dict, top_k: int) -> None:
    methods = list(result["methods"].keys())
    precision_key = f"Precision@{top_k}"
    recall_key = f"Recall@{top_k}"
    ndcg_key = f"NDCG@{top_k}"
    precision = [result["methods"][method][precision_key] for method in methods]
    recall = [result["methods"][method][recall_key] for method in methods]
    ndcg = [result["methods"][method][ndcg_key] for method in methods]

    x = range(len(methods))
    width = 0.26
    figure, axis = plt.subplots(figsize=(9.5, 4.8))
    axis.bar([value - width for value in x], precision, width, label="Precision@K", color="#3B6EA5")
    axis.bar(list(x), recall, width, label="Recall@K", color="#E8A33D")
    axis.bar([value + width for value in x], ndcg, width, label="NDCG@K", color="#1B8A5A")
    axis.set_xticks(list(x))
    axis.set_xticklabels(methods, rotation=0)
    axis.set_ylabel("指标值")
    axis.set_title("推荐方法对比（留一法，1:99 负采样）")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(config.OUTPUT_DIR / "eval_metrics.png", dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="课程推荐离线评估")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=config.RECOMMEND_TOP_K)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    args = parser.parse_args()

    if db.is_database_empty():
        print("数据库为空，请先运行：python scripts/build_dataset.py")
        return

    _setup_matplotlib()
    print("开始评估（留一法 + 1:99 负采样）...")
    result = evaluator.evaluate(
        repeats=args.repeats, top_k=args.top_k, seed=args.seed
    )
    print(json.dumps(result["meta"], ensure_ascii=False, indent=2))
    print("\n" + evaluator.format_markdown(result))
    _save_outputs(result, args.top_k)
    print(f"\n结果已保存到：{config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()
