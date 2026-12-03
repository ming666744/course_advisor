"""生成模拟数据并写入 SQLite 与 data/raw/*.csv。

用法（在 course_advisor 目录下）：
    python scripts/build_dataset.py
    python scripts/build_dataset.py --seed 20260101
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

import config  # noqa: E402
from src import db, generator, preprocess  # noqa: E402


def build(seed: int, reference_date: str | None) -> dict:
    config.ensure_directories()
    print("[1/4] 生成模拟数据 ...")
    frames = generator.generate_all(seed=seed, reference_date=reference_date)
    check = preprocess.check_dataset(frames)
    if check["issues"]:
        print("数据检查发现问题：")
        for issue in check["issues"]:
            print("  -", issue)
    else:
        print("数据完整性检查通过")

    print("[2/4] 写出原始 CSV ...")
    generator.write_raw_csvs(frames)

    print("[3/4] 重建数据库 ...")
    db.init_db()
    db.reset_database()

    print("[4/4] 写入数据表 ...")
    db.bulk_insert_teachers(frames["teachers"].to_dict("records"))
    db.bulk_insert_courses(frames["courses"].to_dict("records"))
    db.bulk_insert_modules(frames["course_modules"].to_dict("records"))
    db.bulk_insert_users(frames["users"].to_dict("records"))
    db.bulk_insert_questionnaires(frames["questionnaires"].to_dict("records"))
    db.bulk_insert_enrollments(frames["enrollments"].to_dict("records"))
    db.bulk_insert_progress(frames["progress_records"].to_dict("records"))
    db.bulk_insert_plans(frames["study_plans"].to_dict("records"))

    counts = db.table_counts()
    summary = pd.DataFrame(
        [{"数据表": table, "记录数": count} for table, count in counts.items()]
    )
    print(summary.to_string(index=False))
    print(f"\n数据库位置：{config.DB_PATH}")
    print(f"演示学生账号：student001 ~ student{config.N_USERS:03d}，密码 {config.DEMO_PASSWORD}")
    print(f"管理员账号：{config.ADMIN_USERNAME}，密码 {config.ADMIN_PASSWORD}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="生成课程推荐系统模拟数据")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument(
        "--reference-date",
        type=str,
        default=config.DATA_REFERENCE_DATE,
        help="模拟数据基准日期，格式 YYYY-MM-DD",
    )
    args = parser.parse_args()
    build(args.seed, args.reference_date)


if __name__ == "__main__":
    main()
