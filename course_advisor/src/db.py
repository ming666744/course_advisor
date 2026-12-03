"""SQLite 数据访问层：建表、连接管理、用户/课程/选课/进度/计划的增删改查。

约定：
1. 所有对外函数都接收一个已打开的 connection，事务由调用方的 with 块统一提交；
2. 所有 SQL 均使用参数化占位符，禁止字符串拼接用户输入；
3. 列表型字段（tags、prereq、answers、plan 等）统一以 JSON 文本入库，
   读取时在数据访问层解码，业务层拿到的始终是 Python 对象。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import math
import re
import secrets
import sqlite3
from contextlib import contextmanager
from typing import Any, Iterable, Iterator

import numpy as np

import config
from src import data_utils

# ---------------------------------------------------------------------------
# 建表语句
# ---------------------------------------------------------------------------
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    user_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    major         TEXT NOT NULL DEFAULT '理科',
    grade         TEXT NOT NULL DEFAULT '大二',
    role          TEXT NOT NULL DEFAULT 'student',
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS questionnaires (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id      INTEGER NOT NULL UNIQUE REFERENCES users(user_id) ON DELETE CASCADE,
    answers_json TEXT NOT NULL,
    ability      REAL NOT NULL DEFAULT 0.5,
    profile_json TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS teachers (
    teacher_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    name         TEXT NOT NULL,
    title        TEXT NOT NULL DEFAULT '讲师',
    style_tags   TEXT NOT NULL DEFAULT '[]',
    rating       REAL NOT NULL DEFAULT 4.0,
    rating_count INTEGER NOT NULL DEFAULT 0,
    intro        TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS courses (
    course_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    name         TEXT NOT NULL,
    direction    TEXT NOT NULL,
    tags         TEXT NOT NULL DEFAULT '[]',
    difficulty   INTEGER NOT NULL DEFAULT 3,
    total_hours  REAL NOT NULL DEFAULT 32,
    weekly_hours REAL NOT NULL DEFAULT 4,
    weeks        INTEGER NOT NULL DEFAULT 12,
    format       TEXT NOT NULL DEFAULT '混合式',
    assessment   TEXT NOT NULL DEFAULT '课程项目',
    capacity     INTEGER NOT NULL DEFAULT 50,
    teacher_id   INTEGER REFERENCES teachers(teacher_id) ON DELETE SET NULL,
    intro        TEXT NOT NULL DEFAULT '',
    prereq       TEXT NOT NULL DEFAULT '[]',
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS course_modules (
    module_id INTEGER PRIMARY KEY AUTOINCREMENT,
    course_id INTEGER NOT NULL REFERENCES courses(course_id) ON DELETE CASCADE,
    seq       INTEGER NOT NULL,
    title     TEXT NOT NULL,
    hours     REAL NOT NULL DEFAULT 4,
    kp_tags   TEXT NOT NULL DEFAULT '[]',
    UNIQUE (course_id, seq)
);

CREATE TABLE IF NOT EXISTS enrollments (
    enrollment_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    course_id     INTEGER NOT NULL REFERENCES courses(course_id) ON DELETE CASCADE,
    status        TEXT NOT NULL DEFAULT 'active',
    start_date    TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS progress_records (
    progress_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    enrollment_id    INTEGER NOT NULL REFERENCES enrollments(enrollment_id) ON DELETE CASCADE,
    module_seq       INTEGER NOT NULL,
    completed        INTEGER NOT NULL DEFAULT 0,
    hours            REAL NOT NULL DEFAULT 0,
    quiz             REAL,
    self_difficulty  INTEGER,
    note             TEXT NOT NULL DEFAULT '',
    created_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS study_plans (
    plan_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    enrollment_id INTEGER NOT NULL REFERENCES enrollments(enrollment_id) ON DELETE CASCADE,
    version       INTEGER NOT NULL DEFAULT 1,
    plan_json     TEXT NOT NULL,
    capacity      REAL NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL,
    UNIQUE (enrollment_id, version)
);

CREATE INDEX IF NOT EXISTS idx_questionnaires_user ON questionnaires(user_id);
CREATE INDEX IF NOT EXISTS idx_courses_direction ON courses(direction);
CREATE INDEX IF NOT EXISTS idx_courses_teacher ON courses(teacher_id);
CREATE INDEX IF NOT EXISTS idx_modules_course ON course_modules(course_id, seq);
CREATE INDEX IF NOT EXISTS idx_enrollments_user ON enrollments(user_id);
CREATE INDEX IF NOT EXISTS idx_enrollments_course ON enrollments(course_id);
CREATE INDEX IF NOT EXISTS idx_progress_enrollment ON progress_records(enrollment_id, created_at);
CREATE INDEX IF NOT EXISTS idx_plans_enrollment ON study_plans(enrollment_id, version DESC);
"""

TABLE_ORDER = [
    "study_plans",
    "progress_records",
    "enrollments",
    "course_modules",
    "courses",
    "questionnaires",
    "users",
    "teachers",
]

PASSWORD_ITERATIONS = 120_000
_USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_\u4e00-\u9fa5]{3,20}$")


# ---------------------------------------------------------------------------
# 连接与初始化
# ---------------------------------------------------------------------------
@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """打开连接并在退出时提交；异常时回滚。"""
    config.ensure_directories()
    conn = sqlite3.connect(str(config.DB_PATH), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 8000")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """首次运行时建表；已存在则跳过。"""
    config.ensure_directories()
    with get_connection() as conn:
        conn.executescript(SCHEMA_SQL)


def reset_database() -> None:
    """清空全部业务表（供 build_dataset.py 重建模拟数据使用）。"""
    config.ensure_directories()
    with get_connection() as conn:
        for table in TABLE_ORDER:
            conn.execute(f"DROP TABLE IF EXISTS {table}")
        conn.executescript(SCHEMA_SQL)


def db_file_mtime() -> float:
    """数据库文件最后修改时间，供 Streamlit 缓存失效使用。"""
    try:
        return config.DB_PATH.stat().st_mtime
    except OSError:
        return 0.0


def is_database_empty() -> bool:
    try:
        with get_connection() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM courses").fetchone()
        return int(row["n"]) == 0
    except sqlite3.DatabaseError:
        return True


def table_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    with get_connection() as conn:
        for table in TABLE_ORDER:
            try:
                row = conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
                counts[table] = int(row["n"])
            except sqlite3.DatabaseError:
                counts[table] = 0
    return counts


# ---------------------------------------------------------------------------
# 密码与用户
# ---------------------------------------------------------------------------
def hash_password(
    password: str, iterations: int = PASSWORD_ITERATIONS, salt: str | None = None
) -> str:
    """PBKDF2-HMAC-SHA256 加盐哈希，格式：pbkdf2_sha256$迭代次数$盐$摘要。

    salt 仅供模拟数据生成时固定随机性使用，真实注册必须留空以生成随机盐。
    """
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations
    )
    encoded = base64.b64encode(digest).decode("ascii")
    return f"pbkdf2_sha256${iterations}${salt}${encoded}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algorithm, iterations, salt, encoded = stored.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt.encode("utf-8"), int(iterations)
        )
        return hmac.compare_digest(base64.b64encode(digest).decode("ascii"), encoded)
    except (ValueError, TypeError):
        return False


def _public_user(row: sqlite3.Row | dict | None) -> dict | None:
    if row is None:
        return None
    data = dict(row)
    data.pop("password_hash", None)
    data["user_id"] = int(data["user_id"])
    return data


def create_user(
    username: str,
    password: str,
    major: str = "理科",
    grade: str = "大二",
    role: str = "student",
) -> dict:
    username = (username or "").strip()
    if not _USERNAME_PATTERN.fullmatch(username):
        raise ValueError("用户名需为 3~20 位中文、字母、数字或下划线")
    if len(password or "") < 6:
        raise ValueError("密码至少 6 位")
    if major not in config.MAJORS:
        major = "理科"
    if grade not in config.GRADES:
        grade = "大二"
    with get_connection() as conn:
        exists = conn.execute(
            "SELECT 1 FROM users WHERE username = ?", (username,)
        ).fetchone()
        if exists:
            raise ValueError("该用户名已被注册")
        cursor = conn.execute(
            "INSERT INTO users (username, password_hash, major, grade, role, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                username,
                hash_password(password),
                major,
                grade,
                role,
                data_utils.now_iso(),
            ),
        )
        user_id = int(cursor.lastrowid)
    return get_user(user_id)  # type: ignore[return-value]


def get_user(user_id: int) -> dict | None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT user_id, username, major, grade, role, created_at "
            "FROM users WHERE user_id = ?",
            (int(user_id),),
        ).fetchone()
    return _public_user(row)


def get_user_by_username(username: str) -> dict | None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT user_id, username, major, grade, role, created_at "
            "FROM users WHERE username = ?",
            ((username or "").strip(),),
        ).fetchone()
    return _public_user(row)


def verify_login(username: str, password: str) -> dict | None:
    """校验账号密码；成功返回不含密码哈希的用户字典。"""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?", ((username or "").strip(),)
        ).fetchone()
    if row is None:
        return None
    if not verify_password(password, row["password_hash"]):
        return None
    return _public_user(row)


def update_user_basic(user_id: int, major: str | None = None, grade: str | None = None) -> None:
    fields: list[str] = []
    values: list[Any] = []
    if major in config.MAJORS:
        fields.append("major = ?")
        values.append(major)
    if grade in config.GRADES:
        fields.append("grade = ?")
        values.append(grade)
    if not fields:
        return
    values.append(int(user_id))
    with get_connection() as conn:
        conn.execute(f"UPDATE users SET {', '.join(fields)} WHERE user_id = ?", values)


def list_users(role: str | None = None) -> list[dict]:
    sql = (
        "SELECT user_id, username, major, grade, role, created_at FROM users"
    )
    params: list[Any] = []
    if role:
        sql += " WHERE role = ?"
        params.append(role)
    sql += " ORDER BY user_id"
    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_public_user(row) for row in rows]  # type: ignore[misc]


def count_users(role: str | None = None) -> int:
    with get_connection() as conn:
        if role:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM users WHERE role = ?", (role,)
            ).fetchone()
        else:
            row = conn.execute("SELECT COUNT(*) AS n FROM users").fetchone()
    return int(row["n"])


# ---------------------------------------------------------------------------
# 问卷与画像快照
# ---------------------------------------------------------------------------
def save_questionnaire(
    user_id: int, answers: dict, ability: float, profile: dict
) -> None:
    payload = (
        data_utils.json_dumps(answers),
        float(ability),
        data_utils.json_dumps(profile),
        data_utils.now_iso(),
        int(user_id),
    )
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO questionnaires (answers_json, ability, profile_json, created_at, user_id) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(user_id) DO UPDATE SET "
            "answers_json = excluded.answers_json, ability = excluded.ability, "
            "profile_json = excluded.profile_json, created_at = excluded.created_at",
            payload,
        )


def save_profile_snapshot(user_id: int, profile: dict) -> None:
    """只更新画像 JSON（用于学习行为的指数滑动平均）。"""
    with get_connection() as conn:
        conn.execute(
            "UPDATE questionnaires SET profile_json = ? WHERE user_id = ?",
            (data_utils.json_dumps(profile), int(user_id)),
        )


def _questionnaire_from_row(row: sqlite3.Row | dict | None) -> dict | None:
    if row is None:
        return None
    data = dict(row)
    data["answers"] = data_utils.safe_json_loads(data.pop("answers_json", "{}"), {})
    data["profile"] = data_utils.safe_json_loads(data.pop("profile_json", "{}"), {})
    data["ability"] = float(data.get("ability", 0.5))
    data["user_id"] = int(data["user_id"])
    return data


def get_questionnaire(user_id: int) -> dict | None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM questionnaires WHERE user_id = ?", (int(user_id),)
        ).fetchone()
    return _questionnaire_from_row(row)


def list_questionnaires() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM questionnaires ORDER BY user_id").fetchall()
    return [_questionnaire_from_row(row) for row in rows]  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 教师
# ---------------------------------------------------------------------------
def _teacher_from_row(row: sqlite3.Row | dict | None) -> dict | None:
    if row is None:
        return None
    data = dict(row)
    data["style_tags"] = data_utils.safe_json_loads(data.get("style_tags"), [])
    data["teacher_id"] = int(data["teacher_id"])
    data["rating"] = float(data.get("rating", 4.0))
    data["rating_count"] = int(data.get("rating_count", 0))
    return data


def insert_teacher(
    name: str,
    title: str = "讲师",
    style_tags: Iterable[str] | None = None,
    rating: float = 4.0,
    rating_count: int = 0,
    intro: str = "",
) -> int:
    with get_connection() as conn:
        cursor = conn.execute(
            "INSERT INTO teachers (name, title, style_tags, rating, rating_count, intro) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                name.strip(),
                title,
                data_utils.json_dumps(list(style_tags or [])),
                float(rating),
                int(rating_count),
                intro.strip(),
            ),
        )
        return int(cursor.lastrowid)


def get_teacher(teacher_id: int) -> dict | None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM teachers WHERE teacher_id = ?", (int(teacher_id),)
        ).fetchone()
    return _teacher_from_row(row)


def list_teachers() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM teachers ORDER BY teacher_id").fetchall()
    return [_teacher_from_row(row) for row in rows]  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 课程与模块
# ---------------------------------------------------------------------------
_COURSE_SELECT = """
SELECT c.*,
       t.name         AS teacher_name,
       t.title        AS teacher_title,
       t.style_tags   AS teacher_style_tags,
       t.rating       AS teacher_rating,
       t.rating_count AS teacher_rating_count,
       t.intro        AS teacher_intro,
       (SELECT COUNT(*) FROM enrollments e
         WHERE e.course_id = c.course_id AND e.status = 'active') AS enrolled
FROM courses c
LEFT JOIN teachers t ON c.teacher_id = t.teacher_id
"""


def _course_from_row(row: sqlite3.Row | dict | None) -> dict | None:
    if row is None:
        return None
    data = dict(row)
    data["tags"] = data_utils.safe_json_loads(data.get("tags"), [])
    data["prereq"] = data_utils.safe_json_loads(data.get("prereq"), [])
    data["teacher_style_tags"] = data_utils.safe_json_loads(
        data.get("teacher_style_tags"), []
    )
    data["course_id"] = int(data["course_id"])
    data["difficulty"] = int(data.get("difficulty", 3))
    data["capacity"] = int(data.get("capacity", 50))
    data["weeks"] = int(data.get("weeks", 12))
    data["total_hours"] = float(data.get("total_hours", 32))
    data["weekly_hours"] = float(data.get("weekly_hours", 4))
    data["enrolled"] = int(data.get("enrolled", 0))
    data["teacher_id"] = (
        int(data["teacher_id"]) if data.get("teacher_id") is not None else None
    )
    data["teacher_rating"] = float(data.get("teacher_rating") or 0.0)
    data["teacher_rating_count"] = int(data.get("teacher_rating_count") or 0)
    data["teacher_name"] = data.get("teacher_name") or "待定"
    data["teacher_title"] = data.get("teacher_title") or ""
    data["teacher_intro"] = data.get("teacher_intro") or ""
    return data


def insert_course(course: dict, modules: Iterable[dict] | None = None) -> int:
    """新增课程并可同时写入章节目录。"""
    with get_connection() as conn:
        cursor = conn.execute(
            "INSERT INTO courses (name, direction, tags, difficulty, total_hours, "
            "weekly_hours, weeks, format, assessment, capacity, teacher_id, intro, "
            "prereq, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                course["name"].strip(),
                course["direction"],
                data_utils.json_dumps(list(course.get("tags") or [])),
                int(course.get("difficulty", 3)),
                float(course.get("total_hours", 32)),
                float(course.get("weekly_hours", 4)),
                int(course.get("weeks", 12)),
                course.get("format", "混合式"),
                course.get("assessment", "课程项目"),
                int(course.get("capacity", 50)),
                course.get("teacher_id"),
                (course.get("intro") or "").strip(),
                data_utils.json_dumps(list(course.get("prereq") or [])),
                data_utils.now_iso(),
            ),
        )
        course_id = int(cursor.lastrowid)
        if modules:
            _insert_modules(conn, course_id, modules)
        return course_id


def _insert_modules(
    conn: sqlite3.Connection, course_id: int, modules: Iterable[dict]
) -> None:
    rows = []
    for index, module in enumerate(modules, start=1):
        rows.append(
            (
                course_id,
                int(module.get("seq", index)),
                module.get("title", f"第 {index} 章"),
                float(module.get("hours", 4)),
                data_utils.json_dumps(list(module.get("kp_tags") or [])),
            )
        )
    conn.executemany(
        "INSERT INTO course_modules (course_id, seq, title, hours, kp_tags) "
        "VALUES (?, ?, ?, ?, ?)",
        rows,
    )


def list_courses() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(_COURSE_SELECT + " ORDER BY c.course_id").fetchall()
    return [_course_from_row(row) for row in rows]  # type: ignore[misc]


def get_course(course_id: int) -> dict | None:
    with get_connection() as conn:
        row = conn.execute(
            _COURSE_SELECT + " WHERE c.course_id = ?", (int(course_id),)
        ).fetchone()
    return _course_from_row(row)


def count_course_enrolled(course_id: int) -> int:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM enrollments WHERE course_id = ? AND status = 'active'",
            (int(course_id),),
        ).fetchone()
    return int(row["n"])


def _module_from_row(row: sqlite3.Row | dict) -> dict:
    data = dict(row)
    data["module_id"] = int(data["module_id"])
    data["course_id"] = int(data["course_id"])
    data["seq"] = int(data["seq"])
    data["hours"] = float(data["hours"])
    data["kp_tags"] = data_utils.safe_json_loads(data.get("kp_tags"), [])
    return data


def list_modules(course_id: int) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM course_modules WHERE course_id = ? ORDER BY seq",
            (int(course_id),),
        ).fetchall()
    return [_module_from_row(row) for row in rows]


def list_all_modules() -> dict[int, list[dict]]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM course_modules ORDER BY course_id, seq"
        ).fetchall()
    grouped: dict[int, list[dict]] = {}
    for row in rows:
        module = _module_from_row(row)
        grouped.setdefault(module["course_id"], []).append(module)
    return grouped


# ---------------------------------------------------------------------------
# 选课
# ---------------------------------------------------------------------------
_ENROLLMENT_SELECT = """
SELECT e.*, c.name AS course_name, c.direction, c.weeks, c.weekly_hours,
       c.difficulty, c.format, c.teacher_id
FROM enrollments e
JOIN courses c ON e.course_id = c.course_id
"""


def _enrollment_from_row(row: sqlite3.Row | dict) -> dict:
    data = dict(row)
    data["enrollment_id"] = int(data["enrollment_id"])
    data["user_id"] = int(data["user_id"])
    data["course_id"] = int(data["course_id"])
    data["weeks"] = int(data.get("weeks") or 12)
    data["weekly_hours"] = float(data.get("weekly_hours") or 4)
    data["difficulty"] = int(data.get("difficulty") or 3)
    return data


def create_enrollment(
    user_id: int,
    course_id: int,
    start_date: str | None = None,
    status: str = "active",
    created_at: str | None = None,
) -> int:
    with get_connection() as conn:
        cursor = conn.execute(
            "INSERT INTO enrollments (user_id, course_id, status, start_date, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                int(user_id),
                int(course_id),
                status,
                start_date or data_utils.today_iso(),
                created_at or data_utils.now_iso(),
            ),
        )
        return int(cursor.lastrowid)


def get_enrollment(enrollment_id: int) -> dict | None:
    with get_connection() as conn:
        row = conn.execute(
            _ENROLLMENT_SELECT + " WHERE e.enrollment_id = ?", (int(enrollment_id),)
        ).fetchone()
    return _enrollment_from_row(row) if row is not None else None


def find_enrollment(user_id: int, course_id: int) -> dict | None:
    with get_connection() as conn:
        row = conn.execute(
            _ENROLLMENT_SELECT
            + " WHERE e.user_id = ? AND e.course_id = ? "
            "ORDER BY e.enrollment_id DESC LIMIT 1",
            (int(user_id), int(course_id)),
        ).fetchone()
    return _enrollment_from_row(row) if row is not None else None


def list_enrollments(
    user_id: int | None = None, status: str | None = None
) -> list[dict]:
    sql = _ENROLLMENT_SELECT
    clauses: list[str] = []
    params: list[Any] = []
    if user_id is not None:
        clauses.append("e.user_id = ?")
        params.append(int(user_id))
    if status:
        clauses.append("e.status = ?")
        params.append(status)
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY e.created_at, e.enrollment_id"
    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_enrollment_from_row(row) for row in rows]


def list_all_enrollments() -> list[dict]:
    return list_enrollments()


def update_enrollment_status(enrollment_id: int, status: str) -> None:
    with get_connection() as conn:
        conn.execute(
            "UPDATE enrollments SET status = ? WHERE enrollment_id = ?",
            (status, int(enrollment_id)),
        )


# ---------------------------------------------------------------------------
# 进度记录
# ---------------------------------------------------------------------------
def _progress_from_row(row: sqlite3.Row | dict) -> dict:
    data = dict(row)
    data["progress_id"] = int(data["progress_id"])
    data["enrollment_id"] = int(data["enrollment_id"])
    data["module_seq"] = int(data["module_seq"])
    data["completed"] = bool(data["completed"])
    data["hours"] = float(data.get("hours") or 0.0)
    data["quiz"] = (
        float(data["quiz"]) if data.get("quiz") is not None else None
    )
    data["self_difficulty"] = (
        int(data["self_difficulty"])
        if data.get("self_difficulty") is not None
        else None
    )
    return data


def add_progress_record(
    enrollment_id: int,
    module_seq: int,
    completed: bool,
    hours: float,
    quiz: float | None = None,
    self_difficulty: int | None = None,
    note: str = "",
    created_at: str | None = None,
) -> int:
    with get_connection() as conn:
        cursor = conn.execute(
            "INSERT INTO progress_records (enrollment_id, module_seq, completed, hours, "
            "quiz, self_difficulty, note, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                int(enrollment_id),
                int(module_seq),
                1 if completed else 0,
                float(hours),
                quiz,
                self_difficulty,
                (note or "").strip()[:200],
                created_at or data_utils.now_iso(),
            ),
        )
        return int(cursor.lastrowid)


def list_progress(enrollment_id: int) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM progress_records WHERE enrollment_id = ? "
            "ORDER BY created_at, progress_id",
            (int(enrollment_id),),
        ).fetchall()
    return [_progress_from_row(row) for row in rows]


# ---------------------------------------------------------------------------
# 学习计划（版本化）
# ---------------------------------------------------------------------------
def _plan_from_row(row: sqlite3.Row | dict) -> dict:
    data = dict(row)
    plan = data_utils.safe_json_loads(data.pop("plan_json", "{}"), {})
    plan["plan_id"] = int(data["plan_id"])
    plan["enrollment_id"] = int(data["enrollment_id"])
    plan["version"] = int(data.get("version", plan.get("version", 1)))
    plan["capacity"] = float(data.get("capacity", plan.get("capacity", 0)))
    plan["created_at"] = data.get("created_at", plan.get("created_at", ""))
    return plan


def save_plan(
    enrollment_id: int,
    plan: dict,
    version: int | None = None,
    capacity: float | None = None,
) -> int:
    plan_version = int(version or plan.get("version") or 1)
    plan_capacity = float(
        capacity if capacity is not None else plan.get("capacity", 0.0)
    )
    with get_connection() as conn:
        cursor = conn.execute(
            "INSERT INTO study_plans (enrollment_id, version, plan_json, capacity, created_at) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(enrollment_id, version) DO UPDATE SET "
            "plan_json = excluded.plan_json, capacity = excluded.capacity, "
            "created_at = excluded.created_at",
            (
                int(enrollment_id),
                plan_version,
                data_utils.json_dumps(plan),
                plan_capacity,
                data_utils.now_iso(),
            ),
        )
        return int(cursor.lastrowid)


def latest_plan(enrollment_id: int) -> dict | None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM study_plans WHERE enrollment_id = ? "
            "ORDER BY version DESC LIMIT 1",
            (int(enrollment_id),),
        ).fetchone()
    return _plan_from_row(row) if row is not None else None


def list_plans(enrollment_id: int) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM study_plans WHERE enrollment_id = ? ORDER BY version",
            (int(enrollment_id),),
        ).fetchall()
    return [_plan_from_row(row) for row in rows]


# ---------------------------------------------------------------------------
# 批量写入（供 scripts/build_dataset.py 使用）
# ---------------------------------------------------------------------------
def _scalar(value: Any) -> Any:
    """把 numpy / pandas 标量转成 sqlite3 可绑定的 Python 类型。"""
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _bulk(
    sql: str,
    columns: list[str],
    rows: Iterable[dict],
    chunk_size: int = 500,
) -> int:
    payload = [[_scalar(row.get(column)) for column in columns] for row in rows]
    if not payload:
        return 0
    with get_connection() as conn:
        for start in range(0, len(payload), chunk_size):
            conn.executemany(sql, payload[start : start + chunk_size])
    return len(payload)


def bulk_insert_teachers(rows: Iterable[dict]) -> int:
    return _bulk(
        "INSERT INTO teachers (teacher_id, name, title, style_tags, rating, "
        "rating_count, intro) VALUES (?, ?, ?, ?, ?, ?, ?)",
        ["teacher_id", "name", "title", "style_tags", "rating", "rating_count", "intro"],
        rows,
    )


def bulk_insert_courses(rows: Iterable[dict]) -> int:
    return _bulk(
        "INSERT INTO courses (course_id, name, direction, tags, difficulty, total_hours, "
        "weekly_hours, weeks, format, assessment, capacity, teacher_id, intro, prereq, "
        "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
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
        ],
        rows,
    )


def bulk_insert_modules(rows: Iterable[dict]) -> int:
    return _bulk(
        "INSERT INTO course_modules (module_id, course_id, seq, title, hours, kp_tags) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        ["module_id", "course_id", "seq", "title", "hours", "kp_tags"],
        rows,
    )


def bulk_insert_users(rows: Iterable[dict]) -> int:
    return _bulk(
        "INSERT INTO users (user_id, username, password_hash, major, grade, role, "
        "created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            "user_id",
            "username",
            "password_hash",
            "major",
            "grade",
            "role",
            "created_at",
        ],
        rows,
    )


def bulk_insert_questionnaires(rows: Iterable[dict]) -> int:
    return _bulk(
        "INSERT INTO questionnaires (id, user_id, answers_json, ability, profile_json, "
        "created_at) VALUES (?, ?, ?, ?, ?, ?)",
        ["id", "user_id", "answers_json", "ability", "profile_json", "created_at"],
        rows,
    )


def bulk_insert_enrollments(rows: Iterable[dict]) -> int:
    return _bulk(
        "INSERT INTO enrollments (enrollment_id, user_id, course_id, status, start_date, "
        "created_at) VALUES (?, ?, ?, ?, ?, ?)",
        [
            "enrollment_id",
            "user_id",
            "course_id",
            "status",
            "start_date",
            "created_at",
        ],
        rows,
    )


def bulk_insert_progress(rows: Iterable[dict]) -> int:
    return _bulk(
        "INSERT INTO progress_records (progress_id, enrollment_id, module_seq, completed, "
        "hours, quiz, self_difficulty, note, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            "progress_id",
            "enrollment_id",
            "module_seq",
            "completed",
            "hours",
            "quiz",
            "self_difficulty",
            "note",
            "created_at",
        ],
        rows,
    )


def bulk_insert_plans(rows: Iterable[dict]) -> int:
    return _bulk(
        "INSERT INTO study_plans (plan_id, enrollment_id, version, plan_json, capacity, "
        "created_at) VALUES (?, ?, ?, ?, ?, ?)",
        ["plan_id", "enrollment_id", "version", "plan_json", "capacity", "created_at"],
        rows,
    )


# ---------------------------------------------------------------------------
# 统计查询（管理端与首页使用）
# ---------------------------------------------------------------------------
def direction_counts() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT direction, COUNT(*) AS course_count FROM courses "
            "GROUP BY direction ORDER BY course_count DESC, direction"
        ).fetchall()
    return [dict(row) for row in rows]


def enrollment_status_counts() -> dict[str, int]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT status, COUNT(*) AS n FROM enrollments GROUP BY status"
        ).fetchall()
    return {row["status"]: int(row["n"]) for row in rows}


def popular_courses(limit: int = 10) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT c.course_id, c.name, c.direction, COUNT(e.enrollment_id) AS enroll_count "
            "FROM courses c LEFT JOIN enrollments e ON c.course_id = e.course_id "
            "AND e.status IN ('active', 'completed') "
            "GROUP BY c.course_id, c.name, c.direction "
            "ORDER BY enroll_count DESC, c.course_id LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [dict(row) for row in rows]
