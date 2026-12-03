"""通用数据工具：时间、JSON、数值与文本的小函数。

只放与业务无关、可被多个模块复用的工具，避免各模块重复实现。
"""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta
from typing import Any, Iterable, Sequence


def now_iso() -> str:
    """当前本地时间，精确到秒，用作 created_at。"""
    return datetime.now().replace(microsecond=0).isoformat(sep=" ")


def today_iso() -> str:
    """当前日期字符串 YYYY-MM-DD。"""
    return date.today().isoformat()


def to_date(value: Any) -> date:
    """把 date/datetime/ISO 字符串统一转成 date，无法解析时返回今天。"""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return date.today()
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
        except ValueError:
            try:
                return datetime.strptime(text[:10], "%Y-%m-%d").date()
            except ValueError:
                return date.today()
    return date.today()


def days_between(start: Any, end: Any) -> int:
    """end - start 的自然日数。"""
    return (to_date(end) - to_date(start)).days


def date_minus_days(anchor: Any, days: int) -> date:
    return to_date(anchor) - timedelta(days=days)


def safe_json_loads(raw: Any, default: Any = None) -> Any:
    """容错 JSON 解析：空值、坏数据统一返回 default。"""
    if default is None:
        default = {}
    if isinstance(raw, (dict, list)):
        return raw
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


def json_dumps(value: Any) -> str:
    """中文不转义、紧凑格式，便于直接写入 SQLite。"""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def clamp(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(result) or math.isinf(result):
        return default
    return result


def to_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def round_or_none(value: Any, digits: int = 1) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number):
        return None
    return round(number, digits)


def unique_keep_order(items: Iterable[str]) -> list[str]:
    """去重且保留原顺序。"""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def mean(values: Sequence[float], default: float = 0.0) -> float:
    values = [float(v) for v in values if v is not None]
    if not values:
        return default
    return sum(values) / len(values)


def format_percent(value: float, digits: int = 0) -> str:
    """0.732 -> '73%'；自动裁剪到 0~1。"""
    return f"{clamp(value, 0.0, 1.0) * 100:.{digits}f}%"


def format_hours(value: float) -> str:
    """学时展示：整数不带小数，非整数保留 1 位。"""
    value = to_float(value)
    if abs(value - round(value)) < 1e-6:
        return f"{int(round(value))}"
    return f"{value:.1f}"


def truncate(text: str, limit: int = 60) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def chunked(items: Sequence[Any], size: int) -> list[list[Any]]:
    if size <= 0:
        return [list(items)]
    return [list(items[i : i + size]) for i in range(0, len(items), size)]
