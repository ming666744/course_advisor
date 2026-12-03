"""学习计划生成与动态重排：把课程模块按周容量贪心分配到周粒度。

对应报告 4.4 与 4.6：
    C = clamp(weekly, 1, 20) * (0.8 + 0.4 * ability)
    每 4 周设置一个复习周，配额降为 0.7C；
    重排时用最近两周实际投入修正容量，并计算剩余负载比 load。
"""

from __future__ import annotations

from typing import Any, Iterable

import config
from src import data_utils
from src.profile import UserProfile

MILESTONE_NUMERALS = ["一", "二", "三", "四", "五", "六", "七", "八"]


def compute_capacity(weekly_hours: float, ability: float) -> float:
    """能力折算后的周可用学时。"""
    weekly = data_utils.clamp(
        data_utils.to_float(weekly_hours, 6.0),
        config.MIN_WEEKLY_HOURS,
        config.MAX_WEEKLY_HOURS,
    )
    capacity = weekly * (config.CAPACITY_BASE + config.CAPACITY_ABILITY_GAIN * float(ability))
    return round(data_utils.clamp(capacity, config.CAPACITY_MIN, config.CAPACITY_MAX), 2)


def weekly_quota(capacity: float, week: int) -> float:
    """普通周为 C，复习周（每 4 周）为 0.7C。"""
    quota = float(capacity)
    if week % config.REVIEW_WEEK_CYCLE == 0:
        quota *= config.REVIEW_WEEK_RATIO
    return max(0.5, quota)


def _milestone(week: int) -> str:
    if week % config.REVIEW_WEEK_CYCLE == 0:
        index = week // config.REVIEW_WEEK_CYCLE - 1
        numeral = MILESTONE_NUMERALS[index % len(MILESTONE_NUMERALS)]
        return f"阶段测验{numeral}"
    return "完成本周模块"


def _normalize_modules(modules: Iterable[dict]) -> list[dict]:
    normalized: list[dict] = []
    for index, module in enumerate(modules, start=1):
        normalized.append(
            {
                "seq": int(module.get("seq", index)),
                "title": module.get("title", f"模块 {index}"),
                "hours": max(0.1, data_utils.to_float(module.get("hours"), 4.0)),
                "kp_tags": list(module.get("kp_tags") or []),
            }
        )
    return normalized


def _allocate(
    modules: list[dict],
    start_week: int,
    week_count: int,
    capacity: float,
) -> tuple[list[dict], list[int]]:
    """按模块顺序把学时装入周计划，返回 (周列表, 未排完模块序号)。"""
    queue: list[dict] = [
        {"seq": module["seq"], "title": module["title"], "remaining": module["hours"]}
        for module in modules
    ]
    schedule: list[dict] = []
    start_week = max(1, int(start_week))
    week_count = max(1, int(week_count))

    for offset in range(week_count):
        week = start_week + offset
        quota = weekly_quota(capacity, week)

        if not queue:
            schedule.append(
                {
                    "week": week,
                    "modules": [],
                    "hours": 0.0,
                    "milestone": "拓展任务或项目实践",
                    "partial": False,
                    "state": "extension",
                    "note": "课程内容已完成，可安排拓展项目或复习",
                }
            )
            continue

        chosen: list[dict] = []
        used = 0.0
        partial = False
        note = ""

        while queue and used < quota - 1e-9:
            head = queue[0]
            room = quota - used
            if head["remaining"] <= room + 1e-9:
                take = head["remaining"]
                queue.pop(0)
            else:
                if used > 1e-9:
                    # 本周已有内容且装不下整个模块，留到下一周，避免碎片化
                    break
                take = room
                head["remaining"] -= take
                partial = True
                note = f"模块 {head['seq']} 跨周进行，下周继续"
            chosen.append(
                {
                    "seq": head["seq"],
                    "title": head["title"],
                    "hours": round(take, 2),
                }
            )
            used += take
            if partial:
                break

        if partial:
            milestone = f"模块 {chosen[-1]['seq']} 进行中"
            state = "in_progress"
        elif week % config.REVIEW_WEEK_CYCLE == 0:
            milestone = _milestone(week)
            state = "review"
        else:
            milestone = "完成本周模块"
            state = "study"

        schedule.append(
            {
                "week": week,
                "modules": chosen,
                "hours": round(used, 2),
                "milestone": milestone,
                "partial": partial,
                "state": state,
                "note": note,
            }
        )

    unfinished = [item["seq"] for item in queue]
    return schedule, unfinished


def _plan_payload(
    course: dict,
    schedule: list[dict],
    unfinished: list[int],
    all_modules: list[dict],
    capacity: float,
    version: int,
) -> dict:
    total_hours = round(sum(module["hours"] for module in all_modules), 2)
    scheduled_hours = round(sum(week["hours"] for week in schedule), 2)
    unfinished_set = set(unfinished)
    remaining_hours = round(
        sum(module["hours"] for module in all_modules if module["seq"] in unfinished_set),
        2,
    )
    weeks = max(1, int(course.get("weeks", len(schedule) or 12)))
    return {
        "course_id": int(course.get("course_id", 0)),
        "course_name": course.get("name", ""),
        "version": int(version),
        "capacity": round(float(capacity), 2),
        "weeks": weeks,
        "total_hours": total_hours,
        "scheduled_hours": scheduled_hours,
        "remaining_hours": remaining_hours,
        "finished": not unfinished,
        "unfinished": list(unfinished),
        "schedule": schedule,
        "created_at": data_utils.now_iso(),
        "strategy": "",
        "load": None,
    }


def build_plan(
    course: dict,
    modules: Iterable[dict],
    profile: UserProfile,
    version: int = 1,
) -> dict:
    """选课后生成初始周计划（覆盖全部模块，或在周数不足时标记未完成）。"""
    module_list = _normalize_modules(modules)
    weeks = max(1, int(course.get("weeks", 12)))
    capacity = compute_capacity(profile.weekly_hours, profile.ability)
    schedule, unfinished = _allocate(module_list, 1, weeks, capacity)
    plan = _plan_payload(course, schedule, unfinished, module_list, capacity, version)
    plan["start_week"] = 1
    return plan


def rebuild_plan(
    course: dict,
    modules: Iterable[dict],
    completed_seqs: set[int],
    weeks_left: int,
    capacity: float,
    version: int,
    start_week: int,
    old_schedule: list[dict] | None = None,
) -> dict:
    """只重排剩余模块；已完成周次原样保留，便于对比历史。"""
    module_list = _normalize_modules(modules)
    remaining = [module for module in module_list if module["seq"] not in completed_seqs]
    schedule, unfinished = _allocate(remaining, start_week, weeks_left, capacity)
    past = [
        week
        for week in (old_schedule or [])
        if int(week.get("week", 0)) < int(start_week)
    ]
    full_schedule = past + schedule
    plan = _plan_payload(
        course, full_schedule, unfinished, module_list, capacity, version
    )
    plan["start_week"] = int(start_week)
    plan["weeks_left"] = int(weeks_left)
    return plan


def strategy_key(load: float) -> str:
    if load <= config.LOAD_THRESHOLDS["accelerate"]:
        return "accelerate"
    if load <= config.LOAD_THRESHOLDS["keep"]:
        return "keep"
    if load <= config.LOAD_THRESHOLDS["compress"]:
        return "compress"
    return "alert"


def strategy_text(load: float) -> str:
    return config.REPLAN_STRATEGY[strategy_key(load)]


def load_ratio(remaining_hours: float, weeks_left: int, capacity: float) -> float:
    required = float(remaining_hours) / max(1, int(weeks_left))
    return required / max(float(capacity), config.REPLAN_MIN_CAPACITY)


def describe_changes(old_plan: dict | None, new_plan: dict) -> list[str]:
    """生成“本周变化”说明，最多 6 条。"""
    if not old_plan:
        return ["生成初始学习计划"]
    old_weeks = {int(week["week"]): week for week in old_plan.get("schedule", [])}
    new_weeks = {int(week["week"]): week for week in new_plan.get("schedule", [])}
    messages: list[str] = []
    for week in sorted(set(old_weeks) | set(new_weeks)):
        old = old_weeks.get(week)
        new = new_weeks.get(week)
        old_seqs = [item["seq"] for item in (old or {}).get("modules", [])]
        new_seqs = [item["seq"] for item in (new or {}).get("modules", [])]
        if old is None:
            messages.append(f"第 {week} 周新增模块 {new_seqs}")
            continue
        added = [seq for seq in new_seqs if seq not in old_seqs]
        removed = [seq for seq in old_seqs if seq not in new_seqs]
        if added:
            messages.append(f"第 {week} 周新增模块 {added}")
        if removed:
            messages.append(f"第 {week} 周移除模块 {removed}")
        if (
            new is not None
            and new.get("modules")
            and old.get("milestone") != new.get("milestone")
        ):
            messages.append(
                f"第 {week} 周里程碑调整为“{new.get('milestone')}”"
            )
        if len(messages) >= 6:
            break
    if not messages:
        messages.append("计划未发生结构性变化，按原节奏推进即可")
    return messages[:6]


def plan_summary(plan: dict | None) -> dict:
    if not plan:
        return {
            "total_hours": 0.0,
            "scheduled_hours": 0.0,
            "capacity": 0.0,
            "weeks": 0,
            "version": 0,
            "finished": False,
            "avg_weekly_hours": 0.0,
        }
    weeks = max(1, int(plan.get("weeks", 1)))
    scheduled = data_utils.to_float(plan.get("scheduled_hours"), 0.0)
    return {
        "total_hours": data_utils.to_float(plan.get("total_hours"), 0.0),
        "scheduled_hours": scheduled,
        "capacity": data_utils.to_float(plan.get("capacity"), 0.0),
        "weeks": weeks,
        "version": int(plan.get("version", 1)),
        "finished": bool(plan.get("finished")),
        "avg_weekly_hours": round(scheduled / weeks, 1),
    }


def plan_rows(plan: dict | None, completed_seqs: set[int] | None = None) -> list[dict]:
    """把计划 JSON 转成界面表格行。"""
    if not plan:
        return []
    completed_seqs = completed_seqs or set()
    rows: list[dict] = []
    for week in plan.get("schedule", []):
        modules = week.get("modules", [])
        seqs = [int(item["seq"]) for item in modules]
        if not modules:
            state = "拓展"
        elif all(seq in completed_seqs for seq in seqs):
            state = "已完成"
        elif any(seq in completed_seqs for seq in seqs):
            state = "进行中"
        else:
            state = "未开始"
        titles = "、".join(
            "模块%d %s" % (item["seq"], data_utils.truncate(item.get("title", ""), 14))
            for item in modules
        )
        rows.append(
            {
                "周次": f"第 {week.get('week')} 周",
                "模块": titles or "—",
                "学时": data_utils.format_hours(week.get("hours", 0)),
                "里程碑": week.get("milestone", ""),
                "状态": state,
            }
        )
    return rows


def next_module(plan: dict | None, modules: list[dict], completed_seqs: set[int]) -> dict | None:
    """按计划顺序找到第一个未完成模块。"""
    order: list[int] = []
    for week in (plan or {}).get("schedule", []):
        for item in week.get("modules", []):
            seq = int(item["seq"])
            if seq not in order:
                order.append(seq)
    by_seq = {int(module["seq"]): module for module in modules}
    for seq in order:
        if seq not in completed_seqs and seq in by_seq:
            return by_seq[seq]
    for module in modules:
        if int(module["seq"]) not in completed_seqs:
            return module
    return None


def completion_ratio(modules: list[dict], completed_seqs: set[int]) -> float:
    if not modules:
        return 0.0
    done = sum(1 for module in modules if int(module["seq"]) in completed_seqs)
    return done / len(modules)


def total_hours(modules: list[dict]) -> float:
    return round(sum(data_utils.to_float(module.get("hours"), 0.0) for module in modules), 2)


def progress_by_week(plan: dict | None, completed_seqs: set[int]) -> list[dict]:
    """每周完成度，供计划进度条形图使用。"""
    rows: list[dict] = []
    for week in (plan or {}).get("schedule", []):
        modules = week.get("modules", [])
        total = len(modules)
        done = sum(1 for item in modules if int(item["seq"]) in completed_seqs)
        rows.append(
            {
                "week": int(week.get("week", 0)),
                "done": done,
                "total": total,
                "rate": (done / total) if total else 0.0,
            }
        )
    return rows


def as_table(plan: dict | None) -> dict[str, Any]:
    summary = plan_summary(plan)
    summary["schedule"] = (plan or {}).get("schedule", [])
    return summary
