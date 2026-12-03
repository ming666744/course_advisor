"""学习建议生成：按“进度—成绩—投入—活跃度”的规则模板输出可执行建议。

每条建议都对应报告中的具体指标，学生能看懂“为什么给这条建议”，
最多输出 3 条，避免信息过载。
"""

from __future__ import annotations

from src import data_utils


def _module_label(report: dict) -> str:
    next_module = report.get("next_module") or {}
    title = next_module.get("title") or "下一模块"
    if next_module.get("seq"):
        return f"第 {next_module['seq']} 模块“{data_utils.truncate(title, 18)}”"
    return "下一模块"


def advise(report: dict, course: dict | None = None) -> list[dict]:
    """根据状态报告生成 1~3 条建议。"""
    tips: list[dict] = []
    pace = data_utils.to_float(report.get("pace"), 0.0)
    avg_score = data_utils.to_float(report.get("avg_score"), 60.0)
    trend = data_utils.to_float(report.get("trend"), 0.0)
    time_ratio = data_utils.to_float(report.get("time_ratio"), 1.0)
    engagement = data_utils.to_float(report.get("engagement"), 1.0)
    difficulty_gap = data_utils.to_float(report.get("difficulty_gap"), 0.0)
    state_score = data_utils.to_float(report.get("state_score"), 0.0)

    if pace < -0.15:
        tips.append(
            {
                "code": "PACE",
                "text": "当前进度落后约 %d%%，建议每周增加 1~2 小时，优先完成%s。"
                % (round(abs(pace) * 100), _module_label(report)),
            }
        )

    if avg_score < 60 or trend < -5:
        weak = report.get("weak_points") or []
        focus = "、".join(weak[:2]) if weak else "近期做错的题目涉及的知识点"
        trend_text = "且近三次成绩呈下降趋势" if trend < -5 else ""
        tips.append(
            {
                "code": "SCORE",
                "text": "近期正确率偏低%s，建议回看%s，并完成一组专项练习。"
                % (trend_text, focus),
            }
        )

    if time_ratio > 1.3:
        tips.append(
            {
                "code": "TIME_HIGH",
                "text": "投入时间明显高于计划（%.1f 倍），建议减少低效重复，用测验检验效果。"
                % time_ratio,
            }
        )

    if engagement < 0.4:
        tips.append(
            {
                "code": "ENGAGEMENT",
                "text": "学习间隔较长，建议固定每周学习时段，每次 45~60 分钟，保持连续性。",
            }
        )

    if difficulty_gap > 1.0:
        tips.append(
            {
                "code": "DIFFICULTY",
                "text": "课程难度高于你的自评水平，建议先补齐先修知识，再推进新模块。",
            }
        )

    if pace > 0.15 and state_score >= 65 and len(tips) < 2:
        tips.append(
            {
                "code": "AHEAD",
                "text": "进度超前，可增加拓展任务或项目实践，也可以帮助同学复习。",
            }
        )

    if not tips:
        tips.append(
            {
                "code": "OK",
                "text": "当前状态良好，按计划推进即可，可适当增加拓展任务。",
            }
        )

    fallback = [
        {
            "code": "REVIEW",
            "text": "每完成一个模块，用 10 分钟整理 3 条要点和 1 个疑问，便于后续复习。",
        },
        {
            "code": "ROUTINE",
            "text": "下周开始前检查一次计划进度，必要时手动重排，避免任务堆积。",
        },
    ]
    for item in fallback:
        if len(tips) >= 3:
            break
        if all(tip["code"] != item["code"] for tip in tips):
            tips.append(item)

    return tips[:3]


def summarize_tips(tips: list[dict]) -> str:
    """把建议列表拼成一行，供导出的报告使用。"""
    return "；".join(tip.get("text", "") for tip in tips)
