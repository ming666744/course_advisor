"""报表导出：把学习状态报告导出为 Excel，把课程库导出为 CSV。

使用 openpyxl 生成带基本样式的 .xlsx，界面通过 st.download_button 直接下载，
不依赖服务器端临时文件。
"""

from __future__ import annotations

import io
from datetime import datetime

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

import config
from src import data_utils, preprocess

HEADER_FILL = PatternFill("solid", fgColor="3B6EA5")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=11)
TITLE_FONT = Font(bold=True, size=14, color="1F2937")
THIN_BORDER = Border(
    left=Side(style="thin", color="D1D5DB"),
    right=Side(style="thin", color="D1D5DB"),
    top=Side(style="thin", color="D1D5DB"),
    bottom=Side(style="thin", color="D1D5DB"),
)


def _style_header(worksheet, row: int, columns: int) -> None:
    for column in range(1, columns + 1):
        cell = worksheet.cell(row=row, column=column)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = THIN_BORDER


def _set_widths(worksheet, widths: list[int]) -> None:
    for index, width in enumerate(widths, start=1):
        worksheet.column_dimensions[get_column_letter(index)].width = width


def build_study_report(
    user: dict,
    profile,
    course_reports: list[dict],
    output_path: str | None = None,
) -> bytes:
    """生成学习报告工作簿，返回二进制内容（同时可写入磁盘）。"""
    workbook = Workbook()

    # ---- 概览 -----------------------------------------------------------
    sheet = workbook.active
    sheet.title = "学习概览"
    sheet["A1"] = "学习状态分析报告"
    sheet["A1"].font = TITLE_FONT
    sheet.merge_cells("A1:D1")
    summary_rows = [
        ("用户名", user.get("username", "")),
        ("专业方向", profile.major if profile else user.get("major", "")),
        ("年级", profile.grade if profile else user.get("grade", "")),
        ("能力分", round(profile.ability, 3) if profile else "—"),
        ("每周可用时长", f"{profile.weekly_hours:g} 小时" if profile else "—"),
        ("偏好方向", "、".join(profile.likes) if profile else "—"),
        ("上课方式", profile.format_name if profile else "—"),
        ("课程数量", len(course_reports)),
        ("报告生成时间", datetime.now().strftime("%Y-%m-%d %H:%M")),
    ]
    for offset, (label, value) in enumerate(summary_rows, start=3):
        sheet.cell(row=offset, column=1, value=label).font = Font(bold=True)
        sheet.cell(row=offset, column=2, value=value)
    _set_widths(sheet, [18, 46, 18, 18])

    # ---- 课程状态 -------------------------------------------------------
    sheet = workbook.create_sheet("课程状态")
    headers = [
        "课程",
        "方向",
        "进度",
        "状态分",
        "等级",
        "平均成绩",
        "成绩趋势",
        "时间投入比",
        "活跃度",
        "下一模块",
    ]
    sheet.append(headers)
    _style_header(sheet, 1, len(headers))
    for item in course_reports:
        report = item["report"]
        course = item["course"]
        next_module = report.get("next_module") or {}
        sheet.append(
            [
                course.get("name", ""),
                course.get("direction", ""),
                data_utils.format_percent(report.get("progress", 0), 0),
                report.get("state_score", 0),
                report.get("level", ""),
                report.get("avg_score", 0),
                report.get("trend", 0),
                report.get("time_ratio", 0),
                data_utils.format_percent(report.get("engagement", 0), 0),
                next_module.get("title", "已完成"),
            ]
        )
    _set_widths(sheet, [26, 12, 10, 10, 8, 10, 10, 12, 10, 34])

    # ---- 学习计划 -------------------------------------------------------
    sheet = workbook.create_sheet("学习计划")
    headers = ["课程", "周次", "模块", "学时", "里程碑", "状态"]
    sheet.append(headers)
    _style_header(sheet, 1, len(headers))
    for item in course_reports:
        course = item["course"]
        plan = item.get("plan") or {}
        completed = item.get("completed_seqs") or set()
        for row in _plan_sheet_rows(plan, completed):
            sheet.append(
                [
                    course.get("name", ""),
                    row["周次"],
                    row["模块"],
                    row["学时"],
                    row["里程碑"],
                    row["状态"],
                ]
            )
    _set_widths(sheet, [26, 10, 52, 8, 18, 10])

    # ---- 学习建议 -------------------------------------------------------
    sheet = workbook.create_sheet("学习建议")
    headers = ["课程", "状态等级", "建议"]
    sheet.append(headers)
    _style_header(sheet, 1, len(headers))
    for item in course_reports:
        course = item["course"]
        report = item["report"]
        tips = item.get("tips") or []
        if not tips:
            sheet.append([course.get("name", ""), report.get("level", ""), "暂无建议"])
        for tip in tips:
            sheet.append(
                [course.get("name", ""), report.get("level", ""), tip.get("text", "")]
            )
    _set_widths(sheet, [26, 12, 80])

    for worksheet in workbook.worksheets:
        worksheet.freeze_panes = "A2"

    buffer = io.BytesIO()
    workbook.save(buffer)
    content = buffer.getvalue()
    if output_path:
        with open(output_path, "wb") as handle:
            handle.write(content)
    return content


def _plan_sheet_rows(plan: dict, completed: set[int]) -> list[dict]:
    from src.planner import plan_rows

    return plan_rows(plan, completed)


def build_courses_csv(courses: list[dict], teachers: list[dict] | None = None) -> bytes:
    """课程库导出为 CSV（utf-8-sig，Excel 直接打开不乱码）。"""
    frame = preprocess.build_feature_frame(courses, teachers)
    return frame.to_csv(index=False).encode("utf-8-sig")


def build_study_report_filename(username: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d")
    return f"学习状态报告_{username}_{stamp}.xlsx"


def build_courses_filename() -> str:
    return f"课程库_{datetime.now().strftime('%Y%m%d')}.csv"


def default_output_path(filename: str) -> str:
    config.ensure_directories()
    return str(config.OUTPUT_DIR / filename)
