"""Streamlit 通用组件：全局样式、侧边栏导航、星级评分、图表与卡片。

页面只关心“放什么内容”，颜色、字体、图表布局统一在这里维护。
"""

from __future__ import annotations

import html
from typing import Any

import plotly.graph_objects as go
import streamlit as st

import config

NAV_ITEMS = [
    ("首页", "home"),
    ("问卷与画像", "questionnaire"),
    ("智能推荐", "recommend"),
    ("课程库", "library"),
    ("我的课程", "my_courses"),
    ("学习计划", "plan"),
    ("学习分析", "analysis"),
    ("数据管理", "admin"),
]
PAGE_LABEL = {page: label for label, page in NAV_ITEMS}
LABEL_PAGE = {label: page for label, page in NAV_ITEMS}
STAR_FIELDS = [
    "base",
    "math",
    "coding",
    "autonomy",
    "extraversion",
    "planning",
    "resilience",
    "teamwork",
]


def inject_global_css() -> None:
    st.markdown(
        f"""
        <style>
        .stApp {{ background: #F5F7FB; }}
        html, body, [class*="css"] {{
            font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", sans-serif;
        }}
        .block-container {{ padding-top: 2.0rem; padding-bottom: 3rem; max-width: 1220px; }}
        h1, h2, h3 {{ color: #1F2937; }}
        .hero {{
            background: linear-gradient(120deg, #2F5D8C 0%, #3B6EA5 55%, #4E8CC4 100%);
            color: #FFFFFF; padding: 26px 30px; border-radius: 16px; margin-bottom: 18px;
        }}
        .hero h1 {{ color: #FFFFFF; font-size: 28px; margin: 0 0 6px 0; }}
        .hero p {{ color: #E8F0FA; margin: 0; font-size: 14px; }}
        .card {{
            background: {config.COLOR_CARD_BG}; border: 1px solid #E5EAF2; border-radius: 14px;
            padding: 18px 20px; margin-bottom: 14px; box-shadow: 0 1px 2px rgba(16, 24, 40, .04);
        }}
        .card h4 {{ margin: 0 0 6px 0; color: #1F2937; font-size: 18px; }}
        .muted {{ color: {config.COLOR_TEXT_MUTED}; font-size: 13px; }}
        .chip {{
            display: inline-block; padding: 2px 10px; margin: 2px 6px 2px 0;
            border-radius: 999px; background: #EEF3FA; color: #2F5D8C; font-size: 12px;
        }}
        .chip-gold {{ background: #FFF4DE; color: #9A5B00; }}
        .chip-green {{ background: #E7F6ED; color: #1B8A5A; }}
        .badge {{
            display: inline-block; padding: 3px 12px; border-radius: 999px;
            color: #FFFFFF; font-size: 12px; font-weight: 600;
        }}
        .star-note {{ color: #6B7280; font-size: 12px; margin-top: -6px; }}
        .st-key-star_base_1 button, .st-key-star_math_1 button,
        .st-key-star_coding_1 button, .st-key-star_autonomy_1 button,
        .st-key-star_extraversion_1 button, .st-key-star_planning_1 button,
        .st-key-star_resilience_1 button, .st-key-star_teamwork_1 button {{
            min-height: 40px;
        }}
        div[data-testid="stMetric"] {{
            background: #FFFFFF; border: 1px solid #E5EAF2; border-radius: 12px;
            padding: 12px 14px;
        }}
        div[data-testid="stMetricLabel"] p {{ color: #6B7280; font-size: 13px; }}
        .stButton > button {{ border-radius: 9px; }}
        .stDownloadButton > button {{ border-radius: 9px; }}
        details {{ background: #FFFFFF; border-radius: 10px; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def navigate_to(page: str) -> None:
    """按钮回调：修改页面与侧边栏选中项（必须在脚本重跑前执行）。"""
    st.session_state["page"] = page
    label = PAGE_LABEL.get(page)
    if label:
        st.session_state["nav_radio"] = label


def go_button(label: str, page: str, key: str, type: str = "secondary") -> bool:
    return st.button(
        label,
        key=key,
        type=type,
        on_click=navigate_to,
        args=(page,),
        use_container_width=True,
    )


def _set_star(field: str, score: int) -> None:
    st.session_state[f"ans_{field}"] = score


def star_rating(
    field: str,
    question_no: int,
    title: str,
    low: str,
    high: str,
    value: int | None = None,
) -> int | None:
    """五颗星评分组件：点击第 x 星，1~x 星变黄，其余保持灰色。"""
    state_key = f"ans_{field}"
    if state_key not in st.session_state:
        st.session_state[state_key] = value
    current = st.session_state.get(state_key)
    st.markdown(f"**{question_no}. {title}**")
    columns = st.columns(5)
    for index in range(1, 6):
        with columns[index - 1]:
            st.button(
                "★",
                key=f"star_{field}_{index}",
                help=f"第 {index} 星，{index} 分",
                on_click=_set_star,
                args=(field, index),
                use_container_width=True,
            )
    css = []
    for index in range(1, 6):
        active = current is not None and index <= int(current)
        color = config.COLOR_STAR_ON if active else config.COLOR_STAR_OFF
        css.append(
            f".st-key-star_{field}_{index} button {{"
            f"color: {color} !important; font-size: 26px; line-height: 1.1;"
            "}"
        )
    st.markdown("<style>" + "".join(css) + "</style>", unsafe_allow_html=True)
    caption = f"已选 **{current}** 分" if current else "尚未选择"
    st.markdown(
        f'<div class="star-note">{html.escape(low)} ← 1~5 分 → {html.escape(high)} · {caption}</div>',
        unsafe_allow_html=True,
    )
    return st.session_state.get(state_key)


def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str = "") -> None:
    st.markdown(f"### {title}")
    if subtitle:
        st.markdown(f'<div class="muted">{html.escape(subtitle)}</div>', unsafe_allow_html=True)


def chips(items: list[str], style: str = "") -> str:
    klass = "chip" + (f" {style}" if style else "")
    return "".join(
        f'<span class="{klass}">{html.escape(str(item))}</span>' for item in items if item
    )


def level_badge(level: str) -> str:
    meta = config.LEVEL_META.get(level, config.LEVEL_META["预警"])
    return (
        f'<span class="badge" style="background:{meta["color"]}">'
        f"{html.escape(level)}</span>"
    )


def course_meta(course: dict) -> str:
    return " · ".join(
        [
            str(course.get("direction", "")),
            "难度 %d/5" % int(course.get("difficulty", 3)),
            "每周 %s 小时" % _hours(course.get("weekly_hours")),
            "%d 周" % int(course.get("weeks", 12)),
            str(course.get("format", "")),
            "考核 %s" % course.get("assessment", "课程项目"),
            "教师 %s" % course.get("teacher_name", "待定"),
        ]
    )


def _hours(value: Any) -> str:
    number = float(value or 0)
    return f"{number:g}"


def reason_chips(reasons: list[dict]) -> str:
    codes = {
        "TAG_MATCH": "方向匹配",
        "DIF_MATCH": "难度适配",
        "TIME_OK": "时间可行",
        "TEACHER": "教师口碑",
        "PEER": "同伴选择",
        "COLD_START": "新用户推荐",
    }
    parts = []
    for reason in reasons:
        label = codes.get(reason.get("code", ""), "推荐理由")
        parts.append(
            f'<span class="chip chip-gold">{html.escape(label)}：'
            f"{html.escape(reason.get('text', ''))}</span>"
        )
    return "".join(parts)


# ---------------------------------------------------------------------------
# 图表
# ---------------------------------------------------------------------------
def _base_layout(figure: go.Figure, height: int = 340) -> go.Figure:
    figure.update_layout(
        height=height,
        margin=dict(l=30, r=20, t=40, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Microsoft YaHei, PingFang SC, sans-serif", size=12),
        showlegend=False,
    )
    return figure


def profile_radar(user_profile) -> go.Figure:
    stars = user_profile.stars or {}
    categories = ["专业基础", "数学", "编程", "自主性", "外向", "计划性", "抗压", "协作"]
    values = [
        int(stars.get("base", 3)) / 5.0,
        int(stars.get("math", 3)) / 5.0,
        int(stars.get("coding", 3)) / 5.0,
        int(stars.get("autonomy", 3)) / 5.0,
        float(user_profile.personality[0]),
        float(user_profile.personality[1]),
        float(user_profile.personality[2]),
        float(user_profile.personality[3]),
    ]
    figure = go.Figure(
        go.Scatterpolar(
            r=values + [values[0]],
            theta=categories + [categories[0]],
            fill="toself",
            line=dict(color=config.COLOR_PRIMARY, width=2),
            fillcolor="rgba(59, 110, 165, 0.25)",
        )
    )
    figure.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        height=360,
        margin=dict(l=40, r=40, t=30, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Microsoft YaHei, PingFang SC, sans-serif", size=12),
        showlegend=False,
    )
    return figure


def state_gauge(report: dict) -> go.Figure:
    score = float(report.get("state_score", 0))
    color = report.get("level_color", config.COLOR_PRIMARY)
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " 分", "font": {"size": 30}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 50], "color": "#F8D7D2"},
                    {"range": [50, 65], "color": "#FCEBCB"},
                    {"range": [65, 80], "color": "#DCEBF7"},
                    {"range": [80, 100], "color": "#DBF0E3"},
                ],
            },
        )
    )
    figure.update_layout(
        height=260,
        margin=dict(l=20, r=20, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Microsoft YaHei, PingFang SC, sans-serif"),
    )
    return figure


def quiz_trend(report: dict) -> go.Figure:
    series = report.get("quiz_series") or []
    x = [item["date"] for item in series]
    y = [item["score"] for item in series]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines+markers",
            line=dict(color=config.COLOR_PRIMARY, width=2),
            marker=dict(size=7, color=config.COLOR_ACCENT),
            name="测验成绩",
        )
    )
    figure.add_hline(
        y=config.PASS_SCORE,
        line_dash="dot",
        line_color="#B03A2E",
        annotation_text="及格线 60",
        annotation_position="bottom right",
    )
    figure.update_layout(
        yaxis=dict(range=[0, 100], title="成绩"),
        xaxis=dict(title="日期"),
        height=300,
        margin=dict(l=40, r=20, t=30, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Microsoft YaHei, PingFang SC, sans-serif", size=12),
    )
    return figure


def components_radar(report: dict) -> go.Figure:
    components = report.get("components") or {}
    categories = ["进度", "成绩", "时间投入", "活跃度"]
    values = [
        float(components.get("progress", 0)),
        float(components.get("quality", 0)),
        float(components.get("time", 0)),
        float(components.get("engagement", 0)),
    ]
    figure = go.Figure(
        go.Scatterpolar(
            r=values + [values[0]],
            theta=categories + [categories[0]],
            fill="toself",
            line=dict(color="#2F6FB0", width=2),
            fillcolor="rgba(47, 111, 176, 0.22)",
        )
    )
    figure.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        height=300,
        margin=dict(l=40, r=40, t=30, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Microsoft YaHei, PingFang SC, sans-serif", size=12),
        showlegend=False,
    )
    return figure


def mastery_bar(mastery: dict[str, float]) -> go.Figure:
    items = sorted(mastery.items(), key=lambda item: item[1])[-8:]
    tags = [item[0] for item in items]
    values = [round(item[1] * 100, 1) for item in items]
    figure = go.Figure(
        go.Bar(
            x=values,
            y=tags,
            orientation="h",
            marker_color=config.COLOR_PRIMARY,
            text=[f"{value:.0f}%" for value in values],
            textposition="outside",
        )
    )
    figure.update_layout(
        xaxis=dict(range=[0, 105], title="掌握度（%）"),
        height=max(240, len(tags) * 34),
        margin=dict(l=10, r=30, t=20, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Microsoft YaHei, PingFang SC, sans-serif", size=12),
    )
    return figure


def plan_progress_chart(rows: list[dict]) -> go.Figure:
    weeks = [f"第{row['week']}周" for row in rows]
    rates = [round(row["rate"] * 100, 1) for row in rows]
    figure = go.Figure(
        go.Bar(
            x=weeks,
            y=rates,
            marker_color=[
                config.COLOR_PRIMARY if rate < 100 else "#1B8A5A" for rate in rates
            ],
            text=[f"{rate:.0f}%" for rate in rates],
            textposition="outside",
        )
    )
    figure.update_layout(
        yaxis=dict(range=[0, 110], title="完成度（%）"),
        height=280,
        margin=dict(l=30, r=20, t=20, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Microsoft YaHei, PingFang SC, sans-serif", size=12),
    )
    return figure


def empty_state(title: str, description: str) -> None:
    st.markdown(
        f'<div class="card"><h4>{html.escape(title)}</h4>'
        f'<div class="muted">{html.escape(description)}</div></div>',
        unsafe_allow_html=True,
    )
