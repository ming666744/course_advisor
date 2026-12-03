"""Streamlit 页面：登录注册、首页、问卷、推荐、课程库、我的课程、计划、分析、管理端。

页面层只负责表单与展示，所有业务规则都调用 src/business_services.py，
这样算法与界面解耦，便于单独测试算法模块。
"""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

import config
from src import analyzer, data_utils, db, planner, questionnaire_schema
from src.business_services import (
    AdminService,
    PlanService,
    ProfileService,
    ProgressService,
    RecommendService,
    ServiceError,
)
from src.course_features import CourseCatalog
from ui import components


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------
def _user() -> dict:
    return st.session_state.get("user") or {}


def _user_id() -> int:
    return int(_user().get("user_id", 0))


def _username() -> str:
    return str(_user().get("username", ""))


def _is_admin() -> bool:
    return _user().get("role") in ("teacher", "admin")


def _flash(message: str) -> None:
    st.session_state["flash"] = message


def _focus_and_nav(enrollment_id: int, page: str) -> None:
    """按钮回调：定位到某次选课并跳转页面。"""
    st.session_state["focus_enrollment_id"] = int(enrollment_id)
    st.session_state["page"] = page
    st.session_state["nav_radio"] = components.PAGE_LABEL.get(page, "首页")


def _enrollment_label(item: dict) -> str:
    course = item["course"]
    status = "已完成" if item["enrollment"].get("status") == "completed" else "进行中"
    return f"{course.get('name', '课程')}（{status}）"


def _plan_options(catalog: CourseCatalog) -> list[dict]:
    return PlanService(catalog).list_my_courses(_user_id())


def _select_enrollment(
    items: list[dict], key: str, focus_page: str | None = None
) -> dict | None:
    if not items:
        return None
    options = [int(item["enrollment"]["enrollment_id"]) for item in items]
    labels = {int(item["enrollment"]["enrollment_id"]): _enrollment_label(item) for item in items}
    if key in st.session_state and st.session_state[key] not in options:
        st.session_state[key] = options[0]
    focus = st.session_state.get("focus_enrollment_id")
    if focus is not None and int(focus) in labels:
        st.session_state[key] = int(focus)
        st.session_state.pop("focus_enrollment_id", None)
    elif key not in st.session_state:
        st.session_state[key] = options[0]
    selected = st.selectbox(
        "选择课程",
        options=options,
        format_func=lambda value: labels.get(int(value), str(value)),
        key=key,
    )
    for item in items:
        if int(item["enrollment"]["enrollment_id"]) == int(selected):
            return item
    return items[0]


# ---------------------------------------------------------------------------
# 登录 / 注册
# ---------------------------------------------------------------------------
def render_login(catalog: CourseCatalog) -> None:
    components.hero(
        "智学选课",
        "基于用户画像的智能课程推荐与学习状态分析系统 · 让选课有依据，让学习有反馈",
    )
    left, right = st.columns([1.1, 0.9])
    with left:
        tab_login, tab_register = st.tabs(["登录", "注册"])
        with tab_login:
            with st.form("login_form"):
                username = st.text_input("用户名", key="login_username")
                password = st.text_input("密码", type="password", key="login_password")
                login_submitted = st.form_submit_button(
                    "登录", type="primary", use_container_width=True
                )
            if login_submitted:
                user = db.verify_login(username, password)
                if user is None:
                    st.error("用户名或密码不正确")
                else:
                    st.session_state["user"] = user
                    st.session_state["page"] = "home"
                    st.session_state["nav_radio"] = "首页"
                    st.rerun()
            st.caption("演示账号：student001 / 123456；管理员：admin / admin123")

        with tab_register:
            with st.form("register_form"):
                new_username = st.text_input("用户名", key="reg_username")
                new_password = st.text_input("密码（至少 6 位）", type="password", key="reg_password")
                confirm = st.text_input("确认密码", type="password", key="reg_confirm")
                role_label = st.radio("角色", ["学生", "教师"], horizontal=True, key="reg_role")
                register_submitted = st.form_submit_button(
                    "注册并登录", type="primary", use_container_width=True
                )
            if register_submitted:
                if new_password != confirm:
                    st.error("两次输入的密码不一致")
                else:
                    try:
                        user = db.create_user(
                            new_username,
                            new_password,
                            role="student" if role_label == "学生" else "teacher",
                        )
                    except ValueError as exc:
                        st.error(str(exc))
                    else:
                        st.session_state["user"] = user
                        st.session_state["page"] = "questionnaire"
                        st.session_state["nav_radio"] = "问卷与画像"
                        st.rerun()

    with right:
        st.markdown(
            """
            <div class="card">
            <h4>系统能做什么</h4>
            <div class="muted">1. 18 题问卷构建多维画像，支持修改与重新计分。</div>
            <div class="muted">2. 内容 + 协同 + 难度 + 教师质量混合推荐，输出 10 门课与可核对理由。</div>
            <div class="muted">3. 选课后按课程模块与每周时长生成周计划。</div>
            <div class="muted">4. 更新进度后计算状态分、等级、薄弱点与建议，并动态重排计划。</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# 首页
# ---------------------------------------------------------------------------
def render_home(catalog: CourseCatalog) -> None:
    user = _user()
    user_profile = ProfileService().get_profile(_user_id())
    components.hero(
        f"你好，{user.get('username', '同学')}",
        "完成问卷 → 查看推荐 → 选课生成计划 → 更新进度 → 查看分析，形成学习闭环",
    )

    if user_profile is None:
        st.warning("你还没有完成问卷。完成 18 题问卷后，系统才能构建画像并生成推荐。")
        components.go_button("去填写问卷", "questionnaire", "home_to_questionnaire", "primary")
    else:
        columns = st.columns(4)
        columns[0].metric("能力分", f"{user_profile.ability:.2f}", help="0~1，由基础、数学、编程、自主性加权")
        columns[1].metric("每周可用", f"{user_profile.weekly_hours:g} 小时")
        columns[2].metric("偏好方向", f"{len(user_profile.likes)} 个")
        columns[3].metric("水平等级", f"{user_profile.level:.1f} / 5")

        left, right = st.columns([1, 1])
        with left:
            st.markdown("#### 我的画像")
            st.plotly_chart(components.profile_radar(user_profile), use_container_width=True)
        with right:
            st.markdown("#### 画像标签")
            st.markdown(
                "**喜欢方向**<br>" + components.chips(user_profile.likes, "chip-green"),
                unsafe_allow_html=True,
            )
            st.markdown(
                "**希望提升**<br>" + components.chips(user_profile.skills),
                unsafe_allow_html=True,
            )
            st.markdown(
                "**已修课程**<br>" + components.chips(user_profile.completed),
                unsafe_allow_html=True,
            )
            st.markdown(
                f"**上课方式**：{user_profile.format_name}　"
                f"**考核偏好**：{user_profile.assessment}　"
                f"**学习时段**：{user_profile.study_time}"
            )

        try:
            courses = _plan_options(catalog)
        except ServiceError:
            courses = []
        if courses:
            overall = analyzer.overall_level([item["report"] for item in courses])
            st.markdown("#### 本学期学习概览")
            metrics = st.columns(4)
            metrics[0].metric("在学课程", len(courses))
            metrics[1].metric("综合状态分", f"{overall['state_score']:.1f}")
            metrics[2].metric("综合等级", overall["level"])
            metrics[3].metric(
                "平均进度",
                data_utils.format_percent(
                    sum(item["report"]["progress"] for item in courses) / len(courses), 0
                ),
            )
            rows = [
                {
                    "课程": item["course"].get("name", ""),
                    "进度": data_utils.format_percent(item["report"]["progress"], 0),
                    "状态分": item["report"]["state_score"],
                    "等级": item["report"]["level"],
                    "下一模块": (item["report"].get("next_module") or {}).get("title", "已完成"),
                }
                for item in courses
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("#### 快速入口")
    quick = st.columns(4)
    with quick[0]:
        components.go_button("完善问卷画像", "questionnaire", "home_q", "primary")
    with quick[1]:
        components.go_button("查看智能推荐", "recommend", "home_r")
    with quick[2]:
        components.go_button("浏览课程库", "library", "home_l")
    with quick[3]:
        components.go_button("更新学习进度", "analysis", "home_a")

    st.markdown(
        """
        <div class="card">
        <h4>系统闭环</h4>
        <div class="muted">问卷画像 → 候选过滤 → 混合打分 → MMR 重排 → Top-10 与理由 →
        选课 → 周计划 → 进度更新 → 状态分析 → 计划重排</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 问卷
# ---------------------------------------------------------------------------
def _init_answer_state(answers: dict) -> None:
    for key, value in answers.items():
        state_key = f"ans_{key}"
        if state_key not in st.session_state:
            st.session_state[state_key] = value


def _collect_answers() -> dict:
    keys = [
        "major",
        "grade",
        "completed",
        "base",
        "math",
        "coding",
        "autonomy",
        "weekly_hours",
        "likes",
        "dislikes",
        "skills",
        "extraversion",
        "planning",
        "resilience",
        "teamwork",
        "format",
        "assessment",
        "study_time",
    ]
    return {key: st.session_state.get(f"ans_{key}") for key in keys}


def render_questionnaire(catalog: CourseCatalog) -> None:
    user_id = _user_id()
    existing = ProfileService().get_answers(user_id)
    answers = existing or questionnaire_schema.default_answers()
    _init_answer_state(answers)

    components.hero(
        "18 题学习画像问卷",
        "约 3 分钟。1~5 星仅用于内部计分，不影响成绩；可随时回来修改。",
    )
    if existing:
        st.info("已加载你上次保存的答案，修改后点击“保存问卷并生成画像”即可覆盖。")

    filled_stars = sum(
        1
        for field in questionnaire_schema.STAR_FIELDS
        if st.session_state.get(f"ans_{field}")
    )
    st.progress(filled_stars / len(questionnaire_schema.STAR_FIELDS))
    st.caption(f"星级题已完成 {filled_stars}/{len(questionnaire_schema.STAR_FIELDS)}，其余题目有默认值，可随时修改。")

    with st.container(border=True):
        st.markdown("#### 一、基本信息")
        st.radio(
            questionnaire_schema.QUESTION_TITLES["major"],
            config.MAJORS,
            horizontal=True,
            key="ans_major",
        )
        st.selectbox(
            questionnaire_schema.QUESTION_TITLES["grade"],
            config.GRADES,
            key="ans_grade",
        )
        st.multiselect(
            questionnaire_schema.QUESTION_TITLES["completed"],
            config.COMPLETED_COURSE_OPTIONS,
            key="ans_completed",
        )

    with st.container(border=True):
        st.markdown("#### 二、学习能力")
        for field in ("base", "math", "coding", "autonomy"):
            meta = questionnaire_schema.STAR_META[field]
            components.star_rating(
                field,
                meta["no"],
                meta["title"],
                meta["low"],
                meta["high"],
                answers.get(field),
            )
        st.number_input(
            questionnaire_schema.QUESTION_TITLES["weekly_hours"],
            min_value=1.0,
            max_value=20.0,
            step=0.5,
            key="ans_weekly_hours",
        )

    with st.container(border=True):
        st.markdown("#### 三、学科偏好")
        st.multiselect(
            questionnaire_schema.QUESTION_TITLES["likes"],
            config.DIRECTIONS,
            key="ans_likes",
        )
        st.multiselect(
            questionnaire_schema.QUESTION_TITLES["dislikes"],
            config.DIRECTIONS,
            key="ans_dislikes",
            help="不喜欢的选项优先级高于喜欢：若两边都选，画像按 -0.6 计分。",
        )
        st.multiselect(
            questionnaire_schema.QUESTION_TITLES["skills"],
            config.SKILLS,
            key="ans_skills",
        )

    with st.container(border=True):
        st.markdown("#### 四、性格特征")
        for field in ("extraversion", "planning", "resilience", "teamwork"):
            meta = questionnaire_schema.STAR_META[field]
            components.star_rating(
                field,
                meta["no"],
                meta["title"],
                meta["low"],
                meta["high"],
                answers.get(field),
            )

    with st.container(border=True):
        st.markdown("#### 五、学习方式")
        st.radio(
            questionnaire_schema.QUESTION_TITLES["format"],
            config.FORMATS,
            horizontal=True,
            key="ans_format",
        )
        st.radio(
            questionnaire_schema.QUESTION_TITLES["assessment"],
            config.ASSESSMENTS,
            horizontal=True,
            key="ans_assessment",
        )
        st.selectbox(
            questionnaire_schema.QUESTION_TITLES["study_time"],
            config.STUDY_TIMES,
            key="ans_study_time",
        )

    left, right = st.columns([1, 1])
    with left:
        save = st.button("保存问卷并生成画像", type="primary", use_container_width=True, key="save_questionnaire")
    with right:
        if st.button("暂存草稿（仅本次会话）", use_container_width=True, key="draft_questionnaire"):
            st.session_state["questionnaire_draft"] = _collect_answers()
            st.toast("草稿已暂存到当前会话")

    if save:
        try:
            user_profile = ProfileService().build_profile(user_id, _collect_answers())
        except ServiceError as exc:
            st.error(str(exc))
        else:
            st.session_state["profile"] = user_profile
            _flash("问卷已保存，画像与推荐已更新")
            st.rerun()

    if existing:
        current_profile = ProfileService().get_profile(user_id)
        if current_profile is not None:
            st.markdown("#### 当前画像")
            st.plotly_chart(components.profile_radar(current_profile), use_container_width=True)
            st.markdown(
                "**偏好方向**<br>" + components.chips(current_profile.likes, "chip-green"),
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# 智能推荐
# ---------------------------------------------------------------------------
def _course_detail_block(course: dict, catalog: CourseCatalog, show_enroll: bool = True) -> None:
    st.markdown(f"**课程简介**：{course.get('intro', '')}")
    st.markdown(
        f"**教师**：{course.get('teacher_name', '待定')}（{course.get('teacher_title', '')}）"
        f"，评分 {data_utils.to_float(course.get('teacher_rating'), 0):.1f}"
    )
    if course.get("teacher_intro"):
        st.caption(course["teacher_intro"])
    st.markdown(
        "**标签**：" + components.chips(course.get("tags") or []),
        unsafe_allow_html=True,
    )
    if course.get("prereq"):
        st.markdown("**先修要求**：" + "、".join(course["prereq"]))
    else:
        st.markdown("**先修要求**：无")
    modules = catalog.modules_of(int(course["course_id"]))
    if modules:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "章节": module["seq"],
                        "标题": module["title"],
                        "学时": module["hours"],
                        "知识点": "、".join(module.get("kp_tags") or []),
                    }
                    for module in modules
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    if show_enroll:
        if st.button("选择这门课", key=f"enroll_detail_{course['course_id']}", type="primary"):
            try:
                PlanService(catalog).enroll(_user_id(), int(course["course_id"]))
            except ServiceError as exc:
                st.error(str(exc))
            else:
                _flash(f"已选课并生成学习计划：{course.get('name', '')}")
                st.rerun()


def render_recommend(catalog: CourseCatalog) -> None:
    user_profile = ProfileService().get_profile(_user_id())
    if user_profile is None:
        st.warning("请先完成问卷，系统才能生成推荐。")
        components.go_button("去填写问卷", "questionnaire", "rec_to_q", "primary")
        return

    components.hero(
        "智能推荐",
        "内容相似 + 协同过滤 + 难度适配 + 教师质量 + 新鲜度，MMR 重排后输出 Top-10",
    )
    try:
        with st.spinner("正在计算推荐..."):
            cards = RecommendService(catalog).recommend(_user_id(), top_k=config.RECOMMEND_TOP_K)
    except ServiceError as exc:
        st.error(str(exc))
        return
    if not cards:
        st.info("暂无可推荐课程：可能已选完所有课程，或先修/时间条件不满足。")
        return

    st.caption(
        "当前画像：能力 %.2f（水平 %.1f/5）、每周 %s 小时、偏好 %s、上课方式 %s"
        % (
            user_profile.ability,
            user_profile.level,
            data_utils.format_hours(user_profile.weekly_hours),
            "、".join(user_profile.likes) or "未填写",
            user_profile.format_name,
        )
    )

    filter_columns = st.columns([1.2, 1, 1])
    with filter_columns[0]:
        selected_directions = st.multiselect(
            "按方向筛选", config.DIRECTIONS, key="rec_filter_direction"
        )
    with filter_columns[1]:
        difficulty_range = st.slider("难度范围", 1, 5, (1, 5), key="rec_filter_difficulty")
    with filter_columns[2]:
        selected_formats = st.multiselect(
            "按上课形式筛选", config.FORMATS, key="rec_filter_format"
        )

    filtered = []
    for card in cards:
        course = card["course"]
        if selected_directions and course["direction"] not in selected_directions:
            continue
        if not (difficulty_range[0] <= int(course["difficulty"]) <= difficulty_range[1]):
            continue
        if selected_formats and course["format"] not in selected_formats:
            continue
        filtered.append(card)

    st.markdown(f"共 {len(filtered)} 门课程符合筛选条件（原始推荐 {len(cards)} 门）")
    columns = st.columns(2)
    for index, card in enumerate(filtered):
        course = card["course"]
        with columns[index % 2]:
            with st.container(border=True):
                st.markdown(
                    f"<h4>{html.escape(course.get('name', ''))}</h4>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="muted">{html.escape(components.course_meta(course))}</div>',
                    unsafe_allow_html=True,
                )
                st.progress(min(1.0, max(0.0, float(card["score"]))))
                st.caption(f"匹配度 {card['match']:.1f}% · 综合得分 {card['score']:.3f}")
                st.markdown(
                    components.reason_chips(card["reasons"]), unsafe_allow_html=True
                )
                with st.expander("查看课程详情与选课"):
                    _course_detail_block(course, catalog, show_enroll=True)


# ---------------------------------------------------------------------------
# 课程库
# ---------------------------------------------------------------------------
def render_library(catalog: CourseCatalog) -> None:
    components.hero("课程库", "浏览全部课程，按方向、难度、上课形式筛选")
    if not catalog.courses:
        st.warning("课程库为空，请联系管理员录入课程，或运行 scripts/build_dataset.py。")
        return

    search = st.text_input("搜索课程名称或教师", key="library_search")
    columns = st.columns(3)
    with columns[0]:
        directions = st.multiselect("方向", config.DIRECTIONS, key="library_direction")
    with columns[1]:
        difficulty_range = st.slider("难度", 1, 5, (1, 5), key="library_difficulty")
    with columns[2]:
        formats = st.multiselect("上课形式", config.FORMATS, key="library_format")

    courses = []
    for course in catalog.courses:
        text = f"{course.get('name', '')}{course.get('teacher_name', '')}{course.get('direction', '')}"
        if search and search.strip() not in text:
            continue
        if directions and course["direction"] not in directions:
            continue
        if not (difficulty_range[0] <= int(course["difficulty"]) <= difficulty_range[1]):
            continue
        if formats and course["format"] not in formats:
            continue
        courses.append(course)

    st.markdown(f"共 {len(courses)} 门课程")
    if courses:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "课程": course["name"],
                        "方向": course["direction"],
                        "难度": course["difficulty"],
                        "周学时": course["weekly_hours"],
                        "周数": course["weeks"],
                        "形式": course["format"],
                        "教师": course["teacher_name"],
                        "评分": course["teacher_rating"],
                    }
                    for course in courses
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
        course_options = [int(course["course_id"]) for course in courses]
        if (
            "library_selected" in st.session_state
            and st.session_state["library_selected"] not in course_options
        ):
            st.session_state["library_selected"] = course_options[0]
        selected_id = st.selectbox(
            "查看课程详情",
            options=course_options,
            format_func=lambda value: catalog.by_id.get(int(value), {}).get("name", str(value)),
            key="library_selected",
        )
        course = catalog.get(int(selected_id))
        if course is not None:
            with st.container(border=True):
                st.markdown(f"### {html.escape(course['name'])}")
                st.markdown(
                    f'<div class="muted">{html.escape(components.course_meta(course))}</div>',
                    unsafe_allow_html=True,
                )
                _course_detail_block(course, catalog, show_enroll=True)


# ---------------------------------------------------------------------------
# 我的课程
# ---------------------------------------------------------------------------
def render_my_courses(catalog: CourseCatalog) -> None:
    components.hero("我的课程", "查看已选课程、计划进度与下一模块")
    items = _plan_options(catalog)
    if not items:
        components.empty_state("还没有选课", "先去智能推荐或课程库选择一门课程，系统会自动生成学习计划。")
        components.go_button("去看看推荐", "recommend", "my_to_rec", "primary")
        return

    for item in items:
        course = item["course"]
        report = item["report"]
        enrollment = item["enrollment"]
        summary = item["summary"]
        with st.container(border=True):
            title_col, badge_col = st.columns([0.8, 0.2])
            with title_col:
                st.markdown(f"#### {html.escape(course.get('name', ''))}")
                st.markdown(
                    f'<div class="muted">{html.escape(components.course_meta(course))}</div>',
                    unsafe_allow_html=True,
                )
            with badge_col:
                st.markdown(
                    components.level_badge(report["level"]),
                    unsafe_allow_html=True,
                )
            st.progress(min(1.0, max(0.0, float(report["progress"]))))
            metrics = st.columns(4)
            metrics[0].metric("进度", data_utils.format_percent(report["progress"], 0))
            metrics[1].metric("状态分", f"{report['state_score']:.1f}")
            metrics[2].metric("平均成绩", f"{report['avg_score']:.1f}")
            metrics[3].metric("计划版本", f"v{summary['version']}")
            next_module = report.get("next_module") or {}
            st.caption(
                "下一模块：%s · 已完成 %d/%d 个模块 · 周容量 %s 学时"
                % (
                    next_module.get("title", "已完成全部模块"),
                    report["done_modules"],
                    report["total_modules"],
                    data_utils.format_hours(summary["capacity"]),
                )
            )
            buttons = st.columns(3)
            with buttons[0]:
                st.button(
                    "查看学习计划",
                    key=f"to_plan_{enrollment['enrollment_id']}",
                    on_click=_focus_and_nav,
                    args=(int(enrollment["enrollment_id"]), "plan"),
                    use_container_width=True,
                )
            with buttons[1]:
                st.button(
                    "更新进度 / 看分析",
                    key=f"to_analysis_{enrollment['enrollment_id']}",
                    on_click=_focus_and_nav,
                    args=(int(enrollment["enrollment_id"]), "analysis"),
                    use_container_width=True,
                    type="primary",
                )
            with buttons[2]:
                if st.button(
                    "退选课程",
                    key=f"drop_{enrollment['enrollment_id']}",
                    use_container_width=True,
                ):
                    try:
                        PlanService(catalog).drop(int(enrollment["enrollment_id"]))
                    except ServiceError as exc:
                        st.error(str(exc))
                    else:
                        _flash("已退选课程")
                        st.rerun()


# ---------------------------------------------------------------------------
# 学习计划
# ---------------------------------------------------------------------------
def render_plan(catalog: CourseCatalog) -> None:
    components.hero("学习计划", "按课程模块与每周容量生成的周粒度计划，可根据进度重排")
    items = _plan_options(catalog)
    if not items:
        components.empty_state("还没有学习计划", "选课成功后系统会自动生成初始计划。")
        return

    selected_item = _select_enrollment(items, "plan_enrollment_select", "plan")
    if selected_item is None:
        return
    enrollment_id = int(selected_item["enrollment"]["enrollment_id"])
    service = PlanService(catalog)
    try:
        detail = service.plan_detail(enrollment_id)
    except ServiceError as exc:
        st.error(str(exc))
        return

    course = detail["course"]
    plan = detail["plan"]
    summary = detail["summary"]
    completed = detail["completed_seqs"]

    st.markdown(f"### {html.escape(course.get('name', ''))}")
    metrics = st.columns(5)
    metrics[0].metric("总学时", data_utils.format_hours(summary["total_hours"]))
    metrics[1].metric("每周容量", data_utils.format_hours(summary["capacity"]))
    metrics[2].metric("周数", summary["weeks"])
    metrics[3].metric("计划版本", f"v{summary['version']}")
    metrics[4].metric("完成率", data_utils.format_percent(detail["report"]["progress"], 0))

    if plan is None:
        st.warning("尚未生成计划，请先更新一次进度或点击下方重排按钮。")
    else:
        if not plan.get("finished", True):
            st.warning(
                "按当前周容量无法在课程周期内完成全部模块，建议增加每周投入、延长周期或调整目标。"
            )
        rows = detail["rows"]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        progress_rows = planner.progress_by_week(plan, completed)
        if progress_rows:
            st.plotly_chart(
                components.plan_progress_chart(progress_rows), use_container_width=True
            )

        versions = detail["versions"]
        version_labels = {
            int(item.get("version", 1)): f"v{int(item.get('version', 1))} · {item.get('created_at', '')}"
            for item in versions
        }
        if versions:
            selected_version = st.selectbox(
                "查看历史版本",
                options=sorted(version_labels, reverse=True),
                format_func=lambda value: version_labels.get(int(value), str(value)),
                key=f"plan_version_select_{enrollment_id}",
            )
            if int(selected_version) != int(plan.get("version", 1)):
                archived = next(
                    item for item in versions if int(item.get("version", 1)) == int(selected_version)
                )
                st.info("当前查看的是历史版本，仅用于对比，不会影响最新计划。")
                st.dataframe(
                    pd.DataFrame(planner.plan_rows(archived, completed)),
                    use_container_width=True,
                    hide_index=True,
                )

    if st.button("根据最新进度重排计划", type="primary", key="replan_button"):
        try:
            result = service.replan(enrollment_id)
        except ServiceError as exc:
            st.error(str(exc))
        else:
            st.session_state["plan_changes"] = result["changes"]
            _flash(
                "已生成计划 v%d，负载比 %.2f，策略：%s"
                % (result["version"], result["load"], result["strategy"])
            )
            st.rerun()

    changes = st.session_state.pop("plan_changes", None)
    if changes:
        st.markdown("#### 本次调整")
        for change in changes:
            st.markdown(f"- {change}")


# ---------------------------------------------------------------------------
# 学习分析
# ---------------------------------------------------------------------------
def render_analysis(catalog: CourseCatalog) -> None:
    components.hero("学习分析", "进度、成绩、投入与活跃度四维分析，输出状态等级与可执行建议")
    items = _plan_options(catalog)
    if not items:
        components.empty_state("还没有可分析的课程", "先完成选课，系统才能跟踪学习状态。")
        return

    selected_item = _select_enrollment(items, "analysis_enrollment_select", "analysis")
    if selected_item is None:
        return
    enrollment_id = int(selected_item["enrollment"]["enrollment_id"])
    plan_service = PlanService(catalog)
    progress_service = ProgressService(catalog)
    try:
        detail = plan_service.plan_detail(enrollment_id)
        report = detail["report"]
    except ServiceError as exc:
        st.error(str(exc))
        return

    course = detail["course"]
    plan = detail["plan"]
    completed = detail["completed_seqs"]
    st.markdown(f"### {html.escape(course.get('name', ''))}")

    notice = st.session_state.pop("analysis_notice", None)
    if notice:
        st.success(notice)
    changes = st.session_state.pop("analysis_changes", None)
    if changes:
        with st.expander("计划重排说明", expanded=True):
            for change in changes:
                st.markdown(f"- {change}")

    gauge_col, radar_col = st.columns([1, 1])
    with gauge_col:
        st.plotly_chart(components.state_gauge(report), use_container_width=True)
        st.markdown(
            f"<div style='text-align:center'>{components.level_badge(report['level'])}"
            f"<div class='muted' style='margin-top:6px'>{html.escape(report['level_advice'])}</div></div>",
            unsafe_allow_html=True,
        )
    with radar_col:
        st.plotly_chart(components.components_radar(report), use_container_width=True)

    metrics = st.columns(4)
    metrics[0].metric("进度偏差", f"{report['pace'] * 100:+.0f}%")
    metrics[1].metric("时间投入比", f"{report['time_ratio']:.2f}")
    metrics[2].metric("活跃天数", f"{report['active_days']} 天")
    metrics[3].metric("难度自评差", f"{report['difficulty_gap']:+.1f}")

    left, right = st.columns([1.1, 0.9])
    with left:
        st.markdown("#### 成绩趋势")
        if report["quiz_series"]:
            st.plotly_chart(components.quiz_trend(report), use_container_width=True)
        else:
            st.info("还没有测验成绩，更新进度时填写成绩即可看到趋势。")
        if report.get("knowledge_mastery"):
            st.markdown("#### 知识点掌握度（BKT）")
            st.plotly_chart(
                components.mastery_bar(report["knowledge_mastery"]),
                use_container_width=True,
            )
    with right:
        st.markdown("#### 学习建议")
        for tip in selected_item["tips"]:
            st.markdown(
                f'<div class="card"><div class="muted">建议 {tip["code"]}</div>'
                f'<div>{html.escape(tip["text"])}</div></div>',
                unsafe_allow_html=True,
            )
        if report.get("weak_points"):
            st.markdown("**薄弱点**：" + "；".join(report["weak_points"]))

    with st.expander("更新学习进度", expanded=True):
        modules = detail["modules"]
        pending = [module for module in modules if int(module["seq"]) not in completed]
        if not pending:
            st.success("全部模块已完成，这门课可以结课了。")
        else:
            has_quiz = st.checkbox(
                "本次有测验成绩",
                value=False,
                key=f"progress_has_quiz_{enrollment_id}",
            )
            with st.form(f"progress_form_{enrollment_id}", clear_on_submit=False):
                module_labels = {
                    int(module["seq"]): f"第 {module['seq']} 章 {module['title']}（{module['hours']} 学时）"
                    for module in pending
                }
                module_key = f"progress_module_{enrollment_id}"
                if (
                    module_key in st.session_state
                    and st.session_state[module_key] not in module_labels
                ):
                    st.session_state[module_key] = list(module_labels)[0]
                module_seq = st.selectbox(
                    "本次学习的模块",
                    options=list(module_labels),
                    format_func=lambda value: module_labels.get(int(value), str(value)),
                    key=module_key,
                )
                completed_flag = st.checkbox(
                    "本次标记为已完成",
                    value=True,
                    key=f"progress_completed_{enrollment_id}",
                )
                hours = st.number_input(
                    "本次投入时间（小时）",
                    min_value=0.0,
                    max_value=20.0,
                    value=1.0,
                    step=0.5,
                    key=f"progress_hours_{enrollment_id}",
                )
                quiz = None
                if has_quiz:
                    quiz = st.number_input(
                        "测验成绩（0~100）",
                        min_value=0.0,
                        max_value=100.0,
                        value=70.0,
                        step=1.0,
                        key=f"progress_quiz_{enrollment_id}",
                    )
                difficulty_choice = st.selectbox(
                    "本次难度自评",
                    options=["未填写", "1 很容易", "2 较容易", "3 适中", "4 较吃力", "5 很吃力"],
                    key=f"progress_difficulty_{enrollment_id}",
                )
                self_difficulty = (
                    None
                    if difficulty_choice == "未填写"
                    else int(difficulty_choice[0])
                )
                note = st.text_input(
                    "备注（可选）", key=f"progress_note_{enrollment_id}"
                )
                submitted = st.form_submit_button(
                    "保存进度并刷新分析", type="primary", use_container_width=True
                )
            if submitted:
                try:
                    result = progress_service.update_progress(
                        enrollment_id,
                        {
                            "module_seq": module_seq,
                            "completed": completed_flag,
                            "hours": hours,
                            "quiz": quiz,
                            "self_difficulty": self_difficulty,
                            "note": note,
                        },
                    )
                except ServiceError as exc:
                    st.error(str(exc))
                else:
                    st.session_state["analysis_notice"] = (
                        "进度已保存：状态分 %.1f（%s）"
                        % (result["report"]["state_score"], result["report"]["level"])
                    )
                    st.session_state["analysis_changes"] = result.get("changes") or []
                    st.rerun()

    if st.button("根据最新进度重排计划", key="analysis_replan"):
        try:
            result = plan_service.replan(enrollment_id)
        except ServiceError as exc:
            st.error(str(exc))
        else:
            st.session_state["analysis_notice"] = (
                "计划已重排为 v%d，负载比 %.2f" % (result["version"], result["load"])
            )
            st.session_state["analysis_changes"] = result["changes"]
            st.rerun()

    try:
        content, filename = AdminService(catalog).export_study_report(_user_id())
    except ServiceError:
        content, filename = b"", ""
    if content:
        st.download_button(
            "下载学习报告（Excel）",
            data=content,
            file_name=filename,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="download_study_report",
        )


# ---------------------------------------------------------------------------
# 管理端
# ---------------------------------------------------------------------------
def _parse_modules_text(text: str, total_hours: float) -> list[dict] | None:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return None
    modules: list[dict] = []
    default_hours = total_hours / len(lines)
    for index, line in enumerate(lines, start=1):
        parts = [part.strip() for part in line.replace("，", ",").split(",")]
        title = parts[0]
        hours = data_utils.to_float(parts[1], default_hours) if len(parts) > 1 else default_hours
        modules.append({"seq": index, "title": title, "hours": hours, "kp_tags": []})
    return modules


def render_admin(catalog: CourseCatalog) -> None:
    if not _is_admin():
        st.error("只有教师或管理员可以访问数据管理页面。")
        return
    components.hero("数据管理", "维护教师与课程、查看统计、导出数据")
    service = AdminService(catalog)
    stats = service.stats()
    counts = stats["counts"]

    metrics = st.columns(5)
    metrics[0].metric("学生", stats["students"])
    metrics[1].metric("课程", counts.get("courses", 0))
    metrics[2].metric("教师", counts.get("teachers", 0))
    metrics[3].metric("选课", counts.get("enrollments", 0))
    metrics[4].metric("进度记录", counts.get("progress_records", 0))

    tab_course, tab_stats, tab_export = st.tabs(["课程与教师", "数据统计", "数据导出"])

    with tab_course:
        left, right = st.columns([1, 1])
        with left:
            st.markdown("#### 新增教师")
            with st.form("add_teacher_form"):
                name = st.text_input("姓名", key="teacher_name")
                title = st.selectbox("职称", config.TEACHER_TITLES, key="teacher_title")
                rating = st.slider("评分", 3.0, 5.0, 4.3, 0.1, key="teacher_rating")
                rating_count = st.number_input("评价人数", 0, 500, 20, key="teacher_count")
                styles = st.multiselect("教学风格", config.TEACHER_STYLE_TAGS, key="teacher_styles")
                intro = st.text_area("简介", key="teacher_intro", height=90)
                teacher_submitted = st.form_submit_button(
                    "保存教师", type="primary", use_container_width=True
                )
            if teacher_submitted:
                try:
                    teacher = service.add_teacher(
                        {
                            "name": name,
                            "title": title,
                            "rating": rating,
                            "rating_count": rating_count,
                            "style_tags": styles,
                            "intro": intro,
                        }
                    )
                except ServiceError as exc:
                    st.error(str(exc))
                else:
                    _flash("教师已保存：%s" % teacher.get("name", ""))
                    st.cache_resource.clear()
                    st.rerun()

        with right:
            st.markdown("#### 新增课程")
            teachers = db.list_teachers()
            teacher_options = {int(item["teacher_id"]): item["name"] for item in teachers}
            with st.form("add_course_form"):
                course_name = st.text_input("课程名称", key="course_name")
                direction = st.selectbox("方向", config.DIRECTIONS, key="course_direction")
                difficulty = st.slider("难度", 1, 5, 3, key="course_difficulty")
                format_name = st.selectbox("上课形式", config.FORMATS, key="course_format")
                assessment = st.selectbox("考核方式", config.ASSESSMENTS, key="course_assessment")
                weekly = st.number_input("每周学时", 1.0, 12.0, 4.0, 0.5, key="course_weekly")
                weeks = st.number_input("课程周数", 4, 24, 12, 1, key="course_weeks")
                total = st.number_input(
                    "总学时", 4.0, 160.0, float(weekly * weeks), 1.0, key="course_total"
                )
                capacity = st.number_input("容量", 5, 500, 50, 5, key="course_capacity")
                teacher_id = st.selectbox(
                    "授课教师",
                    options=[None] + list(teacher_options),
                    format_func=lambda value: "待定" if value is None else teacher_options.get(int(value), ""),
                    key="course_teacher",
                )
                tags_text = st.text_input("标签（用顿号或逗号分隔）", key="course_tags")
                prereq = st.multiselect("先修要求", config.COMPLETED_COURSE_OPTIONS, key="course_prereq")
                intro = st.text_area("课程简介", key="course_intro", height=80)
                modules_text = st.text_area(
                    "章节目录（每行“标题,学时”，留空自动生成 8 章）",
                    key="course_modules",
                    height=110,
                )
                course_submitted = st.form_submit_button(
                    "保存课程", type="primary", use_container_width=True
                )
            if course_submitted:
                tags = [
                    item.strip()
                    for item in tags_text.replace("、", ",").split(",")
                    if item.strip()
                ]
                modules = _parse_modules_text(modules_text, float(total))
                try:
                    course = service.add_course(
                        {
                            "name": course_name,
                            "direction": direction,
                            "difficulty": difficulty,
                            "format": format_name,
                            "assessment": assessment,
                            "weekly_hours": weekly,
                            "weeks": weeks,
                            "total_hours": total,
                            "capacity": capacity,
                            "teacher_id": teacher_id,
                            "tags": tags,
                            "prereq": prereq,
                            "intro": intro,
                        },
                        modules,
                    )
                except ServiceError as exc:
                    st.error(str(exc))
                else:
                    _flash("课程已保存：%s" % course.get("name", ""))
                    st.cache_resource.clear()
                    st.rerun()

        st.markdown("#### 课程列表")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "ID": course["course_id"],
                        "课程": course["name"],
                        "方向": course["direction"],
                        "难度": course["difficulty"],
                        "周学时": course["weekly_hours"],
                        "周数": course["weeks"],
                        "教师": course["teacher_name"],
                        "已选": course["enrolled"],
                        "容量": course["capacity"],
                    }
                    for course in catalog.courses
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    with tab_stats:
        left, right = st.columns([1.1, 0.9])
        with left:
            st.markdown("#### 方向分布")
            if stats["directions"]:
                direction_frame = pd.DataFrame(stats["directions"]).set_index("direction")
                st.bar_chart(direction_frame, use_container_width=True)
        with right:
            st.markdown("#### 选课状态")
            status_rows = [
                {"状态": status, "数量": count}
                for status, count in stats["enrollment_status"].items()
            ]
            st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)
        st.markdown("#### 热门课程")
        st.dataframe(
            pd.DataFrame(stats["popular"]), use_container_width=True, hide_index=True
        )

    with tab_export:
        st.markdown("#### 课程库导出")
        st.download_button(
            "下载课程库 CSV",
            data=service.export_courses_csv(),
            file_name=service.courses_filename(),
            mime="text/csv",
            key="download_courses_csv",
        )
        st.markdown("#### 学生学习报告")
        students = db.list_users("student")
        if not students:
            st.info("暂无学生数据")
        else:
            student_labels = {int(item["user_id"]): item["username"] for item in students}
            selected_student = st.selectbox(
                "选择学生",
                options=list(student_labels),
                format_func=lambda value: student_labels.get(int(value), str(value)),
                key="export_student",
            )
            try:
                content, filename = service.export_study_report(int(selected_student))
            except ServiceError as exc:
                st.error(str(exc))
            else:
                st.download_button(
                    "下载该学生的学习报告",
                    data=content,
                    file_name=filename,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="download_admin_study_report",
                )
