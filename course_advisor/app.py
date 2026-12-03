"""Streamlit 应用入口：会话状态、侧边栏导航与页面路由。

运行方式（在 course_advisor 目录下）：
    streamlit run app.py
首次运行前请先执行：
    python scripts/build_dataset.py
"""

from __future__ import annotations

import streamlit as st

import config
from src import db
from src.business_services import load_catalog
from ui import components, pages

st.set_page_config(
    page_title=config.APP_SHORT_TITLE,
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def _load_catalog_cached(db_mtime: float):
    """课程库与 TF-IDF 只在数据库变化时重建。"""
    return load_catalog()


def _logout() -> None:
    for key in (
        "user",
        "page",
        "nav_radio",
        "profile",
        "focus_enrollment_id",
        "plan_changes",
        "analysis_notice",
        "analysis_changes",
    ):
        st.session_state.pop(key, None)
    st.session_state["page"] = "home"


def _sidebar(catalog) -> None:
    with st.sidebar:
        st.markdown(
            f"<div style='padding:6px 0 12px 0'><div style='font-size:22px;font-weight:700;"
            f"color:#2F5D8C'>{config.APP_SHORT_TITLE}</div>"
            "<div class='muted'>画像 · 推荐 · 计划 · 分析</div></div>",
            unsafe_allow_html=True,
        )
        user = st.session_state.get("user")
        if not user:
            st.caption("请先登录或注册")
            return

        role_label = {"student": "学生", "teacher": "教师", "admin": "管理员"}.get(
            user.get("role"), "学生"
        )
        st.markdown(
            f"**{user.get('username', '')}**　<span class='chip'>{role_label}</span>",
            unsafe_allow_html=True,
        )
        allowed = [
            (label, page)
            for label, page in components.NAV_ITEMS
            if page != "admin" or user.get("role") in ("teacher", "admin")
        ]
        labels = [label for label, _page in allowed]
        if not labels:
            labels = ["首页"]
        current_page = st.session_state.get("page", "home")
        default_label = components.PAGE_LABEL.get(current_page, labels[0])
        if st.session_state.get("nav_radio") not in labels:
            st.session_state["nav_radio"] = (
                default_label if default_label in labels else labels[0]
            )
        choice = st.radio("功能导航", labels, key="nav_radio")
        st.session_state["page"] = components.LABEL_PAGE.get(choice, "home")
        st.divider()
        st.button("退出登录", key="logout_button", on_click=_logout, use_container_width=True)
        st.caption("数据仅保存在本地 SQLite，不采集真实隐私信息。")


def main() -> None:
    config.ensure_directories()
    db.init_db()
    components.inject_global_css()
    st.session_state.setdefault("user", None)
    st.session_state.setdefault("page", "home")

    catalog = _load_catalog_cached(db.db_file_mtime())
    _sidebar(catalog)

    flash = st.session_state.pop("flash", None)
    if flash:
        st.success(flash)

    user = st.session_state.get("user")
    if not user:
        pages.render_login(catalog)
        return

    if db.is_database_empty():
        st.warning(
            "数据库为空。请先在项目目录运行 `python scripts/build_dataset.py` 生成模拟数据，"
            "或使用教师账号在“数据管理”中录入课程。"
        )

    page = st.session_state.get("page", "home")
    renderers = {
        "home": pages.render_home,
        "questionnaire": pages.render_questionnaire,
        "recommend": pages.render_recommend,
        "library": pages.render_library,
        "my_courses": pages.render_my_courses,
        "plan": pages.render_plan,
        "analysis": pages.render_analysis,
        "admin": pages.render_admin,
    }
    if page == "admin" and user.get("role") not in ("teacher", "admin"):
        st.error("没有访问数据管理页面的权限。")
        return
    renderer = renderers.get(page, pages.render_home)
    renderer(catalog)

    st.markdown(
        "<div class='muted' style='text-align:center;margin-top:30px'>"
        "基于用户画像的智能课程推荐与学习状态分析系统 · 课程大作业原型 · 数据为模拟生成"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
