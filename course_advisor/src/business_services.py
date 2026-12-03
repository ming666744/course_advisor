"""业务服务层：把数据访问、画像、推荐、计划、进度、分析与导出串成闭环。

界面只调用这里的服务方法，不直接写 SQL 或算法；服务层不依赖 Streamlit，
因此可以单独用于脚本、测试或替换成其他前端。
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np

import config
from src import analyzer, data_utils, db, planner, profile, questionnaire_schema, recommender
from src.advisor import advise
from src.course_features import CourseCatalog, build_catalog
from src.preprocess import (
    ValidationError,
    generate_default_modules,
    validate_course_payload,
    validate_modules,
    validate_teacher_payload,
)
from src.report_exporter import (
    build_courses_csv,
    build_courses_filename,
    build_study_report,
    build_study_report_filename,
)


class ServiceError(RuntimeError):
    """业务校验失败；界面直接展示 message。"""


def load_catalog() -> CourseCatalog:
    """从数据库加载课程库并构建 TF-IDF（界面层应缓存该结果）。"""
    courses = db.list_courses()
    modules = db.list_all_modules()
    return build_catalog(courses, modules)


def _resolve_catalog(catalog: CourseCatalog | None) -> CourseCatalog:
    return catalog if catalog is not None else load_catalog()


# ---------------------------------------------------------------------------
# 画像
# ---------------------------------------------------------------------------
class ProfileService:
    def build_profile(self, user_id: int, answers: dict) -> profile.UserProfile:
        """校验问卷、保存画像并同步 users.major / users.grade。"""
        try:
            cleaned = questionnaire_schema.validate_answers(answers)
        except questionnaire_schema.QuestionnaireError as exc:
            raise ServiceError(exc.message) from exc
        user_profile = profile.build_profile(cleaned, user_id=user_id)
        db.update_user_basic(user_id, cleaned["major"], cleaned["grade"])
        db.save_questionnaire(
            user_id,
            cleaned,
            user_profile.ability,
            user_profile.to_dict(),
        )
        return user_profile

    def get_profile(self, user_id: int) -> profile.UserProfile | None:
        row = db.get_questionnaire(user_id)
        user_profile = profile.profile_from_questionnaire(row)
        if user_profile is not None and user_profile.user_id is None:
            user_profile.user_id = user_id
        return user_profile

    def get_answers(self, user_id: int) -> dict | None:
        row = db.get_questionnaire(user_id)
        return row.get("answers") if row else None

    def apply_learning_signal(
        self, user_id: int, course: dict, weight: float = 1.0
    ) -> None:
        """完成课程后按 α=0.2 吸收课程向量，更新动态画像。"""
        user_profile = self.get_profile(user_id)
        if user_profile is None:
            return
        updated = profile.blend_profile_with_course(
            user_profile, course, weight=weight
        )
        db.save_profile_snapshot(user_id, updated.to_dict())


# ---------------------------------------------------------------------------
# 推荐
# ---------------------------------------------------------------------------
class RecommendService:
    def __init__(self, catalog: CourseCatalog | None = None):
        self.catalog = _resolve_catalog(catalog)

    def recommend(self, user_id: int, top_k: int = config.RECOMMEND_TOP_K) -> list[dict]:
        user_profile = ProfileService().get_profile(user_id)
        if user_profile is None:
            raise ServiceError("请先完成问卷，系统才能生成推荐")
        user_profile.user_id = user_id

        enrollments = db.list_enrollments(user_id)
        all_enrollments = db.list_enrollments()
        index = recommender.build_interaction_index(all_enrollments)
        peer_rates = self._peer_rates(user_profile, all_enrollments)
        return recommender.recommend_courses(
            user_profile,
            self.catalog,
            enrollments,
            interaction_index=index,
            peer_rates=peer_rates,
            top_k=top_k,
        )

    def _peer_rates(
        self, user_profile: profile.UserProfile, all_enrollments: list[dict]
    ) -> dict[int, float]:
        """画像相似学生的课程完成率，用于 PEER 推荐理由。"""
        rows = db.list_questionnaires()
        similar: list[tuple[float, int]] = []
        for row in rows:
            other_id = int(row["user_id"])
            if other_id == int(user_profile.user_id or 0):
                continue
            other = profile.profile_from_questionnaire(row)
            if other is None:
                continue
            similarity = float(np.dot(user_profile.vector, other.vector))
            if similarity >= 0.70:
                similar.append((similarity, other_id))
        if not similar:
            return {}
        similar.sort(reverse=True)
        peer_ids = {user_id for _score, user_id in similar[:40]}

        totals: dict[int, int] = {}
        completed: dict[int, int] = {}
        for enrollment in all_enrollments:
            if enrollment.get("status") not in ("active", "completed"):
                continue
            if int(enrollment["user_id"]) not in peer_ids:
                continue
            course_id = int(enrollment["course_id"])
            totals[course_id] = totals.get(course_id, 0) + 1
            if enrollment.get("status") == "completed":
                completed[course_id] = completed.get(course_id, 0) + 1
        return {
            course_id: completed.get(course_id, 0) / total
            for course_id, total in totals.items()
            if total >= 3
        }

    def course_detail(self, course_id: int) -> dict | None:
        course = self.catalog.get(course_id)
        if course is None:
            return None
        detail = dict(course)
        detail["modules"] = self.catalog.modules_of(course_id)
        return detail


# ---------------------------------------------------------------------------
# 选课与学习计划
# ---------------------------------------------------------------------------
class PlanService:
    def __init__(self, catalog: CourseCatalog | None = None):
        self.catalog = _resolve_catalog(catalog)

    def _course(self, course_id: int) -> dict | None:
        course = self.catalog.get(course_id)
        if course is None:
            course = db.get_course(course_id)
        return course

    def enroll(self, user_id: int, course_id: int) -> dict:
        """选课校验：重复选课、容量、先修要求与时间冲突。"""
        course = self._course(course_id)
        if course is None:
            raise ServiceError("课程不存在")
        user_profile = ProfileService().get_profile(user_id)
        if user_profile is None:
            raise ServiceError("请先完成问卷，再选择课程")

        existing = db.find_enrollment(user_id, course_id)
        if existing and existing.get("status") in ("active", "completed"):
            raise ServiceError("你已经选过这门课程")

        enrolled = db.count_course_enrolled(course_id)
        if enrolled >= int(course.get("capacity", 50)):
            raise ServiceError("课程容量已满，请选择其他课程")

        missing = [
            item
            for item in (course.get("prereq") or [])
            if item not in user_profile.completed
        ]
        if missing:
            raise ServiceError("缺少先修课程：%s，建议先补齐基础" % "、".join(missing))

        active = db.list_enrollments(user_id, status="active")
        current_weekly = sum(
            data_utils.to_float(item.get("weekly_hours"), 0.0) for item in active
        )
        limit = user_profile.weekly_hours * config.MAX_WEEKLY_RATIO
        if current_weekly + data_utils.to_float(course.get("weekly_hours"), 0.0) > limit:
            raise ServiceError(
                "时间冲突：已选课程每周约 %s 小时，加上本课程会超过你可投入时间（%s 小时）的 %.1f 倍"
                % (
                    data_utils.format_hours(current_weekly),
                    data_utils.format_hours(user_profile.weekly_hours),
                    config.MAX_WEEKLY_RATIO,
                )
            )

        enrollment_id = db.create_enrollment(user_id, course_id)
        plan = self._create_plan(enrollment_id, user_profile, course)
        return {"enrollment_id": enrollment_id, "plan": plan, "course": course}

    def drop(self, enrollment_id: int) -> None:
        enrollment = db.get_enrollment(enrollment_id)
        if enrollment is None:
            raise ServiceError("选课记录不存在")
        if enrollment.get("status") == "dropped":
            raise ServiceError("该课程已退选")
        db.update_enrollment_status(enrollment_id, "dropped")

    def _create_plan(
        self, enrollment_id: int, user_profile: profile.UserProfile | None = None, course: dict | None = None
    ) -> dict:
        enrollment = db.get_enrollment(enrollment_id)
        if enrollment is None:
            raise ServiceError("选课记录不存在")
        course = course or self._course(int(enrollment["course_id"]))
        if course is None:
            raise ServiceError("课程不存在")
        user_profile = user_profile or ProfileService().get_profile(int(enrollment["user_id"]))
        if user_profile is None:
            raise ServiceError("请先完成问卷")
        modules = self.catalog.modules_of(int(course["course_id"]))
        if not modules:
            raise ServiceError("课程缺少章节信息，暂时无法生成计划")
        plan = planner.build_plan(course, modules, user_profile, version=1)
        db.save_plan(enrollment_id, plan, version=1, capacity=plan["capacity"])
        return plan

    def build_plan(self, user_id: int, course_id: int) -> dict:
        """报告 3.8 中的 build_plan(user_id, course_id)：
        未选课则先选课，然后返回当前计划。"""
        enrollment = db.find_enrollment(user_id, course_id)
        if enrollment is None or enrollment.get("status") == "dropped":
            result = self.enroll(user_id, course_id)
            return result["plan"]
        plan = db.latest_plan(int(enrollment["enrollment_id"]))
        if plan is None:
            plan = self._create_plan(int(enrollment["enrollment_id"]))
        return plan

    def get_current_plan(self, enrollment_id: int) -> dict | None:
        return db.latest_plan(enrollment_id)

    def list_plan_versions(self, enrollment_id: int) -> list[dict]:
        return db.list_plans(enrollment_id)

    def list_my_courses(self, user_id: int) -> list[dict]:
        enrollments = [
            item
            for item in db.list_enrollments(user_id)
            if item.get("status") in ("active", "completed")
        ]
        user_profile = ProfileService().get_profile(user_id)
        results: list[dict] = []
        for enrollment in enrollments:
            results.append(self._course_state(enrollment, user_profile))
        return results

    def _course_state(
        self,
        enrollment: dict,
        user_profile: profile.UserProfile | None,
    ) -> dict:
        course = self._course(int(enrollment["course_id"])) or {
            "course_id": enrollment["course_id"],
            "name": enrollment.get("course_name", ""),
            "weeks": enrollment.get("weeks", 12),
            "difficulty": enrollment.get("difficulty", 3),
        }
        modules = self.catalog.modules_of(int(course["course_id"]))
        progress = db.list_progress(int(enrollment["enrollment_id"]))
        plan = db.latest_plan(int(enrollment["enrollment_id"]))
        report = analyzer.analyze(enrollment, course, progress, plan, modules)
        completed = {
            int(record["module_seq"]) for record in progress if record["completed"]
        }
        return {
            "enrollment": enrollment,
            "course": course,
            "modules": modules,
            "progress": progress,
            "plan": plan,
            "report": report,
            "tips": advise(report, course),
            "completed_seqs": completed,
            "summary": planner.plan_summary(plan),
            "next_module": report.get("next_module"),
        }

    def plan_detail(self, enrollment_id: int) -> dict:
        enrollment = db.get_enrollment(enrollment_id)
        if enrollment is None:
            raise ServiceError("选课记录不存在")
        course = self._course(int(enrollment["course_id"]))
        if course is None:
            raise ServiceError("课程不存在")
        modules = self.catalog.modules_of(int(course["course_id"]))
        progress = db.list_progress(enrollment_id)
        plan = db.latest_plan(enrollment_id)
        if plan is None and enrollment.get("status") == "active":
            plan = self._create_plan(enrollment_id)
        completed = {
            int(record["module_seq"]) for record in progress if record["completed"]
        }
        report = analyzer.analyze(enrollment, course, progress, plan, modules)
        return {
            "enrollment": enrollment,
            "course": course,
            "modules": modules,
            "progress": progress,
            "plan": plan,
            "completed_seqs": completed,
            "report": report,
            "rows": planner.plan_rows(plan, completed),
            "versions": db.list_plans(enrollment_id),
            "summary": planner.plan_summary(plan),
        }

    def replan(self, enrollment_id: int) -> dict:
        """根据最近实际投入修正容量，重排剩余模块并保存新版本。"""
        enrollment = db.get_enrollment(enrollment_id)
        if enrollment is None:
            raise ServiceError("选课记录不存在")
        if enrollment.get("status") == "dropped":
            raise ServiceError("已退选的课程无法重排计划")
        course = self._course(int(enrollment["course_id"]))
        if course is None:
            raise ServiceError("课程不存在")
        user_profile = ProfileService().get_profile(int(enrollment["user_id"]))
        if user_profile is None:
            raise ServiceError("请先完成问卷")
        modules = self.catalog.modules_of(int(course["course_id"]))
        progress = db.list_progress(enrollment_id)
        plan = db.latest_plan(enrollment_id)
        if plan is None:
            plan = self._create_plan(enrollment_id, user_profile, course)

        today = date.today()
        start = data_utils.to_date(enrollment["start_date"])
        weeks_elapsed = max(0, (today - start).days // 7)
        weeks_left = max(1, int(course.get("weeks", 12)) - weeks_elapsed)
        start_week = weeks_elapsed + 1
        cutoff = today - timedelta(days=config.REPLAN_HISTORY_DAYS)
        recent_hours = sum(
            data_utils.to_float(record.get("hours"), 0.0)
            for record in progress
            if data_utils.to_date(record.get("created_at")) >= cutoff
        )
        actual_weekly = recent_hours / 2.0
        capacity = (
            config.REPLAN_CAPACITY_OLD_WEIGHT * data_utils.to_float(plan.get("capacity"), 1.0)
            + config.REPLAN_CAPACITY_ACTUAL_WEIGHT * max(actual_weekly, 0.5)
        )
        done = {
            int(record["module_seq"]) for record in progress if record["completed"]
        }
        remaining_hours = sum(
            data_utils.to_float(module.get("hours"), 0.0)
            for module in modules
            if int(module["seq"]) not in done
        )
        load = planner.load_ratio(remaining_hours, weeks_left, capacity)
        version = int(plan.get("version", 1)) + 1
        new_plan = planner.rebuild_plan(
            course,
            modules,
            done,
            weeks_left,
            capacity,
            version=version,
            start_week=start_week,
            old_schedule=plan.get("schedule", []),
        )
        new_plan["load"] = round(load, 2)
        new_plan["strategy"] = planner.strategy_text(load)
        db.save_plan(enrollment_id, new_plan, version=version, capacity=capacity)
        return {
            "plan": new_plan,
            "version": version,
            "load": round(load, 2),
            "strategy": planner.strategy_text(load),
            "strategy_key": planner.strategy_key(load),
            "changes": planner.describe_changes(plan, new_plan),
            "weeks_left": weeks_left,
            "remaining_hours": round(remaining_hours, 1),
        }


# ---------------------------------------------------------------------------
# 进度与学习分析
# ---------------------------------------------------------------------------
class ProgressService:
    def __init__(self, catalog: CourseCatalog | None = None):
        self.catalog = _resolve_catalog(catalog)

    def analyze_enrollment(self, enrollment_id: int, today: date | None = None) -> dict:
        enrollment = db.get_enrollment(enrollment_id)
        if enrollment is None:
            raise ServiceError("选课记录不存在")
        course = self.catalog.get(int(enrollment["course_id"])) or db.get_course(
            int(enrollment["course_id"])
        )
        if course is None:
            raise ServiceError("课程不存在")
        modules = self.catalog.modules_of(int(course["course_id"]))
        progress = db.list_progress(enrollment_id)
        plan = db.latest_plan(enrollment_id)
        return analyzer.analyze(
            enrollment, course, progress, plan, modules, today=today
        )

    def update_progress(self, enrollment_id: int, data: dict) -> dict:
        """写入一条进度记录，刷新状态报告，必要时自动重排计划。"""
        enrollment = db.get_enrollment(enrollment_id)
        if enrollment is None:
            raise ServiceError("选课记录不存在")
        if enrollment.get("status") == "dropped":
            raise ServiceError("已退选的课程无法更新进度")
        if enrollment.get("status") == "completed":
            raise ServiceError("该课程已完成，无需继续更新")

        course = self.catalog.get(int(enrollment["course_id"])) or db.get_course(
            int(enrollment["course_id"])
        )
        if course is None:
            raise ServiceError("课程不存在")
        modules = self.catalog.modules_of(int(course["course_id"]))
        valid_seqs = {int(module["seq"]) for module in modules}
        module_seq = data_utils.to_int(data.get("module_seq"), 0)
        if module_seq not in valid_seqs:
            raise ServiceError("请选择有效的课程模块")

        hours = data_utils.to_float(data.get("hours"), 0.0)
        if hours < 0 or hours > 80:
            raise ServiceError("本次投入时间需在 0~80 小时之间")
        quiz_raw = data.get("quiz")
        quiz = None if quiz_raw in (None, "") else data_utils.to_float(quiz_raw, -1)
        if quiz is not None and not (0 <= quiz <= 100):
            raise ServiceError("测验成绩需在 0~100 分之间")
        self_difficulty = data.get("self_difficulty")
        if self_difficulty not in (None, ""):
            self_difficulty = data_utils.to_int(self_difficulty, 0)
            if not (1 <= self_difficulty <= 5):
                raise ServiceError("难度自评需在 1~5 之间")
        else:
            self_difficulty = None

        db.add_progress_record(
            enrollment_id,
            module_seq,
            bool(data.get("completed", True)),
            hours,
            quiz,
            self_difficulty,
            str(data.get("note", "")),
        )

        report = self.analyze_enrollment(enrollment_id)
        replanned = False
        changes: list[str] = []
        plan = db.latest_plan(enrollment_id)
        if report["pace"] < -0.1:
            result = PlanService(self.catalog).replan(enrollment_id)
            replanned = True
            changes = result["changes"]
            plan = result["plan"]
            report = self.analyze_enrollment(enrollment_id)

        if report["done_modules"] >= report["total_modules"] > 0:
            db.update_enrollment_status(enrollment_id, "completed")
            ProfileService().apply_learning_signal(
                int(enrollment["user_id"]), course, weight=1.0
            )

        return {
            "report": report,
            "plan": plan,
            "tips": advise(report, course),
            "replanned": replanned,
            "changes": changes,
            "next_module": report.get("next_module"),
        }

    def get_report(self, user_id: int) -> dict:
        """用户维度总报告：多门课程状态 + 综合等级 + 建议。"""
        user = db.get_user(user_id)
        if user is None:
            raise ServiceError("用户不存在")
        user_profile = ProfileService().get_profile(user_id)
        plan_service = PlanService(self.catalog)
        courses = plan_service.list_my_courses(user_id)
        reports = [item["report"] for item in courses]
        return {
            "user": user,
            "profile": user_profile,
            "courses": courses,
            "overall": analyzer.overall_level(reports),
            "generated_at": data_utils.now_iso(),
        }


# ---------------------------------------------------------------------------
# 管理端
# ---------------------------------------------------------------------------
class AdminService:
    def __init__(self, catalog: CourseCatalog | None = None):
        self.catalog = _resolve_catalog(catalog)

    def add_teacher(self, payload: dict) -> dict:
        try:
            cleaned = validate_teacher_payload(payload)
        except ValidationError as exc:
            raise ServiceError(str(exc)) from exc
        teacher_id = db.insert_teacher(
            cleaned["name"],
            cleaned["title"],
            cleaned["style_tags"],
            cleaned["rating"],
            cleaned["rating_count"],
            cleaned["intro"],
        )
        return db.get_teacher(teacher_id) or {}

    def add_course(self, payload: dict, modules: list[dict] | None = None) -> dict:
        teacher_ids = {int(item["teacher_id"]) for item in db.list_teachers()}
        existing_names = {item["name"] for item in db.list_courses()}
        try:
            cleaned = validate_course_payload(payload, teacher_ids, existing_names)
            if modules:
                module_list = validate_modules(modules)
            else:
                module_list = generate_default_modules(
                    cleaned["name"],
                    cleaned["direction"],
                    cleaned["total_hours"],
                    config.MODULES_PER_COURSE,
                )
        except ValidationError as exc:
            raise ServiceError(str(exc)) from exc
        course_id = db.insert_course(cleaned, module_list)
        course = db.get_course(course_id)
        if course is None:
            raise ServiceError("课程保存失败")
        return course

    def stats(self) -> dict:
        counts = db.table_counts()
        return {
            "counts": counts,
            "users": db.count_users(),
            "students": db.count_users("student"),
            "directions": db.direction_counts(),
            "enrollment_status": db.enrollment_status_counts(),
            "popular": db.popular_courses(8),
        }

    def export_courses_csv(self) -> bytes:
        return build_courses_csv(db.list_courses(), db.list_teachers())

    def export_study_report(self, user_id: int) -> tuple[bytes, str]:
        report_data = ProgressService(self.catalog).get_report(user_id)
        user = report_data["user"]
        content = build_study_report(
            user,
            report_data["profile"],
            report_data["courses"],
        )
        filename = build_study_report_filename(user.get("username", "student"))
        return content, filename

    def courses_filename(self) -> str:
        return build_courses_filename()
