"""全局配置：项目路径、随机种子、业务常量、算法权重与阈值。

把所有可调参数集中在这里，保证数据生成、推荐、计划与评估使用同一套配置，
也方便按报告第 7 章做消融实验时只改一处。
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# 基本信息
# ---------------------------------------------------------------------------
APP_TITLE = "智学选课 · 智能课程推荐与学习状态分析系统"
APP_SHORT_TITLE = "智学选课"

# ---------------------------------------------------------------------------
# 路径（全部相对项目根目录，便于离线拷贝与运行）
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
DB_PATH = DATA_DIR / "app.db"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# ---------------------------------------------------------------------------
# 可复现性：所有随机过程共用固定种子
# ---------------------------------------------------------------------------
RANDOM_SEED = 20260101

# 演示数据规模（对应报告表 2-4）
N_TEACHERS = 30
N_COURSES = 60
MODULES_PER_COURSE = 8
N_USERS = 300
TARGET_ENROLLMENTS = 1200
TARGET_PROGRESS_RECORDS = 6000
TARGET_PLANS = 1500

# 演示账号（模拟数据，不涉及真实隐私）
DEMO_PASSWORD = "123456"
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "admin123"

# 模拟数据的基准日期：固定后，重复生成的数据完全一致（与运行当天无关）
DATA_REFERENCE_DATE = "2026-12-01"
COURSE_CREATED_AT = "2026-08-20 09:00:00"

# ---------------------------------------------------------------------------
# 选项字典（问卷、课程与界面共用，保证取值一致）
# ---------------------------------------------------------------------------
DIRECTIONS = [
    "编程开发",
    "人工智能",
    "数据分析",
    "网络与安全",
    "数学理论",
    "产品设计",
    "经济管理",
    "人文社科",
]

DIRECTION_COURSE_COUNTS = {
    "编程开发": 8,
    "人工智能": 8,
    "数据分析": 8,
    "网络与安全": 7,
    "数学理论": 7,
    "产品设计": 7,
    "经济管理": 7,
    "人文社科": 8,
}

FORMATS = ["线下讲授", "直播", "录播", "项目实践", "混合式"]
ASSESSMENTS = ["闭卷考试", "开卷考试", "课程项目", "论文或报告"]
STUDY_TIMES = ["上午", "下午", "晚上", "周末", "不固定"]
SKILLS = ["编程实现", "算法与数学", "数据分析", "系统设计", "沟通协作", "论文写作"]
GRADES = ["大一", "大二", "大三", "大四"]
MAJORS = ["文科", "理科"]
COMPLETED_COURSE_OPTIONS = ["高数", "线代", "大学英语", "毛概", "其他"]

TEACHER_TITLES = ["教授", "副教授", "讲师"]
TEACHER_STYLE_TAGS = [
    "项目驱动",
    "案例丰富",
    "互动多",
    "讲授系统",
    "作业量适中",
    "给分严格",
    "注重实践",
    "答疑及时",
    "节奏快",
    "启发式",
]

# 每个方向的课程可携带的知识点标签，用于标签 Jaccard 与知识点掌握度
DIRECTION_TOPIC_TAGS = {
    "编程开发": ["Python", "Java", "C++", "工程实践", "编程实现", "系统设计", "Web 开发", "数据库"],
    "人工智能": ["机器学习", "深度学习", "自然语言处理", "计算机视觉", "算法与数学", "编程实现", "模型调优"],
    "数据分析": ["数据清洗", "统计分析", "数据可视化", "特征工程", "Python", "商业分析", "实验设计"],
    "网络与安全": ["网络协议", "密码学", "系统安全", "Web 安全", "操作系统", "云计算", "系统设计"],
    "数学理论": ["高等数学", "线性代数", "概率统计", "离散数学", "数值计算", "优化方法", "数学建模"],
    "产品设计": ["用户体验", "交互设计", "产品思维", "用户研究", "设计思维", "沟通协作", "信息可视化"],
    "经济管理": ["微观经济", "管理学", "市场营销", "创新创业", "金融基础", "项目管理", "数字经济"],
    "人文社科": ["传统文化", "哲学思辨", "社会学", "心理学", "科技史", "论文写作", "沟通表达"],
}

# ---------------------------------------------------------------------------
# 画像参数（报告 3.6 与 4.1）
# ---------------------------------------------------------------------------
ABILITY_WEIGHTS = {"base": 0.35, "math": 0.25, "coding": 0.25, "autonomy": 0.15}
PREF_LIKE_SCORE = 1.0
PREF_DISLIKE_SCORE = -0.6
PREF_VECTOR_WEIGHT = 2.0
PERSONALITY_VECTOR_WEIGHT = 0.5
PROFILE_EMA_ALPHA = 0.2
MAX_WEEKLY_HOURS = 20.0
MIN_WEEKLY_HOURS = 1.0

# ---------------------------------------------------------------------------
# 课程特征与推荐参数（报告 4.2 与 4.3）
# ---------------------------------------------------------------------------
CONTENT_TEXT_WEIGHT = 0.55
CONTENT_TAG_WEIGHT = 0.25
CONTENT_FORMAT_WEIGHT = 0.20

RECOMMEND_TOP_K = 10
MMR_LAMBDA = 0.8
MAX_WEEKLY_RATIO = 1.5
BAYES_SMOOTH_M = 20.0

SCORE_WEIGHTS = {
    "content": 0.50,
    "cf": 0.20,
    "difficulty": 0.15,
    "quality": 0.10,
    "novelty": 0.05,
}

REASON_LIMIT = 2
REASON_MIN = 1

# ---------------------------------------------------------------------------
# 学习计划参数（报告 4.4）
# ---------------------------------------------------------------------------
CAPACITY_BASE = 0.8
CAPACITY_ABILITY_GAIN = 0.4
REVIEW_WEEK_CYCLE = 4
REVIEW_WEEK_RATIO = 0.7
CAPACITY_MIN = 1.0
CAPACITY_MAX = 24.0

# ---------------------------------------------------------------------------
# 学习状态参数（报告 4.5）
# ---------------------------------------------------------------------------
STATE_WEIGHTS = {"progress": 0.35, "quality": 0.30, "time": 0.20, "engagement": 0.15}
TREND_WINDOW = 3
TREND_DROP_THRESHOLD = -5.0
TREND_PENALTY = 5.0
PASS_SCORE = 60.0
DEFAULT_AVG_SCORE = 60.0
ENGAGEMENT_WINDOW_DAYS = 7

BKT_TRANSFER = 0.15
BKT_GUESS = 0.20
BKT_SLIP = 0.10
BKT_PRIOR = 0.30

LEVEL_ORDER = ["良好", "正常", "关注", "预警"]
LEVEL_META = {
    "良好": {"threshold": 80.0, "color": "#1B8A5A", "advice": "保持节奏，可增加拓展任务"},
    "正常": {"threshold": 65.0, "color": "#2F6FB0", "advice": "按计划推进，关注薄弱点"},
    "关注": {"threshold": 50.0, "color": "#C77C0E", "advice": "检查进度与投入，调整计划"},
    "预警": {"threshold": 0.0, "color": "#B03A2E", "advice": "立即干预，增加投入或调整目标"},
}

# ---------------------------------------------------------------------------
# 计划重排参数（报告 4.6）
# ---------------------------------------------------------------------------
REPLAN_HISTORY_DAYS = 14
REPLAN_CAPACITY_OLD_WEIGHT = 0.7
REPLAN_CAPACITY_ACTUAL_WEIGHT = 0.3
REPLAN_MIN_CAPACITY = 0.5
LOAD_THRESHOLDS = {
    "accelerate": 0.8,
    "keep": 1.0,
    "compress": 1.2,
}
REPLAN_STRATEGY = {
    "accelerate": "可适当加速，增加拓展任务或项目实践",
    "keep": "保持当前节奏，关注成绩趋势",
    "compress": "轻度压缩，优先完成核心模块",
    "alert": "预警：增加每周投入、延长周期或调整目标",
}

# ---------------------------------------------------------------------------
# 界面配色
# ---------------------------------------------------------------------------
COLOR_PRIMARY = "#3B6EA5"
COLOR_ACCENT = "#E8A33D"
COLOR_TEXT_MUTED = "#6B7280"
COLOR_STAR_ON = "#FFC107"
COLOR_STAR_OFF = "#BFBFBF"
COLOR_CARD_BG = "#FFFFFF"


def ensure_directories() -> None:
    """创建运行所需的目录（数据、原始数据、模型、输出）。"""
    for path in (DATA_DIR, RAW_DATA_DIR, MODEL_DIR, OUTPUT_DIR):
        path.mkdir(parents=True, exist_ok=True)
