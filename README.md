# course_advisor

基于用户画像的智能课程推荐与学习状态分析系统（《人工智能编程》期末大作业）。

仓库地址：<https://github.com/ming666744/course_advisor>

## 功能概览

- 问卷驱动的学生画像构建（专业、年级、能力、偏好、性格、每周可投入时间）
- 课程内容特征（TF-IDF + 标签 Jaccard + 授课形式）与协同过滤融合排序
- MMR 多样性重排、贝叶斯平滑质量分、冷启动与新颖度调节
- 个性化学习计划生成与动态重排（按学习状态加速/压缩）
- 学习状态分析（进度、成绩、投入、互动 + BKT 知识点掌握度）
- Streamlit 多页面界面：选课推荐、学习计划、状态分析、报告导出
- 离线评估脚本：留一法 + 1:99 负采样，输出 Precision/Recall/NDCG 及基线、消融对比

## 目录结构

```
course_advisor/
├── app.py                  # Streamlit 入口
├── config.py               # 全局配置：路径、随机种子、权重与阈值
├── src/                    # 核心算法与服务层
│   ├── generator.py        # 模拟数据生成
│   ├── db.py               # SQLite 建表与读写
│   ├── preprocess.py       # 数据检查与清洗
│   ├── course_features.py  # 课程内容特征
│   ├── profile.py          # 学生画像
│   ├── recommender.py      # 推荐与排序
│   ├── planner.py          # 学习计划生成与重排
│   ├── analyzer.py         # 学习状态分析
│   ├── advisor.py          # 结果组装
│   ├── evaluator.py        # 离线评估
│   └── report_exporter.py  # 报告导出
├── ui/                     # Streamlit 页面与组件
├── scripts/
│   ├── build_dataset.py    # 生成模拟数据 → data/raw/*.csv 与 data/app.db
│   └── train_eval.py       # 离线评估 → outputs/eval_*
├── data/                   # 运行数据（已忽略，由脚本生成）
├── models/                 # 模型产物（已忽略）
└── outputs/                # 评估结果（已忽略）
requirements.txt            # 锁定版本依赖
```

## 快速开始

```powershell
cd course_advisor
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r ..\requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

python scripts/build_dataset.py    # 首次运行必须先建数据
streamlit run app.py
```

演示学生账号：`student001` ~ `student300`，密码 `123456`；管理员：`admin` / `admin123`。

离线评估：

```powershell
python scripts/train_eval.py
```

## 版本管理说明

以下内容不会进入仓库（详见 `.gitignore`）：

| 路径 | 原因 |
| --- | --- |
| `.venv/`、`.class/`、`.course/` | 虚拟环境，共约 760 MB，可用 requirements.txt 重建 |
| `offline_wheels/` | 离线安装用的 wheel 包，约 176 MB |
| `course_advisor/data/` | 模拟数据 CSV 与 app.db，由 `build_dataset.py` 重建 |
| `course_advisor/outputs/` | 评估结果，由 `train_eval.py` 重建 |
| `*.cache`、`__pycache__/` | 运行时缓存与字节码 |
| `*.doc` | 报告与作业要求等 Word 文档，按约定不入库 |

数据生成使用固定随机种子（`RANDOM_SEED = 20260101`）与固定基准日期，重复执行可得到完全一致的数据。
