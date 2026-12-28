# ComplaintTriage

CFPB 消费者投诉文本的自动分诊 —— 阶段五：检索增强的选择性分诊与最终综合。

- 仓库：<https://github.com/Elysiaalice/complaint-triage>
- 提交快照：<https://github.com/Elysiaalice/complaint-triage/tree/phase-5-submission>
- 最终快照：<https://github.com/Elysiaalice/complaint-triage/tree/final-submission-v1.0>
- 给定一条投诉叙述文本，预测其**归一后的产品类别**（10 类），在证据不足时弃权并转人工。
- 本仓库是阶段五（最终）的交付物：在阶段四可运行服务（前置校验 → 冻结模型 → 三段式路由 →
  解释与审计日志）之上，增加了一个经过受控评估的创新扩展——**检索增强的选择性分诊**
  （用 train 近邻证据对自动/复核决定做门控与回升），以及 109 项自动化测试。
- 阶段五扩展的结论是**负面但完整**：dev 上期望代价 −16.0%，但 test 上只 −2.7% 且误派率上升
  0.34 个百分点，收益集中在多数类征信并伴随少数类代价上升；因此扩展**默认关闭**，阶段四基线
  仍是默认服务。详见 `report/褚庭乐_85263105_阶段五报告.pdf` 与 `results/stage5_eval.json`。

## 快速开始（已含样本与冻结工件，无需重训）

```bash
# 1. 环境（Python >= 3.10）
pip install -r requirements.txt   # numpy / scipy / scikit-learn / reportlab

# 2. 启动服务（默认 127.0.0.1:8080；自动加载已提交的 models/triage-product-v1.pkl）
python -m cfpb_triage.api

# 3. 另开终端：存活检查、模型卡、一次真实分诊
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/model
curl -s -X POST http://127.0.0.1:8080/triage \
  -H 'Content-Type: application/json' \
  -d '{"narrative":"my credit report shows an account that is not mine and the bureau refuses to remove it after three disputes"}'

# 4. 系统级评估：路由 / 延迟 / 异常输入 / 鲁棒性（只读 test 一次，约 40 秒）
python scripts/run_system_eval.py

# 5. 阶段五扩展评估：dev 选参 + test 一次性评估（约 20 秒）
python scripts/run_stage5_eval.py

# 6. 单元测试（109 项）
python -m unittest discover -s tests -t tests

# 7. 重新生成报告（需要 reportlab，约 10 秒）
python report/build_report5.py     # 阶段五（个人报告）
python report/build_report4.py     # 阶段四
python report/build_report3.py     # 阶段三
```

> 在仓库根目录执行即可：`python -m cfpb_triage.api` 由根目录的 `cfpb_triage/`
> 转发包指向 `src/cfpb_triage/`，无需设置 PYTHONPATH 或执行安装步骤。
> 日志写入 `logs/service.jsonl`（运行期自动创建，不落投诉原文，不入库）。

### 可选：从原始数据完整复现（约 35 分钟）

```bash
python scripts/make_sample.py --zip "D:\下载\complaints.csv.zip"  # 1.4 GB 流式抽样，约 6 分钟
python scripts/eda.py                 # 数据校验 + EDA + 固定划分，约 10 秒
python scripts/run_compare.py         # 六种方法 × 三种子 × 两个任务，约 25 分钟
python scripts/run_ablation.py        # 特征 / 权重 / 截断 / 弃权门限 / 学习曲线，约 5 分钟
python scripts/run_error_analysis.py  # 混淆、子组、模型分歧、标签歧义、置信度校准，约 2 分钟
python scripts/freeze_model.py        # 重训并冻结工件 + dev 上按期望代价选路由门限，约 10 秒
python scripts/run_system_eval.py     # 系统级评估
```

阶段二的基线（`scripts/run_baseline.py`）与阶段三的报告均可独立运行；
阶段一/二的基线与全部数据测试只依赖标准库。

## 目录

```
src/cfpb_triage/      核心库（config / schema / preprocess / features / baselines /
                      models / metrics / validate / data_access /
                      service / api ← 阶段四：服务与 HTTP 层）
cfpb_triage/          转发包（仅把包路径指到 src/cfpb_triage，使 python -m 可从根目录运行）
scripts/              抽样、EDA、覆盖率扫描、基线训练、主比较、消融、错误分析、
                      freeze_model（冻结工件）、run_system_eval（系统级评估）
tests/                109 项测试（模式、清洗、TF-IDF、基线、模型、指标、校验、服务、API、检索扩展）
data/sample/          4 万条固定种子样本（gz，约 12 MB）
data/splits/          固定划分清单 + split_meta.json
results/              compare.json / ablation.json / errors.json / baseline.json /
                      eda.json / coverage.json / system_eval.json /
                      threshold_search.json / stage5_eval.json / tables/ / figures/
models/               triage-product-v1.pkl（2.27 MB，已入库）+ manifest.json
logs/                 service.jsonl（运行时审计日志，不落原文，不入库）
docs/                 数据字典、数据集卡片、演示输入 docs/demo_requests.jsonl
report/               build_report3.py / build_report4.py / build_report5.py 与四份报告的 PDF
```

## 阶段四：系统与接口

服务把阶段三的模型包成端到端链路，模型本身不再训练：

| 项目 | 取值 |
|---|---|
| 工件 | `models/triage-product-v1.pkl`（20,000 维 TF-IDF + 线性 SVM，2.27 MB，**随仓库提交**） |
| 工件内容 | feature_bank + classifier + manifest；版本与限制见同目录 manifest.json |
| 路由门限 | τ_auto = 0.50，τ_review = 0.20（dev 上期望代价最小化选出） |
| 端点 | `POST /triage`、`GET /health`、`GET /model` |
| 校验 | 长度 40–20,000 / 控制字符 ≤1% / ASCII ≥55% / 实词 ≥6 / 类型与 JSON 对象 |
| 弃权条件 | 置信度 < 0.20；最高票为 other；叙述 < 80 字符；特征向量为空 |

test（n=24,013）上的系统级结果：自动派单 49.8%、复核 46.5%、升级 3.6%、退回补充 0.16%；
自动派单精确率 94.5%，误派 2.7%，端到端成功率 97.3%；单条 p50 0.66 ms、p95 1.75 ms，
单线程 1,193 条/秒。代价模型（误派 10、复核 1.0、建议错误 +0.8、升级 1.3）下，
比“经验门限 0.70/0.40”省 15.7%，比全自动省 35.7%。

## 阶段五：检索增强的选择性分诊（默认关闭）

`src/cfpb_triage/retrieval.py` 在 train 的 9,048 条投诉上建立 TF-IDF 余弦近邻索引：

* **门控**：基线判 auto，但 top-k 近邻中与预测同标签的加权占比 < γ（选中 0.70）→ 降为 review；
* **回升**：基线判 review、标签非 other 且叙述 ≥ 80 字符，近邻 top-1 与预测一致且占比 ≥ ρ（选中 0.85）→ 升为 auto。

k、γ、ρ 只在 dev 上按“代价最小、误派率不高于基线、自动精确率不低于基线”选定（k=20, γ=0.70, ρ=0.85），
test 只在 `scripts/run_stage5_eval.py` 中评估一次。结果（test n=24,013）：

| 指标 | 阶段四基线 | 阶段五扩展 | 95% CI（配对自助法） |
|---|---|---|---|
| 期望代价 / 千条 | 852.8 | 829.4 | −37.4 ~ −9.3 |
| 自动派单率 | 49.82% | 55.30% | +4.98 ~ +5.94 pp |
| 误派率 | 2.73% | 3.07% | +0.18 ~ +0.50 pp |
| 自动精确率 | 94.52% | 94.44% | — |
| 复核建议命中率 | 81.95% | 80.38% | — |

分产品看，改善几乎全部来自占 test 75.2% 的征信类（代价 565.6→436.2/千条），债务催收（2813.5→3451.2）、
信用卡、车贷等小类变差；类均衡的鲁棒性子集（n=946）上代价由 1202.6 升到 1366.1/千条。扩展未通过预设的
“误派率不高于基线”约束，因此默认不启用；`TriageService(artifact, retrieval_index=..., retrieval_gate=...)`
可显式启用（默认行为与阶段四逐条一致）。单条在线检索 p50 2.94 ms，单线程吞吐会低于 500 条/秒目标，
也只适合批量/缓存路径。

## 划分方案（防泄漏）

| 划分 | 时间窗口 | 条数 | 用途 |
|---|---|---|---|
| train | 2015-03-01 ~ 2021-12-31 | 9,048 | 拟合词表、IDF、模型参数 |
| dev | 2022-01-01 ~ 2022-12-31 | 3,546 | 仅用于选择超参数与弃权门限 |
| test | 2023-01-01 ~ 2025-09-30 | 24,013 | 只评估一次，不参与任何选择 |

划分按接收日期切分而非随机切分：真实部署时模型看不到未来数据，随机切分会让
同一时期的模板化投诉同时出现在训练与测试中，系统性高估性能。

## 方法

| 方法 | 类型 | 说明 |
|---|---|---|
| B0 多数类 | 下限 | 全部预测训练集多数类 |
| B2 类重心 | 无参数 | TF-IDF 类均值 + 余弦相似度 |
| B3 朴素贝叶斯 | 生成式 | 词频 + Laplace 平滑 |
| M3 逻辑回归 | 判别式线性 | L2 正则，`class_weight=balanced` |
| M4 线性 SVM | 判别式线性 | 平方 hinge，一对多 |
| M5 单隐层 MLP | 非线性 | 64 个 ReLU 单元，Adam |

所有学习型模型共用同一个 TF-IDF 矩阵（词表与 IDF 仅在 train 上估计），
差别只在分类器；超参数只在 dev 上选择。

## 关键结果（test）

| 任务 | 最优方法 | 宏 F1 | 准确率 |
|---|---|---|---|
| 产品（10 类） | M4 线性 SVM | 0.630（95% CI 0.618–0.642） | 0.871 |
| 问题（8 类） | M4 线性 SVM | 0.538 | 0.840 |

非线性 MLP 未超过线性模型（产品宏 F1 0.588），说明瓶颈在特征与标签而非决策边界。

## 版本与标签

本仓库的 `main`、`phase-5-submission` 与 `final-submission-v1.0` 指向最终提交；
`phase-3-submission`、`phase-4-submission` 固定在各自阶段快照。阶段五报告的「仓库 / 标签」
一栏即为 `.../tree/phase-5-submission`。
模型工件（`models/triage-product-v1.pkl`）与样本数据随仓库提交，clone 后可直接运行；
`logs/`、`__pycache__/` 不入库。仓库地址若需改为别处，可覆盖环境变量重生成报告：

```bash
REPO_URL=https://github.com/<账号>/complaint-triage/tree/phase-5-submission python report/build_report5.py
```

## 复现约定

* 全局种子 `20261015`（抽样、自助法、sklearn 的 `random_state` 共用）；
* 样本抽样率 `p = 0.010486`，仅对有叙述文本的行抛硬币；
* 所有数字由 `scripts/*.py` 写入 `results/*.json`，报告表格直接读这些文件，不手抄；
* 逻辑回归与线性 SVM 是凸问题，多种子结果相同（标准差 0）；MLP 报告三种子的均值与标准差。
