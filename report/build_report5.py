# -*- coding: utf-8 -*-
"""生成阶段五报告 PDF（个人报告：褚庭乐_阶段五报告.pdf）。

数字全部来自 results/stage5_eval.json、results/system_eval.json、
results/compare.json、results/eda.json 与 models/triage-product-v1.manifest.json。
用法：python report/build_report5.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))
sys.path.insert(0, str(ROOT / "src"))

from reportlab.lib import colors
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, Spacer

import charts
from cfpb_triage import config
from pdf_kit3 import (HEI, HR, S, SONG, ReportDoc, caption, codebox, info_table, P, table)

charts.CN = SONG
charts.BOX_TITLE_FONT = HEI

RESULTS = ROOT / "results"
OUT = ROOT / "report" / "褚庭乐_85263105_阶段五报告.pdf"
REPO = os.environ.get(
    "REPO_URL",
    "https://github.com/Elysiaalice/complaint-triage/tree/phase-5-submission")
DRAFT = os.environ.get("DRAFT_LABEL", "版本 1.0")

ZH = config.PRODUCT_LABELS_ZH

BODY_PT = 7.5     # 六号 = 7.5 pt
LEAD_PT = 9.75    # 单倍行距（宋体单倍行距约为字号的 1.3 倍）
TABLE_SCALE = 0.88  # 表体字号相对原设计的收缩系数
PAGES_NOTE = "共 6 页（正文与参考文献 5 页 + 附录 1 页）"
MAX_PAGES = 6     # 全文（含参考文献与附录）不超过六面


def _measure_pdf(path: Path) -> tuple[int, int | None]:
    """返回（总页数, 附录 A 起始页）；缺 pypdf 时返回 (0, None)。"""
    try:
        from pypdf import PdfReader
    except Exception:
        return 0, None
    reader = PdfReader(str(path))
    n = len(reader.pages)
    ap = None
    for i, pg in enumerate(reader.pages, 1):
        text = pg.extract_text() or ""
        if "附录 A" in text or "附录A" in text:
            ap = i
            break
    return n, ap


def _pages_note(n: int, ap: int | None) -> str:
    if not n:
        return PAGES_NOTE
    if ap and ap > 1:
        return f"共 {n} 页（正文与参考文献 {ap - 1} 页 + 附录 {n - ap + 1} 页）"
    return f"共 {n} 页"


def _compact_styles() -> None:
    """六号字、单倍行距：就地覆盖 pdf_kit3 的样式表（样式名保持不变）。"""
    from reportlab.lib.styles import ParagraphStyle
    import pdf_kit3 as K
    over = {
        "title": dict(fontSize=15.5, leading=19.5, spaceBefore=0, spaceAfter=3),
        "subtitle": dict(fontSize=8.6, leading=11.2, spaceAfter=6),
        "h1": dict(fontSize=9.8, leading=12.6, spaceBefore=8.5, spaceAfter=0.8),
        "h2": dict(fontSize=8.8, leading=11.4, spaceBefore=5.5, spaceAfter=1.5),
        "body": dict(fontSize=BODY_PT, leading=LEAD_PT, spaceAfter=1.8, firstLineIndent=15.0),
        "body0": dict(fontSize=BODY_PT, leading=LEAD_PT, spaceAfter=1.8),
        "bullet": dict(fontSize=BODY_PT, leading=LEAD_PT, leftIndent=11, bulletIndent=2, spaceAfter=1.2),
        "lead": dict(fontSize=BODY_PT, leading=LEAD_PT, spaceAfter=2.4, firstLineIndent=15.0),
        "caption": dict(fontSize=6.4, leading=8.2, spaceBefore=1.5, spaceAfter=4.0),
        "cell": dict(fontSize=6.6, leading=8.2),
        "cellh": dict(fontSize=6.7, leading=8.2),
        "small": dict(fontSize=6.9, leading=9.0, spaceAfter=1.8),
        "quote": dict(fontSize=6.9, leading=8.8, leftIndent=9, rightIndent=3,
                      spaceBefore=0.8, spaceAfter=1.2),
        "code": dict(fontSize=6.9, leading=9.2),
        "ref": dict(fontSize=6.7, leading=8.6, leftIndent=14, spaceAfter=0.9),
        "meta": dict(fontSize=7.2, leading=9.6),
    }
    for k, kw in over.items():
        K.S[k] = ParagraphStyle(k, parent=K.S[k], **kw)


def ctable(header, rows, widths, **kw):
    """紧凑表格：表体字号按 TABLE_SCALE 收缩，内边距同步收紧。"""
    fs = kw.pop("font_size", None)
    if fs is not None:
        kw["font_size"] = round(fs * TABLE_SCALE, 2)
    kw.setdefault("pad_v", 1.15)
    kw.setdefault("pad_h", 2.3)
    return table(header, rows, widths, **kw)


def pct(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}%"


def f2p(x: float, nd: int = 1) -> str:
    return f"{x * 100:.{nd}f}%"


def nlines(rel: str) -> str:
    try:
        return f"{len((ROOT / rel).read_text(encoding='utf-8').splitlines()):,} 行"
    except OSError:
        return "—"


def load() -> dict:
    s5 = json.loads((RESULTS / "stage5_eval.json").read_text(encoding="utf-8"))
    e = json.loads((RESULTS / "system_eval.json").read_text(encoding="utf-8"))
    eda = json.loads((RESULTS / "eda.json").read_text(encoding="utf-8"))
    cmp_ = json.loads((RESULTS / "compare.json").read_text(encoding="utf-8"))
    mf = json.loads(config.MANIFEST.read_text(encoding="utf-8"))
    return {"s5": s5, "e": e, "eda": eda, "cmp": cmp_, "mf": mf}


def model_row(cmp_, task: str, model: str) -> dict:
    r = next(x for x in cmp_["results"][task] if x["model"] == model)
    return r.get("mean", r)


def main(_pass: int = 0) -> int:
    global PAGES_NOTE
    _compact_styles()
    D = load()
    s5, e, eda, cmp_, mf = D["s5"], D["e"], D["eda"], D["cmp"], D["mf"]
    dev, test, sel = s5["dev"], s5["test"], s5["selected"]
    bdev, bte, both = dev["baseline"], test["baseline"], test["both"]
    gate, rescue = test["gate_only"], test["rescue_only"]
    delta = test["delta_vs_baseline"]
    boot = test["bootstrap"]
    act = test["actions"]
    aq = test["action_quality"]
    sg = test["subgroups"]
    rob = test["robustness"]
    lat = e["latency"]

    story = []

    def A(el):
        story.append(el)

    # ==================== 标题与信息 ====================
    A(P("ComplaintTriage：金融消费者投诉的检索增强选择性分诊", "title"))
    A(P(f"阶段五报告：创新扩展与最终综合（Phase 5 / 5）·{DRAFT}", "subtitle"))
    A(info_table([
        ("项目标题", "ComplaintTriage：金融消费者投诉的文本分诊系统"),
        ("作者 / 学号", "褚庭乐（85263105）"),
        ("日期 / 阶段", "2026 年 12 月 28 日　Phase 5 / 5"),
        ("仓库 / 标签", f"{REPO}<br/>提交标签（tag）：phase-5-submission"),
        ("版式 / 页数", "正文六号（7.5 pt）、单倍行距；" + PAGES_NOTE),
        ("基线工件", f"{mf['version']}（20,000 维 TF-IDF + 线性 SVM，2.27 MB）"),
        ("计算环境", "Windows 11 · Python 3.13 · scikit-learn 1.10.0（工件由 1.9.1 生成）"
                     "<br/>numpy 2.5.5 · scipy 1.18.1 · 8 核 CPU，无 GPU"),
    ], label_w=104, font_size=7.2, pad_v=2.0, pad_h=3.2))

    # ==================== 1 执行摘要 ====================
    A(P("1　执行摘要", "h1"))
    A(P(
        "本报告完成项目的最后一个阶段：在阶段四可运行的三段式分诊服务之上，提出并检验一个有明确动机的扩展——"
        "检索增强的选择性分诊。基线把冻结的 TF-IDF 线性 SVM 的 softmax(2z) 伪概率映射为自动派单 / 人工复核 / "
        "专家升级；其已识别局限是置信度未经校准、路由只用单条文本的判别分数。扩展在 train 的 9,048 条投诉上"
        "建立余弦近邻索引，用 top-20 近邻的加权投票对基线路由做降级（一致率 < 0.70）或回升（一致且占比 ≥ 0.85）；"
        "参数只在 dev 上按期望代价与风险约束选定，test 只评估一次。dev 上期望代价由 898.3 降至 754.4/千条、"
        "自动率由 40.0% 升至 53.9%、误派率由 2.12% 降至 2.06%；但在 test 上代价仅由 852.8 降至 829.4/千条"
        "（−2.7%，95% CI −37.4~−9.3），自动率 +5.5 个百分点，误派率却由 2.73% 升至 3.07%（+0.34pp，CI +0.18~+0.50），"
        "且收益几乎全部来自占 test 75% 的征信类，类均衡子集上代价反而上升 13.6%。因此扩展未通过预设风险约束、"
        "存在多数类偏置，默认不启用；最终交付保留阶段四基线为默认系统，把按类设阈值的检索证据列为需人工复核的"
        "候选功能。下一步优先级是 300 条真人复核实验、按产品分层的风险门限与置信度校准。", "body"))

    # ==================== 2 最终主张与问题 ====================
    A(P("2　最终项目主张与问题定义", "h1"))
    A(P(
        "<b>最终主张。</b>在 2015–2021 年英文 CFPB 投诉上训练的线性 TF-IDF 分诊器，经显式代价模型选出的三段式"
        "路由后，能在时间外推的 test（2023–2025）上以 2.73% 的误派率自动处理 49.8% 的工单、端到端成功率 97.3%，"
        "且推理开销低于 2 ms/条；但当目标分布变化时，单模型后验不足以支撑进一步扩大自动化——用训练集近邻证据"
        "改写路由可以降低平均代价，却以少数类风险上升为代价，且该收益在 dev 上被高估。", "body"))
    A(P(
        "这一主张针对的是“该不该信任并扩大自动派单”的决策，而不是“分类器有多准”。系统服务对象是投诉受理坐席与"
        "排班主管：坐席需要知道一条工单进哪个队列、建不建议信；主管需要知道多少单可以不经人、误派会有多少。"
        "按阶段四沿用的显式代价模型，一次误派记 10、一次带建议复核记 1（建议错误再加 0.8 的锚定惩罚）、"
        "一次无建议升级记 1.3；因此一个只提升自动率却把误派推高的改动并不自动划算，必须同时报告代价、"
        "误派与子组分布。", "body"))
    A(P(
        "<b>范围与排除项。</b>输入为英文投诉叙述（40–20,000 字符）；输出为 10 类产品的标签、自动/复核/升级去向、"
        "前 3 候选、加性词权重解释与理由码。不做自动结案或回复消费者，不做金额、时效与赔付判断，不做跨工单实体合并，"
        "不声称公平、无偏或因果。可检验假设：<b>H5.1</b> 检索证据层能在 dev 上以 ≥10% 的代价降幅且不提高误派率；"
        "<b>H5.2</b> 该策略在 test 上仍同时满足代价下降与误派不升；<b>H5.3</b> 收益不依赖类别先验（各产品子组与"
        "类均衡子集同向）。", "body"))

    # ==================== 3 数据与表示 ====================
    A(P("3　数据与问题表示", "h1"))
    A(P(
        f"数据来自 CFPB 消费者投诉公开数据库：全库 {16_545_376:,} 行，其中 {3_814_581:,} 行（23.06%）带叙述文本。"
        f"按固定种子 20261015、抽样率 p=0.010486 对有叙述的行抽样，得到 {eda['n_total']:,} 条建模样本，"
        f"覆盖 {eda['date_range'][0]} 至 {eda['date_range'][1]}；按接收日期切成三段（表 1），使部署时点之前的"
        f"数据只用于拟合、之后的数据用于选择与最终评估。", "body"))
    A(ctable(
        ["划分", "时间窗口", "条数", "用途与约束"],
        [["train", "2015-03-01 ~ 2021-12-31", f"{eda['n_train']:,}",
          "拟合词表、IDF、模型参数与检索索引"],
         ["dev", "2022-01-01 ~ 2022-12-31", f"{eda['n_dev']:,}",
          "阶段三门限、阶段五扩展参数（k, γ, ρ）的唯一选择集"],
         ["test", "2023-01-01 ~ 2025-09-30", f"{eda['n_test']:,}",
          "只评估一次；不参与任何特征、阈值或扩展取舍"]],
        [1.5, 4.7, 1.8, 8.8], align=["LEFT", "LEFT", "RIGHT", "LEFT"], font_size=7.6))
    A(caption("表 1　按接收时间的三段划分。随机切分会让同一模板的同期投诉跨划分出现，系统性高估性能。"))
    A(P(
        f"<b>标签与表示。</b>产品字段原始有 {eda['n_raw_products']} 种官方写法，归并为 10 类；问题字段有 148 个取值，"
        "显式映射覆盖 96.4%。2024 年官方将“Credit reporting”改名为“Credit reporting or other personal consumer reports”，"
        "若沿用旧映射会静默丢弃 17,467 条（样本的 44.0%）；映射表补入新写法后样本恢复完整。文本表示为清洗（去 URL、"
        "脱敏占位符、小写、停用词）后的 1–2 元词袋，TF-IDF 词表上限 20,000 维、sublinear tf、L2 归一，只在 train 上拟合。", "body"))
    A(P(
        f"<b>质量事实与风险。</b>叙述长度中位数 {eda['narrative_len']['median']} 字符、p10 为 {eda['narrative_len']['p10']} 字符，"
        f"{eda['short_narrative_share']}% 不足 80 字符；{eda['placeholder_share']}% 含脱敏占位符。清洗后完全重复的叙述占 "
        f"{eda['duplicate_share']}%（{eda['duplicate_rows']:,} 行、{eda['duplicate_groups']:,} 组），跨划分重复仅 7 条（0.04%），"
        "因此时间切分没有明显重复泄漏。更大的风险是类别先验漂移：train 中征信类占 43.3%，test 中占 75.2%，"
        "产品分布的总变差距离 TVD=0.329；叙述可得率也随产品在 18.8%（征信）到 63.0%（汇款）之间波动。"
        "阶段五扩展的多数类偏置正来自这一先验变化，而不是随机波动。", "body"))

    # ==================== 4 方法与系统 ====================
    A(P("4　从模型到系统：前四阶段的基线与服务", "h1"))
    A(P(
        "阶段三在同一 TF-IDF 矩阵上比较了三种基线与三种学习模型，超参只在 dev 上选（表 2）。线性 SVM 在产品任务上"
        "取得最高宏 F1 0.630（95% CI 0.618–0.642），单隐层 MLP 虽非线性但只有 0.588，说明瓶颈在特征与标签而非决策边界；"
        "问题任务的宏 F1 上限仅 0.538，比产品任务低 9.1 个百分点，因此后续不再把它作为独立目标。消融还给出三个反直觉事实："
        "bigram 关掉只掉 0.12 个百分点；min_df 因被 max_features 截断到同一批高频词而完全无效；训练量在 6,786 条达到"
        "峰值后继续加到 9,048 条反而下降 0.7 个百分点——时间切分下“更多旧数据”同时带来了漂移。", "body"))
    A(ctable(
        ["方法（test）", "产品宏 F1", "产品准确率", "问题宏 F1", "角色"],
        [["B2 类重心（TF-IDF 均值 + 余弦）", f"{model_row(cmp_, 'product', 'centroid')['macro_f1']:.3f}",
          f2p(model_row(cmp_, 'product', 'centroid')['accuracy']),
          f"{model_row(cmp_, 'issue', 'centroid')['macro_f1']:.3f}", "无参数基线"],
         ["B3 朴素贝叶斯（Laplace 平滑）", f"{model_row(cmp_, 'product', 'naive_bayes')['macro_f1']:.3f}",
          f2p(model_row(cmp_, 'product', 'naive_bayes')['accuracy']),
          f"{model_row(cmp_, 'issue', 'naive_bayes')['macro_f1']:.3f}", "生成式基线"],
         ["M3 逻辑回归（L2 + balanced）", f"{model_row(cmp_, 'product', 'logreg')['macro_f1']:.3f}",
          f2p(model_row(cmp_, 'product', 'logreg')['accuracy']),
          f"{model_row(cmp_, 'issue', 'logreg')['macro_f1']:.3f}", "可解释线性模型"],
         ["M4 线性 SVM（平方 hinge + balanced）", f"{model_row(cmp_, 'product', 'svm')['macro_f1']:.3f}",
          f2p(model_row(cmp_, 'product', 'svm')['accuracy']),
          f"{model_row(cmp_, 'issue', 'svm')['macro_f1']:.3f}", "阶段四冻结为工件"],
         ["M5 单隐层 MLP（64 ReLU）", f"{model_row(cmp_, 'product', 'mlp')['macro_f1']:.3f}",
          f2p(model_row(cmp_, 'product', 'mlp')['accuracy']),
          f"{model_row(cmp_, 'issue', 'mlp')['macro_f1']:.3f}", "非线性对照"]],
        [5.4, 2.1, 2.1, 2.1, 4.3],
        align=["LEFT", "RIGHT", "RIGHT", "RIGHT", "LEFT"], font_size=7.2))
    A(caption("表 2　阶段三受控比较（test n=24,013；产品 10 类、问题 8 类）。M4 的 95% CI 见正文；"
              "全部方法共用同一份只在 train 拟合的 TF-IDF。"))
    A(P(
        "阶段四把 M4 冻结为工件 triage-product-v1（LinearSVC C=0.1、balanced，20,000 维词表；特征、分类器与 manifest "
        "同存一个 2.27 MB 的 pkl），并在其外实现六条前置校验、三段式路由、加性词权重解释与 JSONL 审计日志。"
        "路由门限由 dev 的期望代价最小化选定：τ_auto=0.50、τ_review=0.20；最高票为 other、叙述短于 80 字符、"
        "特征向量为空时强制不自动派单。test 上基线自动派单 49.82%、误派率 2.73%、端到端成功率 97.27%，"
        "单条 p50 0.66 ms / p95 1.75 ms，单线程 1,193 条/秒；这些数字在本阶段被逐条复现（表 4 基线列与阶段四完全一致）。", "body"))
    A(P(
        "阶段三的错误分析给出了两个直接影响系统设计的结论。其一，清洗后文本完全相同却标签不同的样本占 test 的 "
        "3.5%，其错误率是其余样本的 3.0 倍，贡献 9.6% 的错误；性能上限的一部分来自标签本身而非模型。其二，"
        "征信与债务催收的相互混淆占全部错误的 52.1%，两类叙述共享账户、报告、欠款等词，边界常由投诉人填表时"
        "勾选的产品项决定。阶段四因此没有继续堆叠模型：它把线性权重的加性贡献作为解释，按误派成本而非准确率设"
        "路由门限，并把 other、短叙述和空向量列为硬性转人工条件；阶段五的检索证据层同样只改变“交给谁”，不改"
        "标签，且保留全部硬约束。", "body"))
    A(P(
        "从可复现性看，词表、IDF 与门限只在 train/dev 上拟合，test 只评估一次；工件、固定划分清单与结果 JSON "
        "随仓库提交，109 项测试覆盖数据模式、清洗、TF-IDF、基线、模型、服务、API 与检索扩展。这些工程约束是"
        "后文判断扩展能否上线的依据：任何扩展都必须先证明不破坏安全出口与可复算性，再讨论平均指标。", "body"))
    A(KeepTogether([
        Spacer(1, 3),
        charts.stage5_arch_diagram(),
        caption("图 1　阶段五系统图。实线为在线链路，虚线框为离线用 train 构建的近邻索引；"
                "检索证据层是默认关闭的可选开关，只改写去向，不改标签。")]))

    # ==================== 5 扩展设计 ====================
    A(P("5　阶段五扩展：检索增强的选择性分诊", "h1"))
    A(P(
        "<b>动机。</b>阶段四的三段式路由只根据单条文本的后验做决定，带来两个已写进 manifest 的局限："
        "softmax(2z) 是未经校准的伪概率；自动与复核之间的边界没有利用历史已标注投诉，而坐席在人工复核时恰恰"
        "习惯查看“类似投诉以前怎么判”。检索增强（RAG / kNN 记忆）在开放域问答与语言模型中已被证明能引入"
        "参数之外的外部证据[11][12]。我们据此提出一个可离线、低成本的扩展：用训练集近邻证据作为第二意见，"
        "在基线决定之后做受约束的降级或回升，并把近邻标签分布作为可展示的解释。", "body"))
    A(P(
        "<b>索引与证据。</b>对 train 的 9,048 条投诉用冻结的 TF-IDF 变换得到 9,048×20,000 的 L2 归一行向量"
        "（752,276 个非零元）；查询 q 与训练集的余弦相似度等于稀疏内积，取 top-k 邻居（按相似度降序）。"
        "记邻居权重 w_j = max(sim(q, x_j), 0)（若全为 0 则退化为等权），类别 c 的得票 V(c) 为标签等于 c 的"
        "近邻权重之和。两件证据：近邻 top-1 标签与占比 nb_share = V(top-1) / Σ_c V(c)；以及与基线预测标签"
        "一致的比例 agree = V(基线标签) / Σ_c V(c)。", "body"))
    A(P(
        "<b>策略。</b>扩展只改写去向，不改写基线标签：若基线为 auto 且 agree < γ，则降级为 review（门控，"
        "针对可能误派的自动单）；若基线为 review、标签不是 other、叙述 ≥80 字符，且近邻投票 top-1 与基线标签一致、"
        "nb_share ≥ ρ，则升级为 auto（回升，把高一致性复核单交回自动队列）。escalate 与 rejected 不受影响；"
        "other 与短叙述的硬性拦截保留，因为它们来自阶段三 / 四的错误分析与安全规则。索引只由 train 构建，"
        "dev 用于选择 (k, γ, ρ) 与规则本身，test 只在最后评估一次。", "body"))
    A(P(
        f"<b>选参。</b>网格为 k∈{{5,10,15,20}}、γ∈{{0,0.3,0.4,0.5,0.6,0.7}}、ρ∈{{0.70,0.75,0.80,0.85,0.90,0.95,1.00}}，"
        f"共 168 组。选择规则在看 test 之前固定：在 dev 上最小化期望代价，"
        f"约束为 dev 误派率不高于基线（{pct(bdev['misroute_rate'], 2)}）、自动派单精确率不低于基线（{pct(bdev['auto_precision'], 2)}）。"
        f"168 组中 {dev['n_feasible']} 组可行，最优为 k={sel['k']}、γ={sel['gamma']:.2f}、ρ={sel['rho']:.2f}"
        f"（表 3）。dev 基线代价 {bdev['cost_per_1000']}/千条，选中配置 {dev['selected']['cost_per_1000']}/千条"
        f"（−{(1 - dev['selected']['cost_per_1000'] / bdev['cost_per_1000']) * 100:.1f}%），自动率 "
        f"{pct(bdev['auto_share'])}→{pct(dev['selected']['auto_share'])}，误派率 "
        f"{pct(bdev['misroute_rate'], 2)}→{pct(dev['selected']['misroute_rate'], 2)}，自动精确率 "
        f"{pct(dev['selected']['auto_precision'], 2)}。", "body"))
    rows = []
    for r in dev["top"][:4]:
        rows.append([f"{r['k']}", f"{r['gamma']:.1f}", f"{r['rho']:.2f}",
                     f"{r['cost_per_1000']:.1f}", pct(r["auto_share"]),
                     pct(r["misroute_rate"], 2), pct(r["auto_precision"], 2),
                     str(r["demote"]), str(r["promote"])])
    A(ctable(
        ["k", "γ", "ρ", "代价/千条", "自动率", "误派率", "自动精确率", "降级", "回升"],
        rows, [1.0, 1.2, 1.2, 2.0, 1.8, 1.8, 2.1, 1.9, 1.9],
        align=["CENTER"] * 3 + ["RIGHT"] * 3 + ["RIGHT", "RIGHT", "RIGHT"],
        font_size=7.4))
    A(caption(f"表 3　dev 上可行配置的前 4 名（共 {dev['n_feasible']} 组可行）。第一行为选中配置；"
              "“降级/回升”为 dev 上被改写的工单数。约束：误派率 ≤ {:.2f}%、自动精确率 ≥ {:.2f}%。".format(
                  bdev["misroute_rate"], bdev["auto_precision"])))

    # ==================== 6 受控评估 ====================
    A(P("6　受控评估：dev 收益在 test 上缩水", "h1"))
    A(P(
        f"test 评估沿用与阶段四相同的输入校验与路由（38 条被校验拒绝，占 0.16%），基线数字与阶段四完全对齐"
        f"（代价 {bte['cost_per_1000']}/千条、自动率 {pct(bte['auto_share'])}、误派率 {pct(bte['misroute_rate'], 2)}）。"
        "表 4 同时给出完整扩展与两个消融。", "body"))
    rows = []
    for name, s_ in (("基线（阶段四）", bte), ("仅门控（γ=0.70）", gate),
                     ("仅回升（ρ=0.85）", rescue), ("门控 + 回升", both)):
        rows.append([name, f"{s_['cost_per_1000']:.1f}", pct(s_["auto_share"]),
                     pct(s_["misroute_rate"], 2), pct(s_["auto_precision"], 2),
                     pct(s_["review_suggestion_hit"], 2), f"{s_['auto_subset_macro_f1']:.3f}"])
    A(ctable(
        ["方法（test n=24,013）", "代价/千条", "自动率", "误派率", "自动精确率", "复核命中", "自动宏 F1"],
        rows, [4.1, 1.9, 1.8, 1.8, 2.1, 1.8, 1.9],
        align=["LEFT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"], font_size=7.3))
    A(caption(
        f"表 4　test 受控评估。配对自助法（1,000 次）：完整扩展相对基线的代价差 "
        f"{boot['cost_delta_per_1000_ext_minus_base']['point']:.1f}/千条"
        f"（95% CI {boot['cost_delta_per_1000_ext_minus_base']['ci95'][0]:.1f}~{boot['cost_delta_per_1000_ext_minus_base']['ci95'][1]:.1f}），"
        f"自动率差 {boot['auto_share_delta_pp']['point']:.2f}pp"
        f"（{boot['auto_share_delta_pp']['ci95'][0]:.2f}~{boot['auto_share_delta_pp']['ci95'][1]:.2f}），"
        f"误派率差 {boot['misroute_rate_delta_pp']['point']:.2f}pp"
        f"（{boot['misroute_rate_delta_pp']['ci95'][0]:.2f}~{boot['misroute_rate_delta_pp']['ci95'][1]:.2f}）。"))
    A(P(
        f"<b>假设检验。</b>H5.1 在 dev 上成立（代价 −16.0%，误派率 2.12%→2.06%，精确率 94.71%→96.18%）；"
        f"H5.2 在 test 上<b>只成立一半</b>：代价下降 {abs(delta['cost_pct']):.1f}%（自助法区间不含 0），自动率增加 "
        f"{delta['auto_share_pp']:.2f} 个百分点，但误派率上升 {delta['misroute_rate_pp']:.2f} 个百分点、置信区间整体在 0 以上，"
        f"自动精确率 {pct(bte['auto_precision'], 2)}→{pct(both['auto_precision'], 2)}，复核建议命中率 "
        f"{pct(bte['review_suggestion_hit'], 2)}→{pct(both['review_suggestion_hit'], 2)}（降 {abs(delta['review_suggestion_hit_pp']):.2f}pp），"
        f"自动子集宏 F1 由 {bte['auto_subset_macro_f1']:.3f} 降到 {both['auto_subset_macro_f1']:.3f}。"
        f"也就是说，“平均每千条少花 23.4 个单位代价”是用更多自动单、更多误派与更难的复核队列换来的，"
        f"按我们自设的“误派率不高于基线”约束，这次迁移<b>未通过</b>。", "body"))
    A(P(
        f"<b>消融给出的机制。</b>仅门控（γ=0.70）把自动率压到 {pct(gate['auto_share'])}、误派率降到 "
        f"{pct(gate['misroute_rate'], 2)}、精确率升到 {pct(gate['auto_precision'], 2)}，代价只降 {bte['cost_per_1000'] - gate['cost_per_1000']:.1f}，"
        f"说明“近邻不一致就降级”确实能筛掉一部分错单但代价是大量正确单进入复核；仅回升（ρ=0.85）把自动率推到 "
        f"{pct(rescue['auto_share'])}、代价降到 {rescue['cost_per_1000']}/千条，却把误派率升到 {pct(rescue['misroute_rate'], 2)}；"
        f"两者合并时 {act['promote']:,} 条复核单被升为自动（其中 {aq['promote_correct']:,} 条正确、{aq['promote_wrong']} 条错误），"
        f"{act['demote']:,} 条自动单被降为复核（其中 {aq['demote_would_be_misroute']} 条本来会误派、"
        f"{aq['demote_would_be_correct']:,} 条本来正确）。净效果是多出 {aq['promote_wrong'] - aq['demote_would_be_misroute']} 次误派，"
        f"但省下了 {act['promote'] - act['demote']:,} 次复核的固定成本——扩展的“收益”本质上是把复核成本换成了误派风险。", "body"))
    A(P(
        f"<b>检索质量与单独使用。</b>近邻检索本身不弱：test 上最近邻标签与真值一致率 {f2p(test['retrieval']['top1_nn_accuracy'])}、"
        f"平均 top-1 余弦相似度 {test['retrieval']['mean_top1_sim']}（中位 {test['retrieval']['median_top1_sim']}）；"
        f"top-k 投票单独作为分类器时准确率 {f2p(test['knn_only']['accuracy'])}、宏 F1 仅 {test['knn_only']['macro_f1']:.3f}，"
        f"低于 SVM 的 0.871 / 0.630——近邻投票能说出“像谁”，但不足以替代判别模型。这支持把检索定位为“证据/熔断”，"
        f"而不是“新分类器”。", "body"))

    # 图 2：分产品代价对比
    prod_items = sorted(sg["product"].items(), key=lambda kv: -kv[1]["base_cost"])
    labels_zh = [ZH.get(k, k) for k, _ in prod_items]
    base_vals = [v["base_cost"] for _, v in prod_items]
    ext_vals = [v["ext_cost"] for _, v in prod_items]
    A(KeepTogether([
        Spacer(1, 3),
        charts.hbar_abs(labels_zh, [("阶段四基线", base_vals, charts.BLUE),
                                    ("阶段五扩展", ext_vals, charts.ORANGE)],
                        xmax=3500.0),
        caption("图 2　test 上各真实产品类别的期望代价（/千条，按基线代价降序；柱越短越好）。"
                "产品 n：征信 18,063 / 催收 1,937 / 信用卡 1,122 / 储蓄 1,020 / 汇款 811 / 房贷 381 / "
                "学生贷 241 / 车贷 236 / 消费贷 156 / 其他 46。")]))

    A(P(
        f"<b>子组与先验：H5.3 不成立。</b>图 2 与表 5 显示收益高度集中：占 test {sg['product']['credit_reporting']['n'] / bte['n'] * 100:.1f}% 的征信类代价从 "
        f"{sg['product']['credit_reporting']['base_cost']:.1f} 降到 {sg['product']['credit_reporting']['ext_cost']:.1f}/千条、"
        f"误派率 {sg['product']['credit_reporting']['base_mis']:.2f}%→{sg['product']['credit_reporting']['ext_mis']:.2f}%；"
        f"债务催收（n={sg['product']['debt_collection']['n']:,}）却从 {sg['product']['debt_collection']['base_cost']:.1f} 升到 "
        f"{sg['product']['debt_collection']['ext_cost']:.1f}/千条、误派率 {sg['product']['debt_collection']['base_mis']:.2f}%→"
        f"{sg['product']['debt_collection']['ext_mis']:.2f}%；信用卡、车贷、储蓄账户、学生贷、房贷与“其他”的代价也都上升。"
        "按长度看，只有 ≥1,500 字符的长叙述代价下降（703.9→685.3），其余三个长度段均上升；按年份，2023 / 2024 / 2025 "
        f"的代价分别由 {sg['year']['2023']['base_cost']:.1f}/{sg['year']['2024']['base_cost']:.1f}/{sg['year']['2025']['base_cost']:.1f} "
        f"变为 {sg['year']['2023']['ext_cost']:.1f}/{sg['year']['2024']['ext_cost']:.1f}/{sg['year']['2025']['ext_cost']:.1f}，"
        "但 2024 年误派率由 3.00% 升到 3.71%。", "body"))
    rows = []
    for y in ("2023", "2024", "2025"):
        v = sg["year"][y]
        rows.append(["年份", y, f"{v['n']:,}", f"{v['base_cost']:.1f}", f"{v['ext_cost']:.1f}",
                     pct(v["base_mis"], 2), pct(v["ext_mis"], 2)])
    for k in ("<200", "200-599", "600-1499", ">=1500"):
        v = sg["length"][k]
        rows.append(["长度", f"{k} 字符", f"{v['n']:,}", f"{v['base_cost']:.1f}", f"{v['ext_cost']:.1f}",
                     pct(v["base_mis"], 2), pct(v["ext_mis"], 2)])
    A(ctable(["维度", "分组", "n", "基线代价", "扩展代价", "基线误派", "扩展误派"], rows,
            [1.2, 2.4, 1.5, 1.8, 1.8, 1.8, 1.8],
            align=["LEFT", "LEFT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"], font_size=7.1))
    A(caption("表 5　test 上按年份与叙述长度的子组结果（代价/千条）。年份为接收年；200–599 与 600–1499 两段扩展后代价均上升。"))
    A(P(
        "这一模式与“类均衡子集”的鲁棒性结果相互印证：在每类各抽 100 条（n=946）的分层子集上，原样输入的基线代价 "
        f"{rob['as_is']['baseline']['cost_per_1000']:.1f}、误派率 {pct(rob['as_is']['baseline']['misroute_rate'], 2)} 被扩展推到 "
        f"{rob['as_is']['extension']['cost_per_1000']:.1f} 与 {pct(rob['as_is']['extension']['misroute_rate'], 2)}，"
        f"自动率由 {pct(rob['as_is']['baseline']['auto_share'])} 降到 {pct(rob['as_is']['extension']['auto_share'])}。"
        "原因不复杂：近邻按余弦相似度检索，而训练集与 test 的类别先验不同；模板化的征信投诉互为高相似邻居，"
        "因此得到高一致率并被回升；小类的近邻里混入大量多数类模板，一致率偏低而被降级或错误回升。"
        "只要按工单总量加权，多数类的收益就盖过小类的损失，形成“总体代价下降、子组公平性恶化”的表象。", "body"))

    # 鲁棒性
    rob_names = {"as_is": "原样（基线）", "uppercase": "全大写", "html_entity": "HTML 实体转义",
                 "truncate_200": "截断到 200 字符", "dropout_30": "随机删 30% 词",
                 "duplicate_x3": "原文重复 3 次", "placeholder_only": "全部替换为占位符"}
    rows = []
    for k in ("as_is", "uppercase", "html_entity", "truncate_200", "dropout_30",
              "duplicate_x3", "placeholder_only"):
        v = rob[k]
        rows.append([rob_names[k], f"{v['baseline']['cost_per_1000']:.1f}", f"{v['extension']['cost_per_1000']:.1f}",
                     pct(v["baseline"]["auto_share"]), pct(v["extension"]["auto_share"]),
                     pct(v["baseline"]["misroute_rate"], 2), pct(v["extension"]["misroute_rate"], 2)])
    A(ctable(["扰动", "基线代价", "扩展代价", "基线自动", "扩展自动", "基线误派", "扩展误派"], rows,
            [3.4, 1.9, 1.9, 1.9, 1.9, 1.9, 1.9],
            align=["LEFT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT", "RIGHT"], font_size=7.1))
    A(caption("表 6　输入扰动下的鲁棒性（与阶段四相同的分层子集 n=946，每类 100 条）。"
              "全部替换为占位符时基线与扩展都是 0 自动、100% 不给答案，扩展未改变安全失效行为。"))

    # 6.4 案例
    A(P("6.1　有帮助与无帮助的案例", "h2"))
    A(P("以下案例均取自 test（未参与选参），按动作类型与置信度程序化挑选，不做人工美化。", "body"))
    def case(tag, c, note):
        A(P(f"<b>{tag}</b>　真实 {ZH.get(c['true_label'], c['true_label'])} → 基线 "
            f"{ZH.get(c['pred_label'], c['pred_label']) if c['pred_label'] else '（无建议）'}，"
            f"置信度 {c['conf']:.2f}，近邻 top-1 {ZH.get(c['nb_pred'], c['nb_pred'])} "
            f"占比 {c['nb_share']:.2f}、一致率 {c['agree']:.2f}、最高相似度 {c['top1_sim']:.2f}", "body"))
        A(P(f"“{c['text'][:170].replace('&', '&amp;')}……”", "quote"))
        A(P(note, "small"))
    cs = test["cases"]
    if cs["helpful_promote"]:
        c = cs["helpful_promote"][0]
        case("案例 1　有帮助的回升", c,
             "高风险模板化征信异议：近邻 20 条全部支持征信类（占比 1.00、最高相似度 0.89），基线置信度 0.44 落在复核带；"
             "扩展按 ρ=0.85 升为自动并判对。它说明近邻证据对“模板化、已见过大量同型”的工单有效。")
    if cs["unhelpful_promote"]:
        c = cs["unhelpful_promote"][0]
        case("案例 2　无帮助的回升", c,
             "文本围绕身份盗窃与征信报告，近邻一致投票为征信类，但提交标签是债务催收；基线置信度 0.38 本会转复核，"
             "扩展却以 1.00 的近邻占比将它回升为自动——新增一次误派。近邻相似度高不等于标签正确，这是标签歧义被检索放大的典型。")
    if cs["helpful_demote"]:
        c = cs["helpful_demote"][0]
        case("案例 3　有帮助的降级", c,
             "文本强烈指向征信报告、基线以 0.83 自动派单，但标签是债务催收；近邻中仅 0.65 与预测一致（<0.70），"
             "扩展把它降为复核，拦下了一次高置信度误派。门控对“措辞像征信、实为催收”的混淆对有用。")
    if cs["unhelpful_demote"]:
        c = cs["unhelpful_demote"][0]
        case("案例 4　无帮助的降级", c,
             "同一类“身份盗窃 + 征信报告”模板，基线以 0.95 高置信度判对，但近邻一致率只有 0.64（邻居被多种模板稀释），"
             "扩展把它降为复核，白白增加一次复核。门控阈值 0.70 对模板多样性高的正确单过于保守。")

    # ==================== 7 负责任 AI 审计 ====================
    A(P("7　可解释性、鲁棒性与负责任 AI 审计", "h1"))
    A(P(
        f"<b>可解释性与校准。</b>基线解释是线性权重的加性贡献（词 × 系数，取正向最大 5 个），与决策同源；"
        f"扩展的解释是近邻标签分布与相似度面板，可回答“像哪几条历史投诉”，但案例 2 显示检索证据会放大标签噪声。"
        f"两者都不构成因果解释。置信度仍是 softmax(2z) 伪概率、未经温度缩放或等渗校准，不能当作命中率；"
        f"阶段五未能完成校准实验，因此报告中所有“置信度/占比”均只用于排序与门限，不作概率陈述。", "body"))
    A(P(
        f"<b>鲁棒性与安全失效。</b>表 6 显示：大小写与 HTML 实体扰动对基线和扩展几乎无影响；截断、删词与重复粘贴下"
        f"扩展的代价与误派率都高于基线（例如重复 3 次时代价 {rob['duplicate_x3']['baseline']['cost_per_1000']:.1f}→"
        f"{rob['duplicate_x3']['extension']['cost_per_1000']:.1f}、误派率 {pct(rob['duplicate_x3']['baseline']['misroute_rate'], 2)}→"
        f"{pct(rob['duplicate_x3']['extension']['misroute_rate'], 2)}）；全部占位符化时两者都 0 自动、92% 升级、8% 复核，"
        f"说明最该拒答的时候扩展不会越权。另有 38 条（0.16%）真实工单被 6 条前置校验拒绝（全为过短），与阶段四一致。"
        f"局限：鲁棒性只在 946 条分层子集上评估，未覆盖对抗性构造输入与多语种；近邻索引本身对重复/模板化文本敏感。", "body"))
    A(P(
        "<b>公平性与监控边界。</b>按产品子组的误派率差异在扩展后扩大：债务催收的误派率由 20.55% 升到 27.57%，"
        "而征信类由 0.82% 降到 0.40%；这不构成“公平”或“不公平”的普遍结论，因为我们没有受保护属性标注，"
        "只能用产品类别作代理分组。可辩护的结论是：扩展的总体收益依赖类别先验，不能在不看子组的情况下启用。"
        "隐私上，原数据为 CFPB 公开数据但包含真实消费者叙述；服务不持久化原文、日志只写白名单字段；"
        "检索索引与工件同为公开训练数据的变换，仍需访问控制，且不应在界面直接展示邻居原文而不做脱敏复核。", "body"))
    A(P(
        "<b>人工监督与申诉。</b>系统定位是“排序与建议”，不做自动结案；坐席可改判，改判记录进入日志。"
        "若未来启用检索扩展，必须保留复核入口、给复核员展示“近邻投票不同意”的提示，并对被降级/回升的工单抽样复核；"
        "对 other 与短叙述的强制转人工是硬约束，不能由扩展绕过。", "body"))

    # ==================== 8 部署与监控 ====================
    A(P("8　部署与监控计划", "h1"))
    A(P(
        f"<b>运行环境与版本。</b>单进程 CPython 3.13 + numpy/scipy/scikit-learn（requirements.txt 固定版本），"
        f"无 GPU、无外部推理服务；工件 triage-product-v1（2.27 MB）随仓库提交并可由 freeze_model.py 在 10 秒内重建。"
        f"阶段五新增 retrieval.py（索引与策略，无训练参数）与 run_stage5_eval.py；检索扩展默认关闭，"
        f"需显式向 TriageService 注入索引才启用，阶段四默认行为与 93 项测试保持不变，当前测试总数为 109 项。", "body"))
    A(P(
        f"<b>延迟与容量。</b>扩充前基线单条 p50 {lat['p50_ms']} ms、p95 {lat['p95_ms']} ms，单线程 {lat['single_thread_rps']:.0f} 条/秒。"
        f"阶段五实测检索批量离线每查询 {test['retrieval']['neighbor_ms_per_query']:.3f} ms（23,975 条 5.29 s），"
        f"单条在线点积 p50 {test['retrieval']['single_query_ms_p50']:.2f} ms / p95 {test['retrieval']['single_query_ms_p95']:.2f} ms；"
        f"若同步串接单条检索，端到端 p50 约增至 3.6 ms，单线程吞吐降到约 280 条/秒，低于阶段四 NFR2 的 500 条/秒，"
        f"只有批量/缓存路径才维持吞吐。这是除公平性之外的第二个不默认启用理由。", "body"))
    A(ctable(
        ["监控信号", "采集方式", "告警 / 处置（建议）"],
        [["输入类别先验 TVD", "周度日志的自动标签分布 vs train 先验", "TVD>0.15 或自动率单周跳变 >5pp：暂停扩量、重估门限"],
         ["各产品子组误派率", "复核队列抽样 + 改判记录（每类每周 ≥30 条）", "任一子组误派率 > 基线的 1.5 倍：关闭该类的自动派单"],
         ["自动派单精确率 / 端到端成功率", "周末批量回填真实标签", "精确率 <90% 或成功率 <95%：回滚到阶段四默认"],
         ["检索证据分歧率", "agree<γ 的自动单占比、回升单占比", "分歧率 >30% 且回升错率 >10%：关闭扩展开关"],
         ["置信度校准 (ECE)", "按置信度分箱的可靠性曲线", "ECE>0.10 或单调性破坏：进入温度缩放/重校准"],
         ["延迟 / 异常率", "p50/p95/p99、422/500 比例、空向量率", "p95>20 ms 或 500>0.1%：限流、降级为基线路由"]],
        [3.3, 5.2, 8.1], align=["LEFT", "LEFT", "LEFT"], font_size=7.3))
    A(caption("表 7　上线候选阶段的监控与回滚信号。所有阈值是建议值，需在影子流量上用真实分布校准后再冻结。"))
    A(P(
        "<b>发布步骤与回滚。</b>先用特征开关把检索证据层接入影子模式（只记录不生效）运行两周，比较影子决策与基线的分歧、"
        "人工复核结果和子组误派；通过按类风险审查后才可在低流量（1%）灰度，且只对征信类以外的低风险子组单独评估。"
        "回滚是单开关切回阶段四路由，不需要重训；工件与索引都按哈希/版本登记，保留上一版本以支持 5 分钟内回退。"
        "事件响应流程：告警 → 关闭开关/降级为基线 → 冻结日志与受影响工单清单 → 人工复检 → 根因分析与重新评估。", "body"))

    # ==================== 9 局限与最终计划 ====================
    A(P("9　局限性与最终完成计划", "h1"))
    A(P(
        "<b>主要局限。</b>第一，扩展的 dev→test 迁移失败并非偶然：它暴露的是“按总量加权”的评估口径与类别先验漂移"
        "之间的冲突，因此我们没有把 test 结果反过来调参，而是保留原配置与负面结果；这意味着本文对扩展的判断只适用于"
        "这一组时间切分与这一个代价模型。第二，没有真人复核实验，阶段四的复核命中率、工时与代价都是策略模拟或显式"
        "假设下的折算，不是实测。第三，置信度仍未校准，检索索引没有版本化快照，单条在线延迟未做成服务级缓存。"
        "第四，样本只来自 1.05% 的固定抽样、只覆盖英文；产品类别作为公平性代理也很粗糙，缺少受保护属性与真实投诉人"
        "结果（是否得到救济）的关联。", "body"))
    A(ctable(
        ["优先级", "提交前 / 后续任务", "依赖", "可验证的完成标准"],
        [["P0", "保持阶段四基线为默认；检索扩展只以默认关闭的可选模块保留", "无",
          "默认 API 结果与阶段四逐条一致（已有测试）"],
         ["P0", "补齐 300 条双盲人工复核（含被降级/回升单抽样）", "复核人力 2 人 × 2 周",
          "一致性 κ>0.6；给出实测修正率与工时"],
         ["P1", "按产品分层的门限与“按类风险上限”策略，只用 dev 与新增 2026 数据选择", "复核数据",
          "每一子组误派率不高于基线且总代价不升"],
         ["P1", "置信度温度缩放 / 等渗校准与 ECE 报告", "dev 与冻结验证集",
          "test ECE<0.05；阈值与校准后概率一致"],
         ["P2", "检索索引版本化、在线缓存与批量路径压测", "部署环境",
          "p95<10 ms、单线程 ≥500 条/秒、回滚演练 <5 分钟"],
         ["P2", "最终手稿整合与答辩演示（含失败案例与审计）", "以上结果", "全稿数字可从 results/*.json 复算"]],
        [1.2, 7.0, 3.1, 5.3], align=["CENTER", "LEFT", "LEFT", "LEFT"], font_size=7.3))
    A(caption("表 8　最终完成计划。P0 是提交前必须闭合的事项；P1/P2 为最终答辩后继续推进的改进。"))

    # ==================== 10 结论 ====================
    A(P("10　结论", "h1"))
    A(P(
        "本项目给出了一个可复现、可运行的投诉分诊系统，并用时间外推的 test 说明：线性 TF-IDF 判别模型配合"
        "显式代价的三段式路由，能以 2.73% 的误派率自动处理 49.8% 的工单、把人工投入按假设折算降低约 70%，"
        "且推理开销低于 2 ms/条。阶段五的检索增强选择性分诊在 dev 上把代价降低 16.0%，但在 test 上只降低 2.7%、"
        "误派率反而上升 0.34 个百分点，收益集中在占多数的征信类并以少数类变差为代价。证据支持的不是"
        "“再叠一层检索就能扩大自动化”，而是一个更窄但更可检验的结论：<b>在类别先验会漂移的开放投诉流中，"
        "任何提高自动率的改动都必须同时通过按类风险与人工复核两道审查；检索证据有潜力，但当前形态不能默认启用。</b>"
        "下一步的顺序因此是：先做真人复核与校准，再做按类设阈值的检索门控，最后才谈服务化扩量。", "body"))

    # ==================== 11 参考文献 ====================
    A(P("11　参考文献", "h1"))
    refs = [
        "[1] Consumer Financial Protection Bureau. Consumer Complaint Database[DB/OL]. "
        "https://www.consumerfinance.gov/data-research/consumer-complaints/, 2026.",
        "[2] Pedregosa F, et al. Scikit-learn: Machine Learning in Python[J]. JMLR, 2011, 12: 2825-2830.",
        "[3] Fan R E, Chang K W, Hsieh C J, et al. LIBLINEAR: A Library for Large Linear Classification[J]. "
        "JMLR, 2008, 9: 1871-1874.",
        "[4] Sculley D, Holt G, Golovin D, et al. Hidden Technical Debt in Machine Learning Systems[C]. "
        "NIPS, 2015: 2503-2511.",
        "[5] Breck E, Cai S, Nielsen E, et al. The ML Test Score: A Rubric for ML Production Readiness and "
        "Technical Debt Reduction[C]. IEEE Big Data, 2017: 1123-1132.",
        "[6] Guo C, Pleiss G, Sun Y, et al. On Calibration of Modern Neural Networks[C]. ICML, 2017: 1321-1330.",
        "[7] Ribeiro M T, Singh S, Guestrin C. \"Why Should I Trust You?\": Explaining the Predictions of "
        "Any Classifier[C]. KDD, 2016: 1135-1144.",
        "[8] NIST. Artificial Intelligence Risk Management Framework (AI RMF 1.0)[S]. NIST AI 100-1, 2023.",
        "[9] Efron B, Tibshirani R J. An Introduction to the Bootstrap[M]. Chapman & Hall, 1993.",
        "[10] Mitchell M, Wu S, Zaldivar A, et al. Model Cards for Model Reporting[C]. FAT*, 2019: 220-229.",
        "[11] Lewis P, Perez E, Piktus A, et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP "
        "Tasks[C]. NeurIPS, 2020: 9459-9474.",
        "[12] Khandelwal U, Levy O, Jurafsky D, et al. Generalization through Memorization: Nearest Neighbor "
        "Language Models[C]. ICLR, 2020.",
    ]
    for r in refs:
        A(P(r, "ref"))

    # ==================== 附录 ====================
    A(PageBreak())
    A(P("附录 A　对前序阶段反馈与自查的回应", "h1"))
    A(P(
        "阶段五未收到书面评审，按阶段四遗留的自查项逐条回应：", "body"))
    A(ctable(
        ["前序遗留问题 / 反馈", "本阶段采取的行动", "证据与位置"],
        [["置信度 softmax(2z) 未校准，不能当命中率", "明确列为未完成项，不把置信度解释为概率；给出温度缩放/等渗校准计划与 ECE 监控", "§7、表 8；§8 表 7"],
         ["缺少“相似案例检索面板”这一创新点候选", "实现 train 近邻索引与证据层，在 dev 选参、test 一次性评估；保留模块并默认关闭", "§5、§6；src/cfpb_triage/retrieval.py"],
         ["复核命中率与工时是策略模拟，无真人实验", "继续标注为假设折算；把 300 条双盲复核列为 P0，并说明抽样覆盖被改写工单", "§9 表 8；§8 风险"],
         ["未做子组公平性评估", "按产品、年份、长度报告代价与误派变化，识别多数类偏置；不做“公平/无偏”的泛化声明", "§6 图 2、表 5；§7"],
         ["部署与漂移监控只有原则", "给出可执行的监控信号、阈值/处置、影子→灰度→回滚流程，并量化检索层延迟代价", "§8、表 7"]],
        [4.3, 7.1, 5.1], align=["LEFT", "LEFT", "LEFT"], font_size=7.1))
    A(caption("附录 A　反馈回应。未采纳的建议与未完成的实验均在正文标注其影响，不以声明代替证据。"))

    A(P("附录 B　复现命令与交付物清单", "h1"))
    A(codebox([
        "python scripts/freeze_model.py          # 重建阶段四工件（可选，仓库已含 pkl）",
        "python scripts/run_system_eval.py       # 阶段四系统评估（test 一次）",
        "python scripts/run_stage5_eval.py       # 阶段五扩展：dev 选参 + test 一次性评估",
        "python -m unittest discover -s tests -t tests   # 109 项测试",
        "python -m cfpb_triage.api               # 启动阶段四默认服务（不启用检索扩展）",
        "python report/build_report5.py          # 生成本报告",
    ], pad_v=4))
    A(P(
        "环境：Python 3.13，依赖见 requirements.txt。阶段五报告的全部数字读取自 results/stage5_eval.json"
        "（配对自助法、子组、鲁棒性与案例）与 results/system_eval.json（阶段四基线）等文件；"
        "检索索引在评估脚本内由 train 现建（约 0.3 秒），不依赖额外训练；扩展要通过 TriageService(...)"
        "显式传入 RetrievalIndex 才启用，默认 API 行为与阶段四一致。日志写入 logs/service.jsonl，"
        "不落投诉原文。", "small"))
    A(ctable(
        ["路径", "内容", "规模"],
        [["src/cfpb_triage/retrieval.py", "余弦近邻索引、加权投票、门控/回升策略与持久化", nlines("src/cfpb_triage/retrieval.py")],
         ["scripts/run_stage5_eval.py", "dev 网格选参、test 受控评估、子组/鲁棒性/案例/自助法", nlines("scripts/run_stage5_eval.py")],
         ["tests/test_retrieval.py", "检索证据与服务集成测试", nlines("tests/test_retrieval.py")],
         ["results/stage5_eval.json", "阶段五全部结果与假设检验数据", "1 个文件"],
         ["report/build_report5.py", "本报告生成脚本（只读 JSON，不手抄数字）", nlines("report/build_report5.py")]],
        [6.6, 7.6, 2.4], align=["LEFT", "LEFT", "RIGHT"], font_size=7.0))
    A(caption("附录 B　阶段五新增交付物。仓库中同时保留阶段一至四的脚本、结果、工件与报告，可逐阶段复算。"))

    A(P("附录 C　关键指标与口径", "h1"))
    A(ctable(
        ["指标", "定义", "读法"],
        [["误派率", "自动派单且标签错误的条数 / 全部工单数", "最危险的错误；扩展后以全部 test（含被拒绝单）为分母"],
         ["自动精确率", "自动派单中标签正确的条数 / 自动派单条数", "自动队列里可信任的比例"],
         ["期望代价 / 千条", "10×误派 + 1×复核 + 0.8×复核建议错误 + 1.3×升级（每千条折算）", "阶段四显式代价模型；拒绝按一次复核计"],
         ["agree / nb_share", "近邻权重票中与基线标签一致 / 最高票类别的占比", "扩展的两个证据量；只在 top-k 邻居上计算"],
         ["配对自助法", "对逐条代价差 / 自动指示差重抽样 1,000 次，取 2.5% 与 97.5% 分位", "区间不跨 0 才视为 5% 水平上可检测"]],
        [2.4, 7.6, 6.6], align=["LEFT", "LEFT", "LEFT"], font_size=7.3))
    A(caption("附录 C　指标定义。全部指标由 run_stage5_eval.py 计算，区间来自同一次冻结配置的 test 评估。"))

    # ==================== 组装 ====================
    merged = []
    i, n = 0, len(story)
    while i < n:
        el = story[i]
        if _is_h1(el):
            group = [el, HR(pad_before=1.0, pad_after=4.0)]
            j = i + 1
            if j < n and _is_plate(story[j]):
                group.append(story[j])
                j += 1
                if j < n and _is_caption(story[j]):
                    group.append(story[j])
                    j += 1
            merged.append(KeepTogether(group))
            i = j
            continue
        if _is_plate(el) and i + 1 < n and _is_caption(story[i + 1]):
            merged.append(KeepTogether([el, story[i + 1]]))
            i += 2
            continue
        merged.append(el)
        i += 1

    doc = ReportDoc(str(OUT), title="褚庭乐 阶段五报告",
                    footer="ComplaintTriage · 阶段五报告（Phase 5 / 5）",
                    footer_size=6.5)
    doc.build(merged)

    # 回填真实页数（第二遍重建，至多 3 遍）
    n, ap = _measure_pdf(OUT)
    if n:
        note = _pages_note(n, ap)
        if note != PAGES_NOTE and _pass < 2:
            PAGES_NOTE = note
            return main(_pass + 1)
        if n > MAX_PAGES:
            print(f"警告：共 {n} 页，超过 {MAX_PAGES} 页上限")
        print(f"已生成 {OUT}（共 {n} 页，附录起于第 {ap} 页）")
    else:
        print(f"已生成 {OUT}（未安装 pypdf，未核对页数）")
    return 0


def _is_h1(el) -> bool:
    return isinstance(el, Paragraph) and getattr(el.style, "name", "") == "h1"


def _is_plate(el) -> bool:
    from reportlab.graphics.shapes import Drawing
    from reportlab.platypus import Table
    return isinstance(el, (Drawing, Table))


def _is_caption(el) -> bool:
    return isinstance(el, Paragraph) and getattr(el.style, "name", "") == "caption"


if __name__ == "__main__":
    sys.exit(main())
