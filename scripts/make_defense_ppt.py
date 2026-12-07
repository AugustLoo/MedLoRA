"""开题答辩 PPT (2026-12-07, 3 分钟): 英文, 7 页, 内容与表 3 开题报告一致。

用法: python scripts/make_defense_ppt.py docs/weekly/defense_1207/Proposal_Defense_LOO_CHUN_QIAN.pptx
"""
import os
import sys

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

OUT = sys.argv[1]
IMG = os.path.join(os.path.dirname(OUT), "img")
NAVY = RGBColor(0x17, 0x3E, 0x73)
BODY = RGBColor(0x27, 0x34, 0x49)
GRAY = RGBColor(0x64, 0x74, 0x8B)
LIGHT = RGBColor(0x94, 0xA3, 0xB8)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
RED = RGBColor(0xB9, 0x1C, 0x1C)
BG1 = RGBColor(0xF1, 0xF5, 0xF9)
BG2 = RGBColor(0xE6, 0xF4, 0xF1)
BG3 = RGBColor(0xEE, 0xF3, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
N_TOTAL = 8
PAGE = [0]


def tb(slide, x, y, w, h, anchor=MSO_ANCHOR.TOP, margin=0.05):
    tf = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    return tf


def para(tf, parts, size, color=BODY, bold=False, align=PP_ALIGN.LEFT, space=0, first=False, bullet=False):
    p = tf.paragraphs[0] if first and not tf.paragraphs[0].runs else tf.add_paragraph()
    if align is not None:
        p.alignment = align
    p.space_before = Pt(space)
    if isinstance(parts, str):
        parts = [(parts, None, None)]
    if bullet:
        parts = [("•  ", TEAL, True)] + list(parts)
    for text, c, b in parts:
        r = p.add_run()
        r.text = text
        r.font.size, r.font.name = Pt(size), FONT
        r.font.bold = bold if b is None else b
        r.font.color.rgb = c or color
    return p


def box(slide, x, y, w, h, fill=BG1, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.shadow.inherit = False
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.25)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.07
    tf = s.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(0.13))
    return s, tf


def arrow(slide, x, y, w=0.38, h=0.32, color=LIGHT):
    s = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = color
    s.line.fill.background()
    s.shadow.inherit = False


def new(title, kicker):
    s = prs.slides.add_slide(BLANK)
    PAGE[0] += 1
    band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.18), prs.slide_height)
    band.fill.solid()
    band.fill.fore_color.rgb = NAVY
    band.line.fill.background()
    tf = tb(s, 0.6, 0.3, 12.1, 0.5)
    para(tf, kicker.upper(), 12, TEAL, True, first=True)
    tf = tb(s, 0.6, 0.66, 12.1, 0.75)
    para(tf, title, 28, NAVY, True, first=True)
    tf = tb(s, 0.6, 7.0, 12.1, 0.3)
    para(tf, [("LOO CHUN QIAN  ·  Proposal Defense  ·  ", LIGHT, False), (f"{PAGE[0]} / {N_TOTAL}", GRAY, True)],
         10, first=True, align=PP_ALIGN.RIGHT)
    return s


def takeaway(s, text):
    _, tf = box(s, 0.6, 6.2, 12.1, 0.62, BG2)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    para(tf, [("Takeaway  ", TEAL, True), (text, BODY, False)], 15, first=True)


# ---------------------------------------------------------------- 1 封面
s = prs.slides.add_slide(BLANK)
PAGE[0] += 1
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
acc = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.9), Inches(2.0), Inches(1.2), Inches(0.08))
acc.fill.solid()
acc.fill.fore_color.rgb = RGBColor(0x5E, 0xEA, 0xD4)
acc.line.fill.background()
tf = tb(s, 0.9, 1.2, 11.5, 0.6)
para(tf, "UNDERGRADUATE THESIS PROPOSAL DEFENSE", 14, RGBColor(0x5E, 0xEA, 0xD4), True, first=True)
tf = tb(s, 0.9, 2.3, 11.6, 2.0)
para(tf, "Parameter-Efficient Incremental Pretraining and", 36, WHITE, True, first=True)
para(tf, "Instructional Fine-Tuning of Medical Multimodal Models", 36, WHITE, True)
tf = tb(s, 0.9, 4.75, 11.5, 1.6)
para(tf, "LOO CHUN QIAN  ·  2023521460104  ·  Software Engineering, Batch 2023", 17, WHITE, first=True)
para(tf, "Supervisor: Dr. Lei Xu  ·  College of Software Engineering, Sichuan University", 17, RGBColor(0xCB, 0xD5, 0xE1), space=6)
para(tf, "7 December 2026", 15, RGBColor(0x94, 0xA3, 0xB8), space=14)

# ---------------------------------------------------------------- 2 背景
s = new("Open VLMs are weak on medical images, and full fine-tuning is too costly", "Background & motivation")
items = [
    ("Problem", "Open vision-language models are trained mostly on web data. On radiology and pathology images "
                "they confuse modalities, use non-standard terms and rarely say “not sure”."),
    ("Cost", "Full fine-tuning of a 35B model needs a GPU cluster. LoRA trains < 0.1 % of the parameters "
             "and fits on one 4-GPU workstation."),
    ("Gap", "Medical VLM papers report one end-to-end score. Which stage actually helps (incremental pretraining or "
            "instruction fine-tuning), and at what cost to reliability, is rarely measured separately."),
]
for i, (h, t) in enumerate(items):
    x = 0.6 + i * 4.1
    _, tf = box(s, x, 1.75, 3.85, 4.2, BG3 if i < 2 else BG2)
    para(tf, h, 22, NAVY if i < 2 else TEAL, True, first=True)
    para(tf, t, 19, BODY, space=12)
takeaway(s, "Research question: under a fixed parameter-efficient budget, which training stage improves a medical VLM?")

# ---------------------------------------------------------------- 3 研究内容
s = new("A three-stage LoRA pipeline, compared one stage at a time", "Research content")
stages = [("①  Incremental pretraining", "Medical textbooks, guidelines,\nChinese medical encyclopedia\n19.4 M tokens · loss on every token", BG3, NAVY),
          ("②  Instruction fine-tuning", "8 datasets, 27,953 examples\n(image Q&A + text Q&A +\nChinese dialogue) · loss on answers", BG2, TEAL),
          ("③  Reasoning fine-tuning", "13,000 exam questions\n“answer, then explanation”", BG3, NAVY)]
for i, (h, t, fill, col) in enumerate(stages):
    x = 0.6 + i * 4.2
    _, tf = box(s, x, 1.7, 3.7, 2.05, fill)
    para(tf, h, 18, col, True, first=True)
    for ln in t.split("\n"):
        para(tf, ln, 16, BODY, space=3)
    if i < 2:
        arrow(s, x + 3.75, 2.55)
_, tf = box(s, 0.6, 4.0, 12.1, 1.95, BG1)
para(tf, "Five models compared", 17, NAVY, True, first=True)
para(tf, [("Base", NAVY, True), ("   ·   ", LIGHT, False), ("① only", NAVY, True), ("   ·   ", LIGHT, False),
          ("A = ②", NAVY, True), ("   ·   ", LIGHT, False), ("B = ①→②", NAVY, True),
          ("   ·   ", LIGHT, False), ("C = ①→②→③", NAVY, True)], 17, space=8)
para(tf, [("B − A", TEAL, True), (" = effect of incremental pretraining     ", BODY, False),
          ("C − B", TEAL, True), (" = effect of reasoning fine-tuning", BODY, False)], 16, space=8)
takeaway(s, "Only one kind of data changes between two models, so each difference has one cause.")

# ---------------------------------------------------------------- 4 方法与技术路线
s = new("Technical route: data → LoRA training → serving → evaluation", "Methodology")
steps = [("Data", ["Clean, de-duplicate", "Remove every test item", "from training data", "License record per source"]),
         ("LoRA training", ["Intern-S2-Preview 35B MoE", "LoRA on 250 linear layers", "0.054 % trainable (19.2 M)", "rank 16, bf16, 4 × RTX 5090"]),
         ("Merge & serve", ["Merge adapter into weights", "Served by LMDeploy", "Same API path for every", "model, thinking mode off"]),
         ("Evaluation", ["11 test sets, 5 groups:", "medical VQA, knowledge,", "reliability, general ability,", "missed abnormalities"])]
for i, (h, lines) in enumerate(steps):
    x = 0.6 + i * 3.1
    _, tf = box(s, x, 1.7, 2.75, 2.75, BG3 if i % 2 == 0 else BG2)
    para(tf, h, 18, NAVY if i % 2 == 0 else TEAL, True, first=True)
    for ln in lines:
        para(tf, ln, 15, BODY, space=5)
    if i < 3:
        arrow(s, x + 2.78, 2.9, 0.3, 0.3)
_, tf = box(s, 0.6, 4.7, 12.1, 1.3, BG1)
para(tf, "How results are judged", 16, NAVY, True, first=True)
para(tf, "Fixed prompts and greedy decoding  ·  per-question predictions stored  ·  paired bootstrap 95 % "
         "confidence intervals  ·  key models trained with two seeds  ·  image-removed control", 14.5, BODY, space=6)
takeaway(s, "Own training script: LLaMA-Factory does not support this MoE model; routed experts cannot take standard LoRA.")

# ---------------------------------------------------------------- 4b 一个测试例子
s = new("One test example: the fine-tuned model sees what the base model misses", "What the model does")
_, tf = box(s, 0.95, 1.6, 4.1, 4.05, RGBColor(0x0B, 0x11, 0x1A))
s.shapes.add_picture(os.path.join(IMG, "slake_xmlab102.jpg"), Inches(1.05), Inches(1.7), Inches(3.9), Inches(3.85))
cap = tb(s, 0.6, 5.72, 4.8, 0.3)
para(cap, "Chest CT, SLAKE test set (never used in training)", 11, GRAY, first=True, align=PP_ALIGN.CENTER)
qs = [("What diseases are included in the picture?", "Lung cancer", "None", "Lung cancer"),
      ("Is the lung healthy?", "No", "Yes", "No")]
for i, (q, gold, base, ft) in enumerate(qs):
    y = 1.6 + i * 2.3
    _, tf = box(s, 5.45, y, 7.25, 2.1, BG1)
    para(tf, [("Q:  ", TEAL, True), (q, NAVY, True)], 18, first=True)
    para(tf, [("Correct answer:  ", GRAY, False), (gold, BODY, True)], 15, space=6)
    para(tf, [("Base model:  ", GRAY, False), (base, RED, True), ("   ✗", RED, True)], 17, space=8)
    para(tf, [("Fine-tuned model:  ", GRAY, False), (ft, TEAL, True), ("   ✓", TEAL, True)], 17, space=4)
takeaway(s, "Over all 1,061 SLAKE test questions: closed-ended 84.4 → 94.2, open-ended 67.1 → 85.0.")

# ---------------------------------------------------------------- 5 初步结果
s = new("Preliminary results: the gains come from instruction fine-tuning", "Feasibility & progress")
cd = CategoryChartData()
cd.categories = ["SLAKE\nclosed-ended", "SLAKE\nopen-ended", "PathVQA\nclosed-ended", "Pediatric\npneumonia"]
cd.add_series("Base model", (84.4, 67.1, 80.1, 84.9))
cd.add_series("Fine-tuned (A)", (94.2, 85.0, 92.2, 93.1))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(1.6), Inches(6.6), Inches(4.45), cd)
ch = gf.chart
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.TOP
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(13)
ch.font.name = FONT
va = ch.value_axis
va.minimum_scale, va.maximum_scale = 50, 100
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)
va.tick_labels.font.size = Pt(11)
va.format.line.fill.background()
ch.category_axis.tick_labels.font.size = Pt(12)
plot = ch.plots[0]
plot.gap_width, plot.overlap = 60, -10
plot.has_data_labels = True
dl = plot.data_labels
dl.font.size, dl.font.bold = Pt(12), True
dl.number_format, dl.number_format_is_linked = "0.0", False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
for ser, col in zip(plot.series, (LIGHT, TEAL)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = col
_, tf = box(s, 7.35, 1.6, 5.35, 4.45, BG1)
para(tf, "What we found (35B, all stages done)", 16, NAVY, True, first=True)
finds = [[("Instruction fine-tuning: ", TEAL, True), ("SLAKE +10 closed-ended, +18 open-ended; general ability kept", BODY, False)],
         [("Incremental pretraining: ", RED, True), ("no measurable gain, at two seeds", BODY, False)],
         [("Reasoning fine-tuning: ", RED, True), ("only +1.3 on pediatric pneumonia", BODY, False)],
         [("300 yes/no/maybe examples: ", TEAL, True), ("PubMedQA macro-F1 61.4 → 66.3", BODY, False)],
         [("Open issue: ", RED, True), ("more false alarms on adult chest X-rays", BODY, False)]]
for f in finds:
    para(tf, f, 14.5, space=9, bullet=True)
takeaway(s, "The whole pipeline already runs end to end on 4 GPUs: ① 3.1 h, ② about 9 h, ③ 1.4 h.")

# ---------------------------------------------------------------- 6 贡献与计划
s = new("Expected contributions and work plan", "Contributions & schedule")
_, tf = box(s, 0.6, 1.65, 6.15, 4.35, BG3)
para(tf, "Expected contributions", 18, NAVY, True, first=True)
contrib = ["Stage-by-stage measurement of what parameter-efficient pretraining and fine-tuning each add to a 35B medical VLM, with confidence intervals and repeated seeds",
           "Reliability measured alongside accuracy: yes/no bias, “maybe” answers, answer vs description",
           "A reproducible bilingual pipeline, and where LoRA can / cannot be attached in a mixture-of-experts VLM"]
for i, c in enumerate(contrib):
    para(tf, [(f"{i + 1}.  ", TEAL, True), (c, BODY, False)], 17, space=14)
_, tf = box(s, 7.0, 1.65, 5.7, 4.35, BG1)
para(tf, "Schedule", 18, NAVY, True, first=True)
plan = [("Sep – Nov 2026", "Baselines, three-stage training, second seed  ✓"),
        ("Dec 2026", "Proposal defense; Tables 1–3"),
        ("Jan – Feb 2027", "Train on large-scale platform data; supplementary experiments"),
        ("Mar – Apr 2027", "Thesis writing and revision"),
        ("May 2027", "Final revision and thesis defense")]
for d, t in plan:
    para(tf, [(d + "   ", TEAL, True), (t, BODY, False)], 16, space=13)
takeaway(s, "Next: scale up with the platform’s multimodal data and explore efficient tuning of the routed experts.")

# ---------------------------------------------------------------- 7 致谢
s = prs.slides.add_slide(BLANK)
PAGE[0] += 1
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid()
bg.fill.fore_color.rgb = NAVY
bg.line.fill.background()
tf = tb(s, 0.9, 2.6, 11.5, 2.2)
para(tf, "Thank you", 44, WHITE, True, first=True)
para(tf, "Questions and suggestions are welcome", 20, RGBColor(0xCB, 0xD5, 0xE1), space=10)

# ---------------------------------------------------------------- 备注: 讲稿 (英文在上, 中文在下), 与提词器同一份
NOTES = [
    ("Good evening, teachers. I am LOO CHUN QIAN, and my supervisor is Dr. Lei Xu. My topic is parameter-efficient "
     "incremental pretraining and instructional fine-tuning of medical multimodal models.",
     "各位老师晚上好。我是 LOO CHUN QIAN，导师是徐蕾老师。我的题目是：医学多模态模型的参数高效增量预训练与指令微调。"),
    ("On medical images, open vision-language models confuse modalities, use non-standard terms, and rarely admit "
     "uncertainty. LoRA can adapt a 35B model by training less than 0.1 percent of its parameters. But most papers "
     "report only one final score, so we do not know which training stage really helps. My research question is: "
     "which stage improves a medical vision-language model?",
     "在医学图像上，开源的视觉语言模型会把影像类型搞混、用词不规范，而且很少承认自己不确定。LoRA 只训练不到 0.1% 的参数，"
     "就能让一个 35B 模型适应新领域。但大多数论文只报告一个最终分数，所以我们不知道到底是哪一步训练真正起了作用。"
     "我的研究问题是：哪一步训练能提升医学视觉语言模型？"),
    ("I build a three-stage LoRA pipeline. Stage one is incremental pretraining on medical textbooks and guidelines. "
     "Stage two is instruction fine-tuning on eight datasets. Stage three is reasoning fine-tuning on exam questions. "
     "Each model adds one stage, so B minus A shows the effect of pretraining, and C minus B the effect of reasoning fine-tuning.",
     "我搭建了一条三步的 LoRA 训练流程。第一步用医学教材和指南做增量预训练，第二步用 8 个数据集做指令微调，第三步用考题做推理微调。"
     "每个模型只多一步，所以 B 减 A 就是预训练的作用，C 减 B 就是推理微调的作用。"),
    ("The technical route has four steps: data cleaning with all test questions removed, LoRA training on a 35B "
     "mixture-of-experts model, merging and serving, and evaluation on eleven test sets with statistical tests.",
     "技术路线分四步：数据清洗并删掉所有测试题、在 35B 混合专家模型上做 LoRA 训练、合并并部署、在 11 个测试集上评测并做统计检验。"),
    ("Here is one test example. For this chest CT, the base model says there is no disease. After fine-tuning, the "
     "model correctly answers lung cancer.",
     "这是一个测试例子。对这张胸部 CT，原模型说没有病；微调之后，模型正确答出了肺癌。"),
    ("All three stages have already been run. Instruction fine-tuning gives the main gains: SLAKE closed-ended "
     "questions rise from 84 to 94, and general ability is kept. Incremental pretraining gives no measurable gain, "
     "and reasoning fine-tuning only a small one.",
     "三步训练都已经跑完。提升主要来自指令微调：SLAKE 是非题从 84 提高到 94，通用能力也没有下降。增量预训练没有可测的提升，推理微调的作用也很小。"),
    ("My contributions are a stage-by-stage measurement, a reliability evaluation, and a reproducible pipeline. "
     "Next, I will train on the platform's large-scale data and explore efficient tuning of the routed experts.",
     "我的贡献是：分阶段的效果测量、可靠性评测、一条可复现的训练流程。下一步，我会用平台的大规模数据训练，并研究怎样高效地微调路由专家。"),
    ("Thank you, teachers. I welcome your questions.", "谢谢各位老师，欢迎提问。"),
]
assert len(NOTES) == len(prs.slides)
for sl, (en, zh) in zip(prs.slides, NOTES):
    tf = sl.notes_slide.notes_text_frame
    tf.text = en
    p = tf.add_paragraph()
    p.text = ""
    p = tf.add_paragraph()
    p.text = zh

prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
