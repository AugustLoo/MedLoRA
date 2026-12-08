"""第 12 周专题汇报：大模型微调是什么、我怎么做、什么影响结果。

用法: python scripts/make_week12_ppt.py docs/weekly/Weekly_Report_Template.pptx docs/weekly/week12/Topic6_Week12_FineTuning.pptx
沿用周报模板的主题和配色 (Noto Sans SC, 深蓝标题, 中英各一行), 版面自己画。配图在 docs/weekly/week12/img/。
"""
import os
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

SRC, OUT = sys.argv[1], sys.argv[2]
IMG = os.path.join(os.path.dirname(OUT), "img")

NAVY = RGBColor(0x17, 0x3E, 0x73)
BODY = RGBColor(0x27, 0x34, 0x49)
GRAY = RGBColor(0x64, 0x74, 0x8B)
LIGHT = RGBColor(0x94, 0xA3, 0xB8)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
RED = RGBColor(0xB9, 0x1C, 0x1C)
BG1 = RGBColor(0xF1, 0xF5, 0xF9)   # 浅灰底
BG2 = RGBColor(0xE6, 0xF4, 0xF1)   # 浅青底
BG3 = RGBColor(0xEE, 0xF3, 0xFB)   # 浅蓝底
LINE = RGBColor(0xCB, 0xD5, 0xE1)
FONT = "Noto Sans SC"
MONO = "Consolas"

prs = Presentation(SRC)
# 删掉模板原有的 10 页, 只留主题
lst = prs.slides._sldIdLst
for sid in list(lst):
    prs.part.drop_rel(sid.rId)
    lst.remove(sid)
BLANK = prs.slide_layouts[5]
PAGE = [0]


def font(run, size, color=BODY, bold=False, name=FONT):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = name
    rpr = run._r.get_or_add_rPr()
    rpr.set("lang", "zh-CN")
    rpr.set("altLang", "en-US")
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = rpr.makeelement(qn(tag), {})
            rpr.append(el)
        el.set("typeface", name if name != MONO else FONT)


def tb(slide, x, y, w, h, anchor=MSO_ANCHOR.TOP, margin=0.05):
    s = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = s.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    return tf


def para(tf, parts, size, color=BODY, bold=False, align=None, space=0, first=False, name=FONT, line=None):
    """parts: str 或 [(文字, 颜色或None, 粗体)]。"""
    p = tf.paragraphs[0] if first and not tf.paragraphs[0].runs else tf.add_paragraph()
    if align is not None:
        p.alignment = align
    p.space_before = Pt(space)
    ppr = p._p.get_or_add_pPr()  # 中文断行规则: 句号逗号不出现在行首
    ppr.set("eaLnBrk", "1")
    ppr.set("hangingPunct", "1")
    ppr.set("latinLnBrk", "0")
    if line:
        p.line_spacing = line
    if isinstance(parts, str):
        parts = [(parts, None, None)]
    # 幻灯片上句末不要句号 (否则常常单独掉到下一行)
    parts = list(parts)
    t, c, b = parts[-1]
    if name != MONO and t.endswith("。"):
        parts[-1] = (t[:-1], c, b)
    for text, c, b in parts:
        r = p.add_run()
        r.text = text
        font(r, size, c or color, bold if b is None else b, name)
    return p


def bi(tf, zh, en, size=16, color=BODY, bold=False, space=6, first=False, align=None):
    para(tf, zh, size, color, bold, align, space, first)
    if en:
        para(tf, en, max(size - 4.5, 9.5), GRAY, False, align, 0)


def box(slide, x, y, w, h, fill=BG1, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.shadow.inherit = False
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.text_frame.text = ""
    return s


def btf(s, anchor=MSO_ANCHOR.TOP, margin=0.12):
    tf = s.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    return tf


def arrow(slide, x, y, w=0.35, h=0.3, color=LIGHT):
    s = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = color
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def new(zh, en):
    s = prs.slides.add_slide(BLANK)
    PAGE[0] += 1
    tf = tb(s, 0.75, 0.32, 11.9, 0.62, MSO_ANCHOR.BOTTOM)
    para(tf, zh, 27, NAVY, True, first=True)
    tf = tb(s, 0.75, 0.93, 11.9, 0.42)
    para(tf, en, 15, GRAY, first=True)
    tf = tb(s, 12.0, 7.08, 0.6, 0.25)
    para(tf, f"{PAGE[0]:02d}", 11, LIGHT, first=True, align=PP_ALIGN.RIGHT, name="Arial")
    return s


def takeaway(s, zh, en, y=6.3, h=0.68):
    b = box(s, 0.75, y, 11.85, h, BG3)
    bar = box(s, 0.75, y, 0.09, h, NAVY, shape=MSO_SHAPE.RECTANGLE)
    tf = btf(b, MSO_ANCHOR.MIDDLE, 0.1)
    tf.margin_left = Inches(0.3)
    bi(tf, [("重点：", NAVY, True), (zh, None, None)], en and ("Key point: " + en), 14.5, first=True, space=0)


def trimmed(path):
    """切掉图片四周的白边, 存成 _trim_*.png。"""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    box_ = im.convert("L").point(lambda v: 255 if v < 245 else 0).getbbox()
    if not box_:
        return path
    l, t_, r, b = box_
    pad = 12
    im = im.crop((max(l - pad, 0), max(t_ - pad, 0), min(r + pad, im.width), min(b + pad, im.height)))
    out = os.path.join(IMG, "_trim_" + os.path.basename(path))
    im.save(out)
    return out


def pic(s, name, x, y, w=None, h=None):
    path = os.path.join(IMG, name)
    if os.path.exists(path):
        path = trimmed(path)
    if not os.path.exists(path):
        b = box(s, x, y, w or 4, h or 2.25, BG1, LINE)
        para(btf(b, MSO_ANCHOR.MIDDLE), f"[配图 {name}]", 12, LIGHT, first=True, align=PP_ALIGN.CENTER)
        return
    if w and h:  # 等比缩放放进 w×h 的框里, 居中
        from PIL import Image
        iw, ih = Image.open(path).size
        k = min(w / iw, h / ih)
        nw, nh = iw * k, ih * k
        s.shapes.add_picture(path, Inches(x + (w - nw) / 2), Inches(y + (h - nh) / 2), Inches(nw), Inches(nh))
        return
    s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)


def card(s, x, y, w, h, head_zh, head_en, lines, fill=BG1, head_color=NAVY, size=13.5):
    b = box(s, x, y, w, h, fill)
    tf = btf(b, margin=0.14)
    bi(tf, head_zh, head_en, 16, head_color, True, first=True, space=0)
    for zh, en in lines:
        bi(tf, zh, en, size, space=5)
    return b


# ---------------------------------------------------------------- 01 封面
s = prs.slides.add_slide(BLANK)
PAGE[0] += 1
tf = tb(s, 0.9, 1.25, 11.5, 1.9, MSO_ANCHOR.BOTTOM)
para(tf, "大模型微调：是什么、我怎么做、什么影响结果", 34, NAVY, True, first=True)
para(tf, "Fine-tuning a large model: what it is, how I do it, and what affects the result", 20, NAVY, False, space=4)
tf = tb(s, 0.9, 3.75, 11.5, 2.4)
bi(tf, "毕设题目：医学多模态模型的参数高效增量预训练与指令微调",
   "Thesis: Parameter-Efficient Incremental Pretraining and Instructional Fine-Tuning of Medical Multimodal Models",
   17, first=True, space=0)
bi(tf, "LOO CHUN QIAN　　导师 / Supervisor：徐蕾", None, 17, space=12)
bi(tf, "第 12 周专题汇报 / Week 12 topic report　　2026-12-10", None, 17, space=2)
line = s.shapes.add_connector(1, Inches(0.9), Inches(3.45), Inches(4.2), Inches(3.45))
line.line.color.rgb = TEAL
line.line.width = Pt(3)
tf = tb(s, 12.0, 7.08, 0.6, 0.25)
para(tf, "01", 11, LIGHT, first=True, align=PP_ALIGN.RIGHT, name="Arial")

# ---------------------------------------------------------------- 02 三个问题 + 我的位置
s = new("上周老师交代的三件事，今天逐一回答", "Three things I was asked to explain last week, answered one by one")
qs = [
    ("1", "什么是大模型微调？", "What is fine-tuning of a large model?", "第 3–9 页：从「模型只会猜下一个词」讲起，含对齐和增量预训练", "Slides 3–9: from first principles, incl. alignment and pretraining"),
    ("2", "我的微调代码在哪、怎么跑、有哪些参数？", "Where is my code, how does it run, which parameters?", "第 10–12 页：流水线、train_lora.py、参数表", "Slides 10–12: pipeline, script, parameters"),
    ("3", "什么会影响微调的结果？", "What affects the result of fine-tuning?", "第 13–15 页：数据、训练设置、基础模型", "Slides 13–15: data, settings, base model"),
]
y = 1.65
for n, zh, en, sub, suben in qs:
    c = box(s, 0.75, y, 0.62, 0.62, NAVY, shape=MSO_SHAPE.OVAL)
    para(btf(c, MSO_ANCHOR.MIDDLE, 0), n, 20, RGBColor(255, 255, 255), True, PP_ALIGN.CENTER, first=True)
    tf = tb(s, 1.55, y - 0.08, 5.6, 1.3)
    bi(tf, zh, en, 17, NAVY, True, first=True, space=0)
    bi(tf, sub, suben, 13, BODY, space=3)
    y += 1.4
pic(s, "chain.png", 7.35, 1.55, w=5.25, h=2.9)
tf = tb(s, 7.35, 4.6, 5.25, 1.5)
bi(tf, [("我在整条链的位置：", NAVY, True), ("数据组准备数据 → ", None, None), ("我做增量预训练和微调", TEAL, True),
        (" → 评价、智能体、平台都调用我的模型（天府·慧研医学版）", None, None)],
   "My place: data team → my pretraining & fine-tuning → evaluation, agents and the platform all call my model",
   13.5, first=True, space=0)
takeaway(s, "我的任务是把模型训好、讲清楚怎么训；系统评测交给后面的同学。最后一页讲下一步。",
         "my job is training the model well and knowing how it is trained; evaluation belongs to the next stage.")

# ---------------------------------------------------------------- 03 第一性原理
s = new("第一性原理：模型只会做一件事——猜下一个词", "First principles: the model does only one thing, predict the next token")
tf = tb(s, 0.75, 1.6, 5.7, 4.5)
items = [
    ("模型就是一个装了 352 亿个数字的函数，这些数字叫参数。", "The model is a function holding 35.2 billion numbers, called parameters."),
    ("文字先切成小块（token），模型读一串 token，算出「下一个 token 是什么」的概率。", "Text is cut into tokens; the model reads them and outputs probabilities for the next one."),
    ("图片也会变成一串「图片 token」，夹在文字中间一起读。", "An image becomes a run of image tokens placed among the text tokens."),
    ("所谓「学习」，就是一点点调这些数字，让正确答案的概率变高。", "Learning means nudging those numbers so the correct token becomes more likely."),
]
for i, (zh, en) in enumerate(items):
    bi(tf, [("• ", TEAL, True), (zh, None, None)], en, 16, first=(i == 0), space=0 if i == 0 else 12)
# 右边: 训练循环
steps = [("① 猜", "前向计算 forward", "读题，给出预测"),
         ("② 扣分", "损失 loss", "猜错多少，扣多少分"),
         ("③ 找方向", "梯度 gradient", "每个数字该往哪边改"),
         ("④ 改一小步", "学习率 learning rate", "每次只改一点点")]
pos = [(7.55, 1.7), (10.15, 1.7), (10.15, 3.75), (7.55, 3.75)]
for (h, en, d), (x, y) in zip(steps, pos):
    b = box(s, x, y, 2.3, 1.55, BG2 if h.startswith("②") else BG1)
    tf = btf(b, MSO_ANCHOR.MIDDLE, 0.1)
    para(tf, h, 17, NAVY, True, PP_ALIGN.CENTER, first=True)
    para(tf, en, 11, GRAY, False, PP_ALIGN.CENTER)
    para(tf, d, 12.5, BODY, False, PP_ALIGN.CENTER, 3)
arrow(s, 9.88, 2.32, 0.24, 0.3)
a = arrow(s, 11.12, 3.31, 0.3, 0.4)
a.rotation = 90
a = arrow(s, 9.88, 4.37, 0.24, 0.3)
a.rotation = 180
a = arrow(s, 8.55, 3.31, 0.3, 0.4)
a.rotation = 270
tf = tb(s, 7.3, 5.4, 5.4, 0.6)
para(tf, "重复几千到几万次 = 训练 · Repeat thousands of times = training", 11.5, GRAY, align=PP_ALIGN.CENTER, first=True)
takeaway(s, "预训练、增量预训练、微调用的都是这同一个循环，区别只在「喂什么数据」和「哪些 token 算分」。",
         "pretraining, continued pretraining and fine-tuning all run this same loop; they differ only in the data and which tokens are scored.")

# ---------------------------------------------------------------- 04 四个阶段
s = new("训练分四个阶段，我负责中间两个", "Training has four stages; the middle two are my work")
pic(s, "stages.png", 0.75, 1.45, w=11.85, h=2.25)
cols = [
    ("预训练", "Pretraining", "书生官方已做好", "读海量网页和书，学语言和常识。", "Trillions of web tokens; done by the Intern team.", "每个 token 都算分", BG1, GRAY),
    ("增量预训练", "Continued pretraining (CPT)", "我做 ①", "接着读医学书：教材、临床指南、中文医学百科，共 1,937 万 token。", "Medical textbooks, guidelines, encyclopaedia: 19.37M tokens.", "每个 token 都算分", BG2, TEAL),
    ("指令微调", "Supervised fine-tuning (SFT)", "我做 ②③", "做题：给「问题 → 标准答案」，教它怎么回答。", "Question → reference answer pairs teach it how to answer.", "只有答案算分", BG2, TEAL),
    ("对齐", "Alignment (RLHF / DPO)", "以后可选", "给两个答案，告诉它哪个更好。", "Pairs of answers; learn which one is preferred.", "好答案概率要高于差答案", BG1, GRAY),
]
x = 0.75
for zh, en, tag, d, den, loss, fill, tc in cols:
    b = box(s, x, 3.8, 2.86, 2.35, fill)
    tf = btf(b, margin=0.12)
    para(tf, [(zh + "  ", NAVY, True), (tag, tc, True)], 15.5, first=True)
    para(tf, en, 10.5, GRAY)
    para(tf, d, 12.5, BODY, space=5)
    para(tf, den, 10, GRAY)
    para(tf, [("损失：", NAVY, True), (loss, None, None)], 12, space=5)
    x += 3.0
takeaway(s, "预训练教「知识」，微调教「怎么回答」。书生已经读过万卷书，我们让它专门学医学、再学会按要求答题。",
         "pretraining teaches knowledge; fine-tuning teaches how to answer.")

# ---------------------------------------------------------------- 05 对齐: 泰迪熊的例子
s = new("对齐是什么：斯坦福课上一个泰迪熊的例子", "What alignment means: a teddy-bear example from Stanford CME295")
pic(s, "teddy.png", 0.75, 1.5, w=4.9, h=3.75)
tf = tb(s, 0.75, 5.35, 4.9, 0.7)
para(tf, "例子来自斯坦福 CME295 第 5 讲 · Stanford CME295, Lecture 5", 10.5, GRAY, first=True, align=PP_ALIGN.CENTER)
b = box(s, 6.0, 1.5, 6.6, 0.85, BG3)
tf = btf(b, MSO_ANCHOR.MIDDLE, 0.15)
bi(tf, [("用户问：", NAVY, True), ("我的泰迪熊能放进洗衣机吗？", None, None)], "User: Can I put my teddy bear in the washer?", 15, first=True, space=0)
ans = [("指令微调后  After SFT", GRAY, BG1, "「不行，会弄坏，试试手洗。」", "No, it might get damaged. Try hand washing it instead.", "内容是对的，但语气生硬"),
       ("对齐后  After preference tuning (DPO)", TEAL, BG2, "「最好不要，你的泰迪熊可能会受伤，轻轻手洗更安全。」", "It's better not to. Your teddy bear could get hurt. A gentle hand wash is safer.", "意思一样，但更贴心")]
y = 2.5
for h, hc, fill, zh, en, note in ans:
    b = box(s, 6.0, y, 6.6, 1.45, fill)
    tf = btf(b, margin=0.14)
    para(tf, h, 13.5, hc, True, first=True)
    para(tf, zh, 15, BODY, space=3)
    para(tf, en, 11, GRAY, space=2)
    para(tf, "→ " + note, 12.5, hc, True, space=3)
    y += 1.55
tf = tb(s, 6.0, 5.6, 6.6, 0.65)
bi(tf, [("怎么训：", NAVY, True), ("同一个问题配一好一坏两个回答（偏好对），让好回答的概率高于坏回答", None, None)],
   "Train on preference pairs: the preferred answer should become more likely than the rejected one.", 12.5, first=True, space=0)
takeaway(s, "对齐不教新知识，只调「怎么说」：在模型已经会的回答里，挑人更喜欢的那种。我们现在没做，以后可选。",
         "alignment teaches no new facts; it shifts the model toward the answers people prefer. Optional for us later.")

# ---------------------------------------------------------------- 06 微调学什么
s = new("微调到底在学什么：一道题里只有答案算分", "What fine-tuning actually learns: only the answer tokens are scored")
b = box(s, 0.75, 1.6, 5.75, 3.55, RGBColor(0x1E, 0x29, 0x3B))
tf = btf(b, margin=0.18)
code_lines = [
    ("<|im_start|>user", None), ("<|vision_start|>[图片 token]<|vision_end|>", None),
    ("What organ system is pictured?", None), ("Answer with a single word or short phrase.<|im_end|>", None),
    ("<|im_start|>assistant", None), ("<think>", None), ("", None), ("</think>", None), ("", None),
    ("Head<|im_end|>", "hl"),
]
for i, (t, mark) in enumerate(code_lines):
    para(tf, t or " ", 12.5, RGBColor(0x5E, 0xEA, 0xD4) if mark else RGBColor(0xCB, 0xD5, 0xE1),
         bool(mark), first=(i == 0), name=MONO)
tf = tb(s, 0.75, 5.2, 5.75, 0.5)
para(tf, "训练日志里真实的一道 SLAKE 题（套好对话模板后）· A real SLAKE sample from the training log", 11, GRAY, first=True)
tf = tb(s, 6.85, 1.55, 5.75, 4.6)
pts = [
    ("这道题一共 96 个 token，只有 2 个算分：「Head」和结束符。", "96 tokens in total, only 2 are scored: 'Head' and the end-of-turn token."),
    ("题目部分的标签填 −100，意思是「这里不算分」，叫标签掩码。", "Prompt positions get label −100 (not scored): label masking."),
    ("为什么？我们要教它怎么回答，不是教它出题。学会输出结束符，它才知道答完要停。", "We teach answering, not asking; learning the end token teaches it when to stop."),
    ("思考模式关掉（enable_thinking=False），训练和使用必须用同一个模板。", "Thinking mode off; training and use must share one chat template."),
    ("增量预训练不一样：纯文字，不套模板，每个 token 都算分。", "CPT is plain text with no template, and every token is scored."),
]
for i, (zh, en) in enumerate(pts):
    bi(tf, [("• ", TEAL, True), (zh, None, None)], en, 14.5, first=(i == 0), space=0 if i == 0 else 9)
takeaway(s, "SLAKE 的答案大多只有一两个词，模型每道题只学到很短的回答，所以容易养成「只答一两个词」的习惯。",
         "SLAKE answers are one or two words, so the model learns to answer very briefly.")


# ---------------------------------------------------------------- 07 增量预训练
s = new("增量预训练：先让模型读医学书，我是这样做的", "Continued pretraining (CPT): letting the model read medical text first")
steps = [
    ("① 准备语料", "英文医学教材 29 本 + 临床指南 + 中文医学百科，切成 ≤1,000 token 一段，共 24,043 段、1,937 万 token，留 1% 做验证。",
     "Textbooks + guidelines + Chinese encyclopaedia: 24,043 chunks, 19.37M tokens; ~1% held out."),
    ("② 格式", "纯文字，不套对话模板，每段末尾加结束符，每个 token 都算分。",
     "Plain text, no chat template, every token scored (--mode pt)."),
    ("③ 选学习率", "5e-5 / 1e-4 / 2e-4 各跑 120 步，验证损失 1.684 / 1.667 / 1.654；2e-4 只好 0.8%，按事先定的规则选 1e-4。",
     "Sweep: 1.684 / 1.667 / 1.654; 2e-4 only 0.8% better, so 1e-4 by the pre-set rule."),
    ("④ 正式训练", "1 轮，1,502 步，前 3% 预热，4 卡 3.1 小时。验证损失 1.735 → 1.596，一路下降，没有过拟合。",
     "1 epoch, 1,502 steps, 3.1 h on 4 GPUs; validation loss 1.735 → 1.596."),
]
y = 1.55
for h, zh, en in steps:
    b = box(s, 0.75, y, 6.15, 1.1, BG2 if h.startswith("④") else BG1)
    tf = btf(b, MSO_ANCHOR.MIDDLE, 0.12)
    para(tf, [(h + "  ", NAVY, True), (zh, None, None)], 12.5, first=True)
    para(tf, en, 10, GRAY, space=2)
    y += 1.17
b = box(s, 7.1, 1.55, 5.5, 1.95, BG3)
tf = btf(b, margin=0.15)
bi(tf, [("结果 ", NAVY, True), ("Result", GRAY, False)], None, 15, first=True, space=0)
bi(tf, "损失降了，说明它确实在学医学文字；但看图题没有变好：只做 CPT，SLAKE 封闭题 84.4 → 87.7，开放题 67.1 → 64.3。先 CPT 再微调，和直接微调基本一样；3B 上也一样。",
   "Loss fell, but image QA did not improve; CPT → SFT ≈ SFT alone, on both 3B and 35B.", 12.5, space=4)
b = box(s, 7.1, 3.6, 5.5, 2.5, BG1)
tf = btf(b, margin=0.15)
bi(tf, [("我的理解：为什么没起作用 ", NAVY, True), ("Why", GRAY, False)], None, 15, first=True, space=0)
why = [("量太小：1,937 万 token，基础模型的预训练是万亿级。", "Too small: 19.37M vs trillions of tokens."),
       ("只有文字没有图：看图题要学「图像 ↔ 医学词」的对应，纯文字教不到。", "Text only: it cannot teach image–term links."),
       ("后面 3 轮微调把差别追平：B 开头的损失只比 A 低一点（1.40 对 1.41）。", "Three SFT epochs erase the small head start.")]
for zh, en in why:
    bi(tf, [("• ", TEAL, True), (zh, None, None)], en, 12.5, space=5)
takeaway(s, "损失降了 ≠ 模型变好。CPT 值不值得做看两点：语料够不够大，和要做的任务是不是同一种数据（我们要的是图文）。",
         "lower loss ≠ a better model; CPT pays off only with enough data of the same kind as the task (image + text).")

# ---------------------------------------------------------------- 07b 语料长什么样 (BEGIN corpus slide)
s = new("语料长什么样：三个来源各取一段原文", "What the CPT corpus looks like: one real chunk from each source")
SAMPLES = [
    ("英文医学教材", "OpenMedText · 29 books · 7,678 chunks · 7.37M tokens",
     "例：OpenStax《Anatomy and Physiology》", "Example: OpenStax Anatomy and Physiology",
     "The simple squamous epithelium formed by type I alveolar cells is attached to a thin, elastic basement membrane. "
     "… Taken together, the alveoli and capillary membranes form a respiratory membrane that is approximately 0.5 mm thick. "
     "The respiratory membrane allows gases to cross by simple diffusion, allowing oxygen to be picked up by the blood for "
     "transport and CO2 to be released into the air of the alveoli.\nRespiratory System: Asthma\nAsthma is common condition "
     "that affects the lungs in both adults and children. …",
     "讲肺泡的呼吸膜怎样交换氧气和二氧化碳，接着讲哮喘"),
    ("临床指南（抽样）", "epfl-llm/guidelines · 5,409 chunks · 4.00M tokens",
     "例：WikiDoc「奇静脉叶」", "Example: WikiDoc, azygos lobe",
     "# Overview The azygos lobe is a normal variant that is found in 1% of anatomic specimens and on about 0.4% of chest "
     "radiographs. …\n## Chest X-ray\n- The azygos lobe is usually well seen on the chest radiograph, where it is limited by "
     "a fine, convex (relative to the mediastinum) line that crosses the apex of the right lung.\n## CT …",
     "讲一种正常变异在胸片和 CT 上长什么样"),
    ("中文医学百科（抽样）", "MMedC encyclopaedia · 10,956 chunks · 8.00M tokens",
     "例：支气管肺癌的检查", "Example: work-up of lung cancer",
     "检查（1）x线检查：正侧位胸片可见有：①肺门包块影或肺内孤立结节状病灶，肿块边缘毛糙，有时呈分叶状。②肺部炎症样浸润阴影。"
     "③弥漫型结节状影。④癌性空洞……（2）痰脱落细胞检查：连续4～6次送检其阳性率可达70%～80%，并可早期诊断「隐性肺癌」。……",
     "Chest X-ray signs and sputum cytology for lung cancer"),
]
for i, (h_zh, h_en, ex_zh, ex_en, text, gist) in enumerate(SAMPLES):
    x = 0.75 + i * 4.0
    b = box(s, x, 1.5, 3.85, 4.65, BG2 if i == 0 else BG1)
    tf = btf(b, margin=0.14)
    bi(tf, h_zh, h_en, 15, NAVY, True, first=True, space=0)
    para(tf, [(ex_zh, TEAL, True)], 11.5, space=6)
    para(tf, ex_en, 9.5, GRAY)
    for k, line in enumerate(text.split("\n")):
        para(tf, line, 11 if i < 2 else 11.5, BODY, space=8 if k == 0 else 3, name="Georgia" if i < 2 else FONT, line=1.08)
    para(tf, [("→ ", TEAL, True), (gist, None, None)], 11.5, GRAY, space=8)
takeaway(s, "语料是一段段纯文字，没有题目也没有答案；每段约 1,000 token，这里只截了开头。",
         "plain text, no questions or answers; ~1,000 tokens per chunk, only the start is shown.")
# ---------------------------------------------------------------- (END corpus slide)

# ---------------------------------------------------------------- 08 LoRA
s = new("为什么用 LoRA：原模型冻住，只训练旁边的小补丁", "Why LoRA: freeze the model, train only a small side patch")
pic(s, "lora.png", 0.75, 1.5, w=5.4, h=3.1)
tf = tb(s, 0.75, 4.7, 5.4, 1.3)
bi(tf, [("全参数微调太贵：", RED, True), ("352 亿个参数，每个还要存梯度和优化器的两份记录，要几百 GB 显存。我们只有 4 张 32 GB 的卡。", None, None)],
   "Full fine-tuning needs hundreds of GB of GPU memory; we have 4 × 32 GB.", 13.5, first=True, space=0)
b = box(s, 6.5, 1.6, 6.1, 1.25, BG2)
tf = btf(b, MSO_ANCHOR.MIDDLE, 0.15)
para(tf, "新权重  W′ = W（冻住不动）+ (α / r) × B × A", 19, NAVY, True, PP_ALIGN.CENTER, first=True)
para(tf, "A、B 是两个很「瘦」的小矩阵，只训练它们 · only the thin matrices A and B are trained", 11.5, GRAY, align=PP_ALIGN.CENTER)
tf = tb(s, 6.5, 3.0, 6.1, 3.2)
pts = [
    ("r = 16，α = 32：补丁宽 16，放大 2 倍；dropout 0.05 防死记硬背。", "Rank 16, alpha 32 (scale ×2), dropout 0.05."),
    ("挂在 250 个线性层上，可训练 19,169,280 个参数，只占 0.054%。", "250 layers; 19,169,280 trainable parameters = 0.054%."),
    ("B 一开始全是 0，所以训练开始时模型和原版一模一样，再慢慢学出改动。", "B starts at zero, so training starts from the exact original model."),
    ("训完只存补丁，约 77 MB；原模型约 73 GB。合并后就是平台上的「医学版」。", "The adapter is ~77 MB vs a 73 GB model; merged, it is the medical version."),
    ("QLoRA = 先把原模型压成 4 bit 再挂 LoRA，更省显存。3B 在 T4（16 GB）上用 QLoRA；35B 用 bf16 + LoRA，不压缩。", "QLoRA = 4-bit base + LoRA: 3B on a 16 GB T4; 35B uses bf16 LoRA."),
]
for i, (zh, en) in enumerate(pts):
    bi(tf, [("• ", TEAL, True), (zh, None, None)], en, 13, first=(i == 0), space=0 if i == 0 else 6)
takeaway(s, "LoRA 只决定「改哪些参数」，不决定「学到什么」；学到什么由数据和损失决定。",
         "LoRA decides which parameters change, not what is learned; that comes from the data and the loss.")

# ---------------------------------------------------------------- 09 模型结构
s = new("我们的模型：35B 混合专家，LoRA 能挂在哪", "Our model: a 35B mixture-of-experts VLM, and where LoRA can go")
# 结构图
xs = [0.75, 3.05, 5.35]
blocks = [("医学图片", "Image", BG1, ""), ("视觉塔", "Vision encoder", BG1, "冻结 frozen"), ("投影层", "Projector", BG1, "冻结 frozen")]
for (zh, en, fill, st), x in zip(blocks, xs):
    b = box(s, x, 2.35, 1.95, 1.3, fill)
    tf = btf(b, MSO_ANCHOR.MIDDLE, 0.08)
    para(tf, zh, 15, NAVY, True, PP_ALIGN.CENTER, first=True)
    para(tf, en, 10.5, GRAY, align=PP_ALIGN.CENTER)
    if st:
        para(tf, st, 11, GRAY, True, PP_ALIGN.CENTER, 3)
    arrow(s, x + 1.98, 2.85, 0.3, 0.28)
lm = box(s, 7.65, 1.55, 4.95, 3.0, None, NAVY)
tf = tb(s, 7.8, 1.6, 4.7, 0.45)
para(tf, [("语言模型 ", NAVY, True), ("Language model（每层）", GRAY, False)], 14, first=True)
parts = [("注意力层  attention", "LoRA ✓", TEAL, BG2), ("共享专家  shared expert", "LoRA ✓", TEAL, BG2),
         ("256 个路由专家（每个 token 选 8 个）", "挂不上 ✗", RED, BG1), ("路由器  router", "冻结", GRAY, BG1)]
y = 2.05
for zh, tag, c, fill in parts:
    b = box(s, 7.85, y, 4.55, 0.55, fill)
    tf = btf(b, MSO_ANCHOR.MIDDLE, 0.1)
    para(tf, [(zh + "    ", BODY, False), (tag, c, True)], 13, first=True)
    y += 0.61
tf = tb(s, 0.75, 4.0, 6.7, 2.2)
pts = [
    ("总共 352 亿参数，但每个 token 只用约 30 亿：路由器从 256 个专家里挑 8 个。", "35B in total, ~3B active per token: the router picks 8 of 256 experts."),
    ("路由专家在代码里打包成一个三维大数组，不是普通线性层，标准 LoRA 挂不上去。", "Routed experts are one packed 3-D tensor, so standard LoRA cannot attach."),
    ("现成工具 LLaMA-Factory 不认识这个模型，所以 35B 的训练循环是基于 transformers + peft 自己写的；3B 的 Qwen2.5-VL 用 LLaMA-Factory。", "LLaMA-Factory does not support it, so the 35B loop is custom (transformers + peft)."),
]
for i, (zh, en) in enumerate(pts):
    bi(tf, [("• ", TEAL, True), (zh, None, None)], en, 13.5, first=(i == 0), space=0 if i == 0 else 7)
tf = tb(s, 7.65, 4.65, 4.95, 1.5)
bi(tf, "看图的能力（视觉塔）不动，只调语言模型怎么理解和回答：省显存，也不容易把看图能力训坏。",
   "The vision side stays frozen: cheaper, and image understanding is not damaged.", 12.5, first=True, space=0)
takeaway(s, "MoE 的专家挂不上 LoRA，是现在的限制，也可能是方法上的创新点：怎么高效地微调专家。",
         "experts cannot take LoRA today: a limitation, and a possible methodological contribution.")

# ---------------------------------------------------------------- 10 流水线和代码位置
s = new("代码在哪：一条流水线，核心永远是同一个 train_lora.py", "Where the code is: one pipeline, always the same core training script")
flow = [("① 转格式", "data/convert_*.py", "清洗、去重、测试集隔离"), ("② 训练", "train_lora.py", "挂 LoRA，存补丁"),
        ("③ 合并", "merge_lora.py", "补丁并回原模型"), ("④ 部署", "serve.sh", "LMDeploy，4 卡，OpenAI 格式接口"),
        ("⑤ 使用", "平台 · 评测", "通过接口提问")]
x = 0.75
for i, (h, c, d) in enumerate(flow):
    b = box(s, x, 1.6, 2.2, 1.45, BG2 if i == 1 else BG1, TEAL if i == 1 else None)
    tf = btf(b, MSO_ANCHOR.MIDDLE, 0.08)
    para(tf, h, 15, NAVY, True, PP_ALIGN.CENTER, first=True)
    para(tf, c, 10.5, TEAL, True, PP_ALIGN.CENTER, 2, name=MONO)
    para(tf, d, 11.5, BODY, False, PP_ALIGN.CENTER, 3)
    if i < 4:
        arrow(s, x + 2.24, 2.18, 0.2, 0.28)
    x += 2.42
rows = [("脚本 / Script", "做什么 / What it runs", "关键参数 / Key flags"),
        ("run_cpt35.sh", "① 增量预训练（先扫描学习率，再正式训练）", "--mode pt  --epochs 1"),
        ("run_sft35.sh", "② 问答微调 → ③ 推理训练，每步接着上一步的补丁", "--init-adapter <上一步>"),
        ("ablation.sh", "种子和对照实验：每次只改一样东西", "--seed 43  --rank 8 …"),
        ("LLaMA-Factory", "3B 模型：写一个配置文件就能训", "sft_slake_qlora.yaml")]
tbl = s.shapes.add_table(len(rows), 3, Inches(0.75), Inches(3.3), Inches(7.75), Inches(2.55)).table
tbl.columns[0].width = Inches(1.65)
tbl.columns[1].width = Inches(3.8)
tbl.columns[2].width = Inches(2.3)
for r, row in enumerate(rows):
    for c, t in enumerate(row):
        cell = tbl.cell(r, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY if r == 0 else (BG1 if r % 2 else RGBColor(255, 255, 255))
        cell.margin_left = cell.margin_right = Inches(0.08)
        cell.margin_top = cell.margin_bottom = Inches(0.04)
        tf = cell.text_frame
        tf.word_wrap = True
        para(tf, t, (11 if c != 1 else 12) if r else 12, RGBColor(255, 255, 255) if r == 0 else (TEAL if c != 1 else BODY), r == 0,
             first=True, name=MONO if (r and c != 1) else FONT)
b = box(s, 8.7, 3.3, 3.9, 2.55, RGBColor(0x1E, 0x29, 0x3B))
tf = btf(b, margin=0.15)
para(tf, "# 例：训练模型 B（简化）", 10.5, RGBColor(0x94, 0xA3, 0xB8), first=True, name=MONO)
for t in ["python train/interns2/train_lora.py \\", "  --data <第②步数据> \\", "  --init-adapter outputs/<CPT 补丁> \\",
          "  --batch 4 --accum 4 \\", "  --lr 1e-4 --epochs 3 --seed 42 \\", "  --output outputs/<模型 B>"]:
    para(tf, t, 10.5, RGBColor(0xE2, 0xE8, 0xF0), name=MONO, space=3)
takeaway(s, "不同实验不是不同代码，而是同一个训练脚本 + 不同的数据和参数。代码在仓库 MedLoRA 的 train/interns2/ 下。",
         "different experiments = the same script with different data and flags; code is in MedLoRA/train/interns2/.")

# ---------------------------------------------------------------- 11 train_lora.py 六件事
s = new("train_lora.py 一共做 6 件事", "What train_lora.py does, in six steps")
steps = [
    ("① 加载模型", "Load", "bf16 精度；按层切到 4 张卡（device_map=auto）；开梯度检查点，用时间换显存。"),
    ("② 挂 LoRA", "Attach LoRA", "r16、α32，挂在注意力层和共享专家上；三步训练用 --init-adapter 接着上一步的补丁练。"),
    ("③ 准备数据", "Build samples", "套对话模板、关思考模式；图片限制在 512×512 以内；题目部分标签填 −100。"),
    ("④ 打包成批", "Collate", "一次放 4 道题，长度补齐，标出哪些位置是真内容（注意力掩码）。"),
    ("⑤ 训练循环", "Train loop", "前向 → 损失 → 反向 → AdamW 更新；攒 4 次梯度更新一次（有效 batch 16）；梯度裁剪 1.0；预热后余弦下降。"),
    ("⑥ 保存", "Save", "每 100 步存一次检查点，断了能接着跑；训完只存补丁（约 77 MB）。"),
]
for i, (h, en, d) in enumerate(steps):
    x = 0.75 + (i % 3) * 4.0
    y = 1.55 + (i // 3) * 2.05
    b = box(s, x, y, 3.85, 1.9, BG2 if i == 4 else BG1)
    tf = btf(b, margin=0.14)
    para(tf, [(h + "  ", NAVY, True), (en, GRAY, False)], 15.5, first=True)
    para(tf, d, 14.5, BODY, space=6)
b = box(s, 0.75, 5.7, 11.85, 1.2, RGBColor(0xFE, 0xF3, 0xF2))
bar = box(s, 0.75, 5.7, 0.09, 1.2, RED, shape=MSO_SHAPE.RECTANGLE)
tf = btf(b, MSO_ANCHOR.MIDDLE, 0.1)
tf.margin_left = Inches(0.3)
bi(tf, [("我自己修过的 bug：", RED, True), ("训练跑到第 1,745 步崩溃。原因是纯文字题和图片题混在一起时，模型缓存的位置编码（rope_deltas）没有清掉，"
         "下一批沿用了上一批的位置。改成每次前向之前先清空缓存，问题解决。", None, None)],
   "A bug I fixed: a crash at step 1,745; the cached position offsets (rope_deltas) leaked between text-only and image batches; reset before every forward pass.",
   13.5, first=True, space=0)

# ---------------------------------------------------------------- 12 参数表
s = new("关键参数：每个数字是什么意思、调大调小会怎样", "Key hyperparameters: what each one means and what happens if you change it")
rows = [
    ("参数 Parameter", "我们的值 Value", "大白话 Plain meaning", "调大 / 调小会怎样 Effect"),
    ("学习率 learning rate", "1e-4（第③步 5e-5）", "每一步改多少", "太大：学乱、忘掉旧本事；太小：学不动"),
    ("轮数 epochs", "① 1 轮 · ② 3 轮 · ③ 1 轮", "数据从头到尾看几遍", "太多：死记硬背；太少：学不会"),
    ("有效 batch", "4 × 累积 4 = 16", "看几道题才改一次", "大一点更稳，但更新次数变少"),
    ("预热 + 余弦 warmup + cosine", "前 5% 步慢慢升，再降到 0", "学习率的节奏", "开头不预热，第一步容易冲太猛"),
    ("LoRA rank / alpha", "16 / 32", "补丁的宽度 / 放大倍数", "rank 大：能学更多，也更容易学偏"),
    ("dropout", "0.05", "训练时随机关掉 5%", "防止死记硬背"),
    ("最大长度 cutoff", "1,024 token", "超出就截断", "太短会把答案截掉"),
    ("图片像素 max pixels", "≤ 512 × 512", "决定图片 token 有多少", "大图更清楚，但更慢、更占显存"),
    ("精度 precision", "bf16", "用 16 位存数字", "比 32 位省一半显存"),
]
tbl = s.shapes.add_table(len(rows), 4, Inches(0.75), Inches(1.5), Inches(11.85), Inches(4.6)).table
for c, w in enumerate([2.75, 2.75, 2.65, 3.7]):
    tbl.columns[c].width = Inches(w)
for r, row in enumerate(rows):
    tbl.rows[r].height = Inches(0.44)
    for c, t in enumerate(row):
        cell = tbl.cell(r, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY if r == 0 else (BG1 if r % 2 else RGBColor(255, 255, 255))
        cell.margin_left = cell.margin_right = Inches(0.08)
        cell.margin_top = cell.margin_bottom = Inches(0.03)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.word_wrap = True
        para(tf, t, 12.5 if r else 12, RGBColor(255, 255, 255) if r == 0 else (NAVY if c == 0 else (TEAL if c == 1 else BODY)),
             r == 0 or c == 0, first=True)
takeaway(s, "学习率不是拍脑袋定的：5e-5、1e-4、2e-4 各短跑 120 步，事先定好规则，选验证损失在最好值 1% 以内的最小学习率，结果是 1e-4。",
         "the learning rate was chosen by a pre-registered sweep (5e-5 / 1e-4 / 2e-4, 120 steps each) → 1e-4.", y=6.28, h=0.74)

# ---------------------------------------------------------------- 13 影响因素一：数据
s = new("什么影响微调结果（一）：数据决定上限", "What affects the result (1): data sets the ceiling")
pic(s, "mixer.png", 9.35, 1.55, w=3.25, h=1.85)
cards = [
    ("1. 数据量", "Amount", "大模型要在大数据上才学得出新本事。我们的问答微调用了约 2.8 万条，对照实验只用 SLAKE 4,919 道，对 35B 都太小。", "Large models need large data; our ~28k SFT items (4,919 in ablations) are too few for 35B."),
    ("2. 数据质量", "Quality", "错题、重复题、混进测试题都会让模型学歪或分数虚高。我们去掉了 211 道 CMExam、117 道 MedMCQA、8 道 medical-o1 与测试题重复的题。", "Removed 211 + 117 + 8 training items that overlapped the test sets."),
    ("3. 答案格式", "Answer format", "模型会模仿训练数据的说话方式。SLAKE 每道题只学 1–2 个词，模型就爱答短句。", "The model copies the style of its training answers: short answers → short replies."),
    ("4. 数据配比", "Mixture", "只练看图短答题，模型偏向答 yes。混进 300 道三分类（yes / no / maybe）题，35B 上 PubMedQA macro-F1 从 61.4 升到 66.3。", "Adding 300 yes/no/maybe items raised 35B macro-F1 from 61.4 to 66.3."),
]
for i, (h, en, zh, zen) in enumerate(cards):
    x = 0.75 + (i % 2) * 4.25
    y = 1.55 + (i // 2) * 2.3
    b = box(s, x, y, 4.1, 2.15, BG1)
    tf = btf(b, margin=0.14)
    para(tf, [(h + "  ", NAVY, True), (en, GRAY, False)], 15.5, first=True)
    para(tf, zh, 14, BODY, space=5)
    para(tf, zen, 11, GRAY, space=3)
tf = tb(s, 9.35, 3.45, 3.25, 2.6)
bi(tf, "3B 上也一样：混 300 道就拿回了混 900 道约 92% 的效果，再多反而矫枉过正。",
   "On 3B, 300 items recovered ~92% of the gain of 900.", 12.5, first=True, space=0)
takeaway(s, "数据的量、质量、格式和配比，决定了模型最多能学到什么；训练设置只能在这个上限以内调。",
         "the amount, quality, format and mixture of data set the ceiling; settings only tune within it.")

# ---------------------------------------------------------------- 14 影响因素二：训练设置
s = new("什么影响微调结果（二）：训练设置", "What affects the result (2): training settings")
cards = [
    ("5. 学习率", "Learning rate", "太大会学乱、忘掉旧本事；太小学不动。用学习率扫描来选，35B 消融里也试过 5e-5 和 2e-4。", "Chosen by sweep; 5e-5 and 2e-4 also tested in ablations."),
    ("6. 轮数和步数", "Epochs / steps", "练少了学不会，练多了死记硬背、忘通用能力。消融里只训 1 轮，模型的可靠性变差。", "Too few: not learned; too many: memorised. One epoch hurt reliability."),
    ("7. LoRA 设置", "LoRA setup", "rank 决定补丁容量，挂在哪些层决定能改哪部分。消融做过 rank 8 / 32，以及只挂注意力。", "Ablations on rank 8 / 32 and attention-only targets."),
    ("8. 模板和算分位置", "Template / scored tokens", "训练和使用要用同一个对话模板和提示词。SFT 只算答案，CPT 全部都算；算错位置，模型会去学复述题目。", "Same chat template and prompts in training and use; SFT scores answers, CPT everything."),
    ("9. 随机种子", "Random seed", "同一个配方换个种子，结果可能不一样。回放 0 的三个种子只有一个退化，回放 300 三个都退化。", "Same recipe, different seed, different result: run ≥ 3 seeds."),
]
for i, (h, en, zh, zen) in enumerate(cards):
    if i < 3:
        x, y, w = 0.75 + i * 4.0, 1.55, 3.85
    else:
        x, y, w = 0.75 + (i - 3) * 6.0, 3.85, 5.85
    b = box(s, x, y, w, 2.15, BG2 if i == 4 else BG1)
    tf = btf(b, margin=0.14)
    para(tf, [(h + "  ", NAVY, True), (en, GRAY, False)], 15.5, first=True)
    para(tf, zh, 14, BODY, space=5)
    para(tf, zen, 11, GRAY, space=3)
takeaway(s, "做实验要「每次只改一样」（消融），重要结论至少跑 3 个种子，才能分清是真效果还是运气。",
         "change one thing at a time (ablation) and use at least 3 seeds before claiming an effect.")

# ---------------------------------------------------------------- 15 影响因素三：基础模型和阶段
s = new("什么影响微调结果（三）：基础模型和训练阶段", "What affects the result (3): base model and training stages")
rows = [("35B 模型 / Model", "SLAKE 封闭题", "SLAKE 开放题"),
        ("原版书生（不训练）Base", "84.4", "67.1"),
        ("只做增量预训练 CPT only", "87.7", "64.3"),
        ("A：只做指令微调 SFT only", "94.2", "85.0"),
        ("B：先 CPT 再微调 CPT → SFT", "B − A：只有 PathVQA 显著（−0.8），其余都在误差内", ""),
        ("C：再加推理训练 + reasoning", "C − B：只有 PneumoniaMNIST 显著（+1.3）", "")]
tbl = s.shapes.add_table(len(rows), 3, Inches(0.75), Inches(1.55), Inches(6.9), Inches(3.4)).table
for c, w in enumerate([3.1, 1.9, 1.9]):
    tbl.columns[c].width = Inches(w)
for r, row in enumerate(rows):
    for c, t in enumerate(row):
        cell = tbl.cell(r, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY if r == 0 else (BG2 if r == 3 else (BG1 if r % 2 else RGBColor(255, 255, 255)))
        cell.margin_left = cell.margin_right = Inches(0.08)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.word_wrap = True
        para(tf, t, 12.5 if r else 12, RGBColor(255, 255, 255) if r == 0 else (NAVY if c == 0 else BODY),
             r == 0 or (r == 3 and c > 0), first=True, align=PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER)
for r in (4, 5):
    tbl.cell(r, 1).merge(tbl.cell(r, 2))
for r in range(len(rows)):
    tbl.rows[r].height = Inches(0.55)
tf = tb(s, 0.75, 5.2, 6.9, 0.9)
para(tf, "封闭题 = 准确率，开放题 = 召回率；B、C 用配对自助法 95% 置信区间比较，单种子。Closed: accuracy; open: recall; paired bootstrap 95% CI, one seed.",
     10.5, GRAY, first=True)
tf = tb(s, 8.0, 1.55, 4.6, 4.5)
pts = [
    ("10. 基础模型", "起点和习惯都不一样。比如「不爱说 maybe」这个毛病，35B 原模型本来就有，不是微调造成的。",
     "Base model: the 'never says maybe' habit came with the 35B base model."),
    ("11. 训练阶段", "提升主要来自指令微调（84.4 → 94.2）。纯文字的增量预训练，对看图问答没有看到明显帮助。",
     "Stages: gains come from SFT; text-only CPT showed no clear gain on image questions."),
]
for i, (h, zh, en) in enumerate(pts):
    para(tf, h, 16, NAVY, True, first=(i == 0), space=0 if i == 0 else 14)
    para(tf, zh, 13.5, BODY, space=3)
    para(tf, en, 10.5, GRAY, space=2)
takeaway(s, "小数据下看不出预训练的作用，这正好说明下一步要换成大数据，再检验「先预训练、再微调」是否有用。",
         "with small data CPT shows no effect, so the next step is to re-test CPT → SFT on large data.")

# ---------------------------------------------------------------- 16 总结
s = new("总结：三句话说清楚微调", "Summary: fine-tuning in three sentences")
sums = [
    ("微调是什么", "What it is", "在已经训好的大模型上，用「问题 → 标准答案」的数据，继续跑「猜下一个词」的循环，只给答案算分，让它学会按我们要的方式回答医学问题。",
     "Keep running the next-token loop on question → answer data, scoring only the answer."),
    ("我怎么做", "How I do it", "原模型冻住，用 LoRA 只训练 0.054% 的参数；同一个 train_lora.py，按「增量预训练 → 问答微调 → 推理训练」接力训练，再合并、部署到平台。",
     "Frozen model + LoRA (0.054%); one script, three chained stages; merge and serve."),
    ("什么影响结果", "What matters", "首先是数据（量、质量、格式、配比），其次是训练设置（学习率、轮数、LoRA、算分位置），最后是基础模型、训练阶段和随机性。",
     "Data first, then training settings, then the base model, stage order and randomness."),
]
y = 1.6
for i, (h, en, zh, zen) in enumerate(sums):
    c = box(s, 0.75, y, 2.6, 1.35, NAVY)
    tf = btf(c, MSO_ANCHOR.MIDDLE, 0.1)
    para(tf, h, 18, RGBColor(255, 255, 255), True, PP_ALIGN.CENTER, first=True)
    para(tf, en, 11.5, RGBColor(0xCB, 0xD5, 0xE1), False, PP_ALIGN.CENTER)
    b = box(s, 3.5, y, 9.1, 1.35, BG1)
    tf = btf(b, MSO_ANCHOR.MIDDLE, 0.16)
    para(tf, zh, 15, BODY, first=True)
    para(tf, zen, 11, GRAY, space=3)
    y += 1.55

# ---------------------------------------------------------------- 17 下一步
s = new("下一步：用大数据，把预训练和微调的方法做扎实", "Next: large-scale data, and solid pretraining and fine-tuning methods")
nxt = [
    ("数据", "Data", "找 Rafi、Redoan 要科学数据中心整理好的大规模多模态数据，先把格式转换跑通。", "Get the prepared large-scale data from the data team; convert first."),
    ("训练", "Training", "在大数据上重做「增量预训练 → 指令微调」：先冒烟测试几步看显存和速度，再正式训练。", "Redo CPT → SFT on large data: smoke test, then full run."),
    ("方法创新", "Method", "读同类文章，看别人在预训练、微调上做了什么创新。候选：MoE 专家的高效微调、数据配比和回放、分阶段训练。", "Survey related work; candidates: expert-level PEFT, data mixture / replay, staged training."),
    ("评测", "Evaluation", "我只留一个小验证集，判断训练有没有训好；系统评测交给评价组。", "Keep only a small validation set; full evaluation goes to the evaluation team."),
]
for i, (h, en, zh, zen) in enumerate(nxt):
    x = 0.75 + (i % 2) * 6.0
    y = 1.55 + (i // 2) * 2.0
    b = box(s, x, y, 5.85, 1.85, BG2 if i == 2 else BG1)
    tf = btf(b, margin=0.15)
    para(tf, [(f"{i + 1}. {h}  ", NAVY, True), (en, GRAY, False)], 16, first=True)
    para(tf, zh, 15, BODY, space=6)
    para(tf, zen, 11.5, GRAY, space=3)
takeaway(s, "想请老师确认：大规模数据大概什么时候能拿到？创新方向先从哪一个开始？",
         "please confirm when the large-scale data will be ready and which method direction to start with.", y=5.7, h=0.8)

prs.save(OUT)
print("saved", OUT, "slides", len(prs.slides))
