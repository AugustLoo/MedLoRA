"""第 13 周周进展汇报 PPT (课题组统一模板): docs/weekly/week13/Topic6_WeeklyReport13.pptx
内容 = 12-10 导师说的「语料太少」: 同类论文用了多少数据、我们能拿到多少、下一轮怎么训。
做法同 make_week11_ppt.py: 往模板原有的文本框 / 表格里填字, 每格「中文一行 + 英文一行」, 用大白话写。
配图 (Codex 生成, 和第 12 周同一个「医学生」画风) 放在 docs/weekly/week13/img/:
  cover 封面; c1-c3 第 3 页三个原因; f1-f3 第 5 页三个改法; b8 第 8 页瓶颈。缺图就不放, 不报错。
主机上的条数 / token 数从 results/corpus_inventory_2026-12-13.json 读 (scripts/server/count_corpora.py 生成);
论文数字来自仓库外的调研 PDF (C:/Users/Y4/fyp/训练数据调研_2026-12-12.pdf, 已对照原文)。
用法: python scripts/make_week13_ppt.py docs/weekly/Weekly_Report_Template.pptx [输出.pptx]
"""
import copy
import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu, Inches

REPO = Path(__file__).resolve().parents[1]
TEMPLATE = Path(sys.argv[1])
OUT = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else REPO / "docs/weekly/week13/Topic6_WeeklyReport13.pptx"
IMG = OUT.parent / "img"
INV = json.loads((REPO / "results/corpus_inventory_2026-12-13.json").read_text(encoding="utf-8"))
MISSING = [k for k, v in INV.items() if "records" not in v]
if MISSING:  # 慢线 (hf-mirror) 还没下完时先出草稿, 缺的按 0 算; 定稿前必须为空
    print("!! 还没数到, 按 0 算:", MISSING)

# ---------------------------------------------------------------- 数字
CPT_NOW = 19.37e6          # 第①步实际用的 token (cpt35_stage1)
SFT_NOW, SFT_IMG, STAGE3_NOW = 27_953, 12_653, 13_000
SFT_TEXT_NOW = SFT_NOW - SFT_IMG
TOK_PER_H = 19.37e6 / 3.1  # 实测: 4 卡 1,937 万 token 3.1 小时
SFT_PER_H = 8_800          # 实测: 4 卡约 8,800 条 / 小时


def tok(*names):
    return sum(INV[n].get("tokens_est", 0) for n in names)


def rec(*names):
    return sum(INV[n].get("records", 0) for n in names)


def yi(x):        # token → 「x.x 亿」
    return f"{x / 1e8:.1f} 亿"


def wan(x):       # 条 → 「x 万」
    return f"{x / 1e4:.0f} 万" if x >= 1e5 else f"{x / 1e4:.1f} 万"


def en_m(x):
    return f"{x / 1e6:,.0f}M"


def en_k(x):
    return f"{x / 1e3:,.0f}K"


def days(h):
    return f"{h / 24:.1f} 天"


# 第一档: 主机上本来就有的 (指南全量 + MMedC 中文小规模 + 原来的教材)
OMT = 7.37e6
TIER1 = tok("guidelines", "mmedc_zh_smallscale") + OMT
# 本周新下的预训练语料。shibing624 的百科 (361,420 条) 和华佗百科问答 (362,420 条) 基本是同一份, 只算一次
QA_CPT = ("huatuo_encyclopedia",)
NEW_CPT = ("shibing624_book_zh", "baai_med_zh_high_2of12")
CPT_ALL = TIER1 + tok(*QA_CPT, *NEW_CPT)
# 微调: 对话 / 问答 vs 带解析的选择题 (第③步)
DIALOG = ("huatuo_sft_v1", "huatuo2_sft_gpt4", "disc_med_sft", "chatmed_consult", "cmtmedqa", "ultramedical")
KGQA = ("huatuo_kgqa",)
EXAM = ("medmcqa_train", "cmexam_train", "mmedbench_train", "medical_o1", "medreason", "medical_r1_zh")
N_DIALOG, N_KG, N_EXAM = rec(*DIALOG), rec(*KGQA), rec(*EXAM)
N_SFT_ALL = N_DIALOG + N_KG + N_EXAM

H_TIER1 = TIER1 / TOK_PER_H


# ---------------------------------------------------------------- 填字工具 (与 make_week11_ppt.py 相同)
def fill(tf, lines):
    paras = list(tf.paragraphs)
    proto = next((p for p in reversed(paras) if p.runs), paras[0])
    for p in paras[len(lines):]:
        p._p.getparent().remove(p._p)
    paras = paras[:len(lines)]
    while len(paras) < len(lines):
        el = copy.deepcopy(proto._p)
        paras[-1]._p.addnext(el)
        paras = list(tf.paragraphs)
    for p, text in zip(tf.paragraphs, lines):
        runs = p.runs
        if not runs:
            if text == "":
                continue
            p._p.append(copy.deepcopy(proto.runs[0]._r))
            runs = p.runs
        runs[0].text = text
        for r in runs[1:]:
            r._r.getparent().remove(r._r)


def shape(slide, name):
    return next(s for s in slide.shapes if s.name == name)


def table(slide):
    return next(s for s in slide.shapes if s.has_table).table


def set_rows(tbl, n_body, row_h=None):
    rows = tbl._tbl.tr_lst
    while len(rows) - 1 > n_body:
        rows[-1].getparent().remove(rows[-1])
        rows = tbl._tbl.tr_lst
    while len(rows) - 1 < n_body:
        rows[-1].addnext(copy.deepcopy(rows[-1]))
        rows = tbl._tbl.tr_lst
    if row_h:
        for r in tbl.rows:
            r.height = Emu(int(Inches(row_h)))


def fill_table(tbl, body):
    for i, row in enumerate(body, start=1):
        for j, lines in enumerate(row):
            fill(tbl.cell(i, j).text_frame, list(lines))


def boxes(slide, items, takeaway):
    for i, body_lines in enumerate(items):
        fill(shape(slide, f"body-{i}").text_frame, body_lines)
    fill(shape(slide, "takeaway").text_frame, takeaway)


def place(slide, name, x=None, w=None):
    """挪动 / 缩窄模板里的文本框 (单位英寸), 给配图让位置。"""
    s = shape(slide, name)
    if x is not None:
        s.left = Inches(x)
    if w is not None:
        s.width = Inches(w)


def pic(slide, name, x, y, w, h):
    """切掉白边后等比放进 w×h 的框里, 居中。没有图就跳过。"""
    path = IMG / f"{name}.png"
    if not path.exists():
        print("!! 缺图", path.name)
        return
    from PIL import Image
    im = Image.open(path).convert("RGB")
    bbox = im.convert("L").point(lambda v: 255 if v < 245 else 0).getbbox()
    if bbox:
        pad = 10
        l, t_, r, b = bbox
        im = im.crop((max(l - pad, 0), max(t_ - pad, 0), min(r + pad, im.width), min(b + pad, im.height)))
    trimmed = IMG / f"_trim_{name}.png"
    im.save(trimmed)
    k = min(w / im.width, h / im.height)
    nw, nh = im.width * k, im.height * k
    slide.shapes.add_picture(str(trimmed), Inches(x + (w - nw) / 2), Inches(y + (h - nh) / 2), Inches(nw), Inches(nh))


def side_pics(slide, names):
    """三行「标签 + 正文」的页: 标签收窄, 正文左移, 每行右边放一张图。"""
    for i, name in enumerate(names):
        y = shape(slide, f"body-{i}").top / 914400
        place(slide, f"label-{i}", w=2.2)
        place(slide, f"body-{i}", x=3.05, w=6.45)
        pic(slide, name, 9.6, y - 0.05, 2.98, 1.31)


prs = Presentation(str(TEMPLATE))
S = prs.slides
NOTES = []

# ---------------------------------------------------------------- 1 封面
fill(shape(S[0], "details").text_frame, [
    "医学多模态模型的参数高效增量预训练与指令微调",
    "Parameter-Efficient Incremental Pretraining and Instructional Fine-Tuning of Medical Multimodal Models",
    "LOO CHUN QIAN    导师 / Supervisor：徐蕾",
    "第 13 周 / Week 13    2026-12-17",
    "",
    f"这周一句话：数据找够了。预训练语料从 1,937 万涨到约 {yi(CPT_ALL)} token，微调数据约 {wan(N_SFT_ALL)}条",
    f"In one line: data found. Pretraining text 19M → ~{en_m(CPT_ALL)} tokens; ~{en_k(N_SFT_ALL)} SFT items",
])
place(S[0], "details", w=7.3)
pic(S[0], "cover", 8.35, 2.95, 4.25, 3.75)
NOTES.append("老师好，我是 LOO CHUN QIAN，这是第 13 周的汇报。"
             "先说一句话总结：上周老师说预训练没效果，可能是因为语料太少。这周我就专门去找数据，现在数据找够了。"
             f"预训练的语料，从之前的 1,937 万 token，涨到了大概 {yi(CPT_ALL)} token；微调用的数据，大概有 {wan(N_SFT_ALL)}条。"
             "先解释一下 token：它是模型数文字的单位，中文大概 1 个 token 等于一个半到两个字。"
             "所以现在的问题已经不是没数据了，而是显卡和硬盘不够用。下面我一页一页讲。")

# ---------------------------------------------------------------- 2 本周进展 (上周的承诺)
fill_table(table(S[1]), [
    [("预训练语料要多很多", "Much more pretraining text"),
     ("完成：查了 16 篇论文并下载", "Done: survey + download"),
     (f"论文 2 亿–1,290 亿；我们现在约 {yi(CPT_ALL)}", f"Papers 0.2B–129B; we now have ~{CPT_ALL / 1e9:.1f}B")],
    [("找 Rafi、Redoan 要数据", "Ask Rafi / Redoan for data"),
     ("完成：两人都回了", "Done: both replied"),
     ("只有英文胸片报告（MIMIC），不能转", "Only English MIMIC reports; can't share")],
    [("毕设表 1–3", "Thesis Tables 1–3"),
     ("完成：12-11 前交给导师", "Done: submitted before Dec 11"),
     ("双方已签字", "Signed by both")],
])
fill(shape(S[1], "takeaway").text_frame, [
    "还没做：还没开训（在等卡）；看图的数据太大（约 60 GB），系统盘放不下，要等老师同意用共享盘",
    "Not done: no training yet (waiting for GPUs); image data (~60 GB) needs the shared disk",
])
NOTES.append("这一页是上周答应的事。"
             f"第一件，预训练语料要多很多。我查了 16 篇同类的论文，它们预训练一般用 2 亿到 1,290 亿 token，我们之前只有 1,937 万，差太多了。"
             f"现在服务器上已经有大概 {yi(CPT_ALL)}，到了论文的量级。"
             "第二件，找 Rafi 和 Redoan 要数据，两个人都回了。"
             "但他们手上的都是英文的胸片报告，来自 MIMIC 这个数据库。MIMIC 有规定，每个人要自己去申请、签协议，不能互相转，所以他们没办法直接给我。"
             "他们也都没有中文的问答数据。"
             "第三件，毕设表 1 到 3，12 月 11 号之前已经交给老师了。"
             "还没做的有两件：一是还没开训，在等显卡；二是看图的数据很大。比如 PubMedVision，它是华佗团队公开的看图数据：从 PubMed 的医学论文里把图片和图片下面的说明挑出来，再整理成“看图说明”和“看图问答”，一共大约 65 万对，整套大概 60 GB。训练机的系统盘现在只剩 17 GB 左右，放不下，所以想问老师能不能放共享盘，共享盘还剩大约 876 GB。")

# ---------------------------------------------------------------- 3 核心挑战与研究问题 (导师说的三个原因)
for i, lab in enumerate([("原因①", "Cause 1"), ("原因②", "Cause 2"), ("原因③", "Cause 3")]):
    fill(shape(S[2], f"label-{i}").text_frame, list(lab))
boxes(S[2], [
    ["读了书不会答题：预训练里没有一问一答",
     "Read but can't answer: no Q&A in pretraining"],
    ["每 1,000 token 硬切一刀：句子断成两半",
     "Hard cut every 1,000 tokens: sentences broken"],
    ["书读得太少：1,937 万 token，别人几亿起",
     "Too little: 19M tokens vs. 200M+ in papers",
     "这周先解决这一条"],
], [
    "三条要一起改：光多读书、不改切法和形式，可能还是没用（下页 Hippocrates 就是这样）",
    "Fix all three: more data alone may still not help (see Hippocrates, next slide)",
])
side_pics(S[2], ["c1", "c2", "c3"])
NOTES.append("这页是上周老师指出的三个原因。可以把模型想成一个医学生：预训练就是让他读书，微调就是让他做题。"
             "第一个原因，他读了书，但不会拿来答题。因为我们预训练给他的全是一整段一整段的课文，从来没有一问一答的形式，所以他不知道读到的东西怎么用在考试上。"
             "第二个原因，切法有问题。我们是每 1,000 个 token 一刀切下去，不管句子有没有讲完。就像图里这样，一句话被剪成两半，前半句在这一段，后半句跑到下一段，模型就接不上了。"
             "第三个原因，书读得太少。我们只有 1,937 万 token，别人一般是几亿到几百亿。"
             "这周我先解决第三个，多找数据；同时也查到了第一、第二个在论文里是怎么解决的。"
             "老师说得对，这三条最好一起改，因为光加数据可能还是不够，下一页有个例子。")

# ---------------------------------------------------------------- 4 文献 (三个原因各自的出处)
fill_table(table(S[3]), [
    [("Meditron / MMedLM", "Chen et al. 2023; Qiu et al. 2024"),
     ("读了 481 / 255 亿 token → ③", "48.1B / 25.5B tokens → cause 3"),
     ("整个模型都训，要很多卡；没说 LoRA 怎么做", "Full model, huge compute; no LoRA recipe")],
    [("HuatuoGPT-II / AdaptLLM", "Chen 2023; Cheng, ICLR 2024"),
     ("改写成问答再训 → ①", "Rewrite text as Q&A → cause 1"),
     ("要用大模型来改写，比较贵", "Needs an LLM to rewrite; costly")],
    [("Fewer Truncations", "Ding et al., ICML 2024"),
     ("整篇装进去，不切断 → ②", "Whole documents → cause 2"),
     ("测的是通用文本，没测医学和 LoRA", "General text only; no medical / LoRA")],
])
fill(shape(S[3], "takeaway").text_frame, [
    "最像我们的是 Hippocrates：也用 LoRA、读了约 3 亿 token，平均分只从 34.0 到 34.4，光加量不够",
    "Closest to us: Hippocrates (LoRA, ~0.3B tokens) only went 34.0 → 34.4; more data alone is not enough",
])
NOTES.append("每个原因，我都找到了对应的论文。"
             "数据量：Meditron 读了 481 亿 token，MMedLM 读了 255 亿。但它们是整个模型都训，要很多卡，没讲用 LoRA 的话该怎么做。"
             "问答形式：HuatuoGPT-II 把五百多万篇文章全部改写成问答再拿去训；AdaptLLM 发现只读原文，模型反而更不会答题，所以它在每篇文章后面加几道阅读理解题。"
             "缺点是要用大模型来改写，比较花钱。"
             "切法：Fewer Truncations 这篇是整篇文章装进去，不从中间切。这样阅读理解相对提高了 4.7%，乱编的情况最多少了 58%。不过它测的是一般文本，没测医学，也没测 LoRA。"
             "最后，最像我们的是 Hippocrates。它也是用 LoRA，读了大概 3 亿 token，平均分只从 34.0 涨到 34.4，几乎没变。"
             "所以光加数据不够，切法和问答形式也要一起改。")

# ---------------------------------------------------------------- 5 方法 (下一轮怎么训)
boxes(S[4], [
    [f"多读书：服务器现成 {yi(TIER1)} token，不用等",
     f"More reading: ~{en_m(TIER1)} tokens already on server",
     "（临床指南、MMedC 中文、教材）"],
    ["不乱切：整段装进 4,096 token，不断句",
     "No hard cuts: whole paragraphs into 4,096 tokens"],
    [f"加问答：混入华佗百科问答 {wan(rec(*QA_CPT))}条",
     f"Add Q&A: mix in {en_k(rec(*QA_CPT))} Huatuo Q&A items"],
], [
    "一次只改一样，都跟原来那版比；微调数据和考卷都不动，才知道到底是哪一条起作用",
    "Change one thing at a time vs. the old run; same SFT data and test sets",
])
side_pics(S[4], ["f1", "f2", "f3"])
NOTES.append("下一轮就针对这三个原因，一个原因对应一个改法。"
             f"第一，多读书。服务器上其实本来就有大概 {yi(TIER1)} token 干净的文字，就是临床指南、MMedC 中文语料和教材，之前只用了一小部分。这些不用再下载，马上就能用。"
             "第二，不乱切。以前是每 1,000 个 token 硬切一刀；现在改成按段落、按整篇来装，一段一段放进 4,096 token 的窗口里，装不下就放到下一个，不会把一句话切成两半。"
             "就像图里，把完整的纸一张张放进箱子，而不是拿剪刀乱剪。"
             f"第三，加问答。华佗百科问答有 {wan(rec(*QA_CPT))}条，本来就是一问一答的形式，把它混进预训练里，让模型边读书边练答题。"
             "做实验的时候，一次只改一样，都跟原来那版比；微调数据和考卷都不动。这样分数变了，就知道是哪一条起的作用。")

# ---------------------------------------------------------------- 6 实验计划
fill_table(table(S[5]), [
    [("问题与对比", "Question / comparison"),
     ("多读书、不乱切、加问答，各自能让答题好多少", "How much does each of the three changes help?")],
    [("数据与划分", "Data / split"),
     (f"预训练 {yi(TIER1)} token；微调还是那 2.8 万条；考卷和第 12 周一样", f"~{en_m(TIER1)} tokens; same 28K SFT items; same tests as week 12")],
    [("指标与控制变量", "Metrics / controls"),
     ("看每张考卷的正确率；三步都训完再考；种子和步数不变", "Accuracy on each test after all 3 stages; same seeds and steps")],
    [("消融与成功标准", "Ablation / criterion"),
     ("A 原来的 → B 多读书 → C 不乱切 → D 加问答；比 A 稳定高才算有用", "A old → B more data → C no cuts → D Q&A; must beat A reliably")],
])
fill(shape(S[5], "takeaway").text_frame, [
    f"要多久（4 张卡实测）：训一版约 {days(H_TIER1)}，B、C、D 三版加起来约 {days(3 * H_TIER1)}",
    f"Time (measured on 4 GPUs): ~{H_TIER1 / 24:.1f} days per run; B, C, D ≈ {3 * H_TIER1 / 24:.0f} days in total",
])
NOTES.append("实验这样排，一共四版。"
             "A 是原来那版；B 只多读书，还是一刀切；C 在 B 的基础上改成不乱切；D 在 C 的基础上再加问答。"
             "每一版都要把三步全部训完，再用第 12 周同一套考卷来考。比 A 稳定高，才算这一招有用。"
             f"时间是按实际速度算的：4 张卡训一版大概 {days(H_TIER1)}，B、C、D 三版加起来大概 {days(3 * H_TIER1)}。"
             "如果卡比较紧，可以先跳过 B，直接做 C 和 D。")

# ---------------------------------------------------------------- 7 实验结果 (这周的结果 = 数据盘点)
t = table(S[6])
set_rows(t, 5, row_h=0.5)
for c, w in zip(t.columns, (1.85, 2.35, 1.9, 5.73)):
    c.width = Inches(w)
next(x for x in S[6].shapes if x.has_table).top = Inches(2.0)  # 6 行, 往上挪一点免得压到下面的总结句
for j, lines in enumerate([("数据", "Data"), ("同类论文", "Similar papers"), ("我们之前用的", "What we used"),
                           ("服务器上现在有（主要来源）", "On server now (main sources)")]):
    fill(t.cell(0, j).text_frame, list(lines))
fill_table(t, [
    [("预训练", "Pretraining"), ("2 亿–1,290 亿 token", "0.2B–129B tokens"),
     ("1,937 万 token", "19M tokens"),
     (f"约 {yi(CPT_ALL)}：指南、MMedC、华佗百科、BAAI 网页", f"~{en_m(CPT_ALL)}: guidelines, MMedC, Huatuo, BAAI web")],
    [("看图对齐", "Image–text"), ("60 万–2,500 万对", "0.6M–25M pairs"),
     ("0", "none"), ("0；PubMedVision 65 万对（要共享盘）", "0; PubMedVision 647K (needs shared disk)")],
    [("看图问答", "Visual Q&A"), ("6 万–1,000 万条", "60K–10M items"),
     (f"{wan(SFT_IMG)}", f"{SFT_IMG / 1e3:.1f}K"),
     (f"{wan(SFT_IMG)}；MIMIC-CXR 要我自己申请（1–2 周）", f"{SFT_IMG / 1e3:.1f}K; MIMIC-CXR needs my own access")],
    [("文字问答", "Text Q&A"), ("14 万–396 万条", "142K–3.96M items"),
     (f"{wan(SFT_TEXT_NOW)}", f"{SFT_TEXT_NOW / 1e3:.1f}K"),
     (f"{wan(N_DIALOG + N_KG)}：华佗、DISC、ChatMed 等", f"{en_k(N_DIALOG + N_KG)}: Huatuo, DISC, ChatMed, etc.")],
    [("带解析考题", "Exam + notes"), ("3 万–18 万条", "33K–183K items"),
     (f"{wan(STAGE3_NOW)}", f"{STAGE3_NOW / 1e3:.0f}K"),
     (f"{wan(N_EXAM)}：MedMCQA、CMExam 等", f"{en_k(N_EXAM)}: MedMCQA, CMExam, etc.")],
])
fill(shape(S[6], "takeaway").text_frame, [
    "文字数据够了，跟论文同一个量级；缺的是看图的数据：要么用共享盘下公开的，要么我自己申请 MIMIC",
    "Text data is enough now; image data is the gap: shared disk for public sets, or my own MIMIC access",
])
NOTES.append("这周没有训练，所以这页的结果是一张数据盘点表。左边是同类论文用多少，中间是我们之前用多少，右边是服务器上现在有多少，以及主要是哪些数据集。"
             f"第一行，文字预训练：论文 2 亿到 1,290 亿 token，我们从 1,937 万涨到了大概 {yi(CPT_ALL)}。"
             "主要来源是临床指南、MMedC 中文语料、华佗百科问答，还有北京智源 BAAI 整理的中文医学网页，最大的一块就是它。"
             f"文字问答和对话：论文 14 万到 396 万条，我们从 {wan(SFT_TEXT_NOW)}涨到 {wan(N_DIALOG + N_KG)}，像华佗、DISC、ChatMed、UltraMedical 这些。"
             f"带解析的考题：从 {wan(STAGE3_NOW)}涨到 {wan(N_EXAM)}，像 MedMCQA、CMExam。"
             "所以文字这边已经够了。"
             f"真正缺的是看图的数据。看图对齐我们是 0，论文要 60 万到 2,500 万对；看图问答我们只有 {wan(SFT_IMG)}。"
             "办法有两个：一是公开的 PubMedVision，有 65 万对，但要放共享盘；"
             "二是 MIMIC 胸片，Rafi 说要我自己申请，上一个网课再签协议，大概 1 到 2 个星期。")

# ---------------------------------------------------------------- 8 预期成果与阶段结论
boxes(S[7], [
    ["数据不缺了：大多是 Apache / MIT 许可",
     "Enough data, mostly Apache / MIT licensed"],
    [f"缺卡和硬盘：盘只剩约 17 GB",
     "Short on GPUs and disk: ~17 GB left",
     f"50 万条微调训一轮要 {days(500_000 / SFT_PER_H)}"],
    [f"先小后大：先用 {yi(TIER1)} token 试三招",
     f"Small first: try ~{en_m(TIER1)} tokens, then scale"],
], [
    "所以下周不用等下载，直接拿服务器上现成的语料开始试",
    "So next week we start with data already on the server, no waiting",
])
for i in range(3):
    place(S[7], f"label-{i}", w=2.25)
    place(S[7], f"body-{i}", x=3.05, w=5.2)
pic(S[7], "b8", 8.4, 2.08, 4.18, 3.88)
NOTES.append("阶段结论就三句话。"
             "第一，数据不缺了。文字和问答都够，而且大部分是 Apache 或 MIT 许可，以后放到平台上也没问题。"
             f"第二，现在缺的是显卡和硬盘。训练机的系统盘下完这批数据只剩大概 17 GB；微调如果用 50 万条，训一轮就要 {days(500_000 / SFT_PER_H)}。"
             "就像图里，书一箱一箱排着队，但机器只有一台，盘也快满了。"
             f"第三，所以先小后大：先用服务器上现成的 {yi(TIER1)} token 试这三招，有用了再上大数据和图片。"
             "这样下周不用等任何下载，直接就能开始。")

# ---------------------------------------------------------------- 9 时间安排
fill_table(table(S[8]), [
    [("第12周", "W12"), ("讲微调是什么、什么影响结果", "Fine-tuning talk"),
     ("专题汇报 PPT", "Talk slides"), ("完成", "Done")],
    [("第13周", "W13"), ("查论文、下数据", "Data survey; download"),
     ("调研 PDF；数据盘点表", "Survey PDF; data table"), ("完成", "Done")],
    [("第14周", "W14"), ("重切语料、去重；训 C", "Re-chunk, dedup; train C"),
     ("C 和 A 比", "C vs A"), ("等约卡", "Need GPUs")],
    [("第15–16周", "W15–16"), ("训 D（加问答）；加看图数据", "Train D; add image data"),
     ("D 和 C、A 比", "D vs C, A"), ("等数据和硬盘", "Need data / disk")],
])
fill(shape(S[8], "takeaway").text_frame, [
    f"下周承诺：语料按段落重新切、去重；约到卡就训 C（预训练约 {days(H_TIER1)} + 微调约 {days(SFT_NOW * 3 / SFT_PER_H)}）",
    f"Next week: re-chunk and dedup; train C once GPUs are booked (~{H_TIER1 / 24:.1f} + {SFT_NOW * 3 / SFT_PER_H / 24:.1f} days)",
])
NOTES.append("时间安排。第 12 周讲了微调；这周，第 13 周，查完了论文，数据也下到了服务器上。"
             f"下周，第 14 周，先把现成的语料按段落重新切好、把重复的去掉，约到卡就训 C，预训练大概 {days(H_TIER1)}，后面微调再加大概 {days(SFT_NOW * 3 / SFT_PER_H)}。"
             "第 15、16 周训 D，看加问答有没有用；同时把看图的数据加进来，这个要等共享盘或者 MIMIC 的申请下来。")

# ---------------------------------------------------------------- 10 讨论与决策
boxes(S[9], [
    ["① 预训练要读多少？3 亿 token 约 2 天，10 亿约 1 周",
     "How much to pretrain? 0.3B tokens ≈ 2 days, 1B ≈ 1 week",
     "② 看图的数据能不能放共享盘（还剩约 876 GB）？",
     "May I put image data on the shared disk (~876 GB free)?"],
    ["③ MIMIC：共享盘上那份能用吗？还是我自己申请（1–2 周）？",
     "MIMIC: may I use the shared-disk copy, or apply myself (1–2 weeks)?",
     "④ 能不能多借几张卡？⑤ 只能研究用（CC BY-NC）的数据要不要避开？",
     "More GPUs? Avoid research-only (CC BY-NC) data?"],
    ["会议决策：（会后填写）", "Decision: (to fill after the meeting)", "执行事项：（会后填写） / Action: (after the meeting)"],
], [
    "每周材料：汇报 PPT、调研 PDF、代码（GitHub AugustLoo/MedLoRA）",
    "Weekly package: slides, data survey PDF, code (GitHub AugustLoo/MedLoRA)",
])
NOTES.append("最后有五件事想请老师定一下。"
             "第一，预训练要读多少：3 亿 token 大概 2 天，10 亿大概 1 个星期。"
             "第二，看图的数据很大，训练机的系统盘放不下，能不能放共享盘，共享盘现在还剩大概 876 GB。"
             "第三，MIMIC 胸片：共享盘上好像已经有一份，我能不能直接用？如果不行，我就自己去申请，大概要 1 到 2 个星期。"
             "第四，能不能多借几张卡，三招全部试完大概要两三个星期的卡。"
             "第五，有些数据是只能研究用的，就是 CC BY-NC 许可。如果以后模型要放到平台上，这些要不要避开。"
             "我就讲到这里，谢谢老师。")

for slide, note in zip(S, NOTES):
    slide.notes_slide.notes_text_frame.text = note

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(str(OUT))
TITLES = ["封面", "本周进展", "核心挑战与研究问题", "现有文献与研究空白", "拟议方法与独特贡献",
          "实验计划", "实验结果", "预期成果与阶段结论", "时间安排", "讨论与决策"]
script = ["# 第 13 周汇报讲稿（2026-12-17）", "", "和 PPT 备注一样；每页一段，照着说就行。", ""]
for i, (title, note) in enumerate(zip(TITLES, NOTES), start=1):
    script += [f"## {i}. {title}", "", note, ""]
OUT.with_name("Topic6_WeeklyReport13_Script.md").write_text("\n".join(script), encoding="utf-8")
print("written", OUT, "| CPT", f"{CPT_ALL / 1e6:.0f}M", "tier1", f"{TIER1 / 1e6:.0f}M",
      "| SFT dialog", N_DIALOG, "kg", N_KG, "exam", N_EXAM)
