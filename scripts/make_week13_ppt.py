"""第 13 周周进展汇报 PPT (课题组统一模板): docs/weekly/week13/Topic6_WeeklyReport13.pptx
内容 = 12-10 导师说的「语料太少」: 同类论文用了多少数据、我们能拿到多少、下一轮怎么训。
做法同 make_week11_ppt.py: 只往模板原有的文本框 / 表格里填字, 每格「中文一行 + 英文一行」。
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
H_SFT30 = 300_000 / SFT_PER_H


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
    f"本周核心进展：查清同类论文用了多少数据；主机上已备好约 {yi(CPT_ALL)} token 预训练语料、{wan(N_SFT_ALL)}条微调数据",
    f"Main update: data scale of similar papers surveyed; ~{en_m(CPT_ALL)} pretraining tokens and {en_k(N_SFT_ALL)} SFT items now on the server",
])
NOTES.append("老师好。上周老师说增量预训练没有稳定提升，可能有三个原因，其中一个是语料太少。"
             "这周主要做了这一件事：先查清楚同类论文到底用了多少数据，再看我们能拿到多少，然后把能下的先下到服务器上。"
             f"结论是：现在主机上已经有大约 {yi(CPT_ALL)} token 的预训练语料、{wan(N_SFT_ALL)}条微调数据，"
             "数据本身已经不是瓶颈，瓶颈变成了显卡时间和硬盘。")

# ---------------------------------------------------------------- 2 本周进展 (上周的承诺)
fill_table(table(S[1]), [
    [("预训练语料要大很多", "Much larger pretraining corpus"),
     ("完成：查了 16 篇论文并下载", "Done: survey + download"),
     (f"同类 2 亿–1,290 亿 token；我们现有约 {yi(CPT_ALL)}", f"Peers 0.2B–129B tokens; we now have ~{CPT_ALL / 1e9:.1f}B")],
    [("微调数据找 Rafi、Redoan 要", "Ask Rafi / Redoan for SFT data"),
     ("已发消息，等回复", "Messages sent, waiting"),
     (f"公开文字问答 {wan(N_SFT_ALL)}条已在主机", f"{en_k(N_SFT_ALL)} public text QA items on server")],
    [("毕设表 1–3", "Thesis Tables 1–3"),
     ("完成：12-11 前交导师", "Done: submitted before Dec 11"),
     ("双方已签字", "Signed by both")],
])
fill(shape(S[1], "takeaway").text_frame, [
    "没做：还没开训（等用卡）；图文大数据（PubMedVision 约 60 GB）要放共享盘，等老师同意",
    "Not done: no training yet (GPUs); image–text data (~60 GB) needs the shared disk, pending approval",
])
NOTES.append("上周说了两件事。第一，预训练语料要大很多：这周查了 16 篇同类论文，纯文字的医学模型预训练大多用 2 亿到 1,290 亿 token，"
             f"我们之前只有 1,937 万。现在主机上已经有大约 {yi(CPT_ALL)}。"
             f"第二，微调数据找 Rafi 和 Redoan 要：消息已经发了，在等回复；同时公开的文字问答先下了，一共 {wan(N_SFT_ALL)}条。"
             "另外毕设表 1 到 3 已经在 12 月 11 日前交了。"
             "还没做的：还没开训，要等用卡；看图的大数据集，比如 PubMedVision 大概 60 GB，系统盘放不下，要放共享盘，想先问老师可不可以。")

# ---------------------------------------------------------------- 3 核心挑战与研究问题 (导师说的三个原因)
for i, lab in enumerate([("原因①", "Cause 1"), ("原因②", "Cause 2"), ("原因③", "Cause 3")]):
    fill(shape(S[2], f"label-{i}").text_frame, list(lab))
boxes(S[2], [
    ["学到了知识但不会用来答题：预训练语料没有问答形式",
     "Knowledge learned but not used: no QA format in pretraining"],
    ["按 1,000 token 硬切，把上下文切断，半句话也拿去训",
     "Hard 1,000-token chunks cut the context mid-sentence"],
    [f"语料太少：1,937 万 token，同类论文多是几亿到几百亿",
     "Too little data: 19M tokens vs hundreds of millions to tens of billions",
     "本周先解决这一条，同时找到了①②的做法"],
], [
    "三个原因要一起改：只加量不改切法和形式，提升可能还是很小（见下页 Hippocrates）",
    "Fix all three together: more data alone may still give little gain (see Hippocrates, next slide)",
])
NOTES.append("这是上周老师说的三个原因。第一，模型学到了知识但不会用来答题，因为预训练语料都是一整段文字，没有问答形式。"
             "第二，我们按 1,000 个 token 硬切，经常把一句话切成两半，上下文就断了。"
             "第三，语料太少，只有 1,937 万 token。"
             "这周先解决第三条，同时也找到了第一、第二条在论文里是怎么做的。三条最好一起改，下一页会讲为什么。")

# ---------------------------------------------------------------- 4 文献 (三个原因各自的出处)
fill_table(table(S[3]), [
    [("Meditron / MMedLM", "Chen et al. 2023; Qiu et al. 2024"),
     ("预训练 481 / 255 亿 token → ③", "48.1B / 25.5B tokens → cause 3"),
     ("全参数、大算力；没讲 LoRA 怎么配", "Full-parameter; no LoRA recipe")],
    [("HuatuoGPT-II / AdaptLLM", "Chen 2023; Cheng, ICLR 2024"),
     ("预训练语料改成问答形式 → ①", "Turn corpus into QA → cause 1"),
     ("要大模型改写，成本高", "Needs LLM rewriting; costly")],
    [("Fewer Truncations", "Ding et al., ICML 2024"),
     ("按文档装箱，不硬切 → ②", "Pack documents → cause 2"),
     ("通用领域，没测医学和 LoRA", "General domain; no medical / LoRA")],
])
fill(shape(S[3], "takeaway").text_frame, [
    "Hippocrates 也用 LoRA 训了约 3 亿 token，平均分只从 34.0 到 34.4：光加量不够",
    "Hippocrates also used LoRA on ~0.3B tokens: average only 34.0 → 34.4, so more data alone is not enough",
])
NOTES.append("每个原因都有论文对应。语料多少：Meditron 用了 481 亿 token，MMedLM 用了 255 亿，但它们是全参数训练、算力很大，没讲 LoRA 该怎么配。"
             "问答形式：HuatuoGPT-II 把 525 万篇文档全部改写成问答再训；AdaptLLM 发现只用原文训会让模型更不会答题，就在每篇后面加阅读理解题。"
             "切法：Fewer Truncations 按整篇文档装箱，不在中间硬切，阅读理解相对提升 4.7%，幻觉最多少 58%。"
             "还有一篇很像我们的：Hippocrates 也是用 LoRA 训了大约 3 亿 token，平均分只从 34.0 到 34.4，所以只加量很可能不够，要和另外两条一起改。")

# ---------------------------------------------------------------- 5 方法 (下一轮怎么训)
boxes(S[4], [
    [f"加量：主机现成约 {yi(TIER1)} token（指南、MMedC 中文、教材）+ 新下",
     f"More data: ~{en_m(TIER1)} tokens on server + new downloads"],
    ["改切法：按段落 / 整篇装进 4,096 token，不在句子中间切",
     "Chunking: pack whole paragraphs, never cut mid-sentence"],
    [f"加问答形式：百科问答 {wan(rec(*QA_CPT))}条等问答语料混进预训练",
     f"Add QA format: {en_k(rec(*QA_CPT))} encyclopedia QA items mixed into pretraining"],
], [
    "每次只改一样，都和原来的 1,937 万 token 版本比；微调数据和考卷不变",
    "Change one thing at a time vs the 19M-token run; SFT data and test sets unchanged",
])
NOTES.append("下一轮打算这样训，三条对应三个原因。"
             f"一，加量：主机上本来就有大约 {yi(TIER1)} token 干净的文本，就是临床指南全量、MMedC 中文小规模语料和原来的教材，之前只用了一小部分，不用再下载。"
             "二，改切法：不再按 1,000 token 硬切，改成按段落或整篇装进 4,096 token 的窗口，不在句子中间切。"
             f"三，加问答形式：把华佗百科问答这类本来就是问答形式的语料，{wan(rec(*QA_CPT))}条，混进预训练。"
             "每次只改一样，都和原来 1,937 万 token 的版本比，微调数据和考卷不变，这样才知道是哪一条起作用。")

# ---------------------------------------------------------------- 6 实验计划
fill_table(table(S[5]), [
    [("问题与对比", "Question / comparison"),
     ("加量、改切法、加问答形式，各自让答题变好多少", "How much does each of the three changes help?")],
    [("数据与划分", "Data / split"),
     (f"预训练约 {yi(TIER1)} token；微调沿用 2.8 万条；考卷同第 12 周", f"~{en_m(TIER1)} tokens; same 28K SFT; same test sets as week 12")],
    [("指标与控制变量", "Metrics / controls"),
     ("各考卷正确率，三步训完再测；种子、步数设置不变", "Accuracy after all 3 stages; same seeds and settings")],
    [("消融与成功标准", "Ablation / criterion"),
     ("A 原版 → B 加量 → C 改切法 → D 加问答；比 A 稳定高才算有效", "A → B more data → C chunking → D QA; must beat A reliably")],
])
fill(shape(S[5], "takeaway").text_frame, [
    f"用卡估算（4 卡实测）：{yi(TIER1)} token 预训练 1 轮约 {days(H_TIER1)}，B、C、D 三个共约 {days(3 * H_TIER1)}",
    f"GPU estimate (4 cards): ~{H_TIER1 / 24:.1f} days per ~{en_m(TIER1)}-token run; B, C, D ≈ {3 * H_TIER1 / 24:.0f} days",
])
NOTES.append("实验这样排：A 是原来的版本；B 只加量，还是硬切；C 在 B 上改成按段落切；D 在 C 上再加问答形式的语料。"
             "每个都要接着做完微调和第③步，再用第 12 周同样的考卷测，比 A 稳定高才算有效。"
             f"时间按实测速度算：4 张卡训 {yi(TIER1)} token 一轮大约 {days(H_TIER1)}，B、C、D 三个加起来大约 {days(3 * H_TIER1)}，"
             "如果卡紧，可以先跳过 B，直接做 C 和 D。")

# ---------------------------------------------------------------- 7 实验结果 (这周的结果 = 数据盘点)
t = table(S[6])
set_rows(t, 5, row_h=0.5)
for j, lines in enumerate([("数据", "Data"), ("同类论文", "Similar papers"), ("我们之前用的", "What we used"), ("主机上现有", "On server now")]):
    fill(t.cell(0, j).text_frame, list(lines))
fill_table(t, [
    [("预训练（文字）", "Pretraining text"), ("2 亿–1,290 亿 token", "0.2B–129B tokens"),
     ("1,937 万 token", "19M tokens"), (f"约 {yi(CPT_ALL)} token", f"~{CPT_ALL / 1e9:.1f}B tokens")],
    [("看图对齐（图 + 说明）", "Image–text alignment"), ("60 万–2,500 万对", "0.6M–25M pairs"),
     ("0", "none"), ("PubMedVision 65 万（要共享盘）", "PubMedVision 647K (shared disk)")],
    [("看图微调（图 + 问答）", "Visual instruction"), ("6 万–1,000 万条", "60K–10M items"),
     (f"{wan(SFT_IMG)}", f"{SFT_IMG / 1e3:.1f}K"), ("等 Rafi；公开的要共享盘", "Rafi's data; public needs disk")],
    [("文字问答 / 对话微调", "Text QA / dialogue SFT"), ("14 万–396 万条", "142K–3.96M items"),
     (f"{wan(SFT_TEXT_NOW)}", f"{SFT_TEXT_NOW / 1e3:.1f}K"), (f"{wan(N_DIALOG + N_KG)}", en_k(N_DIALOG + N_KG))],
    [("带解析的考题（第③步）", "Explained exam questions"), ("3 万–18 万条", "33K–183K items"),
     (f"{wan(STAGE3_NOW)}", f"{STAGE3_NOW / 1e3:.0f}K"), (f"{wan(N_EXAM)}", en_k(N_EXAM))],
])
fill(shape(S[6], "takeaway").text_frame, [
    "文字数据已经够同类论文的量级；差的是看图数据：要共享盘放公开图文，或等 Rafi 的平台数据",
    "Text data now matches peers; the gap is image data: needs the shared disk or Rafi's platform data",
])
NOTES.append("这周没有训练，所以结果是一张数据盘点表：左边是同类论文，中间是我们之前用的，右边是现在主机上有的。"
             f"文字预训练，论文 2 亿到 1,290 亿 token，我们从 1,937 万变成了大约 {yi(CPT_ALL)}。"
             f"文字问答和对话，论文 14 万到 396 万条，我们从 {wan(SFT_TEXT_NOW)}变成 {wan(N_DIALOG + N_KG)}；"
             f"带解析的考题从 {wan(STAGE3_NOW)}变成 {wan(N_EXAM)}。所以文字这边已经到了同类论文的量级。"
             f"差的是看图的数据：看图对齐我们是 0，论文 60 万到 2,500 万对；看图问答我们只有 {wan(SFT_IMG)}。"
             "公开的 PubMedVision 有 65 万对，但要放共享盘；或者等 Rafi 平台上的数据。")

# ---------------------------------------------------------------- 8 预期成果与阶段结论
boxes(S[7], [
    ["数据不是瓶颈：文字语料和问答都够了，大多是 Apache / MIT 许可",
     "Data is not the bottleneck: enough text, mostly Apache / MIT licensed"],
    [f"瓶颈是卡和硬盘：系统盘只剩约 19 GB；50 万条微调 1 轮约 {days(500_000 / SFT_PER_H)}",
     f"Bottleneck is GPUs and disk: ~19 GB free; 500K SFT items ≈ {500_000 / SFT_PER_H / 24:.1f} days"],
    [f"先小后大：先在 {yi(TIER1)} token 上验证三条改法，有效再上图文和平台数据",
     f"Small first: test the fixes on ~{en_m(TIER1)} tokens, then scale to image data"],
], [
    "所以：下周先用现成语料验证「加量 + 改切法 + 问答形式」，不用等任何下载",
    "So: next week, test the three fixes on data already on the server, without waiting for downloads",
])
NOTES.append("阶段结论三句话。第一，数据不是瓶颈，文字语料和问答都够了，而且大多是 Apache 或 MIT 许可，以后放到平台上也没问题。"
             f"第二，瓶颈是卡和硬盘：训练机系统盘只剩大约 19 GB（下完这批之后）；微调 50 万条训一轮大约要 {days(500_000 / SFT_PER_H)}。"
             f"第三，所以先小后大：先在 {yi(TIER1)} token 上验证三条改法有没有用，有用再上图文和平台的大数据。")

# ---------------------------------------------------------------- 9 时间安排
fill_table(table(S[8]), [
    [("第12周", "W12"), ("讲微调是什么、什么影响结果", "Fine-tuning talk"),
     ("专题汇报 PPT", "Talk slides"), ("完成", "Done")],
    [("第13周", "W13"), ("调研数据；下载公开语料", "Data survey; download"),
     ("调研 PDF；主机数据盘点", "Survey PDF; server inventory"), ("完成", "Done")],
    [("第14周", "W14"), ("重切语料；训 C（改切法）", "Re-chunk; train C"),
     ("C 对比 A", "C vs A"), ("待约卡", "Need GPUs")],
    [("第15–16周", "W15–16"), ("训 D；加图文和平台数据", "Train D; add image data"),
     ("D 对比 C、A；大数据上重做", "D vs C, A; redo at scale"), ("等数据 / 硬盘", "Need data / disk")],
])
fill(shape(S[8], "takeaway").text_frame, [
    f"下周承诺：语料按段落重切并去重；约到卡就训 C（预训练约 {days(H_TIER1)} + 微调约 {days(SFT_NOW * 3 / SFT_PER_H)}）",
    f"Next week: re-chunk and dedup; train C once GPUs are booked (~{H_TIER1 / 24:.1f} + {SFT_NOW * 3 / SFT_PER_H / 24:.1f} days)",
])
NOTES.append("时间安排。第 12 周讲了微调；这周做完了数据调研，语料也下到了主机上。"
             f"下周先把现成语料按段落重新切好、去重，约到卡就训 C，预训练大约 {days(H_TIER1)}，后面微调再加大约 {days(SFT_NOW * 3 / SFT_PER_H)}。"
             "第 15、16 周训 D，看问答形式有没有用，再加图文和 Rafi、Redoan 平台的数据，在大数据上重做三步。")

# ---------------------------------------------------------------- 10 讨论与决策
boxes(S[9], [
    ["① 预训练目标定多大？3 亿 token 约 2 天，10 亿约 1 周",
     "Target size? 0.3B tokens ≈ 2 days, 1B ≈ 1 week",
     "② 能不能用共享盘（剩约 968 GB）放图文数据？上面的 MIMIC 能不能用？",
     "Shared disk (~968 GB free) for image data? May we use its MIMIC copy?"],
    ["③ 能不能多借几张卡？④ 只许研究用（CC BY-NC）的数据要不要避开？",
     "More GPUs? Avoid non-commercial (CC BY-NC) data?"],
    ["会议决策：（会后填写）", "Decision: (to fill after the meeting)", "执行事项：（会后填写） / Action: (after the meeting)"],
], [
    "每周材料：汇报 PPT、调研 PDF、代码（GitHub AugustLoo/MedLoRA）",
    "Weekly package: slides, data survey PDF, code (GitHub AugustLoo/MedLoRA)",
])
NOTES.append("最后想请老师定四件事。"
             "第一，预训练目标定多大：3 亿 token 大约 2 天，10 亿大约 1 周。"
             "第二，看图的数据大，训练机系统盘放不下，能不能用共享盘，现在还剩大约 968 GB；共享盘上已经有一份 MIMIC 胸片，能不能用。"
             "第三，能不能多借几张卡，三条改法全部做完大约要 2 到 3 周卡时。"
             "第四，有些数据只许研究用，是 CC BY-NC 许可，以后模型要放到平台上的话，这些要不要避开。")

for slide, note in zip(S, NOTES):
    slide.notes_slide.notes_text_frame.text = note

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(str(OUT))
TITLES = ["封面", "本周进展", "核心挑战与研究问题", "现有文献与研究空白", "拟议方法与独特贡献",
          "实验计划", "实验结果", "预期成果与阶段结论", "时间安排", "讨论与决策"]
script = ["# 第 13 周汇报讲稿（2026-12-17）", "", "与 PPT 备注相同；每页讲一段，大白话。", ""]
for i, (title, note) in enumerate(zip(TITLES, NOTES), start=1):
    script += [f"## {i}. {title}", "", note, ""]
OUT.with_name("Topic6_WeeklyReport13_Script.md").write_text("\n".join(script), encoding="utf-8")
print("written", OUT, "| CPT", f"{CPT_ALL / 1e6:.0f}M", "tier1", f"{TIER1 / 1e6:.0f}M",
      "| SFT dialog", N_DIALOG, "kg", N_KG, "exam", N_EXAM)
