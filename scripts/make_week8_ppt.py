"""第8周10篇文献阅读汇报准备稿: 使用统一10页模板, 中英对照, 不代填个人阅读完成状态。

用法: python scripts/make_week8_ppt.py <模板.pptx> [输出.pptx]
讲稿同时写到输出旁边; 周报只留本机。
"""
from pathlib import Path
import copy
import sys

from pptx import Presentation
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else ROOT / 'docs/weekly/week8/Topic6_WeeklyReport8_Literature_Draft.pptx'
LINKS = {
    'P01': 'https://arxiv.org/abs/2106.09685',
    'P02': 'https://aclanthology.org/2020.acl-main.740/',
    'P03': 'https://arxiv.org/abs/2306.00890',
    'P04': 'https://aclanthology.org/2024.emnlp-main.677/',
    'P05': 'https://www.nature.com/articles/s41467-025-58344-x',
    'P06': 'https://arxiv.org/abs/2402.04333',
    'P07': 'https://aclanthology.org/2020.emnlp-main.117/',
    'P08': 'https://aclanthology.org/2024.findings-emnlp.21/',
    'P09': 'https://aclanthology.org/2025.acl-long.1342/',
    'P10': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC10499844/',
}


def fill(frame, lines):
    paragraphs = list(frame.paragraphs)
    prototype = next((p for p in reversed(paragraphs) if p.runs), paragraphs[0])
    for paragraph in paragraphs[len(lines):]:
        paragraph._p.getparent().remove(paragraph._p)
    paragraphs = list(frame.paragraphs)
    while len(paragraphs) < len(lines):
        paragraphs[-1]._p.addnext(copy.deepcopy(prototype._p))
        paragraphs = list(frame.paragraphs)
    for paragraph, text in zip(frame.paragraphs, lines):
        runs = paragraph.runs
        if not runs:
            paragraph.add_run()
            runs = paragraph.runs
        runs[0].text = text
        for run in runs[1:]:
            run._r.getparent().remove(run._r)


def named(slide, name):
    return next(s for s in slide.shapes if s.name == name)


def pair(slide, name, zh, en):
    fill(named(slide, name).text_frame, [zh, en])


def title(slide, zh, en):
    fill(named(slide, 'title').text_frame, [zh])
    fill(named(slide, 'subtitle').text_frame, [en])


def grid(slide, headers, rows, font=14):
    table = next(s.table for s in slide.shapes if s.has_table)
    while len(table.rows) < len(rows) + 1:
        table._tbl.tr_lst[-1].addnext(copy.deepcopy(table._tbl.tr_lst[-1]))
    while len(table.rows) > len(rows) + 1:
        table._tbl.tr_lst[-1].getparent().remove(table._tbl.tr_lst[-1])
    height = 3.5 / (len(rows) + 1)
    for i, values in enumerate([headers] + rows):
        table.rows[i].height = Inches(height)
        for j, lines in enumerate(values):
            cell = table.cell(i, j)
            fill(cell.text_frame, lines)
            cell.margin_top = Inches(.025)
            cell.margin_bottom = Inches(.025)
            for paragraph in cell.text_frame.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(font)
                    for paper, url in LINKS.items():
                        if paper in run.text:
                            run.hyperlink.address = url


def boxes(slide, labels, bodies, takeaway):
    for i, (label, body) in enumerate(zip(labels, bodies)):
        fill(named(slide, f'label-{i}').text_frame, label)
        fill(named(slide, f'body-{i}').text_frame, body)
        for paragraph in named(slide, f'body-{i}').text_frame.paragraphs:
            for run in paragraph.runs:
                run.font.size = Pt(17)
    fill(named(slide, 'takeaway').text_frame, takeaway)


prs = Presentation(TEMPLATE)
slides = prs.slides
assert len(slides) == 10, '必须使用统一10页模板'
notes = []
headings = []


def heading(index, zh, en):
    title(slides[index], zh, en)
    headings.append(zh)


fill(named(slides[0], 'title').text_frame, ['10 篇文献：方法与创新性分析', 'Ten papers: methods and contributions'])
fill(named(slides[0], 'details').text_frame, [
    '医学多模态模型的参数高效增量预训练与指令微调',
    'Parameter-Efficient Adaptation of Medical Multimodal Models',
    '第 8 周 / Week 8    2026-11-05',
    '',
    '汇报准备稿：原文、机制、实验、局限与项目关联',
    'Preparation draft: sources, mechanisms, evidence and project relevance',
    '阅读进度与会议决策按实际情况更新 / Update reading status before presenting',
])
headings.append('封面')
notes.append('这份是下周文献汇报的准备稿，汇报前需要按实际阅读情况修改。目的不是把十个标题念一遍，而是说清楚论文为什么做、具体改了什么、靠什么实验支持，以及哪些想法能用到现有项目。详细原文和每篇的创新点、证据定位、局限与追问，放在配套精读笔记里。')

heading(1, '本次阅读任务', 'The literature study task')
grid(slides[1], [('任务', 'Task'), ('准备材料', 'Prepared material'), ('汇报前完成', 'Before presenting')], [
    [('10篇原始论文', '10 original papers'), ('全文链接与精读笔记', 'Full texts and study notes'), ('核对方法和主要实验', 'Check methods and evidence')],
    [('比较论文创新点', 'Compare contributions'), ('机制、对照与局限', 'Mechanisms, controls, limits'), ('每篇用自己的话复述', 'Explain each in plain words')],
    [('定位项目下一步', 'Position the next study'), ('候选方向与验证方案', 'Candidate ideas and controls'), ('请导师确定创新边界', 'Agree on scope with supervisor')],
], 15)
pair(slides[1], 'takeaway', '阅读材料已备 ≠ 已完成个人精读；不新增未经验证的实验结论', 'Prepared material does not mean completed reading; no new experimental claims')
notes.append('老师要求找十篇文献，深度理解自己在做什么。每篇都要能回答四件事：前人有什么不足，作者究竟改变了哪一步，实验怎样排除别的解释，这个办法在哪些条件下仍可能失败。阅读记录先不填完成，等自己能脱稿解释后再勾选。')

heading(2, '把文献对应到项目问题', 'Map the papers to the project questions')
boxes(slides[2], [('训练方法', 'Adaptation'), ('数据选择', 'Data selection'), ('回答可靠性', 'Answer reliability')], [
    ['P01–P05：LoRA、预训练、图文适配，分别改变什么？', 'P01–P05: what do LoRA, CPT and visual adaptation change?'],
    ['P06：为何挑这些训练样本，而不是随机多加数据？', 'P06: why select these examples instead of adding random data?'],
    ['P07–P10：答题正确、报告完整、临床事实正确有何区别？', 'P07–P10: distinguish QA accuracy, completeness and factuality.'],
], ['研究目标：减少胸片漏报，同时检查误报、矛盾和原有问答能力', 'Goal: reduce omission while checking false alarms, contradictions and QA retention'])
notes.append('这些论文围绕三个问题来读。第一，模型怎么适配医学：LoRA只是更新参数的方法，预训练和问答微调是不同学习任务。第二，数据怎么选：不能因为加了一批胸片后提高，就说选择方法有效。第三，结果怎么判：一个模型可能是非题回答有异常，却在描述里说正常，所以问答分数和描述质量必须分开检查。')

heading(3, 'P01–P05：训练与医学适配', 'P01–P05: training and medical adaptation')
grid(slides[3], [('论文', 'Paper'), ('具体贡献', 'Contribution'), ('项目边界', 'Project boundary')], [
    [('P01 LoRA', 'ICLR 2022'), ('低秩补丁替代全参更新', 'Low-rank weight updates'), ('参数比例不是最优性证明', 'Small does not mean optimal')],
    [("P02 Don't Stop Pretraining", 'ACL 2020'), ('领域与任务预训练对照', 'Compare DAPT and TAPT'), ('纯文字结果不等于图像收益', 'Text gains may not transfer')],
    [('P03 LLaVA-Med', 'NeurIPS 2023'), ('医学图文对齐与指令学习', 'Medical visual instruction tuning'), ('医学合成数据仍需核对', 'Synthetic data needs checking')],
    [('P04 Medical Adaptation', 'EMNLP 2024'), ('匹配基座、提示与不确定性', 'Matched bases, prompts and CIs'), ('零/少样本不同于本项目SFT', 'Prompting differs from our SFT')],
    [('P05 LLaVA-Rad', 'Nature Communications 2025'), ('胸片视觉编码与分阶段适配', 'CXR encoder and staged adaptation'), ('本项目视觉塔保持冻结', 'Our vision encoder is frozen')],
], 13)
pair(slides[3], 'takeaway', '预训练有没有用，取决于数据、训练范围和任务；不能脱离条件下结论', 'The value of pretraining depends on data, trainable modules and the evaluated task')
notes.append('前五篇建立训练主线。LoRA提出的是小矩阵更新，不是医学专属创新。Dont Stop Pretraining说明领域和任务预训练需要分别验证。LLaVA-Med把医学图文对齐和指令学习连起来。Medical Adaptation提醒，必须与对应原版公平比较，并考虑提示词和统计不确定性。LLaVA-Rad还训练了胸片领域视觉编码器，而本项目的视觉塔没有更新，不能直接照搬它的收益。注意它的2024预印本和2025期刊版题名不同。')

heading(4, 'P06：怎样证明选数据有用', 'P06: test whether data selection helps')
boxes(slides[4], [('论文机制', 'Mechanism'), ('不能直接照搬', 'Transfer limits'), ('待讨论的方向', 'Candidate direction')], [
    ['LESS：用梯度影响估计，挑选对目标任务更有用的数据', 'LESS uses gradient-based influence estimates for targeted selection.'],
    ['原论文以文本指令任务为主；不等于胸片图文分数', 'Text instruction selection is not an image–report alignment score.'],
    ['先定义错误类型，再比较等量随机与覆盖这些错误的选样', 'Define error types, then compare matched random and targeted samples.'],
], ['已有B3的对齐分数筛选无可测收益；新方向需解释具体增加了什么', 'B3 alignment filtering showed no measurable gain; a new study needs an explicit difference'])
notes.append('LESS重要的地方不是少量数据一定更好，而是它给出了数据对目标任务作用的估计办法。它用目标任务样本的梯度，估计训练样本的影响，再挑选数据。这个思路对本项目有启发，但原论文主要是文本指令，不能直接声称适用于胸片。项目早期已经做过对齐分数挑选五千对与随机五千对，没有可测收益。若提出新方案，必须说明是改变了异常覆盖、选择目标还是训练损失，并与等预算随机混训比较。')

heading(5, 'P07–P10：怎样判断回答质量', 'P07–P10: assess answer quality')
grid(slides[5], [('论文', 'Paper'), ('创新与限制', 'Contribution and limitation')], [
    [('P07 CheXbert', 'EMNLP 2020'), ('从报告抽取14类标签；不看图，不判整段医学正确性', 'Extracts 14 report labels; not image-based or full-report verification')],
    [('P08 GREEN', 'Findings EMNLP 2024'), ('报告对比中解释临床错误；仍受参考报告与裁判限制', 'Explains report errors; depends on references and the evaluator')],
    [('P09 CheXalign', 'ACL 2025'), ('自动偏好反馈改善报告；警惕长度造成的奖励钻空子', 'Automatic preferences for reports; controls length-based reward exploitation')],
    [('P10 Evaluating progress', 'Patterns 2023'), ('用放射科专家核对指标；分数不等于临床可靠', 'Validates metrics against radiologists; scores are not clinical guarantees')],
], 14)
pair(slides[5], 'takeaway', 'CheXbert复核是评测，不会更新A/B/C；CheXalign才是另一种训练研究', 'CheXbert re-scoring does not train A/B/C; CheXalign studies an additional training method')
notes.append('这四篇帮助分清尺子和训练。CheXbert只读文字并输出标签，本项目用它复核已有描述，不会更新A、B、C。GREEN比较候选报告与参考报告，解释漏报、误报等错误，仍不是直接看图片判断。CheXalign进一步把自动评价用于偏好训练，属于新增训练方法，还专门研究了报告变长可能让奖励分数虚高的问题。最后一篇用放射科专家评价检验自动指标，提醒不能只凭词面相似或一个分数宣称模型可靠。')

heading(6, '候选验证方案：尚未执行', 'Candidate experiment: not yet performed')
grid(slides[6], [('对照组', 'Arm'), ('训练内容', 'Training data'), ('控制条件', 'Controls'), ('要回答的问题', 'Question')], [
    [('A', 'Existing baseline'), ('原八来源微调', 'Original 8-source SFT'), ('已训练的参照', 'Existing reference'), ('现在错在哪里？', 'What fails now?')],
    [('随机混训', 'Random mixing'), ('原数据＋随机报告', 'Original + random reports'), ('固定数量与预算', 'Fixed size and budget'), ('普通加数据有用吗？', 'Does adding reports help?')],
    [('目标选样混训', 'Targeted mixing'), ('原数据＋规则选报告', 'Original + selected reports'), ('匹配数量、长度、预算', 'Match size, length, budget'), ('选择方法有额外作用吗？', 'Does selection add value?')],
], 14)
pair(slides[6], 'takeaway', '规则先用训练/验证集确定；测试病人不参与选样或调参；再按可用预算讨论复验', 'Set rules on train/validation only; keep test patients untouched and plan replication by budget')
notes.append('这个方案只是讨论稿，没有开始新训练。第一组是已有A，第二组加随机报告，第三组用明确规则选相同数量的报告。第二和第三组还要匹配报告长度分布和训练预算，避免选样效果其实只是更多token或更长训练造成。选择规则和比例在训练、验证数据上定，不能用现在三千一百八十九张测试胸片反复挑规则。指标同时看漏报、误报、矛盾和原来的问答能力，不能只优化漏报一个数字。')

heading(7, '创新性：现有工作与待验证设想', 'Separate existing work from candidate contributions')
boxes(slides[7], [('已经有的方法', 'Established methods'), ('已有项目证据', 'Our current evidence'), ('还需回答', 'Open questions')], [
    ['LoRA、报告混训、异常均衡、偏好训练都不能直接称首次', 'LoRA, report mixing, balancing and preferences are established ideas.'],
    ['A/B两种子未见预训练稳定收益；胸片描述尚待复核', 'Two A/B SFT seeds show no stable CPT gain; CXR re-check pending.'],
    ['具体规则与最近论文差在哪？消融能否证明这个差异？', 'What differs from the closest paper, and which ablation isolates it?'],
], ['预期交付：10篇精读卡、机制对照、证据定位、一个经导师确认的研究问题', 'Deliverables: study cards, mechanism comparison, evidence locations and an agreed research question'])
notes.append('现在不能把换rank、换种子或者直接加胸片报告单独说成方法创新。已有实验能支持的贡献是受控的经验分析，特别是预训练、微调与可靠性之间的关系。B43沿用同一个第①步补丁，复验的是第②步随机性，不能说预训练本身已换两个种子。如果导师要求方法改进，还需把新方法与最近的论文逐项比较，明确到底改变选择函数、任务配比还是学习目标，并用消融证明。不能保证提出一个新名字就算创新，也不能预先保证实验一定提高。')

heading(8, '到11月5日前的阅读安排', 'Reading plan before November 5')
grid(slides[8], [('时间', 'When'), ('阅读重点', 'Reading focus'), ('可检查的产出', 'Checkable output'), ('状态', 'Status')], [
    [('10/30–10/31', 'Days 1–2'), ('P01–P03：训练主线', 'Training foundations'), ('画出训练流程与参数范围', 'Explain pipeline and weights'), ('计划', 'Planned')],
    [('11/01–11/02', 'Days 3–4'), ('P04–P06：对照与选样', 'Controls and selection'), ('对照一张原文实验表', 'Explain one original table'), ('计划', 'Planned')],
    [('11/03–11/04', 'Days 5–6'), ('P07–P10：可靠性评估', 'Reliability evaluation'), ('区分4种评价/训练作用', 'Distinguish tools and methods'), ('计划', 'Planned')],
    [('11/05会前', 'Before the meeting'), ('复述创新与研究问题', 'Rehearse contributions'), ('每篇1分钟＋重点3篇深讲', '1 min each; 3 in depth'), ('计划', 'Planned')],
], 14)
pair(slides[8], 'takeaway', '不以读完页数验收：每篇能说明机制、对照、局限和项目关联，才标记已读', 'Completion means explaining mechanism, controls, limits and relevance, not just page count')
notes.append('阅读顺序先把基础问题弄懂，再看怎么改进和怎么评价。前两天读LoRA、Dont Stop Pretraining和LLaVA-Med；中间两天读医学适配评估、LLaVA-Rad和LESS；最后两天读CheXbert、GREEN、CheXalign和指标验证。每篇至少能脱稿说明问题、具体改动、一个关键对照和一条局限，再标为完成。重点三篇可以选LLaVA-Med、LESS、CheXalign，用更长时间讲方法。')

heading(9, '请导师确认的研究范围', 'Research scope to agree with the supervisor')
boxes(slides[9], [('创新要求', 'Contribution scope'), ('下一步顺序', 'Next steps'), ('会后记录', 'Meeting follow-up')], [
    ['重点是受控实证贡献，还是必须提出新的选样/训练机制？', 'Is a controlled empirical study enough, or is a new mechanism required?'],
    ['先完成文献比较与CheXbert复核，再定方法、预算与新实验', 'Finish the literature comparison and re-check before new experiments.'],
    ['待会后填写：接受的方向、最近基线、成功标准与资源安排', 'After the meeting: direction, closest baseline, criteria and resources.'],
], ['材料：10篇原文、中文精读PDF、PPT准备稿和讲稿；最终方向仍待确认', 'Package: 10 full texts, study PDF, slide draft and script; final direction remains open'])
notes.append('这次请导师确认的是研究范围：现有受控实验与可靠性发现是否可以作为主要贡献，还是需要进一步提出数据选择或训练机制。如果需要新方法，先明确最近基线和可被反驳的假设，再估计训练预算。CheXbert复核还没有执行，需要容器共用方同意；新增训练也需要另约GPU。会议决定和个人阅读进度按实际情况记录，不提前填完成。')

for slide, note in zip(slides, notes):
    slide.notes_slide.notes_text_frame.text = note + '\n\n原文索引 / Sources:\n' + '\n'.join(f'{k}: {v}' for k,v in LINKS.items())
OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
text = ['# 第8周文献汇报讲稿（准备稿，2026-11-05）', '',
        '这是可修改的讲稿。个人阅读完成情况、候选方向与会议决定均需按实际情况更新。', '']
for i,(name,note) in enumerate(zip(headings,notes),1):
    text += [f'## {i}. {name}', '', note, '']
text += ['## 原文索引', ''] + [f'- {key}: {url}' for key,url in LINKS.items()]
OUT.with_name('Topic6_WeeklyReport8_Literature_Script.md').write_text('\n'.join(text), encoding='utf-8')
print('written', OUT)
