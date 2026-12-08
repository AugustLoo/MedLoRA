"""把「语料长什么样」这一页插进已有的第 12 周 PPT (保留 PPT 里手动改过的地方), 放在「增量预训练」之后, 后面页码顺延。

用法: python scripts/insert_week12_corpus_slide.py docs/weekly/week12/Topic6_Week12_FineTuning.pptx
页面代码就是 make_week12_ppt.py 里 BEGIN/END corpus slide 之间那段; 重新整份生成时它已经在里面, 不用再跑本脚本。
"""
import re
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches

PPTX = sys.argv[1]
src = (Path(__file__).parent / "make_week12_ppt.py").read_text(encoding="utf-8")
helpers = src[src.index("NAVY = "):src.index("prs = Presentation(SRC)")] + \
    src[src.index("def font("):src.index("# ---------------------------------------------------------------- 01 封面")]
block = src[src.index("# ---------------------------------------------------------------- 07b"):src.index("# ---------------------------------------------------------------- (END corpus slide)")]

prs = Presentation(PPTX)
titles = []
for sl in prs.slides:
    t = [sh.text_frame.text for sh in sl.shapes if sh.has_text_frame and sh.text_frame.text.strip()]
    titles.append(t[0] if t else "")
assert not any(t.startswith("语料长什么样") for t in titles), "已经插过了"
pos = next(i for i, t in enumerate(titles) if t.startswith("增量预训练")) + 1  # 新页的序号 (从 0 起)

head = src[:src.index("NAVY = ")]
ns = {}
exec(head.split("SRC, OUT")[0], ns)  # imports
exec(helpers, ns)
ns.update(prs=prs, BLANK=prs.slide_layouts[5], PAGE=[pos], IMG="")
exec(block, ns)

# 新页在最后, 挪到 pos
lst = prs.slides._sldIdLst
el = lst[-1]
lst.remove(el)
lst.insert(pos, el)

# 后面各页的页码 (右下角两位数字) 加一
for i, sl in enumerate(prs.slides):
    if i <= pos:
        continue
    for sh in sl.shapes:
        if sh.has_text_frame and re.fullmatch(r"\d\d", sh.text_frame.text.strip()) and sh.left > Inches(11.5) and sh.top > Inches(6.9):
            r = sh.text_frame.paragraphs[0].runs[0]
            r.text = f"{int(r.text) + 1:02d}"
prs.save(PPTX)
print("inserted at slide", pos + 1, "of", len(prs.slides))
