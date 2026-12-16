# AGENTS.md · 给代码助手的工作说明

这份文件写给在本仓库里干活的代码助手 (Codex 等)。人看的介绍在 [README.md](README.md)。
**动手之前先读完第 1 节「红线」。** 本机若有 `AGENTS.local.md` (不进 git, 写的是个人偏好、联系人和近期事务), 也先读它。
**每做完一件事都要更新本文件** (现状、待办、命令), 规则见第 6 节。

---

## 0. 项目一句话与现状 (2026-10-29)

- **课题**: 医学多模态模型的参数高效增量预训练与指令微调。也是作者 (LOO CHUN QIAN, 导师徐蕾) 的本科毕设。
- **主线模型**: Intern-S2-Preview (35B, 混合专家, 看图 + 文字), LoRA 微调。早期在 Qwen2.5-VL-3B 上做过同一套实验 (Kaggle / 单卡, `configs/`、`notebooks/`), 已结束。
- **主线实验**: 三步训练 ① 文字知识预训练 → ② 问答微调 → ③ 推理训练, 得到模型 A / B / C, 外加换种子 43 重训的 A43 / B43。全部训完、评完。
- **已确立的结论**: 分数主要来自第②步微调; 第①步预训练没有可测提升 (两个 SFT 种子都成立)。第③步推理训练只有单种子结果, 总体收益有限。
- **还没定的**: 成人胸片描述的漏报。换种子就能差约 4 点, 中文对话数据有没有影响要等 CheXbert 复核。
- **报告已同步** (2026-10-25): 英文报告 5.14 已补 A/B 两个 SFT 种子的分数与配对区间, 摘要、分析、局限和复现命令同步更新, PDF 已重出; B43 沿用种子 42 的第①步补丁, 还没有检验预训练本身换种子的影响。
- **周报已同步** (2026-10-25): 第 7 周 PPT 和讲稿已同步报告 v1.6 (37 页), 胸片结果明确标为关键词判断; CheXbert 复核按用户安排放到下周, 执行前仍需队友同意。周报只留本机。
- **人工试用说明已备** (2026-10-29): [docs/MODEL_TRIAL_GUIDE.pdf](docs/MODEL_TRIAL_GUIDE.pdf) 列出补丁位置、合并部署和 7 组双语试题。`gpu_window.sh` 新增 `STEPS=demo` 限时试用, 本机模拟检查通过; 尚未同步或执行服务器试用, 仍需借卡、借盘许可。
- **VS Code 容器连接已修复** (2026-10-29): 用远程 URI 避开 Git Bash 的路径转换, 已确认工作区和新 Bash 终端均在 `/workspace/chunqian`。仅核对图片目录和训练 JSON 存在, 未读取受控内容, 未启动训练或模型服务; 打开方法见 4.10。
- **文献阅读材料已备** (2026-10-31): 用户取消了 `docs/weekly/week8/` 那版 10 篇 (留在本机, 不再更新, 不作依据)。现在这版从 59 篇候选里选出 10 篇 CCF A 类会议论文, 每篇有中英对照阅读页和五步拆解 PDF, 已逐篇对照原文核对。个人精读仍待完成, 第五步的建议都未验证。材料只留本机, 重出命令见 4.11。
- **11-05 文献综述 PPT 已生成** (2026-11-03): 独立成稿、只放中文 (英文版用户待定), 19 页: 课题、已做的训练和现象、文献地图、其余七篇按用途压成两页 (诊断 4 篇 / 修复 3 篇, 只列创新点和怎么用, 各配原文小图)、星标三篇 (MMedPO / DEPO / PU-DPO) 每篇一页详讲 (原文图 + 问题 / 做法 / 创新 / 没解决的 / 参考价值)、横向对比、研究空白、按导师目标函数的拟议方法和偏好版备选、之前与之后对比、计划 (右栏只列第 1–2 周要训哪些模型, 不写卡号和时长)、user0 挖矿报告、问题页 (请教导师的四个问题)。附讲稿。只留本机, 重出见 4.11。
- **汇报改到下周, PPT 在重做** (2026-11-05): 用户要求更专业、更贴合导师文档。已做完深度检索 (6 个方向, 报告见 4.11); 已定结构为「文献综述 + 研究提案」两段式、视觉风格为白底学术会议风 (样张在 `docs/weekly/week9/样张/`), 另做一段 1–2 分钟无旁白动画短片嵌进 PPT。创新口径定为「一个能被推翻的发现 + 两个配套」。**成品已生成** (2026-11-05): `docs/weekly/week9/Topic6_Week9_ReviewProposal.pptx` 27 页 (15–17 分钟版: 正文 20 页 + 参考文献 2 页 + 附录 5 页备用; PPT 备注是短讲稿, 长版在 `_讲稿.md` 里标为「被问到再展开」, 短讲稿在 `docs/private/文献/talk.py`) + `_讲稿.md` + `Topic6_Week9_Teaser.mp4` (106 秒, 2026-11-08 起带中文旁白: edge-tts 男声云扬 `zh-CN-YunyangNeural`, 旁白稿用户已确认, 在 `docs/private/文献/narration.py`; 场景按旁白自动拉长; 无声版另存 `_silent.mp4`; 嵌在第 2 页, 标题改为「两分钟看懂」), 重出见 4.11; 第 8 周那版 PPT 保留不动。胸片 (2026-11-07) 已从自己画的示意图换成 Wikimedia Commons 上公开授权的真实胸片 (`File:Effusion.png`, James Heilman, MD, CC BY-SA 3.0, 右侧胸腔积液; 不是 CheXpert Plus 的图), 署名写在图角和来源行, 描述文字随之从「右侧少量胸腔积液」改为「右侧胸腔积液」。附录实验矩阵 (2026-11-09) 拆成上下两张表: 上为老师规划表 2 的 8 类 (方法对比含 SFT、简单回放、配对 SFT、相关偏好方法、新方法), 下为另加的 4 类审稿人对照 (R0–R2、能力保持、一致性基线、新方法消融)。另有短讲稿 PDF `docs/weekly/week9/Topic6_Week9_ReviewProposal_短讲稿.pdf` (2026-11-08, 用户要的, 只放 PPT 备注里的短版)。 **2026-11-16 用户要求去掉原第 13 页「哪些话能说、哪些不能说」** (另把用户在 WPS 里手动删掉的第 6 页「局限」框同步进脚本): `slides_review.py`、`talk.py`、`make_talk_pdf.py` 的 `QA_SLIDE`、讲解问答记录的页码都已改 (新版 26 页: 正文 19 页 + 参考文献 2 页 + 附录 5 页, 正文预计 13 分 29 秒), **2026-11-17 成品已重出 (老师改到 11-19 再汇报)**: 按用户在 WPS 里的删改, 去掉「问题」「参考文献（一）（二）」「之前做的 vs 之后要做的」4 页 (`slides_proposal.build` 不再调用 `questions` / `references`, 附录不再放 `before_after`); 「其余七篇（一）（二）」从附录挪到 PU-DPO 后面进正文并配短讲稿 (`talk.py`); 封面讲稿去掉「四个问题」, 计划页讲稿收尾改成「请老师指正」; 封面日期改 2026-11-19; 附录最后一页的复查时间更新为 11-17。现为 22 页 (正文 20 页 + 附录 2 页), 正文预计 14 分 59 秒; `check_deck.py` 通过, `pytest tests` 17 passed。短讲稿 PDF (27 页, 红字问答)、`_短讲稿_无问答.pdf`、Word 版都已按 22 页重出, 讲解问答记录页码和 `QA_SLIDE` 已同步。 **2026-11-18**: 用户要求「其余七篇」每篇用大白话讲在说什么, 两页讲稿改成「每篇做了什么 + 我们借什么」(正文预计 16 分 8 秒), 讲解问答记录加第 28 节 (七篇大白话表格, 放第 12 页下); PDF 和 Word 已用临时目录里的新版 PPT 重出 (29 页), **但 week9 里的 PPT 和 `_讲稿.md` 还是 11-17 版**: 用户在 WPS 里开着 PPT 写不进去, 关掉后跑 `python make_proposal_ppt.py && python check_deck.py <pptx>` 即可 。 **2026-11-18 第 2 页不放视频了** (用户要自己讲): 改成「一页看懂：问答对了，描述漏了」, 动画 6 个场景的最终画面 (由 `make_teaser.draw_scene` 现画, 存 `figs/teaser_<场景>.png`) 排成 3 × 2 分镜, 讲稿改成按六格讲 (`talk.py`, `EXTRA` 清空), 正文预计 15 分 52 秒; 动画 mp4 文件留在 week9 不删。同日 PPT (22 页, 无视频)、`_讲稿.md`、短讲稿 PDF (31 页)、无问答 PDF、Word 全部已重出, `check_deck.py` 通过。 **Word 版** (2026-11-16, 用户要自己改讲稿): `docs/weekly/week9/Topic6_Week9_ReviewProposal_短讲稿.docx`, 由 `docs/private/文献/make_talk_docx.py` 生成, 2026-11-17 已按 22 页版重出 (用户当时还没在 Word 里改过)。用户在 Word 里改的讲稿不会自动回到 PPT 备注, 要同步得把改过的文字抄回 `talk.py` 再重出; **重跑 `make_talk_docx.py` 会覆盖用户在 Word 里的修改, 重跑前先问**。 2026-11-15 起这份 PDF 带红字问答 (24 页): 每页下面用红字附上 `docs/weekly/week9/讲解问答记录.md` 里对应的问答 (用户逐页问过的解释, 共 27 节; 新问答继续追加到该 md, 再重跑 `make_talk_pdf.py`), 节到页的对应在 `make_talk_pdf.py` 的 `QA_SLIDE` (标题写了「第 N 页」的节自动对应)。
- **第 9 周汇报已讲完, 导师同意开工** (2026-11-19): 导师同意开始执行方案的第 1–2 周 (多种子复现 + 三个对照实验 + 数据审计); 第 1–2 周有效果的话, 毕设题目可以换成这个方向 (表 1–3 在 12-11 前交, 题目届时与导师确认)。讲稿脚本 `talk.py` 第 12–20 页已改成大白话, `slides_proposal.py` 第 16 页标题改为「先做三个对照实验：漏报是不是只因为格式或数据？」, **PPT 未重出** (本机那份是用户 11-19 在 WPS 里改过的版本, 重出前先问用户)。`docs/weekly/week9/Topic6_Week9_ReviewProposal_短讲稿.docx` 用户手改过、红字问答已删 (含红字的备份在同目录), **不要再跑 `make_talk_docx.py` 覆盖它**; 同名 `.md` 是从这份 Word 转出来的。
- **完整结果**: [results/README.md](results/README.md) (实验日志, 按时间往下记), [docs/report.md](docs/report.md) (英文报告, 第 5 节结果, 第 8 节复现命令)。

---

## 1. 红线 (违反任何一条都可能伤到别人或违反数据协议)

1. **仓库是公开的** (github.com/AugustLoo/MedLoRA)。不写密码、IP、密钥、token、个人联系方式。服务器凭据只在用户本机的 `~/.ssh/config` 里。
2. **CheXpert Plus 是受控数据** (签过 DUA)。
   - 报告原文、图片、逐题记录 (`chexpert_*_preds.jsonl`、`chexbert_*_labels.jsonl`) 只能留在服务器上: 不打印到终端, 不拷回本机, 不发到任何网络服务。
   - 只有汇总文件 `chexpert_<tag>.json`、`chexbert_<tag>.json` 可以带回本机。它们只有比例和计数。
3. **0-3 号卡平时是同学世龙的推理服务在用** (端口 23333, 目录 `/home/ubuntu/Large-Model-Service-Interns2`, 对我们只读)。
   - 要用卡, 必须先由用户征得他同意, 并约好还卡的时间。
   - 停服务一律用 `scripts/server/gpu_window.sh`: 到点自动停、退出时自动恢复。
   - 不要手动 `stop_server.sh` 之后就走开。
4. **2026-11-23 起改用 4-7 号卡, 不碰 0-3。** 0-3 号世龙要跑导师的新任务; 4-7 号是用户向苏同学借的 (他给了 `gpu47` 账号, 那个账号只能密码登录、进去是另一个空容器, 所以用户跟他说明后仍用 ubuntu 账号, 只是卡限定 4-7)。所有脚本前面加 `GPUS=4,5,6,7`; 不用停世龙的服务。此前 (到 11-20) 的规矩是只用 0-3。容器里看到的卡是主机的 6、7 号, 不能用, 容器里只用 CPU。
5. **容器 (user0) 是和队友共用的账号。**
   - tmux 一律加私有 socket: `tmux -L chunqian ...`。
   - 不要 `pkill -f`、`killall`, 只按 PID 杀自己的进程。
   - 不改 `~/.bashrc`, 不 `conda init`。
   - 容器 CPU 也是共用的: 跑 CheXbert 这类长时间 CPU 任务之前, 先让用户问队友。
6. **删服务器上的任何文件之前先问用户。** 没有回收站。例外: 本仓库脚本自己产生、按设计用完即删的合并模型 (`merged/<tag>`)。
7. **主机系统盘只剩约 45 GB。** 合并一个 35B 模型要约 75 GB。
   - 临时借用 `/home/share` 要先由用户问管理员 (苏学长)。
   - 2026-10-24 同意过一次, 用完已还原, 每次都要重新问。
8. **周报 (`docs/weekly/`) 只留本机**, 已在 `.gitignore` 里, 不要强行 `git add -f`。
9. **`results/` 里已有的快照不改。** 新结果写成新文件 `<名字>_<日期>.json`, 旧文件是报告里数字的出处。

---

## 2. 三台机器

| 机器 | 怎么进 | 我们的目录 | 用途 |
|---|---|---|---|
| 本机 (Windows 11, RTX 3050 4 GB) | — | `C:\Users\Y4\fyp\Topic 6\MedLoRA` (本仓库, git) | 写代码、汇总结果、出报告 / PPT。**不能训练 35B** |
| 5090 主机 (8 × RTX 5090 32 GB, 账号 `ubuntu`) | `ssh 5090` | `/home/ubuntu/chunqian/` | 35B 训练、合并、起服务、评测 |
| user0 容器 (同一台机器里的 Docker) | `ssh gpu-user0` | `/workspace/chunqian/` | CheXpert Plus 数据只在这里; CheXbert (CPU) |

- `ssh 5090` 和 `ssh gpu-user0` 是用户本机 `~/.ssh/config` 里配好的别名。
  - 两个都要密码: `5090` 直接要, `gpu-user0` 经过的跳板那一步要。
  - 用户本机已配好无人值守登录 (仓库外的凭据文件 + `SSH_ASKPASS`), 用法写在本机的 `AGENTS.local.md`「登录服务器」一节。
  - 不要把密码写进仓库, 也不要打印出来。
  - 连不上就停下, 请用户处理, 不要反复重试 (多次失败可能被服务器封)。
- **主机和容器上的代码都不是 git 仓库**, 是从本机打包传上去的副本。改了代码要同步过去 (第 4 节)。
- 主机时钟是北京时间, **容器时钟是 UTC**。
- 两边互相访问: 容器 → 主机服务 `http://172.17.0.1:23334`; 主机 → 容器 `http://172.20.0.2:38531` (只用来放「完成」标记)。

### 主机 `/home/ubuntu/chunqian/` 里有什么

```
MedLoRA/            代码副本 (与本仓库同结构)
  outputs/<tag>/    LoRA 补丁 (adapter_model.safetensors) + train_log.jsonl + 检查点; 永久保留
  outputs/eval/     评测结果: <测试>_<tag>.json (汇总) + <测试>_<tag>_preds.jsonl (逐题)
envs/s2train/       训练环境 (conda, torch 2.10+cu128, transformers 5.x); 激活: conda activate /home/ubuntu/chunqian/envs/s2train
data/processed/     训练用 json (slake_train / pubmedqa_sft_train_* / sft35_zh_dialog / sft35_reasoning / cpt35_stage1 …)
data/SLAKE  data/sft6_images  data/medmnist  data/cpt_corpora  data/sft35_raw  data/chexpert_s2
hf/                 HF_HOME (评测数据集缓存; 服务器连不上 huggingface.co, 一律走 HF_ENDPOINT=https://hf-mirror.com)
merged/             临时合并的完整模型 (每个约 75 GB, 评完就删); 平时应为空
logs/               各脚本的日志 (sft35.log、gpu_window.log、<tag>.train.log、<tag>.eval.log、serve_23334.log …)
scripts/            旧的一次性接力脚本 (已整理进仓库 scripts/server/, 新任务用仓库里的)
```

基座模型 (只读): `/home/ubuntu/Large-Model-Service-Interns2/models/Intern-S2-Preview`。
交给世龙部署的训练版 (回放 300): 同目录 `Intern-S2-Preview-MedLoRA`。

### 容器 `/workspace/chunqian/` 里有什么

- `MedLoRA/`: 代码副本。conda 环境叫 `chunqian`:
  `source /opt/conda/etc/profile.d/conda.sh && conda activate chunqian`
- `MedLoRA/outputs/eval/`: `chexpert_*`、`chexbert_*` 结果。逐题文件不许带出, 见红线 2。
- `data/`: SLAKE 等。CheXpert Plus 在队友目录, 只读, 缩图缓存在 `data/chexpert_test_1024/`。
- `xfer3/`: 给主机看的「完成」标记。

---

## 3. 仓库地图

```
AGENTS.md / README.md
train/interns2/       35B 的全部流程 (每个脚本开头的注释就是它的用法, 先读注释)
  train_lora.py         LoRA 训练 (自写循环, 支持 --resume / --init-adapter / --smoke-steps / --path-map)
  merge_lora.py         补丁合并成完整模型
  serve.sh              用世龙环境里的 LMDeploy 起我们的模型 (端口 23334, tp 4)
  run_sft35.sh          ★ 三步训练第②③步 + 评测: data2|data3|smoke|train|merge|eval|evalzh|status, 模型 a|b|c|cpt1|a43|b43
  run_cpt35.sh          第①步知识预训练: data|smoke|sweep|train|status
  run_6ds.sh / run_cxp.sh   S2-6datasets / S2-CheXpertPlus 两个对照模型
  ablation.sh / external.sh / overnight.sh / serve_for_container.sh / compare_serve.sh   早期 35B 实验与工具
scripts/server/       ★ 服务器上直接跑的运维脚本
  gpu_window.sh         借卡时间窗: 训练 / 评测 / 人工试用 (STEPS=demo), 到点或结束都恢复服务 (主机)
  container_cxp_watch.sh   与上面配对: 容器里自动跑 CheXpert Plus 评测 (容器)
  dl_cpt.sh / dl_omt.sh / omt_files.txt / dl_sft35.sh   三步训练的原始语料下载 (主机, 走 hf-mirror)
eval/                 各测试的评测脚本 (都经 OpenAI 兼容接口调用模型: MEDVLM_API_BASE)
  eval_slake / eval_medvqa (VQA-RAD, PathVQA) / eval_medqa / eval_cmexam / eval_pneumonia / eval_pubmedqa / eval_general (TextVQA) / eval_mmbench
  eval_chexpert.py      成人胸片漏报 (容器)      chexbert_judge.py   用 CheXbert 重判描述 (容器 CPU)
  eval_openended.py     自由描述探针
data/                 下载与转换脚本 (convert_*.py); data/raw、data/processed 不进 git; pubmedqa_split.json 是固定的考卷划分
medvlm/               共用代码: 提示词 prompts.py (训练和评测必须用同一套)、指标 metrics.py、远程调用 remote.py
scripts/              本机脚本: 汇总 (summarize_3stage.py、summarize_seed43.py)、配对区间 (bootstrap_ci.py)、
                      报告 PDF (make_report_pdf.py)、试用说明 PDF (make_model_trial_pdf.py)、
                      图 (make_fig*.py)、周报 (make_weekN_ppt.py)
results/              结果快照 json + README.md (实验日志); 报告里的每个数字都能在这里找到出处
docs/                 report.md/.pdf (英文报告)、cards/ (模型卡、数据卡)、PLAN_35B_CPT.md (三步训练方案)、
                      INTERNS2.md (35B 操作记录)、TRAINING_35B.md (35B 训练说明, 中文)、SERVER.md (早期 3B 的服务器记录)、
                      COMPARE_API.md / API.md (给同学调用的接口)、refs.bib
tests/                pytest, 只测数据转换和训练脚本的纯逻辑, 本机就能跑
configs/ notebooks/   早期 3B 实验 (LLaMA-Factory yaml、Kaggle notebook), 不再改
```

模型标签 (tag) 是贯穿全项目的名字: 补丁在 `outputs/<tag>/`, 评测结果是 `outputs/eval/<测试>_<tag>.json`。

| 简称 | tag | 是什么 |
|---|---|---|
| 原版 | `interns2_base` | 不训练的基座 |
| S2-2datasets | `interns2_mix_300` | SLAKE + 300 条 PubMedQA 回放 (交给世龙部署的那个) |
| S2-6datasets | `interns2_6ds` | 六个测试集的训练部分 |
| S2-CheXpertPlus | `interns2_cxp` | 只用 1 万对胸片 → 报告 |
| cpt1 | `interns2_cpt1` | 只做第①步 |
| A / B / C | `interns2_s2a` / `interns2_s2b` / `interns2_s3c` | 三步训练 (种子 42) |
| A43 / B43 | `interns2_s2a_s43` / `interns2_s2b_s43` | A、B 换种子 43 |

---

## 4. 常用操作

### 4.1 本机检查 (改完代码先跑)

```bash
cd "/c/Users/Y4/fyp/Topic 6/MedLoRA"
python -m pytest -q tests                  # 本机检查, 现在 51 passed 1 skipped
bash -n train/interns2/*.sh scripts/server/*.sh
```

Windows 注意事项:
- 打印中文前设 `PYTHONIOENCODING=utf-8`, 否则 GBK 报错。
- Git Bash 的 heredoc 会吞反斜杠: 含反斜杠的脚本先写成文件再运行。
- shell 脚本必须是 LF 换行 (`.gitattributes` 已规定)。

### 4.2 把改过的代码同步到服务器

服务器上不是 git。只打包改过的文件:

```bash
# 本机 Git Bash, 仓库根目录
tar -czf 5090-update.tar.gz train/interns2/run_sft35.sh scripts/server/gpu_window.sh     # 列出改过的文件
scp 5090-update.tar.gz 5090:/home/ubuntu/chunqian/
ssh 5090 'cd /home/ubuntu/chunqian/MedLoRA && tar -xzf ../5090-update.tar.gz --keep-directory-symlink && md5sum train/interns2/run_sft35.sh'
md5sum train/interns2/run_sft35.sh                                                        # 两边一致才算同步好
```

- **必须带 `--keep-directory-symlink`**: 容器上的 `data/raw` 是指向 `/workspace/chunqian/data` 的符号链接, 不带会被换成空目录 (主机上是普通目录, 带上也无害)。
- **正在运行的 bash 脚本不能原地覆盖。** bash 边跑边读文件, 覆盖会让正在跑的流程读到错位的内容。
  先 `ps -eo pid,cmd | grep <脚本名>` 看有没有在跑。在跑就等它结束, 或者先写到临时文件再 `mv` 过去 (换新文件, 正在跑的进程继续读旧的)。
- 容器同理: `scp` 到 `gpu-user0:/workspace/chunqian/`, 在 `/workspace/chunqian/MedLoRA` 里解压。

### 4.3 看服务器状态 (只读, 随时可以做)

```bash
ssh 5090 'nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv; ss -ltn | grep -E ":2333[34] "; df -h / /home/share; tmux ls'
ssh 5090 'tail -20 /home/ubuntu/chunqian/logs/gpu_window.log'
ssh 5090 'tail -1 /home/ubuntu/chunqian/MedLoRA/outputs/<tag>/train_log.jsonl'     # 训练进度, 有 eta_min
ssh 5090 'cd /home/ubuntu/chunqian/MedLoRA && bash train/interns2/run_sft35.sh status'
```

- 23333 在监听 = 世龙的服务开着; 23334 = 我们的模型服务。
- 0-3 号卡显存 > 1 GB 就是有人在用。

### 4.4 训练 / 评测一个 35B 模型 (要借卡)

前提: 用户已征得世龙同意并约好截止时间; 要评测的话, 合并空间已解决 (4.5)。

```bash
# 主机, 先同步好代码 (4.2)
ssh 5090
tmux new-session -d -s gpuwin "DEADLINE_AT='2026-11-01 14:00' MODELS='a43 b43' STEPS=train,eval \
    bash /home/ubuntu/chunqian/MedLoRA/scripts/server/gpu_window.sh"
```

- 开头先看 2 分钟: 世龙的服务有请求或卡在忙就不开始, 直接退出。
- 然后停他的服务, 按顺序训练 / 评测; 结束、失败、被中断、到截止时间, 都会恢复他的服务。
- 训练每 100 步存断点。重跑同一命令会自动接着训; 已有补丁的跳过训练, 已有结果的测试跳过评测。
- 时长 (0-3 号卡):
  - 第②步一个模型 5,241 步 × 约 6.7 秒 ≈ 10 小时。
  - 合并约 3 分钟。
  - 主机评测约 2 小时: 四张表、SLAKE 中文、CMExam、去掉图像、VQA-RAD、PathVQA、MedQA、PneumoniaMNIST。
- 新的训练变体: 先在 `run_sft35.sh` 的 `model_of` 里加一行, 同时在 `gpu_window.sh` 的 `tag_of` 里加同一个映射。

要同时跑成人胸片评测 (CheXpert Plus, 约 1 小时, 和主机评测并行), 先在容器里起配对脚本, 把它打印的 `CXP_SIG=...` 传给主机:

```bash
ssh gpu-user0
TAGS="interns2_s2a_s43 interns2_s2b_s43" END_AT="2026-11-01 14:10" \
  tmux -L chunqian new-session -d -s cxpwatch "bash /workspace/chunqian/MedLoRA/scripts/server/container_cxp_watch.sh"
head -1 /workspace/chunqian/MedLoRA/outputs/eval/cxp_watch.log        # CXP_SIG=http://172.20.0.2:38531/<随机串>
# 回到主机: 在 gpu_window.sh 的命令里加 CXP_SIG='<上面那个地址>'
```

### 4.5 硬盘不够合并时 (要管理员同意)

`run_sft35.sh merge` 会检查合并目录所在盘的剩余空间, 少于 80 GB 就拒绝。系统盘不够时, 经苏学长同意后把合并目录临时指到 `/home/share`:

```bash
# 主机; merged/ 必须是空的才做
R=/home/ubuntu/chunqian; ls -A $R/merged
mkdir -p /home/share/chunqian_tmp && chmod 700 /home/share/chunqian_tmp
rmdir $R/merged && ln -s /home/share/chunqian_tmp $R/merged
# 用完 (gpu_window.sh 每评完一个就删一个合并模型) 还原:
rmdir /home/share/chunqian_tmp && rm $R/merged && mkdir $R/merged
```

### 4.6 CheXbert 复核 (容器 CPU, 先问队友)

`eval_chexpert.py` 用关键词判断描述里有没有报异常。`chexbert_judge.py` 用 CheXbert 模型重读同一批描述, 结论以它为准。

```bash
ssh gpu-user0
tmux -L chunqian new-session -d -s chexbert "source /opt/conda/etc/profile.d/conda.sh && conda activate chunqian \
  && cd /workspace/chunqian/MedLoRA && PYTHONIOENCODING=utf-8 python eval/chexbert_judge.py score interns2_s2a_s43 interns2_s2b_s43 \
  >> outputs/eval/chexbert_night.log 2>&1"
tail -5 /workspace/chunqian/MedLoRA/outputs/eval/chexbert_night.log
```

(conda 激活要写在 tmux 命令里面: tmux 的新会话不继承当前终端的环境。)

- 需要该模型的 `chexpert_<tag>_preds.jsonl` 已经在容器里。
- 输出: `chexbert_<tag>.json` 是汇总, 可带回本机; `chexbert_<tag>_labels.jsonl` 是逐条, 留在服务器。
- 尺子校验 (`validate --limit 300`) 已做过, 一致率 96.2%, 不用重做。

### 4.7 结果带回本机并汇总

```bash
# 主机上的汇总和逐题记录 (逐题记录可以带回, 配对区间要用; 但 chexpert / chexbert 的逐题文件不行)
ssh 5090 'cd /home/ubuntu/chunqian/MedLoRA && tar czf - outputs/eval/*_<tag>.json outputs/eval/*_<tag>_preds.jsonl outputs/<tag>/train_log.jsonl' | tar xzf -
# 容器上只拿汇总
scp gpu-user0:/workspace/chunqian/MedLoRA/outputs/eval/chexpert_<tag>.json outputs/eval/

python scripts/bootstrap_ci.py <对照tag> <tag1> <tag2> --out results/<名字>_<日期>.json    # 配对 95% 区间, 区间不跨 0 才算有差别
python scripts/summarize_seed43.py      # 或 summarize_3stage.py; 新实验照它们的样子写一个 summarize_*.py
```

然后:
1. 在 `results/README.md` 末尾加一节: 表格和「读法」。
2. 需要的话更新 `docs/report.md` (第 5 节结果、第 6 节分析、第 7 节局限、第 8 节复现命令, 以及摘要)。
3. 运行 `python scripts/make_report_pdf.py` 重出 `docs/report.pdf`。要本机装有 Edge; 输出路径用绝对路径。

`outputs/` 不进 git, 本机只放带回来的副本。

### 4.8 下载原始语料 / 重做数据 (主机, 不占卡)

```bash
bash scripts/server/dl_cpt.sh        # 第①步语料: OpenMedText 教材 (失败时用 dl_omt.sh 逐个文件下)、临床指南、MMedC 中文
bash scripts/server/dl_sft35.sh      # 第②③步: HuatuoGPT、DISC-Med、CMExam、MedMCQA、medical-o1
bash train/interns2/run_cpt35.sh data && bash train/interns2/run_sft35.sh data2 && bash train/interns2/run_sft35.sh data3
# 12-13 扩充 (纯文字约 5 GB): 华佗 2 代 / ChatMed / CMtMedQA / UltraMedical / 知识图谱问答 / MMedBench / MedReason / R1 中文,
# 预训练加华佗百科问答、shibing624 百科与中文教材、BAAI 中文高质量医学网页 2/12 片。日志 logs/dl_more.log
bash scripts/server/dl_more.sh
# 数每个来源多少条 / 字 / token (按 Intern-S2 分词器抽样实测), 只出计数, 可带回本机 results/
envs/s2train/bin/python scripts/count_corpora.py logs/corpus_inventory_<日期>.json
```

- **主机上 hf-mirror 只有约 100 KB/s** (流量限速), `huggingface.co` 连不上; **ModelScope 有 20–40 MB/s**, 能在 ModelScope 找到的数据集优先从那里下 (`https://www.modelscope.cn/datasets/<owner>/<name>/resolve/master/<文件>`, 查文件列表用 `/api/v1/datasets/<owner>/<name>/repo/tree?Revision=master&Root=/&Recursive=true`)。名字可能不同, 如 ChatMed 在 `xiaofengalg/ChatMed_Consult_Dataset`。
- 数据来源、许可、清洗规则见 `docs/PLAN_35B_CPT.md` 和 `docs/cards/DATA_CARD.md`。

### 4.9 人工提问试用 (主机, 要借卡)

按 `docs/MODEL_TRIAL_GUIDE.pdf` 操作: 先获准借卡、约定截止时间, 需要临时盘时重新获准借盘, 再同步新版 `gpu_window.sh`。`STEPS=demo`、`MODELS=a` 表示只合并 A42 并启动供人工提问, 不训练、不跑整套评测; MODELS 一次只能指定一个。合并目录需至少 80 GB 空间, 距截止至少 15 分钟, 不覆盖已有同名模型或已有的 23334 服务。结束时删除本次生成的临时合并模型、保留补丁并恢复原服务。该模式尚未在服务器实跑。

本机重出说明 (输出用绝对路径):

```bash
python scripts/make_model_trial_pdf.py 'C:/Users/Y4/fyp/Topic 6/MedLoRA/docs/MODEL_TRIAL_GUIDE.pdf'
```

### 4.10 用本机 VS Code 打开容器目录 (不占卡)

本机 Git Bash 中执行, 先按 `AGENTS.local.md` 准备登录环境, 或在 VS Code 提示时完成登录:

```bash
MSYS_NO_PATHCONV=1 code --reuse-window --folder-uri 'vscode-remote://ssh-remote+gpu-user0/workspace/chunqian'
```

使用远程 URI 保留 Linux 路径。直接把 `/workspace/chunqian` 作为普通参数传给 Windows 的 code, Git Bash 会将其转换成错误的本机路径, 即使 SSH 成功也无法打开目录。修复后检查左侧资源管理器, 再新建终端; 实际工作目录应为 `/workspace/chunqian`, 不能只看 SSH 连接成功的日志。受控图片和报告仍按第 1 节限制处理。

### 4.11 文献阅读材料 (本机)

- **成品和论文原文**: `C:/Users/Y4/fyp/Topic 6/论文/` (在仓库外)。`拆解/` 是十篇的五步拆解 PDF 和合订本, `精读/目录.html` 是中英对照阅读页, 其余文件夹是论文 PDF。
- **数据和脚本**: `docs/private/文献/` (不进 git, 投稿前不公开)。`拆解数据/<id>.md` 是拆解正文, `精读数据/<id>.json` 是阅读页数据, `候选表.md` 是 59 篇候选。
- 拆解里关于课题的说法只能依据 `拆解数据/_课题事实.md`; 项目结果变了先改这份, 再回头改受影响的拆解。
- **深度检索 (2026-11-05)**: 汇总报告 `reports/视觉证据保持 创新点检索.md`, 六份分题笔记在 `research_notes/视觉证据保持 创新点检索/`。检索额度中途用完, 2026 年的会议论文集没扫全, 投稿前要再查一轮; 报告里的「没找到先例」只能写成「据我们所知」。
- **导出 PPT 图片检查版面**: 64 位 PowerShell 里的 `PowerPoint.Application` 被 WPS 接管, 导出的不是 PowerPoint 的效果。用 32 位 `C:\Windows\SysWOW64\WindowsPowerShell\v1.0\powershell.exe` 调 COM 才是真 PowerPoint 16 (`$app.Version` 为 16.0)。

```bash
cd "docs/private/文献"
python check_breakdown.py   # 查标题、出处页码、数字 (报出来的要回原文看)
python check_reading.py     # 查阅读页的原文和翻译
python make_breakdown.py    # 重出全部 PDF 和合订本; 带篇目 id 时只出那几篇, 不出合订本
python make_reading.py      # 重出阅读页
python crop_figs.py figs    # 从十篇原文 PDF 裁论文页用的图 (原文 PDF 在仓库外的 Topic 6/论文/, 图存 figs/)
python make_review_ppt.py   # 重出 11-05 文献综述 PPT 和讲稿 (docs/weekly/week8/Topic6_Week8_LiteratureReview*)
python narration.py        # 第 9 周动画旁白 (edge-tts, 缓存在 audio/, 只重合成改过的段), 先于下一行跑
python make_teaser.py       # 第 9 周动画短片和海报帧 (docs/weekly/week9/Topic6_Week9_Teaser*), 先于下一行跑
python make_proposal_ppt.py # 第 9 周 PPT 和讲稿 (docs/weekly/week9/Topic6_Week9_ReviewProposal*)
python check_deck.py ../../weekly/week9/Topic6_Week9_ReviewProposal.pptx   # 交付前检查: 禁用词、页码、来源行、讲稿
python make_talk_pdf.py     # 短讲稿 PDF, 带红字问答 → _短讲稿.pdf (每页缩略图 + PPT 备注里的短版 + 累计时间 + 讲解问答记录.md 的对应问答), 先跑上面的 make_proposal_ppt.py
python make_talk_docx.py    # 同样内容的 Word 版 → _短讲稿.docx (用户要在 Word 里改讲稿; 黑字讲稿 + 红字问答); 可加参数 [pptx 路径] [讲稿.md 路径]
python make_talk_pdf.py --plain   # 不带问答的纯短讲稿 → _短讲稿_无问答.pdf; 目标 PDF 正开着时写不进去, 脚本会报错
python -m pytest tests -q   # 版式工具、胸片、动画、检查脚本的测试
```

PDF 用 Edge 无头打印, 重出前先关掉正开着的 PDF。不要把准备材料当作用户已读的记录, 不要把候选方向写成已验证创新。旧的第 8 周文献稿 (`docs/weekly/week8/Topic6_WeeklyReport8_*`、`literature_review.*`、`scripts/make_literature_pdf.py`、`scripts/make_week8_ppt.py`) 已被用户取消, 不再更新, 不作依据。论文全文仅用于阅读, 不涉及服务器受控数据或新增训练。

---

## 5. 写代码的约定

- **注释和日志用中文, 大白话**, 与现有代码一致。代码标识符、提交信息用英文。
- **服务器脚本要能重跑**: 做完的步骤自动跳过; 长任务有断点; 失败时日志里写清楚是哪一步 (日志行以 `!!` 开头表示出错)。
- 要用卡的脚本自己检查 23333 和 0-3 号卡 (照 `run_sft35.sh` 的 `need_gpus`), **从不自己停世龙的服务**。停服务只在 `gpu_window.sh` 里做。
- 训练和评测用同一套提示词 (`medvlm/prompts.py`), 改一边必须改两边。
- 评测一律经接口 (`MEDVLM_API_BASE`, 关思考: `MEDVLM_API_EXTRA='{"chat_template_kwargs":{"enable_thinking":false}}'`)。
- 测试集与训练数据隔离: 转换脚本里有按题目去重 / 排除测试集的逻辑, 新数据也要做。PubMedQA 只用 `data/pubmedqa_split.json` 的 train 半边训练。
- 结论只写两个种子都成立、且配对区间不跨 0 的; 单种子的结果要标「单种子」。
- 提交前: `pytest`, `bash -n`, 再扫一遍没有密码 / IP / 受控数据。改动小而集中, 一次提交一件事。

---

## 6. 维护本文件 (每次做完都要做)

每完成一件事 (训练、评测、新脚本、改流程、更新报告等), 收尾时更新本文件, 和改动一起提交推送:

1. 第 0 节「现状」: 改日期, 写进新结论。
2. 第 7 节「待办」: 做完的删掉, 新冒出来的加上, 写清楚卡在谁那里。
3. 命令、路径、脚本有变化, 同步改第 3、4 节。写进去的命令要先核对路径确实存在。
4. 个人事务 (联系人、毕设表格、周会上的决定) 改本机的 `AGENTS.local.md`, 不进 git。
5. 提交前照第 1 节检查一遍: 不写密码、IP、受控数据。

## 7. 待办 (2026-12-05)

**12-03 / 12-04 导师纠偏, 以这段为准**: 用户的工作是**预训练和微调的方法**, 不是评测 (评测、证据由别人做); 先把「怎么微调」吃透, 下次周会 (12-10 或 12-17) 讲清楚「什么是大模型微调、什么影响微调结果」。数据以后找 Rafi、Redoan 要 (平台科学数据中心), 要在大数据上训; 论文要有方法上的创新; 毕设题目不变。下面 11-20 的漏报 / 种子 / 对照 / CheXbert 计划**暂停**。
- 专题汇报 PPT: `python scripts/make_week12_ppt.py docs/weekly/Weekly_Report_Template.pptx docs/weekly/week12/Topic6_Week12_FineTuning.pptx` (17 页, 12-06 补了第 5 页对齐的泰迪熊例子 (CME295 第 5 讲, 配图 teddy.png)、第 7 页增量预训练、模板一致这一因素; 沿用模板配色但版面自画; 配图在 `docs/weekly/week12/img/`, 由 Codex 生成; 讲稿 `docs/weekly/week12/Topic6_Week12_FineTuning_Script.md/.pdf`; docs/weekly 不进 git)。用户改过 PPT 或讲稿后就不要再重跑脚本覆盖。 12-08 加第 8 页「语料长什么样」(教材 / 指南 / 中文百科各一段 cpt35_stage1.json 原文), 现为 18 页: 代码在 make_week12_ppt.py 的 07b 段, 已有 PPT 用 `python scripts/insert_week12_corpus_slide.py <pptx>` 插入 (保留手改, 页码顺延); 讲稿另有 Word 版 `Topic6_Week12_FineTuning_Script.docx`, 用户在 Word 里改字, 不要再从 .md 覆盖。 12-08 晚按用户要求第 7 页只讲增量预训练是什么、怎么做: 去掉右边「结果 / 为什么没起作用」, 四步改成整行大字 (07 body 段, 结果仍在第 16 页); 已就地改进现有 PPT (只换第 7 页正文, 标题和其他页的手改都保留)。注意按标题找页要看每页第一个文字框, 第 4 页的卡片也以「增量预训练」开头。 同晚 LoRA 页删了 QLoRA 一条 (35B 没用 QLoRA), 现有 PPT 已就地删掉。 模型结构页删了 LLaMA-Factory 一条, 重点改成「LoRA 挂在注意力层和共享专家; 路由专家挂不上」(创新点留到下一步那页讲)。 又把原第 14–16 页「影响因素一/二/三」合成一页「什么影响微调结果：三类因素」(13 影响因素 BEGIN/END 段), 现为 16 页, 第 2 页目录页码同步改为 3–10 / 11–13 / 14。 12-09 删了「总结：三句话说清楚微调」页 (内容与前面重复, 为压到 15 分钟), 生成脚本里的 16 总结段也删了; 现为 15 页, 最后一页「下一步」页码改为 15。 12-10 最后一页「下一步」改成只讲数据两块: ① 增量预训练语料要大很多 (现 1,937 万 token, MMedC 255 亿 / Meditron 约 480 亿, 差上千倍; 候选: MMedC 未用的中文医学网页 29 万篇) ② 指令微调数据找 Rafi、Redoan 要 (先问条数和格式: 图文配对还是问答); 删了方法创新 / 评测两块; 现有 PPT 只替换了第 15 页 (新版先生成到临时文件, 再把最后一页的形状搬进去)。 12-10 第 12 页「train_lora.py 一共做 6 件事」每张卡加了对应代码节选 (深色代码框, 首行注明 train_lora.py 行号), bug 说明压成一行并指向 ⑤ 第 468 行; 现有 PPT 用同样方法只替换了第 12 页。
- 开题答辩 (2026-12-07 18:30 腾讯会议, 每人 3 分钟 + 2 分钟问答; 主持 Yao Zhou, 参会 Haixian Zhang / Yao Zhou / Lei Xu): `python scripts/make_defense_ppt.py docs/weekly/defense_1207/Proposal_Defense_LOO_CHUN_QIAN.pptx` (英文 8 页, 内容同表 3, 第 5 页是 SLAKE 测试集一张胸部 CT 的原版 vs 微调对比, 图在 `docs/weekly/defense_1207/img/`); 中英对照讲稿与 12 个预备问答 `docs/weekly/defense_1207/Proposal_Defense_Script_QA.pdf` (约 270 词); 提词器 `docs/weekly/defense_1207/提词器_开题答辩.html` (同目录 build_teleprompter.py 生成, 沿用 Granular Computing Milestone 提词器的版面)。会后把老师的问题和建议写进表 3 第 3 页会议记录。
- 下一步: 向数据组要大规模多模态数据并跑通格式转换; 大数据上重做 CPT → SFT; 调研同类文章找方法创新 (候选: MoE 专家的参数高效微调、数据配比与回放、分阶段训练)。
- **12-10 导师对汇报的意见** (增量预训练没稳定提升的三个可能原因, 要综合考虑): ① 学到知识但不会用来答题 (预训练没有问答形式) ② 按 1,000 token 硬切把上下文切断 ③ 语料太少 (1,937 万 token vs 同类几十亿)。计划 PDF 在仓库外 `C:/Users/Y4/fyp/下一步计划_2026-12-10.pdf`。
- **12-12 训练数据调研已完成** (仓库外 `C:/Users/Y4/fyp/训练数据调研_2026-12-12.pdf`, 6 页, 数字已对照论文原文 / Hub 数据页): 同类纯文字医学模型预训练 2 亿–1,290 亿 token, 看图模型对齐 60 万–2,500 万条、微调 6 万–1,000 万条; 列了能下载的预训练 (文字 / 图文) 与微调 (看图 / 文字) 公开数据及许可。要点: (1) **主机上现成就有约 2.3 亿 token 干净文本** (12-13 用 Intern-S2 分词器实测; 原写 3 亿是按论文口径估的, PDF 已改), 不用下载: `cpt_corpora/guidelines/open_guidelines.jsonl` 全量 37,970 篇约 1.01 亿 token (只数 clean_text; 现只用 400 万), `cpt_corpora/mmedc/Chinese.zip` 里 `SmallScaleCorpora_ZH` 约 1.2 亿 token (现只用 800 万); 同一 zip 的 `FilteredCorpus_Chinese` 约 33 亿 token 但广告多, 要先做质量过滤。(2) **主机系统盘 878 GB 已用 98%, 只剩约 24 GB**, PubMedVision (约 60 GB)、PMC-VQA (22 GB)、GMAI-VL-5.5M (152 GB) 都放不下; 共享盘 `/home/share` 12-12 还剩约 968 GB (7 T 用了 86%), 用前先跟老师和同学说。共享盘上已有 `MIMIC/mimic-cxr-jpg` (2.1.0) + `mimic-cxr-reports`、`chexpert_plus`、`nih_chestxray14`; MIMIC 的使用协议要求每个使用者都有 PhysioNet 认证, 用前先问清楚是谁下的、能不能用。(3) 速度按实测 (4 卡): 预训练 1 亿 token ≈ 16 h, 微调 / 图文 10 万条 1 轮 ≈ 11 h。建议分三档: 主机现成 3 亿 token 按段落重切 → 下载公开图文与问答 (对齐约 50 万、微调约 30 万) → 并入 Rafi / Redoan 的平台数据。给 Rafi (多模态对齐) 和 Redoan (统一分词) 的英文消息已分别写好, 由用户发送。
- **12-13 公开文字语料已下到主机** (`bash scripts/server/dl_more.sh`, 约 5 GB, 系统盘剩 19 GB), 计数 `results/corpus_inventory_2026-12-13.json` (Intern-S2 分词器抽样实测): 预训练可用约 9.4 亿 token = 主机原有 2.3 亿 (指南 1.01 亿 + MMedC 中文小规模 1.2 亿 + 教材 0.07 亿) + 华佗百科问答 36 万条 1.2 亿 (问答形式, 对应原因①) + shibing624 中文教材 0.09 亿 + BAAI 中文高质量医学网页 2/12 片 5.9 亿 (全 12 片约 33 亿, 要共享盘)。**shibing624 的百科 (361,420 条) 与华佗百科问答 (362,420 条) 基本同一份, 只算一次**。微调可用约 303 万条: 对话 / 问答 186 万 (华佗 v1 / 2 代、DISC、ChatMed、CMtMedQA、UltraMedical) + 知识图谱短问答 80 万 + 带解析考题 37 万 (MedMCQA、CMExam、MMedBench 训练划分、medical-o1、MedReason、R1 中文)。用前要去重, 并查与考卷 (CMExam / MedMCQA / PubMedQA 等测试划分) 有无重题。图文数据 (PubMedVision 约 60 GB 等) 还没下, 等老师 / 管理员同意用 `/home/share` (12-16 实测: 系统盘 878 GB 剩 17 GB / 99%, 共享盘 7.0 T 剩 876 GB / 88%; 第 13 周 PPT 与讲稿已改用这两个数)。Rafi、Redoan 12-14 都回了: 两人只有英文胸片报告 (MIMIC-CXR, PhysioNet 协议规定不能转给别人), 没有中文问答 / 教材, Rafi 没算过 CheXpert Plus 的对齐分数; 要用 MIMIC-CXR 得用户自己申请 PhysioNet (CITI 课程 + 签协议, 约 1-2 周), 拿到后 Rafi 会给他的测试 / 保留集病人 ID 用来排除; 他确认 MIMIC 与 SLAKE、VQA-RAD、PathVQA、PneumoniaMNIST 不重叠。
- **第 13 周周报 (12-17)**: `python scripts/make_week13_ppt.py docs/weekly/Weekly_Report_Template.pptx` → `docs/weekly/week13/Topic6_WeeklyReport13.pptx` + 同目录讲稿 `_Script.md` (统一模板 10 页, 数字从上面的 inventory 读)。内容: 三个原因 → 下一轮 A 原版 / B 加量 / C 改切法 (按段落装进 4,096) / D 加问答形式, 每次只改一样; 第 7 页是数据盘点表; 第 10 页五个问题 (预训练目标、共享盘、MIMIC 用共享盘那份还是自己申请、多借卡、CC BY-NC 数据)。12-15 按用户要求改成大白话 (模型比作医学生: 预训练 = 读书, 微调 = 做题), 讲稿整份口语化, 第 7 页右列写出主要数据集名; 加了 8 张 Codex 配图 (`docs/weekly/week13/img/`: cover 封面, c1-c3 第 3 页三个原因, f1-f3 第 5 页三个改法, b8 第 8 页瓶颈, 和第 12 周同一个医学生画风), 脚本把第 3、5、8 页标签收窄、正文左移给图让位, 缺图就跳过。用户改过 PPT 后不要再重跑覆盖。

以下是 11-20 的旧待办 (已暂停, 仅供查):

**本周 (执行方案第 1 周, 导师 11-19 已同意)**, 细节以 `docs/private/` 的执行方案和第 9 周 PPT「计划」页为准:
- **进度勾选** (用户 11-20 同意的 13 步顺序; 做完一步勾一步): ☑ 1 审计「否」 ☑ 2 数据隔离 (本机部分; 11-29 容器实数: R1 乙的 1 万对训练池与成人胸片测试集 994 个病人 0 重叠, 与队友子集全部 4,965 个病人也是 0, 脚本 `C:/Users/Administrator/gpu47_overlap.ps1`) ☑ 3 定三个对照的做法 (用户 11-20 同意) ☑ 4 写脚本 (本机测试通过) ☑ 5 用户约卡 (11-23: 4-7 号卡) ☑ 6 训短答退化种子 44 两个 (11-23) ☑ 7 自己评测 (11-27 成人胸片 10 个都测完; CheXbert 复核另排) ☑ 8 第一道关结果 (回放 300 三个种子都退化, 回放 0 只有种子 42, 见 results/README.md 最后一节) ☑ 9 训 R0 / R2 / R1 (11-24 11:37 十个模型全部训完) ☑ 10 评测 ◐ 11 第二道关结果 (R1 甲 / 乙稳定在 14.5-19.6%, R2 反而更差, R0 居中; 但对照做在没过第一道关的回放 0 上, 等用户 / 导师决定是否在回放 300 上重做; **11-27 23:32 用户让直接跑完, 回放 300 上的 10 个已开训**, 见下一条最后; **11-29 回放 300 版结果 (按第 9 周规则: R1 消掉了退化 = 第二道关没过, 主线待导师定; R1 实际没做到「总步数不变」): R1 甲 / 乙两个种子都修好 (漏报 15-23%, 区分 54-63), 只用 PubMedQA 不退化 (30-34%), R0 种子 42 更差 (83%); R0 种子 43、R2 两个种子胸片还没测**, 见 results/README.md 最后一节) ☐ 12 有余力再补其他种子、简单回放、A 加长版 ◐ 13 汇总和周报 (11-29 第 11 周 PPT 已出: `scripts/make_week11_ppt.py` → `docs/weekly/week11/Topic6_WeeklyReport11.pptx` + `_Script.md`, 12-03 周会用; 按第 9 周规则讲: 第一关过、第二关没过, 给导师 A/B/C 三个方向; 版面已逐页出图检查; 11-30 第 3 页改成两道关 + 三道对照回顾页, 第 2 页讲稿按用户要求缩短到约 210 字, 审计数字更正为 61; 12-01 用户手改了 `_Script.md`, 12-02 按用户要求把回顾页挪到第 2 页、本周进展挪到第 3 页, PPT 备注换成用户改好的讲稿, 另出 `_Script.pdf`。12-02 按用户意见改成「这周定方向、倾向 A」(第 9、10 页正文和讲稿); **不要再跑 make_week11_ppt.py**, 会覆盖用户的修改和页序)。过两道关只需第 6、9 步的 5 个模型 (短答配方, 978 步)。
- **第一批正在跑 (11-23 18:19 起)**: 主机 tmux 会话 `chunqian-w12`, 命令 `GPUS=4,5,6,7 OPENENDED=1 bash train/interns2/ablation.sh s44 r0_s44 nofmt nofmt_s43` (训练 → 合并 → 四张表 + 开放式探针 → 删合并模型, 一个接一个)。进度 `ssh -o BatchMode=yes 5090 "grep -a '11-2' /home/ubuntu/chunqian/logs/ablation.log | tail"`, 屏幕输出另存 `logs/w12_batch1.out`。实测 4.86 秒 / 步, 978 步约 80 分钟 (比 9 月快)。跑完后还差: 成人胸片漏报 (要进 user0 容器, 只能密码登录 → 用户自己登; `serve_for_container.sh` 里还没加这几个新名字)、CheXbert 判描述。第二批 (rw20 / dself) 开训前要先起原版模型做改写和描述。**11-24 00:42 改了安排 (以这一句为准)**: user0 的密码改了, 用户当晚登不进容器, 所以取消了下面说的胸片评测排队; 苏学长随后说卡可以一直用到跑完。现在 tmux `chunqian-night` 跑 `scripts/server/controls_night.sh` (`GPUS=4,5,6,7 DEADLINE_AT='2026-11-24 23:00' MODELS='rw20 dself dcxp rw20_s43 dself_s43 dcxp_s43' WAIT_TMUX=chunqian-w12`): 等第一批结束 → 起原版模型生成 984 句改写和 450 条描述 (`gen_control_text.py` 已加 `--concurrency 8`, 00:41 用几条在主机上试通) → `rw-apply` / `desc-apply` → 六个模型一个接一个, 预计 11-24 中午前后跑完; 进度 `tail -5 /home/ubuntu/chunqian/logs/controls_night.log`。改写通过率不到 95% 时 rw20 两轮自动跳过。**之后要做**: 用户拿到 user0 新密码后登容器起 `container_cxp_watch.sh`, 主机用 `cxp_queue.sh` (可设 `WAIT_TMUX=chunqian-night`) 给 10 个模型测成人胸片 (约 9 小时); `rw_gen.jsonl` 带回本机给用户抽查改写句; CheXpert Plus 病人重叠数还没数 (dcxp 两轮已先训)。**11-24 11:37 十个模型全部跑完, 没有报错, 卡 4-7 已空出, 合并模型都已删 (补丁在 `outputs/interns2_abl_*`)**。生成 01:03–01:06: 改写 984 句, 953 句过检查 (96.9%), 31 句保持原短答 (全是多项答案, 模型把逗号改成了 and / or); 描述 450 条。`rw_gen.jsonl` / `rw_req.jsonl` 已带回本机 `data/processed/` (不进 git), 抽查表 `docs/private/R2改写句抽查_2026-11-24.md` (31 句没过的 + 随机 80 句过的), 等用户看。十个模型的数字 (SLAKE closed / PubMedQA F1 / TextVQA / MMBench / COCO CIDEr / 异常说成正常): s44 94.95 / 76.87 / 88.11 / 94.0 / 66.04 / 12; r0_s44 93.27 / 63.04 / 88.44 / 94.0 / 67.15 / 1; nofmt 92.55 / 62.89 / 87.89 / 94.0 / 65.88 / 4; nofmt_s43 91.83 / 63.67 / 87.89 / 94.0 / 66.71 / 3; rw20 94.47 / 65.67 / 87.89 / 93.8 / 71.64 / 4; rw20_s43 94.71 / 65.29 / 87.67 / 93.8 / 69.70 / 1; dself 93.27 / 64.25 / 88.44 / 93.8 / 63.46 / 2; dself_s43 94.23 / 63.95 / 87.78 / 93.4 / 64.63 / 1; dcxp 93.99 / 65.80 / 88.22 / 93.8 / 66.41 / 3; dcxp_s43 94.23 / 64.12 / 85.78 / 94.0 / 63.76 / 7。注意「异常说成正常」只有 44 张图, 之前已知种子间波动大 (回放 0 种子 42 是 13、种子 43 是 3), 不能单凭它下结论; 两道关看的是成人胸片漏报。这些数字还没写进 results/README.md, 汇总 JSON 还在主机 `outputs/eval/`。**11-27 01:08 成人胸片评测开跑 (改在 gpu47 容器, 不用 user0)**: 苏学长说用 4 卡那个容器 (gpu47); 实查它的 /workspace 和 user0 是同一个 (rafi 的 `pairs_with_text_labels.csv`、缩好的 3,189 张图都在), 容器里的 4 张卡就是主机 4-7 号 (UUID 对过), 容器地址 172.23.0.2、主机在该网段 172.23.0.1; user0 的网桥 172.20 当时是断开的。gpu47 没有 `chunqian` conda 环境, pillow / numpy / tqdm 装在 `/workspace/chunqian/pylib`, 用 `/home/gpu47/envs/research/bin/python3`。容器端由 `scripts/server/gpu47_start.sh` 起 (私有 tmux `-L chunqian` 会话 `cxp47`; 用户本机用 `C:/Users/Administrator/gpu47_start.ps1` 把变量 + 脚本经 `ssh ... bash -s` 喂进去, 密码用户自己输), `container_cxp_watch.sh` 已加 `HOST_IP` / `PY`。主机 tmux `chunqian-cxp47`: `GPUS=4,5,6,7 DEADLINE_AT='2026-11-27 15:30' CXP_SIG='http://172.23.0.2:38531/<随机串>' TAGS='<10 个>' bash scripts/server/cxp_queue.sh`, 进度 `tail -5 /home/ubuntu/chunqian/logs/cxp_queue.log`, 实际 04:44 全部测完 (每个约 20 分钟, 全部退出码 0); 汇总用 `C:/Users/Administrator/gpu47_fetch.ps1` 取回 (只读, 只有比例和计数), 存成 `results/interns2_chexpert_controls_2026-11-27.json`。之后: 汇总 `outputs/eval/chexpert_<tag>.json` (只有比例和计数, 可带回本机) → 第一、二道关结论; CheXbert 判描述另排。**11-23 23:04 已排上成人胸片评测 (已取消)**: 新脚本 `scripts/server/cxp_queue.sh` (主机端, 不碰世龙的服务, 只用 `GPUS` 指定的卡, 到 `DEADLINE_AT` 一定停下清理) 在 tmux `chunqian-cxp` 里等 `chunqian-w12` 结束, 然后四个模型轮流合并 → 起服务 → 等容器的「完成」标记 → 删; 截止 11-24 05:30 (用户答应早上还卡)。容器那边要用户自己登 `gpu-user0` 起 `container_cxp_watch.sh` (随机串两边一致, 环境变量写在 tmux 命令字符串里面); 容器 10 分钟没发请求主机就全部停下。进度 `tail -5 /home/ubuntu/chunqian/logs/cxp_queue.log`。前两个模型的四张表已出: s44 SLAKE closed 94.95 / PubMedQA F1 76.87 / 异常说成正常 12/44; r0_s44 93.27 / 63.04 / 1/44。剩下的第二、三批改天再借卡跑。**11-27 23:32 回放 300 上的对照开训 (以这一句为准)**: 回放 0 只有 1/3 种子退化, 回放 300 是 3/3, 所以把对照搬到回放 300 上重做, 用户说「直接跑完全部需要跑的」(导师还没拍板)。`ablation.sh` 新加 10 个名字: `pqonly` / `pqonly_s43` (只用 300 条 PubMedQA, 拆原因), `p3dself*` (R1 甲), `p3dcxp*` (R1 乙), `p3nofmt*` (R0), `p3rw20*` (R2), 都是种子 42 + 43, PubMedQA 部分不改。主机 tmux `chunqian-p3`: `GPUS=4,5,6,7 DEADLINE_AT='2026-11-28 20:00' MODELS='pqonly pqonly_s43 p3dself p3dself_s43 p3dcxp p3dcxp_s43 p3nofmt p3nofmt_s43 p3rw20 p3rw20_s43' bash scripts/server/controls_night.sh`, 进度 `tail -5 /home/ubuntu/chunqian/logs/controls_night.log`。预计每个约 1 小时 50 分 (pqonly 只有约 57 步, 很快), 11-28 下午训完。之后同 11-27 的做法: 用户登 gpu47 起 `gpu47_start.ps1` (TAGS 换成这 10 个) + 主机 `cxp_queue.sh`, 约 4 小时。对照组: `interns2_mix_300` / `s43` / `s44`。 **11-28 11:22 进度**: 9 个已训完并测完四张表; `p3dcxp_s43` 06:05 开训时上一个模型的服务还没放完显存, 第 0 张卡 OOM 退出 (没训), 已另开 tmux `chunqian-p3b` 等 `chunqian-p3` 结束后单独重跑 (同一截止 20:00), 预计 15:00 左右完。 **胸片评测已排好 (11-28 11:35)**: 主机 tmux `chunqian-cxpp3` 跑 `/home/ubuntu/chunqian/run_cxp_p3.sh` (仓库外): 等 `chunqian-p3` / `chunqian-p3b` 结束 → 等 gpu47 容器的标记服务 (172.23.0.2:38531) 起来, 19:30 还没起来就放弃 → `cxp_queue.sh` (`DEADLINE_AT='2026-11-28 20:00' PER_MODEL=1800`, 10 个回放 300 对照)。容器端由用户运行 `C:/Users/Administrator/gpu47_start.ps1` (TAGS / 随机串已换成这一批, 上一批的留在 `gpu47_start_1127.sh`), 什么时候运行都行, 容器端会一直等到 20:30。 **11-28 14:53 十个全部训完 (p3dcxp_s43 补跑正常); 17:03 用户起了容器端, 胸片评测开始, 20:00 前约能测 7 个, 剩下的改天补。** **11-28 19:41 胸片评测停下: 测完 7 个 (p3dself / p3dself_s43 / pqonly / pqonly_s43 / p3dcxp / p3dcxp_s43 / p3nofmt, 全部退出码 0, 每个约 18-21 分钟), 还差 p3nofmt_s43 / p3rw20 / p3rw20_s43 三个, 改天借卡补; 卡已空, 合并模型已删。汇总要用户运行 `gpu47_fetch.ps1` 取回 (上一批的另存为 `cxp_summaries_1127.json`)。** **11-29 01:50 用户取回汇总, 已写成 `results/interns2_chexpert_r300controls_2026-11-28.json` 和 results/README.md「第二道关重做」一节。** 主机另有一块共享盘 `/home/share` (7 T, 剩 2 T, 可写, 放着大家的数据集), 还没用, 要用先跟同学说。
- **第 1 步结果 (11-20)**: 「把没提当没有来教」在 SLAKE 短答数据上不成立 —— 817 条「否」里说「没有异常」的只有 61 条 (全部样本的 1.2%), X 光片 122 张里 118 张是异常片。详见 results/README.md 最后一节, 重跑 `python scripts/audit_slake_no.py --out results/slake_no_audit_2026-11-20.json` (要先有 `data/raw/SLAKE/train.json`, 11-20 已从 hf-mirror 下到本机, 不进 git)。
- **第 3 步定下的做法 (11-20, 用户同意)**: 三个对照都在回放 0 (只用 SLAKE) 上每次只改一样, 每个训种子 42、43。**R0**: 发现现有训练数据每道题后面本来就带格式提示句 (`medvlm/prompts.py` 从建仓库起就有), 所以新训的是「去掉提示句」那一边, 已有模型是「带提示句」那一边; 下次周会要跟导师说明这一点。**R2**: 20% 的题 (984 条) 答案由原版模型改成一句完整的话, 不加新内容。**R1 甲**: 加原版模型对 450 张训练图的描述; **R1 乙**: 加 490 条胸片报告 (同时当「简单回放基线」)。加上种子 44 两个, 共 10 个模型: `ablation.sh` 的 s44 r0_s44 nofmt nofmt_s43 rw20 rw20_s43 dself dself_s43 dcxp dcxp_s43。数据脚本 `data/make_short_answer_controls.py` + `scripts/gen_control_text.py`, 主机上的全部命令在 docs/INTERNS2.md 最后一节。
- **主机现在可以免密登录** (11-20 用户把本机公钥加进了 ubuntu 账号): `ssh -o BatchMode=yes 5090 "<命令>"` 直接可用, 不再需要密码通道; 不要替用户输密码。11-20 10:56 主机状态: 8 张卡全空, 23333 / 23334 没有服务在听, 磁盘 90% (剩 85 G, 一份合并模型 73 G, 只能同时存在一份)。世龙说这几天主要用 0、1 号卡, 大模型服务没开 → 打算用 `GPUS=2,3,4,5`, **要等世龙答应后才开训**。已在主机上核对: `slake_train.json` 4,919 条全部带格式提示句 (是 / 否 1,943, 短语 2,976, 不带 0)。
- **主机上不用卡的数据准备已做完 (11-20 18:30)**: 三个文件 (`data/make_short_answer_controls.py`、`scripts/gen_control_text.py`、`train/interns2/ablation.sh`) 已传到主机并校验一致; 已生成 `slake_train_nofmt.json` (4,919)、`rw_req.jsonl` (984)、`desc_req.jsonl` (450)、`chexpert_s2/cxp_s2_train_490.json` (490, 权限 600)、`pubmedqa_sft_train_300s44.json` (300), 日志 `logs/prep_controls.log`, 脚本 `/home/ubuntu/chunqian/scripts/prep_controls.sh`。**所以 s44 / r0_s44 / nofmt / nofmt_s43 四个模型的数据已齐, 卡一到就能开; rw20 和 dself 还差要用卡的那一步 (原版模型改写 984 句、描述 450 张图)。** 主机 ssh 会掐断等得久的连接: 长一点的事写成脚本用 nohup / tmux 跑, 再回来看日志。主机上 ubuntu 没有 docker 权限, CheXpert Plus 病人级重叠数要进 user0 容器数 (还没做)。
- **第 2 步结果 (11-20)**: 英文 SLAKE、PubMedQA、成人胸片三张考卷干净; **SLAKE 中文考卷 96 张图里 70 张在英文训练集里见过** (官方中英文各分了一次), 拆开重算结论不变 (没见过的图上原版 83.6, 微调 92.6–95.9), 以后报中文分数要注明。重跑 `python scripts/check_data_isolation.py`。
- 不用卡: ① (已完成) 审计 SLAKE 短答训练集里的「否」有多少来自「未提及」; ② 核对训练 / 验证 / 测试按病人隔离; ③ 在 `run_sft35.sh` 里备好种子 44 和 R0 / R2 / R1 三个对照的训练数据与配置, 卡到就能开训。
- 要卡 (每个模型约 12 小时, 先约世龙; 35B 要四张卡, 用卡安排未定): 先补短答退化两种配方 (回放 0、回放 300) 的种子 44, 再补 A、B (44) 和 C、S2-6datasets (43、44); 第 2 周跑三个对照、简单回放基线 (掺什么、掺多少未定)、「A 加长版」。
- **评测可以自己做** (导师 11-19 说的, 改掉了 10-29「评测归专人」的分工; 专人那边还做不做、谁的结果为准, 用户待确认): 新训的模型用现成的 `eval/eval_chexpert.py` + `eval/chexbert_judge.py` 自己测漏报 / 误报 / 矛盾, 不用等别人。注意 CheXbert 在容器 CPU 上一个模型要 11–28 小时, 要和训练一起排。
- 第 2 周末按「三个种子至少两个退化且对照消不掉」决定主线。论文主次仍按第 9 周 PPT: 诊断是主角, 方法第二, 评测协议是配套。
- VinDr-CXR (外部测试用) 还没下载: 用户 11-19 已注册 PhysioNet 和 CITI (课程 Data or Specimens Only Research, 未上完), 之后要申请认证 (推荐人填导师) 并签 DUA。

以下是 10-31 的旧待办, 与上面冲突时以上面为准:

0. **导师 10-29 给了新的论文规划** (目标 CCF A 类会议, 方向是「参数高效适配中的视觉证据保持」)。本机执行方案在 `docs/private/` (不进 git, 投稿前不公开), **开工前先读它**; 下面各项的先后以它为准。第 1–2 周的重点: 多种子核查描述漏报是否稳定、简单回放能否解决。 **分工 (10-29 导师说明): 评测有专门的同学负责, 我们只负责把模型训好** —— 造训练数据、多种子与对照训练、基线和新方法的训练、小模型训练, 以及交付补丁和训练记录; 评测、CheXbert 判定、统计和人工抽查都不由我们做。

1. **CheXbert 复核 → 交给评测同学** (10-29 起评测不归我们): 还没判的是 `interns2_s2a`、`interns2_s2b`、`interns2_s3c`、`interns2_cpt1`、`interns2_s2a_s43`、`interns2_s2b_s43`。我们只在对方需要时提供模型名单和补丁位置, 不自己跑。
2. **加种子 44**: 导师 11-19 已同意 (见上面「本周」)。要做的话, 先在 `run_sft35.sh` 里加 `a44`, 用 `gpu_window.sh` 跑, 约 12 小时卡。
3. **要不要把 CheXpert Plus 胸片报告混进问答微调 (A + 报告)**: 10-29 周会上请导师决定, 第 7 周 PPT 第 10 页第 ② 问。
   - 理由: 只练报告的 `interns2_cxp` 胸片最平衡 (CheXbert 描述漏报 10.2%, 是非题误报 25.1%), 但 SLAKE 是非题掉回 83.9 (A 是 94.2); 混训是想两边都保住, 不保证更好。
   - 导师同意后的顺序: 先做完待办 1 的 CheXbert → 再在 `run_sft35.sh` 加一个模型 (第②步数据 + 一部分 B3 候选池报告, 只用训练划分, 与测试 3,189 张不同病人) → 种子 42、43 各训一次 → 看胸片漏报 / 误报 / 矛盾和 SLAKE 等问答。每个种子约 12 小时以上卡, 要先约世龙。
   - 报告数据是受控数据: 只在服务器上生成和使用 (见 `run_cxp.sh` 和 docs/INTERNS2.md「S2-CheXpertPlus」), 不带回本机。
4. 每周四周会前做周报 PPT: `scripts/make_weekN_ppt.py`, 模板 `docs/weekly/Weekly_Report_Template.pptx`, 输出在 `docs/weekly/weekN/`, 只留本机。第 7 周 PPT / 讲稿已同步 (10-27 加了 CheXpert Plus 混训的决策问题); 周会后的决定另行记录。生成脚本可带第二个参数指定输出路径 (PPT 被 WPS 打开时先输出到别处预览)。
5. **A 模型人工试用**: 说明 PDF 和限时 demo 模式已备; 等用户取得借卡时段, 需要临时盘时另获借盘许可。届时先同步代码、核对补丁和空间, 再启动服务, 用固定题目保存实际回答。已用 VS Code 连接容器并核对数据路径存在, 尚未启动模型试用或同步新运维脚本。 (10-29: 属于评测 / 演示, 先问导师还要不要做。)
6. **10 篇文献精读与创新性汇报 (11-05)**: 材料和 PPT 见 4.11, 已对照原文核对; PPT 版面已逐页导出检查, 用户需过一遍并决定要不要加英文; 用户需逐篇读、用自己的话复述创新和局限 (每篇末尾有一段汇报准备稿)。先比较最近方法, 再与导师确定研究问题、基线和验证方案; 第五步的建议都未实施、未验证, 不预填个人已读或新实验完成。
