#!/usr/bin/env bash
# 12-13 扩充语料 (纯文字, 共约 5 GB, 放主机系统盘)。断了重跑即可续传。
# 主机上 hf-mirror 只有约 100 KB/s (流量限速), ModelScope 有 20–40 MB/s: 有 ModelScope 镜像的走 ModelScope,
# 其余 4 个 (UltraMedical、CMtMedQA、MMedBench、shibing624) 只在 hf-mirror 上, 另开一条线并行慢慢下。
# 图文大数据 (PubMedVision 约 60 GB 等) 要放 /home/share, 等老师 / 管理员同意后另写脚本。
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_DISABLE_XET=1
HF=/home/ubuntu/chunqian/envs/s2train/bin/hf
S=/home/ubuntu/chunqian/data/sft35_raw      # 微调
C=/home/ubuntu/chunqian/data/cpt_corpora    # 预训练
ms() {  # ms <ModelScope 仓库> <输出目录> <文件...>    逐个文件 curl, -C - 续传
  repo=$1 out=$2; shift 2
  for f in "$@"; do
    mkdir -p "$(dirname "$out/$f")"
    curl -sSL --retry 5 --retry-delay 10 -C - -o "$out/$f" "https://www.modelscope.cn/datasets/$repo/resolve/master/$f" \
      && echo "ok  $repo/$f $(du -h "$out/$f" | cut -f1)" || echo "!! 失败: $repo/$f"
  done
}
hfm() {  # hfm <HF 仓库> <输出目录> <文件...>
  repo=$1 out=$2; shift 2
  for try in 1 2 3 4 5 6; do
    "$HF" download "$repo" --repo-type dataset --local-dir "$out" "$@" >/dev/null 2>&1 && { echo "ok  $repo"; return 0; }
    echo "  重试 $try ($repo)"; sleep $((try * 30))
  done
  echo "!! 失败: $repo"
}
df -h / | tail -1
( # ---- 只有 hf-mirror 的, 慢线
  hfm Henrychur/MMedBench $S/mmedbench MMedBench.zip README.md
  hfm Suprit/CMtMedQA $S/cmtmedqa CMtMedQA.json README.md
  hfm TsinghuaC3I/UltraMedical $S/ultramedical data/train-00000-of-00003.parquet data/train-00001-of-00003.parquet data/train-00002-of-00003.parquet README.md
  hfm shibing624/medical $C/shibing624 pretrain/train_encyclopedia.json pretrain/medical_book_zh.json README.md
  echo "== 慢线完成 $(date '+%F %T')"
) &
# ---- ModelScope 快线: 微调
ms FreedomIntelligence/HuatuoGPT2-SFT-GPT4-140K $S/huatuo2_sft HuatuoGPT2-GPT4-SFT-140K.json README.md
ms xiaofengalg/ChatMed_Consult_Dataset $S/chatmed ChatMed_Consult-v0.3.json README.md
ms UCSC-VLAA/MedReason $S/medreason ours_quality_33000.jsonl README.md
ms FreedomIntelligence/Medical-R1-Distill-Data-Chinese $S/medical_r1_zh medical_r1_distill_sft_Chinese.json README.md
ms FreedomIntelligence/huatuo_knowledge_graph_qa $S/huatuo_kgqa train_datasets.jsonl validation_datasets.jsonl test_datasets.jsonl README.md
# ---- ModelScope 快线: 预训练 (百科问答也可当问答形式的预训练语料)
ms FreedomIntelligence/huatuo_encyclopedia_qa $C/huatuo_encyclopedia train_datasets.jsonl validation_datasets.jsonl test_datasets.jsonl README.md
# BAAI 中文高质量医学网页: 共 12 个分片约 10 GB, 系统盘放不下全部, 先下 2 个看质量和 token 数
ms BAAI/IndustryCorpus2_medicine_health_psychology_traditional_chinese_medicine $C/baai_med_zh \
  chinese/high/rank_00069.parquet chinese/high/rank_00070.parquet README.md
echo "== 快线完成 $(date '+%F %T')"
wait
echo "== 全部完成 $(date '+%F %T')"; du -sh $S/* $C/*; df -h / | tail -1
