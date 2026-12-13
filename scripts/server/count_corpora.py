"""数主机上已下载的语料: 每个来源多少条、多少字、约多少 token (主机, 只用 CPU)。
token 数 = 字数 × 比例; 比例由每个来源随机 300 条用 Intern-S2 自己的分词器实测。
只输出计数 (不含原文), 可以带回本机: results/corpus_inventory_<日期>.json
用法: /home/ubuntu/chunqian/envs/s2train/bin/python scripts/count_corpora.py logs/corpus_inventory_2026-12-13.json
"""
import io
import json
import random
import sys
import zipfile
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path("/home/ubuntu/chunqian/data")
TOK = AutoTokenizer.from_pretrained("/home/ubuntu/Large-Model-Service-Interns2/models/Intern-S2-Preview", trust_remote_code=True)

# 名字: (用途, 文件或 glob 列表)。测试 / 验证划分不算 (MedMCQA、CMExam 的测试题要留作考卷)。
SOURCES = {
    # ---- 预训练
    "guidelines": ("cpt", ["cpt_corpora/guidelines/open_guidelines.jsonl"]),
    "mmedc_zh_smallscale": ("cpt", ["zip:cpt_corpora/mmedc/Chinese.zip:SmallScale"]),
    "huatuo_encyclopedia": ("cpt", ["cpt_corpora/huatuo_encyclopedia/train_datasets.jsonl"]),
    "shibing624_encyclopedia": ("cpt", ["cpt_corpora/shibing624/pretrain/train_encyclopedia.json"]),
    "shibing624_book_zh": ("cpt", ["cpt_corpora/shibing624/pretrain/medical_book_zh.json"]),
    "baai_med_zh_high_2of12": ("cpt", ["cpt_corpora/baai_med_zh/chinese/high/*.parquet"]),
    # ---- 微调
    "huatuo_sft_v1": ("sft", ["sft35_raw/huatuo_sft/HuatuoGPT_sft_data_v1.jsonl"]),
    "huatuo2_sft_gpt4": ("sft", ["sft35_raw/huatuo2_sft/HuatuoGPT2-GPT4-SFT-140K.json"]),
    "disc_med_sft": ("sft", ["sft35_raw/disc_med_sft/DISC-Med-SFT_released.jsonl"]),
    "chatmed_consult": ("sft", ["sft35_raw/chatmed/ChatMed_Consult-v0.3.json"]),
    "cmtmedqa": ("sft", ["sft35_raw/cmtmedqa/CMtMedQA.json"]),
    "ultramedical": ("sft", ["sft35_raw/ultramedical/data/*.parquet"]),
    "huatuo_kgqa": ("sft", ["sft35_raw/huatuo_kgqa/train_datasets.jsonl"]),
    "medmcqa_train": ("sft", ["sft35_raw/medmcqa/data/train-*.parquet"]),
    "cmexam_train": ("sft", ["sft35_raw/cmexam/train.json"]),
    "mmedbench_train": ("sft", ["zip:sft35_raw/mmedbench/MMedBench.zip:Train/"]),
    "medical_o1": ("sft", ["sft35_raw/medical_o1/*.json"]),
    "medreason": ("sft", ["sft35_raw/medreason/ours_quality_33000.jsonl"]),
    "medical_r1_zh": ("sft", ["sft35_raw/medical_r1_zh/medical_r1_distill_sft_Chinese.json"]),
}


# 只数正文字段的来源 (指南每篇同时存了 clean_text 和 raw_text, 全数会翻倍)
FIELD = {"guidelines": "clean_text", "baai_med_zh_high_2of12": "text"}


def texts(obj):
    """一条记录里所有字符串拼起来 (问答、对话、选项都算)。"""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        return "\n".join(texts(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return "\n".join(texts(v) for v in obj)
    return ""


def records_from_bytes(name, raw):
    if name.endswith(".parquet"):
        import pyarrow.parquet as pq
        return pq.read_table(io.BytesIO(raw)).to_pylist()
    s = raw.decode("utf-8", "ignore")
    if name.endswith(".txt"):
        return [s]
    try:
        d = json.loads(s)
        if isinstance(d, dict):  # 有的文件是 {"data": [...]} 或按划分分组
            lists = [v for v in d.values() if isinstance(v, list)]
            return lists[0] if len(lists) == 1 else [d]
        return d
    except json.JSONDecodeError:
        # 不用 splitlines: 正文里的   等也会被它当成换行
        return [json.loads(l) for l in s.split("\n") if l.strip()]


def iter_records(spec):
    if spec.startswith("zip:"):
        _, zpath, prefix = spec.split(":")
        z = zipfile.ZipFile(ROOT / zpath)
        for i in z.infolist():
            if not i.is_dir() and prefix in i.filename:
                yield from records_from_bytes(i.filename, z.read(i))
        return
    for p in sorted(ROOT.glob(spec)):
        yield from records_from_bytes(p.name, p.read_bytes())


out = {}
for name, (use, specs) in SOURCES.items():
    n = chars = 0
    sample = []
    rng = random.Random(0)
    try:
        for spec in specs:
            for rec in iter_records(spec):
                t = texts(rec[FIELD[name]] if name in FIELD else rec)
                n += 1
                chars += len(t)
                if len(sample) < 300:          # 蓄水池抽样
                    sample.append(t)
                elif rng.random() < 300 / n:
                    sample[rng.randrange(300)] = t
    except Exception as e:  # noqa: BLE001  没下完 / 格式不对就记下来, 不中断
        out[name] = {"use": use, "error": repr(e)[:200]}
        print(name, "ERROR", e, flush=True)
        continue
    if n == 0:
        out[name] = {"use": use, "error": "no file"}
        print(name, "no file", flush=True)
        continue
    sc = sum(len(t) for t in sample)
    st = sum(len(TOK(t, add_special_tokens=False)["input_ids"]) for t in sample)
    ratio = st / max(sc, 1)
    out[name] = {"use": use, "records": n, "chars": chars, "tok_per_char": round(ratio, 4), "tokens_est": int(chars * ratio)}
    print(f"{name:28s} {use} {n:>10,} 条  {chars / 1e6:9.1f} M 字  ≈ {chars * ratio / 1e6:9.1f} M token", flush=True)

Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
for use in ("cpt", "sft"):
    ok = [v for v in out.values() if v["use"] == use and "records" in v]
    print(use, "合计", f"{sum(v['records'] for v in ok):,} 条", f"{sum(v['tokens_est'] for v in ok) / 1e6:.0f} M token")
