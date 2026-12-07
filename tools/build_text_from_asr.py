# -*- coding: utf-8 -*-
"""build_text_from_asr.py · 用"音频实际转写(ASR)"作为训练文本, 替代字幕拼接(解决文本-音频对齐)。
读 work/asr/<stem>.jsonl(已有104条ASR) -> ja_text = 拼合转写(去空格); 更新 manifest + audio_list_uvr。
ASR文本=音频内容=>天然对齐; 同音/汉字异写可接受(读音对齐)。
"""
import csv, json, os

ROOT = "<RYO_ROOT>"
D = f"{ROOT}/work/final_dataset_uvr"
man = list(csv.DictReader(open(f"{D}/manifest.csv", encoding="utf-8-sig")))
changed, miss = 0, 0
for r in man:
    stem = os.path.splitext(r["file"])[0]
    jp = f"{ROOT}/work/asr/{stem}.jsonl"
    if not os.path.exists(jp):
        miss += 1; continue
    asr = "".join(json.loads(l)["text"] for l in open(jp, encoding="utf-8")).replace(" ", "").strip()
    if asr and asr != r["ja_text"]:
        changed += 1
        r["ja_text"] = asr
with open(f"{D}/manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
    fd = list(man[0].keys()); w = csv.DictWriter(f, fieldnames=fd); w.writeheader(); w.writerows(man)
al = f"{ROOT}/voice-ryo/train/m3/audio_list_uvr.tsv"
with open(al, "w", encoding="utf-8") as f:
    for r in man:
        f.write(os.path.abspath(f"{D}/{r['file']}") + "\t" + r["ja_text"] + "\n")
print(f"用ASR文本替换: 变化{changed}条, 缺ASR{miss}条; audio_list_uvr 已更新")
print("样例:", man[0]["file"], "=>", man[0]["ja_text"])