# -*- coding: utf-8 -*-
"""merge_uvr.py · 合并 12 集 UVR 重切结果为 UVR 版数据集 + audio_list_uvr, 供 v8b 重训。
读 work/final_eXX/manifest.csv(cut_rows 产物), 复制 wav 到 work/final_dataset_uvr/,
输出合并 manifest.csv + voice-ryo/train/m3/audio_list_uvr.tsv。
"""
import csv, os, shutil

ROOT = "<RYO_ROOT>"
OUT = f"{ROOT}/work/final_dataset_uvr"
os.makedirs(OUT, exist_ok=True)
for f in os.listdir(OUT):
    if f.endswith(".wav"):
        os.remove(os.path.join(OUT, f))

rows = []
for i in range(1, 13):
    e = f"e{i:02d}"
    man = f"{ROOT}/work/final_{e}/manifest.csv"
    if not os.path.exists(man):
        continue
    for r in csv.DictReader(open(man, encoding="utf-8-sig")):
        fn = f"{e}_{r['file']}"
        src = f"{ROOT}/work/final_{e}/{r['file']}"
        if not os.path.exists(src):
            continue
        shutil.copy(src, f"{OUT}/{fn}")
        rows.append({"file": fn, "ep": e, "line_start": r.get("line_start", ""), "line_end": r.get("line_end", ""),
                     "dur": r.get("dur", ""), "noise": r.get("noise", ""), "ja_text": r.get("ja_text", "")})

with open(f"{OUT}/manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
    fd = ["file", "ep", "line_start", "line_end", "dur", "noise", "ja_text"]
    w = csv.DictWriter(f, fieldnames=fd); w.writeheader(); w.writerows(rows)

al = f"{ROOT}/voice-ryo/train/m3/audio_list_uvr.tsv"
with open(al, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(os.path.abspath(f"{OUT}/{r['file']}") + "\t" + r["ja_text"].replace("\t", " ") + "\n")
print(f"合并 {len(rows)} 条 -> {OUT}; audio_list -> {al}")