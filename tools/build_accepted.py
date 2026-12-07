# -*- coding: utf-8 -*-
"""build_accepted.py · 把 v8 已认可的 104 条素材固化成明确规格表(含行段),供将来换音源重切/复用,不再重筛。
读 work/final_dataset/manifest.csv, 从文件名解析 L{start}-{end} 行段, 输出 voice-ryo/corpus/v8_accepted.tsv。
列: ep  line_start  line_end  ja_text  dur  origin  file
"""
import csv, re, os

ROOT = "<RYO_ROOT>"
man = list(csv.DictReader(open(f"{ROOT}/work/final_dataset/manifest.csv", encoding="utf-8-sig")))
out = []
bad = []
for r in man:
    key = r["key"]; fn = r["file"]
    ep = key.split("/")[0].replace("final_", "")       # e02 / e01
    m = re.search(r"_L(\d+)-(\d+)", fn)
    if not m:
        bad.append(fn); continue
    out.append({"ep": ep, "line_start": int(m.group(1)), "line_end": int(m.group(2)),
                "ja_text": r["ja_text"], "dur": r["dur"], "origin": r["origin"], "file": fn})

os.makedirs(f"{ROOT}/voice-ryo/corpus", exist_ok=True)
path = f"{ROOT}/voice-ryo/corpus/v8_accepted.tsv"
with open(path, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["ep", "line_start", "line_end", "ja_text", "dur", "origin", "file"], delimiter="\t")
    w.writeheader(); w.writerows(out)

from collections import Counter
by = Counter(x["ep"] for x in out)
print(f"v8已认可素材: {len(out)} 条 -> {path}")
print("各集:", dict(sorted(by.items())))
if bad:
    print("!! 无法解析行段的:", bad)
print("样例:", out[0], out[-1])