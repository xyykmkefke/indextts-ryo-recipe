# -*- coding: utf-8 -*-
"""build_rows_accepted.py · 从 voice-ryo/corpus/v8_accepted.tsv 按集生成 work/final_eXX/rows.tsv,
供 cut_rows 按同规格从 UVR 人声重切(不重筛)。
"""
import csv, os
from collections import defaultdict

ROOT = "<RYO_ROOT>"
acc = list(csv.DictReader(open(f"{ROOT}/voice-ryo/corpus/v8_accepted.tsv", encoding="utf-8-sig"), delimiter="\t"))
g = defaultdict(list)
for r in acc:
    g[r["ep"]].append(r)

total = 0
for ep in sorted(g):
    d = f"{ROOT}/work/final_{ep}"
    os.makedirs(d, exist_ok=True)
    rs = g[ep]; total += len(rs)
    with open(f"{d}/rows.tsv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["en_index", "line_start", "line_end", "ja_text", "conf"])
        for r in rs:
            w.writerow(["", r["line_start"], r["line_end"], r.get("ja_text", ""), "high"])
    print(f"{ep}: {len(rs)} 行段")
print("total", total)