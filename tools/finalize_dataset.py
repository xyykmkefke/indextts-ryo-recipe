# -*- coding: utf-8 -*-
"""finalize_dataset.py · 合成最终训练集 work/final_dataset/ = 92保留(orig) + 17精修(refix)。
排除: 特殊演绎(skip)、2条过短(short)。输出 manifest.csv + 统计。
"""
import csv, os, shutil

ROOT = "<RYO_ROOT>"
OUT = f"{ROOT}/work/final_dataset"
os.makedirs(OUT, exist_ok=True)
for f in os.listdir(OUT):
    if f.endswith(".wav"):
        os.remove(os.path.join(OUT, f))

keep = list(csv.DictReader(open(f"{ROOT}/work/pool_final/final_keep.tsv", encoding="utf-8-sig"), delimiter="\t"))
refix = list(csv.DictReader(open(f"{ROOT}/work/pool_refixed/refixed.tsv", encoding="utf-8-sig"), delimiter="\t"))
noise_map = {r["key"]: r.get("noise", "") for r in csv.DictReader(open(f"{ROOT}/work/final_tofix.tsv", encoding="utf-8-sig"), delimiter="\t")}

rows = []
for r in keep:
    fn = r["key"].split("/")[1]
    src = f"{ROOT}/work/{r['src']}"
    if not os.path.exists(src):
        continue
    shutil.copy(src, f"{OUT}/{fn}")
    rows.append({"key": r["key"], "file": fn, "ep": r["ep"], "kind": r["kind"], "origin": "orig",
                 "dur": r["dur"], "noise": r["noise"], "ja_text": r.get("ja_text", ""), "asr": r.get("asr", "")})
for r in refix:
    if r["status"] != "ok":
        continue
    fn = os.path.basename(r["src"])
    src = f"{ROOT}/work/pool_refixed/{fn}"
    if not os.path.exists(src):
        continue
    shutil.copy(src, f"{OUT}/{fn}")
    rows.append({"key": r["key"], "file": fn, "ep": r["key"].split("/")[0], "kind": "精修", "origin": "refix",
                 "dur": r["new_dur"], "noise": noise_map.get(r["key"], ""),
                 "ja_text": r.get("ja_text", ""), "asr": r.get("asr", "")})

rows.sort(key=lambda x: (x["ep"], x["file"]))
with open(f"{OUT}/manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["key", "file", "ep", "kind", "origin", "dur", "noise", "ja_text", "asr"])
    w.writeheader(); w.writerows(rows)

from collections import Counter
by = Counter(r["ep"] for r in rows)
tot = sum(float(r["dur"]) for r in rows if r["dur"])
print(f"最终集 {len(rows)} 条 / {tot:.1f}s -> {OUT}")
for ep in sorted(by):
    print(f"  {ep}: {by[ep]}")
print("origin:", dict(Counter(r["origin"] for r in rows)))