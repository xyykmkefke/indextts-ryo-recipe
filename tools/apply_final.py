# -*- coding: utf-8 -*-
"""apply_final.py · 应用终审: 删弃(明确/强情绪/他人短词/精切后<2s) + 更新 manifest + 重生成终审页。"""
import csv, json, os

ROOT = "<RYO_ROOT>"
D = f"{ROOT}/work/final_dataset"
DROP = set([
    "final_e11_W30_L383-383.wav", "final_e07_W02_L36-37.wav", "final_e08_W07_L189-190.wav",
    "final_e09_W30_L306-306.wav", "final_e11_W25_L295-297.wav", "final_e10_W15_L425-425.wav",
    "final_e02_W03_L40-40.wav", "final_e08_W12_L324-327.wav", "final_e09_W25_L286-287.wav",
    "final_e10_W16_L428-429.wav",
])
ce = json.load(open(f"{ROOT}/work/clean_edges.json", encoding="utf-8"))
for fn, v in ce.items():
    if v.get("status") == "drop":
        DROP.add(fn)

for fn in DROP:
    p = f"{D}/{fn}"
    if os.path.exists(p):
        os.remove(p)

rows = list(csv.DictReader(open(f"{D}/manifest.csv", encoding="utf-8-sig")))
new = []
for r in rows:
    fn = r["file"]
    if fn in DROP:
        continue
    if fn in ce and ce[fn].get("status") == "ok":
        r["dur"] = ce[fn]["new"]; r["origin"] = "refix-clean"
    new.append(r)
fd = ["key", "file", "ep", "kind", "origin", "dur", "noise", "ja_text", "asr"]
with open(f"{D}/manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fd); w.writeheader()
    for r in new:
        w.writerow({k: r.get(k, "") for k in fd})

from collections import Counter
by = Counter(r["ep"] for r in new)
tot = sum(float(r["dur"]) for r in new if r["dur"])
print(f"删弃 {len(DROP)} 条 -> 最终 {len(new)} 条 / {tot:.1f}s")
print("各集:", dict(sorted(by.items())))
print("origin:", dict(Counter(r["origin"] for r in new)))