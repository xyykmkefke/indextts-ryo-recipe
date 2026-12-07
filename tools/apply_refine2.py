# -*- coding: utf-8 -*-
"""apply_refine2.py · 应用二次收紧: 删 drop, 更新 manifest 时长。"""
import csv, json, os

ROOT = "<RYO_ROOT>"
D = f"{ROOT}/work/final_dataset"
r2 = json.load(open(f"{ROOT}/work/refine2.json", encoding="utf-8"))
drop = {fn for fn, v in r2.items() if v.get("status") == "drop"}
for fn in drop:
    p = f"{D}/{fn}"
    if os.path.exists(p):
        os.remove(p)
rows = list(csv.DictReader(open(f"{D}/manifest.csv", encoding="utf-8-sig")))
keep = []
for r in rows:
    fn = r["file"]
    if fn in drop:
        continue
    if fn in r2 and r2[fn].get("status") == "ok":
        r["dur"] = r2[fn]["new"]; r["origin"] = "refix-clean2"
    keep.append(r)
fd = ["key", "file", "ep", "kind", "origin", "dur", "noise", "ja_text", "asr"]
with open(f"{D}/manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fd); w.writeheader()
    for r in keep:
        w.writerow({k: r.get(k, "") for k in fd})
tot = sum(float(r["dur"]) for r in keep if r["dur"])
print(f"二次收紧: 删 {len(drop)} -> 最终 {len(keep)} 条 / {tot:.1f}s")