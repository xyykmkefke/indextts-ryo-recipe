# -*- coding: utf-8 -*-
"""pick_noisy_long.py · 从 review.tsv 挑出"完整长句(≥2s)但噪声稍高"被弃的, 复制单独成集供听。
规则: dur>=2.0 且 reason 含'噪声高' 且 不含 内容过长/内容过短/短<2s —— 即纯因背景噪被弃的完整句。
输出: work/pool_noisy_long/<ep>_<file>.wav + noisy_long.tsv(清单)
用法: python pick_noisy_long.py
"""
import csv, os, glob, shutil

ROOT = "<RYO_ROOT>"
OUT = f"{ROOT}/work/pool_noisy_long"
os.makedirs(OUT, exist_ok=True)
for f in glob.glob(f"{OUT}/*.wav"):
    os.remove(f)

rev = f"{ROOT}/work/pool_final/review.tsv"
picked = []
for r in csv.DictReader(open(rev, encoding="utf-8-sig"), delimiter="\t"):
    try:
        dur = float(r["dur"]); nz = float(r["noise"])
    except (ValueError, KeyError):
        continue
    reason = r.get("reason", "")
    if dur < 2.0:
        continue
    if "噪声高" not in reason:
        continue
    if any(x in reason for x in ("内容过长", "内容过短", "短<2s")):
        continue
    ep = r["ep"]; fn = r["file"]
    src = f"{ROOT}/work/{ep}/{fn}"
    if not os.path.exists(src):
        continue
    dst_name = f"{ep}_{fn}"
    shutil.copy(src, f"{OUT}/{dst_name}")
    picked.append({"ep": ep, "file": fn, "dst": dst_name, "dur": round(dur, 2),
                   "noise": nz, "ja_text": r.get("ja_text", ""), "asr": r.get("asr", "")})

picked.sort(key=lambda x: (x["ep"], x["file"]))
with open(f"{OUT}/noisy_long.tsv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["ep", "file", "dst", "dur", "noise", "ja_text", "asr"], delimiter="\t")
    w.writeheader(); w.writerows(picked)

by_ep = {}
for p in picked:
    by_ep.setdefault(p["ep"], []).append(p)
print(f"=== 完整长句但噪声稍高: 共 {len(picked)} 条 / {sum(p['dur'] for p in picked):.1f}s -> {OUT} ===")
for ep in sorted(by_ep):
    print(f"  {ep}: {len(by_ep[ep])} 条")
print("--- 明细 ---")
for p in picked:
    print(f"{p['dst']:<44} {p['dur']:>5}s nz={p['noise']:<7} | {p['ja_text'][:30]}")