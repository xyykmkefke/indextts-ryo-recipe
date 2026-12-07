# -*- coding: utf-8 -*-
"""uvpack_check.py · 对 UVR 版 104 条做词级ASR(先跑 pipeline asr work/final_dataset_uvr)后, 比对 ja_text 算CER, 揪坏样本。
高CER/内容乱 -> 疑似UVR切错/串味/文本不符, 训练应剔除。
"""
import csv, json, os

ROOT = "<RYO_ROOT>"
man = list(csv.DictReader(open(f"{ROOT}/work/final_dataset_uvr/manifest.csv", encoding="utf-8-sig")))

def lev(a, b):
    a, b = list(a), list(b)
    dp = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev = dp[0]; dp[0] = i
        for j, y in enumerate(b, 1):
            cur = dp[j]; dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (x != y)); prev = cur
    return dp[-1]

rows = []
miss = 0
for r in man:
    stem = os.path.splitext(r["file"])[0]
    jp = f"{ROOT}/work/asr/{stem}.jsonl"
    if not os.path.exists(jp):
        miss += 1; continue
    asr = "".join(json.loads(l)["text"] for l in open(jp, encoding="utf-8")).replace(" ", "")
    ref = r["ja_text"].replace(" ", "")
    cer = lev(asr, ref) / max(len(ref), 1)
    rows.append({"file": r["file"], "cer": round(cer, 2), "ref": ref[:26], "asr": asr[:30]})

rows.sort(key=lambda x: -x["cer"])
bad = [x for x in rows if x["cer"] > 0.35]
print(f"总{len(rows)} 缺ASR{miss} | CER>0.35 疑似坏样本 {len(bad)} 条")
print("--- 坏样本(按CER降序,前25) ---")
for x in rows[:25]:
    flag = "坏" if x["cer"] > 0.35 else ""
    print(f"{x['file']:<24} CER={x['cer']:.2f} {flag} | 文:{x['ref']} => {x['asr']}")
with open(f"{ROOT}/work/uvr_pack_bad.tsv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["file", "cer", "ref", "asr"], delimiter="\t"); w.writeheader(); w.writerows(rows)
print("全表 -> work/uvr_pack_bad.tsv")