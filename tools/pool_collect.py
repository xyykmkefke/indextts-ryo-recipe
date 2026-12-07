# -*- coding: utf-8 -*-
"""pool_collect.py · 汇总各集 final_eXX 的切句+校验, 按规则筛选, 输出全季清单。

筛选规则(可调): 保留 dur>=KEEP_DUR 且 noise<=KEEP_NOISE 且 无 LONG/SHORT 内容异常;
  TAILCUT/uncertain 保留但标记(便于人工听).
输出:
  work/pool_final/<ep>_<file>.wav   全部保留clip
  work/pool_final/summary.csv       每集 total/keep/keep_dur
  work/pool_final/all_keep.tsv      保留清单
  work/pool_final/review.tsv        被弃清单+原因(供复核)
用法: python pool_collect.py   (系统python即可, 纯文件操作)
"""
import glob, csv, os, shutil

ROOT = "<RYO_ROOT>"
OUT = f"{ROOT}/work/pool_final"
KEEP_DUR = 2.0
KEEP_NOISE = 0.0002

os.makedirs(OUT, exist_ok=True)
for old in glob.glob(f"{OUT}/*.wav"):
    os.remove(old)

summary, all_keep, review = [], [], []
for d in sorted(glob.glob(f"{ROOT}/work/final_e*")):
    ep = os.path.basename(d)
    man = os.path.join(d, "manifest.csv")
    ver = os.path.join(d, "verify.csv")
    if not (os.path.exists(man) and os.path.exists(ver)):
        print(f"[{ep}] 缺 manifest/verify, 跳过")
        continue
    vrows = list(csv.DictReader(open(ver, encoding="utf-8-sig")))
    keep = 0; kt = 0.0
    for v in vrows:
        try:
            dur = float(v["dur"]); nz = float(v["noise"])
        except (ValueError, KeyError):
            continue
        flag = v.get("flag", "")
        note = v.get("conf", "") + v.get("note", "")
        reasons = []
        if dur < KEEP_DUR:
            reasons.append("短<2s")
        if nz > KEEP_NOISE:
            reasons.append("噪声高")
        if "LONG" in flag:
            reasons.append("内容过长")
        if "SHORT" in flag:
            reasons.append("内容过短")
        rec = {"ep": ep, "file": v["file"], "ja_text": v.get("ja_text", ""),
               "dur": round(dur, 2), "noise": nz, "flag": flag, "asr": v.get("asr", "")}
        if reasons:
            rec["reason"] = "|".join(reasons)
            review.append(rec)
        else:
            src = os.path.join(d, v["file"])
            if os.path.exists(src):
                shutil.copy(src, os.path.join(OUT, f"{ep}_{v['file']}"))
            all_keep.append(rec)
            keep += 1; kt += dur
    summary.append({"ep": ep, "total": len(vrows), "keep": keep, "keep_dur": round(kt, 1)})

with open(f"{OUT}/summary.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["ep", "total", "keep", "keep_dur"]); w.writeheader(); w.writerows(summary)
def dump(name, rows, fields):
    with open(f"{OUT}/{name}", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t"); w.writeheader(); w.writerows(rows)
dump("all_keep.tsv", all_keep, ["ep", "file", "ja_text", "dur", "noise", "flag", "asr"])
dump("review.tsv", review, ["ep", "file", "ja_text", "dur", "noise", "flag", "reason", "asr"])

print("=== 各集保留 ===")
for s in summary:
    print(f"  {s['ep']}: 总{s['total']} 留{s['keep']} ({s['keep_dur']}s)")
tot = sum(s['keep'] for s in summary); totd = sum(s['keep_dur'] for s in summary)
print(f"=== 全季保留 {tot} 条 / {totd:.1f}s ; 待复核(弃) {len(review)} 条 -> review.tsv ===")