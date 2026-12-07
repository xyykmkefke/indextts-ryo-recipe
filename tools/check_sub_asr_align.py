# -*- coding: utf-8 -*-
"""check_sub_asr_align.py · 校验"字幕全行段原文"与"音频ASR转写"的一致性。
- 字幕原文 = epXX_ja.tsv 按 [line_start,line_end] 拼全部行(非首末行).
- ASR = work/asr/<stem>.jsonl (final_dataset_uvr 的 104 条转写).
- 低差=字幕≈音频(双确认对齐,可放心训);高差=待甄别(字幕省略/错位 OR ASR听错).
输出 work/sub_asr_align.tsv + 三档统计 + 高差清单。
"""
import csv, json, os, re

ROOT = "<RYO_ROOT>"
D = f"{ROOT}/work/final_dataset_uvr"
PUNCT = " 　、。！？…「」『』・!?,♪★☆“”《》【】ー"

ja_cache = {}


def ja_of(ep):
    if ep not in ja_cache:
        ep_al = "ep" + ep[1:]
        d = {}
        with open(f"{ROOT}/work/align/{ep_al}_ja.tsv", encoding="utf-8") as fh:
            for row in fh:
                p = row.rstrip("\n").split("\t")
                if p and p[0].isdigit():
                    d[int(p[0])] = p[3]
        ja_cache[ep] = d
    return ja_cache[ep]


def norm(t):
    import unicodedata
    t = unicodedata.normalize("NFKC", t)
    out = []
    for c in t:
        if c.isalnum():  # 英数 + 假名 + 汉字; 去标点/空格/控制符/♪/‪/&lrm;
            o = ord(c)
            if 0x30A1 <= o <= 0x30F6:   # 片假名 -> 平假名(音同统一, 压 ASR 假名差异)
                out.append(chr(o - 0x60))
            else:
                out.append(c)
    return "".join(out)


def lev(a, b):
    a, b = list(a), list(b)
    dp = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev = dp[0]; dp[0] = i
        for j, y in enumerate(b, 1):
            cur = dp[j]; dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (x != y)); prev = cur
    return dp[-1]


man = list(csv.DictReader(open(f"{D}/manifest.csv", encoding="utf-8-sig")))
res = []
miss = 0
for r in man:
    ep = r["ep"]; a = int(r["line_start"]); b = int(r["line_end"])
    stem = os.path.splitext(r["file"])[0]
    jp = f"{ROOT}/work/asr/{stem}.jsonl"
    if not os.path.exists(jp):
        miss += 1; continue
    sub = "".join(ja_of(ep).get(i, "") for i in range(a, b + 1))
    asr = "".join(json.loads(l)["text"] for l in open(jp, encoding="utf-8")).replace(" ", "")
    ns, na = norm(sub), norm(asr)
    cer = lev(ns, na) / max(len(ns), 1)
    res.append({"file": r["file"], "ep": ep, "cer": round(cer, 3),
                "sub": sub[:40], "asr": asr[:40]})

res.sort(key=lambda x: -x["cer"])
hi = [x for x in res if x["cer"] > 0.35]
mid = [x for x in res if 0.15 < x["cer"] <= 0.35]
lo = [x for x in res if x["cer"] <= 0.15]
print(f"总 {len(res)} (缺ASR {miss}) | 字幕≈音频(≤0.15) {len(lo)} | 中(0.15-0.35) {len(mid)} | 高(>0.35待甄别) {len(hi)}")
print("--- 高差(>0.35)清单: 可能是字幕省略/错位, 或 ASR听错, 需甄别 ---")
for x in hi[:25]:
    print(f"{x['file']:<24} CER={x['cer']:.2f} | 字幕:{x['sub']} | ASR:{x['asr']}")
with open(f"{ROOT}/work/sub_asr_align.tsv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["file", "ep", "cer", "sub", "asr"], delimiter="\t")
    w.writeheader(); w.writerows(res)
print("全表 -> work/sub_asr_align.tsv")