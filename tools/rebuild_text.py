# -*- coding: utf-8 -*-
"""rebuild_text.py · 修复 UVR 版 104 条训练文本: ja_text = 行段全部行拼接(修多行句缺中间行), 去非语音符号。
读 work/final_dataset_uvr/manifest.csv(file=e01_Wxx_L{a}-{b}.wav) + work/align/epXX_ja.tsv,
按 line_start..line_end 拼全部行日文, 更新 manifest + audio_list_uvr.tsv。
"""
import csv, os, re

ROOT = "<RYO_ROOT>"
D = f"{ROOT}/work/final_dataset_uvr"
STRIP = re.compile(r'[♪★☆“”《》【】「」『』\r\n]')

ja_cache = {}


def ja_of(ep):
    if ep not in ja_cache:
        ep_al = ep if ep.startswith("ep") else "ep" + ep[1:]
        d = {}
        with open(f"{ROOT}/work/align/{ep_al}_ja.tsv", encoding="utf-8") as fh:
            for row in fh:
                p = row.rstrip("\n").split("\t")
                if p and p[0].isdigit():
                    d[int(p[0])] = p[3]
        ja_cache[ep] = d
    return ja_cache[ep]


man = list(csv.DictReader(open(f"{D}/manifest.csv", encoding="utf-8-sig")))
changed = 0
for r in man:
    fn = r["file"]
    m = re.search(r"^(e\d\d)_W\d+_L(\d+)-(\d+)", fn)
    if not m:
        continue
    ep, a, b = m.group(1), int(m.group(2)), int(m.group(3))
    ja = ja_of(ep)
    full = "".join(ja.get(i, "") for i in range(a, b + 1))
    full = STRIP.sub("", full).strip()
    if full and full != r["ja_text"]:
        changed += 1
    r["ja_text"] = full or r["ja_text"]

with open(f"{D}/manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
    fd = list(man[0].keys())
    w = csv.DictWriter(f, fieldnames=fd)
    w.writeheader()
    w.writerows(man)

al = f"{ROOT}/voice-ryo/train/m3/audio_list_uvr.tsv"
with open(al, "w", encoding="utf-8") as f:
    for r in man:
        f.write(os.path.abspath(f"{D}/{r['file']}") + "\t" + r["ja_text"].replace("\t", " ") + "\n")

print(f"重建文本: 共 {len(man)} 条, 修正(补全/去符号) {changed} 条; audio_list_uvr 已更新")