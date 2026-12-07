# -*- coding: utf-8 -*-
"""normalize_text.py · 再规范一层: ja_text 只保留 假名/汉字/英数 + 。！？、…ー, 去装饰符号与半角空格。
在 rebuild_text(全行段拼接)基础上做。更新 work/final_dataset_uvr/manifest.csv + audio_list_uvr.tsv。
打印变化较大的样例供核对(防误删内容)。
"""
import csv, os, re, unicodedata

ROOT = "<RYO_ROOT>"
D = f"{ROOT}/work/final_dataset_uvr"
KEEP = re.compile(r"[^\u3041-\u309F\u30A0-\u30FF\u4E00-\u9FFF\u3400-\u4DBFA-Za-z0-9。！？、…ー]")

def norm(t):
    t = unicodedata.normalize("NFKC", t)   # 全角英数->半角等
    t = KEEP.sub("", t)
    t = re.sub(r"、{2,}", "、", t)
    t = re.sub(r"。{2,}", "。", t)
    return t.strip()

man = list(csv.DictReader(open(f"{D}/manifest.csv", encoding="utf-8-sig")))
changed, big = 0, []
for r in man:
    old = r["ja_text"]; new = norm(old)
    if new and new != old:
        changed += 1
        if len(old) - len(new) >= 6:
            big.append((r["file"], old, new))
    if new:
        r["ja_text"] = new
with open(f"{D}/manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
    fd = list(man[0].keys()); w = csv.DictWriter(f, fieldnames=fd); w.writeheader(); w.writerows(man)
al = f"{ROOT}/voice-ryo/train/m3/audio_list_uvr.tsv"
with open(al, "w", encoding="utf-8") as f:
    for r in man:
        f.write(os.path.abspath(f"{D}/{r['file']}") + "\t" + r["ja_text"] + "\n")
print(f"规范化: 共{len(man)}条, 变化{changed}条; audio_list_uvr 已更新")
print("--- 删除较多(>=6字)的样例(核对是否误删内容) ---")
for fn, o, n in big[:12]:
    print(f"{fn}\n  原:{o}\n  新:{n}")