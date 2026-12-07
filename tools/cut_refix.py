# -*- coding: utf-8 -*-
"""cut_refix.py (index-tts venv) · 按 note 精修待修条: 去掉指定他人短词 / 末尾动静切到干净语音末。
从原 clip 内按词时间重切, 输出 work/pool_refixed/ + refixed.tsv。
- note 含'特殊演绎' -> 跳过(保留原, 待用户说明)
- note 含 ええ/あっ/はい/えっ/ぐあ -> 删含该词元的词, 保留其余, 边界=保留词首尾
- note 含'最后混了一点动静' -> 保留全部词, 尾部切到最后词end+0.08(去掉词后动静)
"""
import csv, json, os
import soundfile as sf

ROOT = "<RYO_ROOT>"
OUT = f"{ROOT}/work/pool_refixed"; os.makedirs(OUT, exist_ok=True)
for f in os.listdir(OUT):
    if f.endswith(".wav"):
        os.remove(os.path.join(OUT, f))

rows = list(csv.DictReader(open(f"{ROOT}/work/final_tofix.tsv", encoding="utf-8-sig"), delimiter="\t"))
W = json.load(open(f"{ROOT}/work/refix_words.json", encoding="utf-8"))

def badwords(note):
    bw = set()
    for kw in ("ええ", "あっ", "はい", "えっ", "ぐあ"):
        if kw in note:
            bw.add(kw)
    return bw

res = []
for r in rows:
    key = r["key"]; note = r["note"]
    if "特殊演绎" in note:
        res.append({**r, "status": "skip(特殊演绎待说明)", "new_dur": r["dur"]}); continue
    if key not in W:
        res.append({**r, "status": "no_words", "new_dur": r["dur"]}); continue
    words = W[key]["words"]; bw = badwords(note)
    keep = [w for w in words if not any(b in w[2] for b in bw)]
    if not keep:
        res.append({**r, "status": "all_cut", "new_dur": r["dur"]}); continue
    s = max(0.0, keep[0][0] - 0.05); e = keep[-1][1] + 0.08
    y, sr = sf.read(f"{ROOT}/work/{r['src']}", dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    seg = y[int(s * sr):int(e * sr)]
    nd = len(seg) / sr
    fn = os.path.basename(r["src"])
    sf.write(f"{OUT}/{fn}", seg, sr)
    res.append({**r, "status": "ok" if nd >= 2.0 else "short(<2s)", "new_dur": round(nd, 2),
                "new_s": round(s, 2), "new_e": round(e, 2),
                "cut_words": "|".join(w[2].strip() for w in words if w not in keep)})

with open(f"{OUT}/refixed.tsv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["key", "src", "note", "status", "old_dur", "new_dur", "new_s", "new_e", "cut_words", "ja_text", "asr"], delimiter="\t")
    w.writeheader()
    for r in res:
        w.writerow({k: r.get(k, "") for k in w.fieldnames})
from collections import Counter
print("精修结果:", dict(Counter(r["status"] for r in res)))
for r in res:
    print(f"  {os.path.basename(r['src']):<22} {r['status']:<18} {r['old_dur']}s->{r.get('new_dur')}s  去掉:{r.get('cut_words','')}  [{r['note']}]")