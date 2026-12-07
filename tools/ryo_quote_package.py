# -*- coding: utf-8 -*-
"""ryo_quote_package.py · 台词表切音频查重 + 复查包生成。

1) quote_clips.tsv 中 sub_text 与确认集 12 字重叠的条目剔除（已在库）
2) 剩余 NEW 条目按集排序 → quote_review.wav（连续复查音频）+ quote_new.tsv
3) clips 打包 quote_clips_new.zip
"""
from __future__ import annotations

import csv
import re as _re
import sys
import zipfile
import numpy as np
import soundfile as sf
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RYO = ROOT / "voice-ryo"
OUT = RYO / "corpus" / "ryo_round5"
CLIPS = OUT / "quote_clips"
SR = 22050


def norm(s: str) -> str:
    return _re.sub(r"[\s。、，．,.！？!?…「」『』（）()【】\[\]・～~♪♡]+", "", s or "")


def overlap(a: str, b: str, n: int = 12) -> bool:
    a, b = norm(a), norm(b)
    if len(a) < n or len(b) < n:
        return a in b or b in a
    return any(a[i:i + n] in b for i in range(len(a) - n + 1))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    man = [ln.split("\t", 1)[1] for ln in
           open(RYO / "corpus" / "ryo_train_v0" / "manifest.tsv", encoding="utf-8") if ln.strip()]
    rows = list(csv.DictReader(open(OUT / "quote_clips.tsv", encoding="utf-8"),
                               delimiter="\t"))
    keep, drop = [], []
    for r in rows:
        (drop if any(overlap(r["sub_text"], m) for m in man) else keep).append(r)
    print(f"台词表切音频 {len(rows)} 条 → 与确认集重复 {len(drop)}，新增 {len(keep)}")
    for r in drop:
        print(f"  [已在库] {r['ep']} r={r['ratio']} {r['quote'][:30]}")
    keep.sort(key=lambda r: (r["ep"], r["start"]))
    with open(OUT / "quote_new.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(keep[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(keep)
    # 复查音频
    chunks = []
    for r in keep:
        y, sr = sf.read(CLIPS / r["file"], dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        chunks.append(y)
        chunks.append(np.zeros(int(0.25 * sr), dtype="float32"))
    review = np.concatenate(chunks)
    rv = OUT / "quote_review.wav"
    sf.write(rv, review, sr)
    # zip
    with zipfile.ZipFile(OUT / "quote_clips_new.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for i, r in enumerate(keep, 1):
            z.write(CLIPS / r["file"], f"{i:03d}_{r['ep']}_{r['dur']}s.wav")
        z.write(OUT / "quote_new.tsv", "quote_new.tsv")
    print(f"复查音频 quote_review.wav {len(review)/sr/60:.1f} min；"
          f"quote_new.tsv + quote_clips_new.zip -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
