# -*- coding: utf-8 -*-
"""recap_vs_tv_compare.py · 对比 TV 完整字幕(12集) 与 剧场版(Recap)全部对白，量化台词出入。
方法：字符 bigram 倒排索引取候选 + difflib 精算相似度（无需第三方库，快）。
用法：.venv-uvr\\Scripts\\python.exe tools\\recap_vs_tv_compare.py
"""
from __future__ import annotations

import csv
import difflib
import glob
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRTDIR = ROOT / "参考" / "ぼっち・ざ・ろっく" / "字幕" / "kitsunekko" / "acg_bluray_ja"
OUT = ROOT / "voice-ryo" / "out"
STRIP = re.compile(r"[\s\W_]+", re.UNICODE)


def norm(s: str) -> str:
    return STRIP.sub("", s or "")


def parse_srt(p: Path):
    out = []
    for b in p.read_text(encoding="utf-8-sig").replace("\r", "").split("\n\n"):
        lines = [x for x in b.strip().split("\n") if x.strip()]
        if len(lines) >= 3 and "-->" in lines[1]:
            t = " ".join(lines[2:])
            t = re.sub(r"<[^>]+>", "", t)
            t = re.sub(r"\{[^}]*\}", "", t)
            if norm(t):
                out.append(t.strip())
    return out


def bgset(s: str):
    return {s[i:i + 2] for i in range(len(s) - 1)}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tv = []
    for f in sorted(glob.glob(str(SRTDIR / "*.srt"))):
        tv += parse_srt(Path(f))
    recap = []
    for part in (1, 2):
        for r in csv.DictReader(open(OUT / f"recap_part{part}_dialogue.tsv", encoding="utf-8"),
                                delimiter="\t"):
            if r["jp"].strip():
                recap.append((part, r["jp"]))
    print(f"TV 字幕句 {len(tv)} | 剧场版对白句 {len(recap)}")

    tvn = [norm(s) for s in tv]
    idx = defaultdict(list)
    for i, s in enumerate(tvn):
        for bg in bgset(s):
            idx[bg].append(i)

    def best(rn):
        cnt = defaultdict(int)
        for bg in bgset(rn):
            lst = idx.get(bg)
            if lst:
                for i in lst:
                    cnt[i] += 1
        if not cnt:
            return 0.0, -1
        top = sorted(cnt, key=cnt.get, reverse=True)[:8]
        b, bi = -1.0, -1
        for i in top:
            rr = difflib.SequenceMatcher(None, rn, tvn[i]).ratio()
            if rr > b:
                b, bi = rr, i
        return b, bi

    ratios = []
    worst = []
    for part, jp in recap:
        b, bi = best(norm(jp))
        ratios.append(b)
        worst.append((b, part, jp, tv[bi] if bi >= 0 else ""))
    r = np.array(ratios)

    def pct(cond):
        return float(np.mean(cond) * 100)

    print("\n=== 剧场版对白 在 TV 字幕中的最佳匹配相似度分布 ===")
    print(f"  均值 {r.mean():.3f}  中位 {np.median(r):.3f}")
    print(f"  >=0.90 (几乎一致)     : {pct(r>=0.9):5.1f}%")
    print(f"  0.70~0.90 (基本一致)  : {pct((r>=0.7)&(r<0.9)):5.1f}%")
    print(f"  0.50~0.70 (部分出入)  : {pct((r>=0.5)&(r<0.7)):5.1f}%")
    print(f"  <0.50  (出入大/新台词): {pct(r<0.5):5.1f}%")
    print(f"  >=0.70 合计(基本对得上): {pct(r>=0.7):5.1f}%")

    print("\n=== 出入最大的 12 句(剧场版台词 -> TV 最相似句) ===")
    worst.sort(key=lambda x: x[0])
    for b, part, jp, tvm in worst[:12]:
        print(f"  [P{part} r={b:.2f}] 剧:{jp[:30]}")
        print(f"                TV:{tvm[:30]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())