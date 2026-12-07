# -*- coding: utf-8 -*-
"""recap_match_ryolib.py · 用「已知凉台词库(86精选+36确认)」模糊匹配剧场版全部对白，
衡量基线召回（哪些剧场版句子疑似是凉说的）。纯文本匹配，不截音频。

产物：voice-ryo/out/recap_ryolib_hits.tsv (ratio,part,start,jp,matched_lib)
用法：.venv-uvr\\Scripts\\python.exe tools\\recap_match_ryolib.py
"""
from __future__ import annotations

import csv
import difflib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import ryo_quote_match as Q  # noqa: E402


def norm(s: str) -> str:
    return Q.norm(s)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    lib = []
    for ep, qs in Q.QUOTES.items():
        for q in qs:
            lib.append((f"TVe{ep}", q))
    for r in csv.DictReader(open(ROOT / "voice-ryo/corpus/ryo_confirmed/confirmed.tsv",
                                 encoding="utf-8"), delimiter="\t"):
        if r.get("verdict") != "quote_pass" and r.get("text", "").strip():
            lib.append(("confirmed36", r["text"]))
    # 去重
    seen, lib2 = set(), []
    for src, t in lib:
        n = norm(t)
        if n and n not in seen:
            seen.add(n)
            lib2.append((src, t, n))
    print(f"凉台词库(去重): {len(lib2)} 句")

    recap = []
    for part in (1, 2):
        for r in csv.DictReader(open(ROOT / f"voice-ryo/out/recap_part{part}_dialogue.tsv",
                                     encoding="utf-8"), delimiter="\t"):
            if r["jp"].strip():
                recap.append((part, r["start"], r["jp"]))
    print(f"剧场版对白: {len(recap)} 句")

    hits = []
    for part, st, jp in recap:
        rn = norm(jp)
        if not rn:
            continue
        best, bl = 0.0, ""
        for _src, t, n in lib2:
            # 长度差太大直接跳过（提速）
            if abs(len(n) - len(rn)) > max(len(rn), len(n)) * 0.6 + 3:
                continue
            rr = difflib.SequenceMatcher(None, rn, n).ratio()
            if rr > best:
                best, bl = rr, t
        hits.append((best, part, st, jp, bl))

    rat = np.array([h[0] for h in hits])
    print(f"\n相似度: 均值 {rat.mean():.3f}  中位 {np.median(rat):.3f}")
    for th in (0.9, 0.8, 0.7, 0.6, 0.5):
        print(f"  >={th}: {int((rat >= th).sum())} 句  ({ (rat>=th).mean()*100:.1f}%)")

    H = sorted([h for h in hits if h[0] >= 0.6], key=lambda x: -x[0])
    out = ROOT / "voice-ryo/out/recap_ryolib_hits.tsv"
    with open(out, "w", encoding="utf-8") as f:
        f.write("ratio\tpart\tstart\tjp\tmatched_lib\n")
        for h in H:
            f.write(f"{h[0]:.3f}\tP{h[1]}\t{h[2]}\t{h[3]}\t{h[4]}\n")
    print(f"\n命中(>=0.6): {len(H)} 句 -> {out.name}")
    print("前 25:")
    for h in H[:25]:
        print(f"  [{h[0]:.2f}] P{h[1]} {h[3][:36]}  <= {h[4][:22]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())