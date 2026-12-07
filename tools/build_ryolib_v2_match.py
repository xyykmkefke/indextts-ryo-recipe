# -*- coding: utf-8 -*-
"""build_ryolib_v2_match.py · 汇总 12 集对齐结果 → 凉日文台词库 v2 → 重新匹配剧场版对白。
产物：voice-ryo/out/ryo_lib_v2.tsv、recap_ryolib_v2_hits.tsv
用法：.venv-uvr\\Scripts\\python.exe tools\\build_ryolib_v2_match.py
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

OUT = ROOT / "voice-ryo" / "out"
norm = Q.norm


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    lib = []
    n_align = 0
    for ep in range(1, 13):
        ja = {}
        for r in csv.DictReader(open(ROOT / f"work/align/ep{ep:02d}_ja.tsv",
                                     encoding="utf-8"), delimiter="\t"):
            ja[int(r["line_no"])] = r["jp"]
        for r in csv.DictReader(open(ROOT / f"work/align/ep{ep:02d}_alignment.tsv",
                                     encoding="utf-8"), delimiter="\t"):
            ln = int(r["ja_line_no"])
            if ln > 0 and ln in ja:
                lib.append((f"E{ep:02d}L{ln}", ja[ln], r["confidence"]))
                n_align += 1
    for ep, qs in Q.QUOTES.items():
        for q in qs:
            lib.append((f"TVe{ep}", q, "quote"))
    for r in csv.DictReader(open(ROOT / "voice-ryo/corpus/ryo_confirmed/confirmed.tsv",
                                 encoding="utf-8"), delimiter="\t"):
        if r.get("verdict") != "quote_pass" and r.get("text", "").strip():
            lib.append(("confirmed36", r["text"], "quote"))
    seen, lib2 = set(), []
    for src, t, c in lib:
        n = norm(t)
        if not n or n in seen:
            continue
        seen.add(n)
        lib2.append((src, t, c, n))
    n_align_in = sum(1 for x in lib2 if x[2] in ("high", "med", "low"))
    print(f"对齐取回 {n_align} 条；凉日文台词库 v2(去重): {len(lib2)} 句"
          f"（对齐 {n_align_in} + 台词表/确认 {len(lib2)-n_align_in}）")
    with open(OUT / "ryo_lib_v2.tsv", "w", encoding="utf-8") as f:
        f.write("src\tconfidence\tjp\n")
        for src, t, c, _ in lib2:
            f.write(f"{src}\t{c}\t{t}\n")

    recap = []
    for part in (1, 2):
        for r in csv.DictReader(open(OUT / f"recap_part{part}_dialogue.tsv",
                                     encoding="utf-8"), delimiter="\t"):
            if r["jp"].strip():
                recap.append((part, r["start"], r["jp"]))
    hits = []
    for part, st, jp in recap:
        rn = norm(jp)
        best, bl = 0.0, ""
        for _s, t, _c, n in lib2:
            if abs(len(n) - len(rn)) > max(len(rn), len(n)) * 0.6 + 3:
                continue
            rr = difflib.SequenceMatcher(None, rn, n).ratio()
            if rr > best:
                best, bl = rr, t
        hits.append((best, part, st, jp, bl))
    rat = np.array([h[0] for h in hits])
    print(f"\n剧场版匹配（库 {len(lib2)} 句 vs 对白 {len(recap)} 句）: 均值 {rat.mean():.3f}")
    for th in (0.9, 0.8, 0.7, 0.6, 0.5):
        print(f"  >={th}: {int((rat >= th).sum())} 句 ({(rat>=th).mean()*100:.1f}%)")
    H = sorted([h for h in hits if h[0] >= 0.6], key=lambda x: -x[0])
    with open(OUT / "recap_ryolib_v2_hits.tsv", "w", encoding="utf-8") as f:
        f.write("ratio\tpart\tstart\tjp\tmatched_lib\n")
        for h in H:
            f.write(f"{h[0]:.3f}\tP{h[1]}\t{h[2]}\t{h[3]}\t{h[4]}\n")
    print(f"\n命中(>=0.6): {len(H)} 句 -> recap_ryolib_v2_hits.tsv")
    print("前 15（新增命中样例）:")
    for h in H[:15]:
        print(f"  [{h[0]:.2f}] P{h[1]} {h[3][:36]}  <= {h[4][:22]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())