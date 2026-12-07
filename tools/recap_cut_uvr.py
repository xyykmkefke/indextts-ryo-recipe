# -*- coding: utf-8 -*-
"""recap_cut_uvr.py · 从 recap 的 7_HP2-UVR 人声整集，按台词命中时间切凉的完整句（合并相邻命中句）。
纯 UVR 音源（与 v1 同管线）。产物：work/recap_uvr_seg/*.wav + _index.tsv
用法：.venv-uvr\\Scripts\\python.exe tools\\recap_cut_uvr.py
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np
import soundfile as sf

ROOT = "<RYO_ROOT>"
OUT = ROOT + "/voice-ryo/out"
VOC = ROOT + "/work/recap_uvr_out"
SEG = ROOT + "/work/recap_uvr_seg"
GAP, MAXD, MIND = 1.0, 12.0, 1.5
RATIO_MIN = 0.6


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cands = []
    for r in csv.DictReader(open(OUT + "/recap_candidates.txt", encoding="utf-8"), delimiter="\t"):
        if float(r["ratio"]) < RATIO_MIN:
            continue
        cands.append((int(r["part"]), float(r["start"]), float(r["end"]), r["jp"]))
    groups = []
    for part in (1, 2):
        cs = sorted([c for c in cands if c[0] == part], key=lambda x: x[1])
        i = 0
        while i < len(cs):
            g = [cs[i]]
            j = i + 1
            while j < len(cs) and cs[j][1] - g[-1][2] <= GAP and cs[j][2] - g[0][1] <= MAXD:
                g.append(cs[j]); j += 1
            groups.append((part, g[0][1], g[-1][2], " ".join(x[3] for x in g)))
            i = j
    os.makedirs(SEG, exist_ok=True)
    data = {}
    for part in (1, 2):
        y, sr = sf.read(VOC + f"/part{part}_(Vocals)_7_HP2-UVR.wav", dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        data[part] = (y, sr)
    rows = []
    for part, st, en, jp in groups:
        dur = en - st
        if dur < MIND or dur > 13:
            continue
        y, sr = data[part]
        a, b = int(st * sr), int(en * sr)
        if b > len(y):
            continue
        seg = y[a:b]
        if len(seg) < int(sr * 0.8):
            continue
        fn = f"P{part}_{int(st * 100):07d}.wav"
        sf.write(SEG + "/" + fn, seg, sr)
        rows.append((fn, part, round(st, 2), round(en, 2), round(len(seg) / sr, 2), jp))
    with open(SEG + "/_index.tsv", "w", encoding="utf-8") as f:
        f.write("file\tpart\tstart\tend\tdur\tjp\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")
    d = np.array([r[4] for r in rows]) if rows else np.array([0.0])
    print(f"命中{len(cands)}→合并{len(groups)}组→切{MIND}-13s完整句 {len(rows)} 条, "
          f"净{d.sum()/60:.1f}min, 中位{np.median(d):.1f}s, 3-6s{int(((d>=3)&(d<6)).sum())} / >6s{int((d>=6).sum())}")
    for r in rows[:8]:
        print(f"  {r[0]} {r[4]}s | {r[5][:44]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())