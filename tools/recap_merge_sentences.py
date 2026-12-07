# -*- coding: utf-8 -*-
"""recap_merge_sentences.py · 把剧场版里"时间紧邻的凉命中句"合并成完整长句(≥~3s)，
输出统一音源(纯剧场版5.1)的完整句训练切片。滤掉短应答碎片。
产物：work/recap_full/*.wav + _index.tsv
用法：.venv-uvr\\Scripts\\python.exe tools\\recap_merge_sentences.py
"""
from __future__ import annotations

import csv
import os
import sys

import soundfile as sf

ROOT = "<RYO_ROOT>"
OUT = ROOT + "/voice-ryo/out"
GAP = 1.0        # 相邻句间隔 <=1s 才合并（中间无他人长间隔）
MAXD = 12.0      # 单组最长 12s
MIND = 1.0       # 时长下限放宽到1s(保留"完整短句"，纯碎片/应答靠后续ASR判据剔)
RATIO_MIN = 0.6  # 命中阈值(放宽以扩量，后续质检会筛掉误匹配)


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
            while j < len(cs) and cs[j][1] - g[-1][2] <= GAP and (cs[j][2] - g[0][1]) <= MAXD:
                g.append(cs[j])
                j += 1
            st, en = g[0][1], g[-1][2]
            jp = " ".join(x[3] for x in g)
            groups.append((part, st, en, round(en - st, 2), len(g), jp))
            i = j

    data = {}
    for part in (1, 2):
        y, sr = sf.read(ROOT + f"/work/recap_center/part{part}.wav", dtype="float32")
        data[part] = (y, sr)
    os.makedirs(ROOT + "/work/recap_full", exist_ok=True)
    rows = []
    for part, st, en, dur, ng, jp in groups:
        if dur < MIND:
            continue
        y, sr = data[part]
        seg = y[int(st * sr):int(en * sr)]
        fn = f"P{part}_{int(st * 100):07d}.wav"
        sf.write(ROOT + f"/work/recap_full/{fn}", seg, sr)
        rows.append((fn, part, round(st, 2), round(en, 2), round(len(seg) / sr, 2), ng, jp))
    with open(ROOT + "/work/recap_full/_index.tsv", "w", encoding="utf-8") as f:
        f.write("file\tpart\tstart\tend\tdur\tngroup\tjp\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")

    import numpy as np
    durs = np.array([r[4] for r in rows]) if rows else np.array([0])
    print(f"原命中句 {len(cands)} 条 → 合并成 {len(groups)} 组 → 时长>= {MIND}s 的完整句 {len(rows)} 条")
    print(f"净时长 {durs.sum()/60:.1f} min | 时长中位 {np.median(durs):.1f}s | 3-6s {int(((durs>=3)&(durs<6)).sum())} / >=6s {int((durs>=6).sum())}")
    print("前 8:")
    for r in rows[:8]:
        print(f"  {r[0]} ({r[4]}s, {r[5]}句合并) | {r[6][:44]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())