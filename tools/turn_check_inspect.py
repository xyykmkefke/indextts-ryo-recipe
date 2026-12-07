# -*- coding: utf-8 -*-
"""turn_check_inspect.py · 抽查 turn_sim 两端的 ASR 文本，校准多人切片阈值。"""
import csv
import json
from pathlib import Path

W = Path(r"<RYO_ROOT>\work\slices")
ASR = Path(r"<RYO_ROOT>\work\asr")
for ep in ["S01E01_vocals", "S01E03_vocals"]:
    turn = {}
    for r in csv.DictReader(open(W / ep / "turn.csv", encoding="utf-8-sig"), delimiter="\t"):
        if r["turn_sim"]:
            turn[r["file"]] = float(r["turn_sim"])
    items = sorted(turn.items(), key=lambda x: x[1])
    print(f"== {ep} ==  n={len(items)}")
    for label, pick in [("高sim(应单人)", items[-3:]), ("低sim(应多人)", items[:3])]:
        print(f"-- {label}")
        for f, s in pick:
            jl = ASR / (f.replace(".wav", ".jsonl"))
            texts = []
            if jl.exists():
                for line in open(jl, encoding="utf-8"):
                    t = json.loads(line).get("text", "")
                    if t:
                        texts.append(t)
            joined = " | ".join(texts)[:64]
            print(f"   {s:.3f}  {joined}")
