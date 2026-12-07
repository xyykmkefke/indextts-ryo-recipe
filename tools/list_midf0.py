# -*- coding: utf-8 -*-
"""list_midf0.py · 列出确认集中 F0 靠近中位数（230–260Hz）且 ≥2s 的切片。"""
import csv
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
conf = list(csv.DictReader(open(r"corpus/ryo_confirmed/confirmed.tsv", encoding="utf-8"),
                           delimiter="\t"))
cand = {c["slice"]: c for c in csv.DictReader(
    open(r"corpus/candidates.tsv", encoding="utf-8"), delimiter="\t")}
items = []
for r in conf:
    c = cand.get(r["slice"])
    if c and c.get("f0_med"):
        f = float(c["f0_med"])
        if 230 <= f <= 260 and float(r["dur"]) >= 2.0:
            items.append((f, r))
items.sort(key=lambda x: abs(x[0] - 242))
for f0, r in items[:8]:
    print(f"  {f0:.0f}Hz {r['dur']:>5}s [{r['verdict'][:12]}] {r['file']}  {r['text'][:32]}")
