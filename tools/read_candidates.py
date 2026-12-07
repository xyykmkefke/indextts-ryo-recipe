# -*- coding: utf-8 -*-
"""read_candidates.py · 带上下文打印候选，供人工归属。"""
import csv
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
rows = list(csv.DictReader(open(r"corpus/ryo_round5/mine_candidates.tsv",
                                encoding="utf-8"), delimiter="\t"))
for i, r in enumerate(rows, 1):
    print(f"[{i}] {r['ep']} {r['start']}-{r['end']} ({r['hit']})")
    print(f"    ←前: {r['prev'][:40]}")
    print(f"    ■本: {r['text']}")
    print(f"    后→: {r['next'][:40]}")
