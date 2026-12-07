# -*- coding: utf-8 -*-
"""list_round2_passed.py · 打印 round2 通过清单（含处理方式与保留文本）。"""
import csv
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
rows = [r for r in csv.DictReader(
    open(r"corpus/ryo_confirmed/confirmed.tsv", encoding="utf-8"), delimiter="\t")
    if r["file"].startswith("round2")]
rows.sort(key=lambda r: int(r["idx"]))
label = {"clean": "整条", "keep_all": "整条", "tail": "去尾", "drop_head": "去头",
         "keep_first": "保前半", "keep_latter": "保后半", "head_only": "只留开头",
         "tail_only": "只留最后", "middle_only": "只留中间"}
print(f"=== round2 通过 {len(rows)} 条 ===")
for r in rows:
    print(f"#{int(r['idx']):>3}  {label.get(r['verdict'], r['verdict'])}  "
          f"{r['dur']:>5}s  {r['text'][:40]}")
