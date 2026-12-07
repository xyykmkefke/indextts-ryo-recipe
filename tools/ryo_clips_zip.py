# -*- coding: utf-8 -*-
"""ryo_clips_zip.py · 从 confirmed.tsv 直接打包逐条切片 zip（不经过可被锁定的文件夹）。

zip 内条目与 review_passed.wav 顺序一致：NNN_<集>_<时长>s.wav + clips_ledger.tsv。
"""
from __future__ import annotations

import csv
import sys
import zipfile
from pathlib import Path

RYO = Path(__file__).resolve().parent.parent / "voice-ryo"
CONF = RYO / "corpus" / "ryo_confirmed"
OUT = RYO / "corpus" / "ryo_train_v0" / "clips.zip"


def key(r: dict) -> tuple:
    order = [f"e{i:02d}" for i in range(1, 13)]
    for k, v in [(k, i) for i, k in enumerate(order, 1)]:
        if f"_{k}_" in r["file"] or r["file"].endswith(f"_{k}.wav"):
            return (0, v, r["file"])
    return (1, 0, r["file"])


def main() -> int:
    rows = list(csv.DictReader(open(CONF / "confirmed.tsv", encoding="utf-8"),
                               delimiter="\t"))
    rows.sort(key=key)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for i, r in enumerate(rows, 1):
            z.write(CONF / r["file"], f"{i:03d}_{r['src_tag']}_{r['dur']}s.wav")
        z.write(CONF / "confirmed.tsv", "clips_ledger.tsv")
    print(f"clips.zip: {len(rows)} 条 -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
