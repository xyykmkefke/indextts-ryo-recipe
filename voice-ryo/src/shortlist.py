# -*- coding: utf-8 -*-
"""shortlist.py · 从 candidates.tsv 拉凉的候选短名单（人工盲听用）v2。

三重过滤（PROJECT §11 / spk_probe 实测结论：F0 不能单独定位凉）：
  1. QC PASS/WARN + 有文本 + turn_sim 干净（>=0.5 或未判定）
  2. F0 落在 profile 区间附近（默认 155–232 Hz）
  3. 台词含凉相关词（--all 可关闭）
每条附字幕命中文本与前后文（从 work/slices/<stem>/subs.csv 取），供盲听时
对照说话序列判断。最终采用仍靠人工（P4）。

用法：python src/shortlist.py [--f0-lo 155] [--f0-hi 232] [--all] [--min-dur 3]
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT.parent / "work"
CAND = ROOT / "corpus" / "candidates.tsv"
OUT = ROOT / "corpus" / "shortlist_ryo"

KEYWORDS = re.compile(
    r"ベース|借|貸|金|バイト|無料|安い|ライブ|バンド|練習|リョウ|涼|しゃかり|"
    r"シュガ|スパ|ダム|ひひ|ふふ|どうでも|別に|カラオケ|ケーキ|食べ|ふーん|へー")


def subs_ctx(stem: str, slice_name: str) -> tuple[str, str, str]:
    """切片的字幕命中 + 前后文（无则空串）。"""
    p = WORK / "slices" / stem / "subs.csv"
    if not p.is_file():
        return "", "", ""
    with open(p, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["file"] == slice_name:
                return r.get("sub_text", ""), r.get("prev_ctx", ""), r.get("next_ctx", "")
    return "", "", ""


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--f0-lo", type=float, default=155)
    ap.add_argument("--f0-hi", type=float, default=232)
    ap.add_argument("--min-dur", type=float, default=3.0)
    ap.add_argument("--all", action="store_true", help="不看关键词，F0 区间内全列")
    a = ap.parse_args()

    with open(CAND, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    ok = [r for r in rows if r["note"] in ("PASS", "WARN(lead/tail)") and r["text"]]
    clean = [r for r in ok if not r.get("turn_sim") or float(r["turn_sim"]) >= 0.5]
    lo = [r for r in clean
          if a.f0_lo <= float(r["f0_med"] or 0) <= a.f0_hi and float(r["dur"] or 0) >= a.min_dur]
    hit = lo if a.all else [r for r in lo if KEYWORDS.search(r["text"])]

    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.wav"):
        old.unlink()
    with open(OUT / "shortlist.tsv", "w", encoding="utf-8") as f:
        f.write("idx\tfile\tf0\tdur\ttext_src\tturn_sim\ttext\tprev_ctx\tnext_ctx\n")
        for i, r in enumerate(sorted(hit, key=lambda x: float(x["f0_med"])), 1):
            name = f"{i:03d}_{float(r['f0_med']):.0f}Hz_{r['src_tag']}.wav"
            shutil.copy2(ROOT / r["file"], OUT / name)
            sub, prev, nxt = subs_ctx(r["src_stem"], r["slice"])
            f.write(f"{i}\t{name}\t{r['f0_med']}\t{r['dur']}\t{r.get('text_src','')}\t"
                    f"{r.get('turn_sim','')}\t{r['text']}\t{prev}\t{nxt}\n")
    print(f"台账 {len(rows)} → 通过 {len(ok)} → turn 干净 {len(clean)} → "
          f"F0 {a.f0_lo}-{a.f0_hi}Hz & ≥{a.min_dur}s {len(lo)} → "
          f"{'全部' if a.all else '含凉相关词'} {len(hit)}")
    print(f"短名单 -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
