# -*- coding: utf-8 -*-
"""ryo_round2.py · 生成第二轮盲听集（锚点排序 top，默认 sim>=0.75）。

输出 voice-ryo/corpus/ryo_round2/：NNN_sim.wav（按 sim 降序）+ round2.tsv
（sim/文本/前后上下文，从 subs.csv 取）。听的时候对照 prev_ctx/next_ctx 判断
说话人；确认/否认结果记到 round2.tsv 手工加 verdict 列即可。

用法：python tools/ryo_round2.py [--min-sim 0.75]
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RYO = ROOT / "voice-ryo"
WORK = ROOT / "work"


def subs_ctx(stem: str, slice_name: str) -> tuple[str, str]:
    p = WORK / "slices" / stem / "subs.csv"
    if not p.is_file():
        return "", ""
    with open(p, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["file"] == slice_name:
                return r.get("prev_ctx", ""), r.get("next_ctx", "")
    return "", ""


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", default="", help="排除台账（含 slice 列，如 ryo_confirmed/confirmed.tsv）")
    ap.add_argument("--ranked", default="corpus/ryo_ranked.tsv")
    ap.add_argument("--out", default="corpus/ryo_round2")
    ap.add_argument("--top", type=int, default=0, help="只取前 N 条（0=不限）")
    ap.add_argument("--min-sim", type=float, default=0.75)
    a = ap.parse_args()
    out = RYO / a.out
    out.mkdir(exist_ok=True)
    for old in out.glob("*.wav"):
        old.unlink()
    with open(RYO / a.ranked, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t")
                if float(r["sim"]) >= a.min_sim]
    if a.exclude and Path(RYO / a.exclude).is_file():
        done = {r["slice"] for r in csv.DictReader(open(RYO / a.exclude, encoding="utf-8"), delimiter="\t")}
        rows = [r for r in rows if r["slice"] not in done]
    if a.top:
        rows = rows[:a.top]
    with open(out / (out.name + ".tsv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["idx", "file", "sim", "src_tag", "slice", "dur", "f0_med",
                    "text", "prev_ctx", "next_ctx", "verdict"])
        for i, r in enumerate(rows, 1):
            name = f"{i:03d}_{float(r['sim']):.3f}.wav"
            shutil.copy2(RYO / r["file"], out / name)
            prev, nxt = subs_ctx(r["src_stem"] if "src_stem" in r else "", r["slice"])
            # ryo_ranked.tsv 无 src_stem，从 corpus 台账补
            w.writerow([i, name, r["sim"], r["src_tag"], r["slice"], r["dur"],
                        r["f0_med"], r["text"], prev, nxt, ""])
    print(f"盲听集 {len(rows)} 条（{Path(a.ranked).name} sim>={a.min_sim}" +
          (f"，top {a.top}" if a.top else "") + f"）-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
