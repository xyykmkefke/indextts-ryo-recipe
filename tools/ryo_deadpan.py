# -*- coding: utf-8 -*-
"""ryo_deadpan.py · timbre_deadpan.wav 候选预筛（只排序不采用，P4）。

口径（SOURCES §3.2 / PROJECT §11）：平淡档音色参考 = 凉本人 8–12s（本管线
切片上限 10s，即 ≥8s）、F0 std ≤ 18 Hz、单说话人（turn_sim 干净）、
声纹锚点 sim 达标。输出 voice-ryo/corpus/ryo_deadpan/（wav + deadpan.tsv），
最终由盲听选定一条并复制为 characters/ryo/prompts/timbre_deadpan.wav。

用法：python tools/ryo_deadpan.py [--min-sim 0.65] [--f0-std 18] [--min-dur 8]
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
    ap.add_argument("--exclude-verdicts", default="",
                    help="round 裁定目录（含 verdicts.tsv + round2.tsv）：已裁定切片从候选排除，"
                         "因候选是完整版而确认集只有裁剪版")
    ap.add_argument("--ranked", default="corpus/ryo_ranked.tsv",
                    help="排序台账（相对 voice-ryo），v2 锚点用 ryo_ranked_v2.tsv")
    ap.add_argument("--min-sim", type=float, default=0.65)
    ap.add_argument("--f0-std", type=float, default=18.0)
    ap.add_argument("--min-dur", type=float, default=8.0)
    a = ap.parse_args()
    out = RYO / "corpus" / "ryo_deadpan"
    out.mkdir(exist_ok=True)
    for old in out.glob("*.wav"):
        old.unlink()
    excl: set[str] = set()
    if a.exclude_verdicts:
        vd = RYO / a.exclude_verdicts
        vmap = {int(r["idx"]): r["verdict"]
                for r in csv.DictReader(open(vd / "verdicts.tsv", encoding="utf-8"), delimiter="\t")}
        for r in csv.DictReader(open(vd / "round2.tsv", encoding="utf-8"), delimiter="\t"):
            if vmap.get(int(r["idx"])) not in (None, "clean"):
                excl.add(r["slice"])
    with open(RYO / a.ranked, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t")
                if float(r["dur"] or 0) >= a.min_dur
                and float(r["sim"]) >= a.min_sim
                and r["f0_std"]
                and (not r.get("turn_sim") or float(r["turn_sim"]) >= 0.5)
                and "\u266a" not in (r["text"] or "")
                and r["slice"] not in excl]
    # 平淡 = F0 起伏小：按 f0_std 升序（实测自然语音 50–65Hz，规范的 18Hz
    # 是合成语音口径，套自然语音必空 —— 见 PROJECT §11 2026-12-06 行）
    rows.sort(key=lambda r: float(r["f0_std"]))
    with open(out / "deadpan.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["idx", "file", "sim", "dur", "f0_med", "f0_std", "src_tag",
                    "slice", "text", "prev_ctx", "next_ctx", "verdict"])
        for i, r in enumerate(rows, 1):
            name = f"{i:03d}_{float(r['sim']):.3f}_{r['dur']}s.wav"
            shutil.copy2(RYO / r["file"], out / name)
            prev, nxt = subs_ctx(r["src_stem"], r["slice"])
            w.writerow([i, name, r["sim"], r["dur"], r["f0_med"], r["f0_std"],
                        r["src_tag"], r["slice"], r["text"], prev, nxt, ""])
    print(f"deadpan 候选 {len(rows)} 条（sim>={a.min_sim}, dur>={a.min_dur}s，"
          f"按 f0_std 升序；自然语音实测 36–66Hz，规范的 18Hz 为合成口径）-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
