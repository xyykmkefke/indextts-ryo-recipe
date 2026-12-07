# -*- coding: utf-8 -*-
"""recap_extract_dialogue.py · 解析两个剧场版(Recap Part1/Part2)的 Kitauji 双语 ass，
提取全部「日文对白」(Text - JP / Text - JP - UP)，配对中文对照，输出清单 + 统计。

产物：
  voice-ryo/out/recap_part1_dialogue.tsv  (part,start,end,dur,jp,cn)
  voice-ryo/out/recap_part2_dialogue.tsv
用法：.venv-uvr\\Scripts\\python.exe tools\\recap_extract_dialogue.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUB = ROOT / "参考" / "ぼっち・ざ・ろっく" / "字幕" / "kitsunekko"
OUT = ROOT / "voice-ryo" / "out"
TAG = re.compile(r"\{[^}]*\}")
JP_STYLES = {"Text - JP", "Text - JP - UP"}  # 仅对白；排除 Insert/OP/ED 歌词


def t2s(s: str) -> float:
    h, m, rest = s.strip().split(":")
    return int(h) * 3600 + int(m) * 60 + float(rest)


def clean(text: str) -> str:
    text = TAG.sub("", text)
    text = text.replace("\\N", "").replace("\\n", "").replace("\\h", " ")
    return re.sub(r"\s+", " ", text).strip()


def parse(path: Path):
    """返回 [(start_s, end_s, style, jp)]，仅日文对白。"""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    in_ev = False
    rows = []
    for ln in lines:
        if ln.startswith("[Events]"):
            in_ev = True
            continue
        if in_ev and ln.startswith("Dialogue:"):
            f = ln[len("Dialogue:"):].split(",", 9)
            if len(f) < 10:
                continue
            start, end, style, text = f[1].strip(), f[2].strip(), f[3].strip(), f[9]
            if style in JP_STYLES:
                jp = clean(text)
                if jp:
                    rows.append((t2s(start), t2s(end), style, jp))
    # 中文对照：按起止时间配 Text - CN
    cn_map = {}
    in_ev = False
    for ln in lines:
        if ln.startswith("[Events]"):
            in_ev = True
            continue
        if in_ev and ln.startswith("Dialogue:"):
            f = ln[len("Dialogue:"):].split(",", 9)
            if len(f) < 10:
                continue
            start, end, style, text = f[1].strip(), f[2].strip(), f[3].strip(), f[9]
            if style in ("Text - CN", "Text - CN - UP", "Insert - CN"):
                cn_map[(t2s(start), t2s(end))] = clean(text)
    out = []
    for s, e, style, jp in rows:
        out.append((s, e, jp, cn_map.get((s, e), "")))
    out.sort(key=lambda x: x[0])
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUT.mkdir(exist_ok=True)
    for part in (1, 2):
        p = SUB / f"[KitaujiSub] Bocchi the Rock! - Recap Part {part}.chs_jp.ass"
        rows = parse(p)
        fn = OUT / f"recap_part{part}_dialogue.tsv"
        with open(fn, "w", encoding="utf-8") as f:
            f.write("start\tend\tdur\tjp\tcn\n")
            for s, e, jp, cn in rows:
                f.write(f"{s:.2f}\t{e:.2f}\t{e - s:.2f}\t{jp}\t{cn}\n")
        total_dur = sum(e - s for s, e, _, _ in rows)
        span = rows[-1][1] - rows[0][0] if rows else 0
        print(f"=== Recap Part {part} ===")
        print(f"  日文对白句数: {len(rows)}")
        print(f"  首句 {rows[0][0]:.1f}s  末句止 {rows[-1][1]:.1f}s  时间跨度 {span/60:.1f} min")
        print(f"  对白净时长(句时长和): {total_dur/60:.1f} min")
        print(f"  清单 -> {fn.name}")
        print("  前 6 句样例:")
        for s, e, jp, cn in rows[:6]:
            print(f"    [{s:7.1f}-{e:7.1f}] {jp[:44]}")
    print("\n完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())