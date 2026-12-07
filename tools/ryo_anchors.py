# -*- coding: utf-8 -*-
"""ryo_anchors.py · 按盲听裁定生成凉的声纹锚点（2026-12-06 首轮 16 条裁定）。

裁定（idx=shortlist.tsv 行号）：
  4 全句 / 5 首句 / 6 去尾 / 7 去尾 / 9 去尾 / 11 去尾 / 13 全句 / 14 全句（15 与 14 同句弃）
「去尾」用字幕句边界切音频（sub 行末时刻 − 切片起点 + 0.3s pad），
保证锚点里不残留其他说话人。

输出 voice-ryo/corpus/anchors/ryo/NNN.wav + anchors.tsv（溯源：切片/保留文本/时刻）。
"""
from __future__ import annotations

import csv
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
RYO = ROOT / "voice-ryo"
WORK = ROOT / "work"
SHORT = RYO / "corpus" / "shortlist_ryo"
OUT = RYO / "corpus" / "anchors" / "ryo"
SRT_DIR = ROOT / "参考" / "ぼっち・ざ・ろっく" / "字幕" / "kitsunekko" / "acg_bluray_ja"
RECAP_ASS = {"recap1": ROOT / "参考" / "ぼっち・ざ・ろっく" / "字幕" / "kitsunekko"
             / "[KitaujiSub] Bocchi the Rock! - Recap Part 1.chs_jp.ass",
             "recap2": ROOT / "参考" / "ぼっち・ざ・ろっく" / "字幕" / "kitsunekko"
             / "[KitaujiSub] Bocchi the Rock! - Recap Part 2.chs_jp.ass"}

KEEP = {4: "all", 5: "sub:1", 6: "sub:1-2", 7: "sub:1-2", 9: "sub:1",
        11: "sub:1-2", 13: "all", 14: "all"}
PAD_END = 0.3


def parse_srt(p: Path) -> list[tuple[float, float, str]]:
    out = []
    for block in open(p, encoding="utf-8-sig").read().replace("\r", "").split("\n\n"):
        m = re.match(r"(\d+)\n(\d\d:\d\d:\d\d[,.]\d\d\d) --> (\d\d:\d\d:\d\d[,.]\d\d\d)\n(.+)",
                     block.strip())
        if m:
            def t(s: str) -> float:
                h, mm, rest = s.replace(",", ".").split(":")
                return int(h) * 3600 + int(mm) * 60 + float(rest)
            out.append((t(m.group(2)), t(m.group(3)), m.group(4).replace("\n", " ").strip()))
    return out


def parse_ass_jp(p: Path) -> list[tuple[float, float, str]]:
    """Kitauji 双语 ASS → 仅 Text - JP 对白行。"""
    out = []
    for line in open(p, encoding="utf-8-sig"):
        if not line.startswith("Dialogue:"):
            continue
        parts = line.split(",", 9)
        if len(parts) < 10 or not parts[3].strip().startswith("Text - JP"):
            continue
        def t(s: str) -> float:
            h, mm, rest = s.split(":")
            return int(h) * 3600 + int(mm) * 60 + float(rest)
        txt = re.sub(r"\{[^}]*\}", "", parts[9]).replace("\\N", " ").strip()
        if txt:
            out.append((t(parts[1]), t(parts[2]), txt))
    return out


def matched_sub_lines(tag: str, st: float, en: float) -> list[tuple[float, float, str]]:
    """tag = e0x（ACG srt）或 recap1/2（Kitauji ass）。"""
    if tag.startswith("recap"):
        subs = parse_ass_jp(RECAP_ASS[tag])
    else:
        srt = SRT_DIR / f"Bocchi the Rock S01E{tag[1:]}-[1080p][BDRIP][x265.FLAC].ja[cc].srt"
        subs = parse_srt(srt)
    return [(a, b, x) for a, b, x in subs if a < en - 0.1 and b > st + 0.1]


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {int(r["idx"]): r for r in csv.DictReader(open(SHORT / "shortlist.tsv",
                                                         encoding="utf-8"), delimiter="\t")}
    with open(RYO / "corpus" / "candidates.tsv", encoding="utf-8") as f:
        cands = list(csv.DictReader(f, delimiter="\t"))

    manifest = []
    for n, i in enumerate(sorted(KEEP), 1):
        r = rows[i]
        # 回查台账：F0（0.005Hz 内）+ 文本全等 → 唯一命中
        hit = [c for c in cands
               if abs(float(c["f0_med"] or 0) - float(r["f0"])) < 0.005
               and (c["text"] or "").strip() == r["text"].strip()]
        if not hit:
            print(f"[SKIP] idx{i}: 台账未命中 F0={r['f0']}")
            continue
        cand = hit[0]
        tag = cand["src_tag"]
        st = float(cand["start"])
        end = float(cand["end"])
        src = RYO / cand["file"]
        y, sr = sf.read(src, dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)

        spec = KEEP[i]
        if spec == "all":
            kept_lines = [ln.strip() for ln in r["text"].split("|")]
            keep_to = end - st
        else:
            if tag not in ("recap1", "recap2") and not re.match(r"e\d+$", tag):
                print(f"[SKIP] idx{i}: 未知来源标签 {tag}")
                continue
            lines = matched_sub_lines(tag, st, end)
            k = int(spec.split(":")[1].split("-")[-1])
            if len(lines) < k:
                print(f"[SKIP] idx{i}: 字幕行不足（{len(lines)}<{k}）")
                continue
            kept_lines = [x[2] for x in lines[:k]]
            keep_to = lines[k - 1][1] - st + PAD_END
        cut = y[: int(keep_to * sr)]
        out = OUT / f"ryo_{n:02d}_{tag}_{float(cand['f0_med']):.0f}Hz.wav"
        sf.write(out, cut, sr)
        manifest.append({"file": out.name, "src_slice": cand["slice"], "src_stem": cand["src_stem"],
                         "keep": spec, "dur": round(len(cut) / sr, 2),
                         "f0_med": cand["f0_med"], "turn_sim": cand.get("turn_sim", ""),
                         "text": " ".join(kept_lines)})
        print(f"[OK] idx{i} -> {out.name}  {len(cut)/sr:.2f}s  {' '.join(kept_lines)[:40]}")

    with open(OUT / "anchors.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(manifest)
    print(f"锚点 {len(manifest)} 条 -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
