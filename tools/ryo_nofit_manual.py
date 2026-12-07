# -*- coding: utf-8 -*-
"""ryo_nofit_manual.py · NOFIT 台词手工对位：按特征片段 grep 字幕 → 切音频。

输入：下方 NOFIT 列表（ep, 特征片段）。去重：与确认集 + 已有 quote_new 12 字重叠。
输出：ryo_round5/nofit_clips/ + nofit_clips.tsv（含 きのこヘア 这类夹在已匹配行中间的）。
"""
from __future__ import annotations

import csv
import re
import sys
import soundfile as sf
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RYO = ROOT / "voice-ryo"
SRT = ROOT / "参考" / "ぼっち・ざ・ろっく" / "字幕" / "kitsunekko" / "acg_bluray_ja"
VOC = ROOT / "work" / "uvr_out"
OUT = RYO / "corpus" / "ryo_round5"

NOFIT = [
    (5, "きのこヘア"),
    (6, "圧をかけられた"),
    (10, "迷う気持ちも分かる"),
    (10, "文化祭でしょ"),
    (11, "ウジャウジャいる"),
    (11, "気絶してるだけ"),
    (11, "水着にしよう"),
    (11, "MCなんかない"),
    (12, "伝説のロックスター"),
]
STRIP = re.compile(r"[\s。、，．,.！？!?…「」『』（）()【】\[\]・～~♪♡“”\"'&\u200e\u200f\u202a-\u202e\u2066-\u2069]")


def norm(s: str) -> str:
    return STRIP.sub("", s).lower()


def parse_srt(p: Path):
    out = []
    for block in open(p, encoding="utf-8-sig").read().replace("\r", "").split("\n\n"):
        m = re.match(r"(\d+)\n(\d\d:\d\d:\d\d[,.]\d\d\d) --> (\d\d:\d\d:\d\d[,.]\d\d\d)\n(.+)",
                     block.strip())
        if m:
            def t(s):
                h, mm, rest = s.replace(",", ".").split(":")
                return int(h) * 3600 + int(mm) * 60 + float(rest)
            txt = m.group(4).replace("\n", " ").strip()
            if txt:
                out.append((t(m.group(2)), t(m.group(3)), txt))
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    outdir = OUT / "nofit_clips"
    outdir.mkdir(exist_ok=True)
    # 查重集合：确认集 + quote_new
    excl = []
    for mf in (RYO / "corpus" / "ryo_train_v0" / "manifest.tsv",
               OUT / "quote_new.tsv"):
        p = Path(mf)
        if not p.is_file():
            continue
        for ln in open(p, encoding="utf-8"):
            if not ln.strip():
                continue
            parts = ln.rstrip("\n").split("\t")
            excl.append(norm(parts[-1] if len(parts) > 1 else parts[0]))
    rows = []
    for ep, frag in NOFIT:
        subs = parse_srt(SRT / f"Bocchi the Rock S01E{ep:02d}-[1080p][BDRIP][x265.FLAC].ja[cc].srt")
        fn = norm(frag)
        found = [(a, b, t) for a, b, t in subs if fn in norm(t)]
        if not found:
            print(f"[NOFIND] e{ep:02d} {frag}")
            continue
        a, b, t = found[0]
        tn = norm(t)
        if any(overlap and (tn in e or e in tn) for e in excl for overlap in [True]):
            pass
        if any(tn == e or (len(tn) >= 12 and tn[:12] in e) or (len(e) >= 12 and e[:12] in tn)
               for e in excl):
            print(f"[DUP]   e{ep:02d} {frag}  已在库")
            continue
        y, sr = sf.read(VOC / f"S01E{ep:02d}_vocals.wav", dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        cut = y[int(max(0, a - 0.2) * sr):int((b + 0.3) * sr)]
        if len(cut) < sr:
            print(f"[SKIP]  e{ep:02d} {frag} 裁后过短")
            continue
        fn_wav = f"n_e{ep:02d}_{int(a):04d}.wav"
        sf.write(outdir / fn_wav, cut, sr)
        rows.append({"ep": f"e{ep:02d}", "start": round(a, 2), "dur": round(len(cut) / sr, 2),
                     "file": fn_wav, "frag": frag, "sub_text": t})
        print(f"[OK]    e{ep:02d} {len(cut)/sr:.1f}s  {t[:36]}")
    with open(OUT / "nofit_clips.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t") if rows else None
        if w:
            w.writeheader()
            w.writerows(rows)
    print(f"NOFIT 手工对位：{len(rows)}/{len(NOFIT)} -> {outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
