# -*- coding: utf-8 -*-
"""subs_align.py · 外部字幕 ↔ 切片对齐（SOURCES §5 台词口径升级：字幕优先，ASR 兜底）。

来源（kitsunekko，均验证与 BD Remux 时间轴一致，偏差 ~0.3s）：
  TV  12 集   参考ぼっち・ざ・ろっく字幕/kitsunekko/acg_bluray_ja/*.srt
  Recap 前後編 参考ぼっち・ざ・ろっく字幕/kitsunekko/[KitaujiSub] *.chs_jp.ass
输出 work/slices/<stem>/subs.csv：file, start, end, sub_text, prev_ctx, next_ctx,
sub_n（命中行数）。命中 = 字幕行与切片窗口重叠 >0.1s。
说话人归属：字幕本身不带角色名；sub_text + 前后文 + turn.csv + 锚点声纹
共同构成打标证据，最终人工定（P4）。

用法：python tools/subs_align.py <slices_stem> <subtitle_path>
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

SLICES = Path(r"<RYO_ROOT>\work\slices")


def parse_srt(p: Path) -> list[tuple[float, float, str]]:
    out = []
    for block in open(p, encoding="utf-8-sig").read().replace("\r", "").split("\n\n"):
        m = re.match(r"(\d+)\n(\d\d:\d\d:\d\d[,.]\d\d\d) --> (\d\d:\d\d:\d\d[,.]\d\d\d)\n(.+)",
                     block.strip())
        if m:
            def t(s: str) -> float:
                h, mm, rest = s.replace(",", ".").split(":")
                return int(h) * 3600 + int(mm) * 60 + float(rest)
            txt = m.group(4).replace("\n", " ").strip()
            if txt:  # 去掉整行都是歌词标记/纯符号的
                out.append((t(m.group(2)), t(m.group(3)), txt))
    return out


def parse_ass(p: Path) -> list[tuple[float, float, str]]:
    out = []
    for line in open(p, encoding="utf-8-sig"):
        if not line.startswith("Dialogue:"):
            continue
        parts = line.split(",", 9)
        if len(parts) < 10:
            continue
        style = parts[3].strip()
        # 双语包（chs_jp/cht_jp）同一时刻有两行：只留日文对白行，中文/歌词/屏幕字不要
        if not style.startswith("Text - JP"):
            continue
        def t(s: str) -> float:
            h, mm, rest = s.split(":")
            return int(h) * 3600 + int(mm) * 60 + float(rest)
        txt = re.sub(r"\{[^}]*\}", "", parts[9]).replace("\\N", " ").replace("\\n", " ").strip()
        if txt:
            out.append((t(parts[1]), t(parts[2]), txt))
    return out


def align(stem: str, subp: Path) -> int:
    subs = parse_srt(subp) if subp.suffix == ".srt" else parse_ass(subp)
    epdir = SLICES / stem
    seg = list(csv.DictReader(open(epdir / "segments.csv", encoding="utf-8-sig")))
    rows, hit = [], 0
    for r in seg:
        st, en = float(r["start"]), float(r["end"])
        idx = [i for i, s in enumerate(subs) if s[0] < en - 0.1 and s[1] > st + 0.1]
        if idx:
            hit += 1
        prev = " / ".join(subs[i][2] for i in range(max(0, idx[0] - 2), idx[0])) if idx else ""
        nxt = " / ".join(subs[i][2] for i in range(idx[-1] + 1, min(len(subs), idx[-1] + 3))) if idx else ""
        rows.append({
            "file": r["file"], "start": st, "end": en,
            "sub_text": " | ".join(subs[i][2] for i in idx),
            "prev_ctx": prev, "next_ctx": nxt, "sub_n": len(idx),
        })
    with open(epdir / "subs.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"{stem}: {len(seg)} 段，字幕命中 {hit} 段（{hit / len(seg) * 100:.0f}%）"
          f"（未命中多为静音/BGM/无台词段）-> subs.csv")
    return 0


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    a = sys.argv[1:]
    if len(a) != 2:
        print(__doc__)
        return 2
    return align(a[0], Path(a[1]))


if __name__ == "__main__":
    sys.exit(main())
