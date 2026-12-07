# -*- coding: utf-8 -*-
"""ryo_mine_subtitles.py · 从 12 集官方日字挖掘凉的候选台词（第一遍：语言指纹粗筛）。

特征权重（强→弱）：
  金钱系  金|お金|借[りき]|貸し|バイト|換算|無糖|無料
  贝斯系  ベース|四弦|フレット|スパイク
  口癖系  ひひ|ふー?ん|別に|どうでも|まあね|カラオケ|ケーキ
  短句冷淡  长度 ≤14 字且无疑问词的平句
排除：已在确认集（与 manifest 文本 12 字重叠）、纯标点、歌词行。
输出 corpus/ryo_round5/mine_candidates.tsv（含 ±1 上下文供人工归属）。
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

RYO = Path(__file__).resolve().parent.parent / "voice-ryo"
SRT_DIR = ROOT = Path(__file__).resolve().parent.parent / "参考" / "ぼっち・ざ・ろっく" / "字幕" / "kitsunekko" / "acg_bluray_ja"
OUT = RYO / "corpus" / "ryo_round5"

STRONG = re.compile(r"金|お金|借[りき]|貸し|バイト|換算|ベース|四弦|フレット|布教|ひひ|ふー?ん")
MEDIUM = re.compile(r"別に|どうでも|まあね|カラオケ|ケーキ|腹[減こ]|食べよ|寒[いっ]|浴|裏垢")


def parse_srt(p: Path) -> list[tuple[float, float, str]]:
    out = []
    for block in open(p, encoding="utf-8-sig").read().replace("\r", "").split("\n\n"):
        m = re.match(r"(\d+)\n(\d\d:\d\d:\d\d[,.]\d\d\d) --> (\d\d:\d\d:\d\d[,.]\d\d\d)\n(.+)",
                     block.strip())
        if m:
            def t(s):
                h, mm, rest = s.replace(",", ".").split(":")
                return int(h) * 3600 + int(mm) * 60 + float(rest)
            txt = m.group(4).replace("\n", " ").strip()
            if txt and not txt.startswith("♪"):
                out.append((t(m.group(2)), t(m.group(3)), txt))
    return out


def norm(s: str) -> str:
    return _re.sub(r"[\s。、，．,.！？!?…「」『』（）()【】\[\]・～~♪]+", "", s or "")


import re as _re  # noqa: E402


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUT.mkdir(exist_ok=True)
    # 已入库文本（12 字重叠判重）
    man = [norm(ln.split("\t", 1)[1]) for ln in
           open(RYO / "corpus" / "ryo_train_v0" / "manifest.tsv", encoding="utf-8")
           if ln.strip()]
    def dup(t: str) -> bool:
        tn = norm(t)
        return any(tn[i:i + 12] in m for m in man if len(m) >= 12 for i in range(max(1, len(tn) - 11))) \
            or (len(tn) < 12 and any(tn in m for m in man))
    n = 0
    with open(OUT / "mine_candidates.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["ep", "start", "end", "text", "prev", "next", "hit"])
        for ep in range(1, 13):
            srt = SRT_DIR / f"Bocchi the Rock S01E{ep:02d}-[1080p][BDRIP][x265.FLAC].ja[cc].srt"
            subs = parse_srt(srt)
            for i, (a, b, t) in enumerate(subs):
                if len(t) > 40 or re.search(r"です|ます|でしょうか|ください", t):
                    continue  # 凉不用敬语；长句多为旁白/他人
                if STRONG.search(t) or (MEDIUM.search(t) and len(t) <= 12):
                    if dup(t):
                        continue
                    prev = subs[i - 1][2] if i else ""
                    nxt = subs[i + 1][2] if i + 1 < len(subs) else ""
                    hit = STRONG.search(t) or MEDIUM.search(t) or "短句"
                    w.writerow([f"e{ep:02d}", round(a, 2), round(b, 2), t, prev, nxt,
                                hit.group(0) if hasattr(hit, "group") else hit])
                    n += 1
    print(f"候选 {n} 条 -> {OUT / 'mine_candidates.tsv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
