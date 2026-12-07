# -*- coding: utf-8 -*-
"""ryo_dedupe_sfx.py · 训练集 v0 精修：模糊文本去重 + 音效可疑条目扫描。

1) 12 字滚动重叠判重（TV 版优先于总集篇，先到先得），删重复条目
2) 列出文本含拟声词/音效标记（♪、ドン、バン 等）或 ！？密集的可疑条目，
   供用户听感指认（自动判不了音量，P4）

用法：python tools/ryo_dedupe_sfx.py [--apply]
"""
from __future__ import annotations

import csv
import re as _re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RYO = ROOT / "voice-ryo"
CONF = RYO / "corpus" / "ryo_confirmed"

SFX = _re.compile(r"♪|ド[ンッ]|バ[ンッ]|ガ[チャンッー]|ザッ|ピシャ|ドス|ゴゴゴ|"
                  r"ガガ|キ[ューィ]|ワ[ァー]|ドキ|ビク|ガタ|ポン|カラン")


def norm(s: str) -> str:
    return _re.sub(r"[\s。、，．,.！？!?…「」『』（）()【】\[\]・～~♪]+", "", s or "")


def overlap(a: str, b: str, n: int = 12) -> bool:
    if len(a) < n or len(b) < n:
        return a in b or b in a
    return any(a[i:i + n] in b for i in range(len(a) - n + 1)) or \
        any(b[i:i + n] in a for i in range(len(b) - n + 1))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    apply = "--apply" in sys.argv
    rows = list(csv.DictReader(open(CONF / "confirmed.tsv", encoding="utf-8"),
                               delimiter="\t"))
    # TV 优先：按集排序后先到先得
    order = [f"e{i:02d}" for i in range(1, 13)]
    def key(r):
        for k, v in [(k, i) for i, k in enumerate(order, 1)]:
            if f"_{k}_" in r["file"] or r["file"].endswith(f"_{k}.wav"):
                return (0, v, r["file"])
        return (1, 0, r["file"])
    rows.sort(key=key)

    seen, kept, dups = [], [], []
    for r in rows:
        t = norm(r["text"])
        hit = next((s for s in seen if overlap(t, s["tn"])), None)
        if hit:
            dups.append((r, hit))
            continue
        seen.append({"tn": t, "row": r})
        kept.append(r)

    print(f"=== 模糊去重：{len(rows)} → {len(kept)}（删 {len(dups)} 条重复）===")
    for r, hit in dups:
        print(f"  [DUP删] {r['file']:<28} 与 {hit['row']['file']} 重复")
        print(f"          「{r['text'][:44]}」")
        if apply:
            (CONF / r["file"]).unlink(missing_ok=True)

    print("=== 音效/拟声可疑条目（听感指认，未自动删）===")
    n = 0
    for r in kept:
        if SFX.search(r["text"]):
            n += 1
            m = SFX.search(r["text"]).group(0)
            print(f"  [SFX? clip内「{m}」] {r['file']:<28} {r['text'][:40]}")
    if n == 0:
        print("  （无拟声词命中）")

    if apply:
        with open(CONF / "confirmed.tsv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(kept[0].keys()), delimiter="\t")
            w.writeheader()
            w.writerows(kept)
        total = sum(float(r["dur"]) for r in kept)
        print(f"已应用：{len(kept)} 条 / {total/60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
