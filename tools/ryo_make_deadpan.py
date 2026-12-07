# -*- coding: utf-8 -*-
"""ryo_make_deadpan.py · 从确认集拼装 timbre_deadpan.wav（平淡档音色参考）。

口径（SOURCES §3.2 + PROJECT §11 2026-12-06 修正）：8–12s、平淡、凉本人。
整条 8–10s 纯凉独白在对话动画里稀缺（长片多对话混杂），故改为：
  确认集（用户已听过的 56 条）按 f0_std 升序贪心取 2–4 条，
  组合总时长落在 [8, 12]s，120ms 线性交叉淡化拼接。
产出仍是「提案」：最终以用户听感点头为准（P4），不满意可换组合重拼。

用法：python tools/ryo_make_deadpan.py [--target 9.0] [--lo 8.0] [--hi 12.0]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
RYO = ROOT / "voice-ryo"
CONF = RYO / "corpus" / "ryo_confirmed"
OUT = RYO / "characters" / "ryo" / "prompts" / "timbre_deadpan.wav"
XFADE = 0.12


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=9.0)
    ap.add_argument("--lo", type=float, default=8.0)
    ap.add_argument("--hi", type=float, default=12.0)
    ap.add_argument("--skip", default="", help="逗号分隔的排除切片名")
    ap.add_argument("--require", default="", help="逗号分隔的必须包含切片名")
    a = ap.parse_args()

    # f0_std 从台账回查
    f0std = {}
    with open(RYO / "corpus" / "candidates.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            f0std[r["slice"]] = float(r["f0_std"] or 1e9)
    items = []
    for r in csv.DictReader(open(CONF / "confirmed.tsv", encoding="utf-8"), delimiter="\t"):
        items.append({"file": CONF / r["file"], "dur": float(r["dur"]),
                      "std": f0std.get(r["slice"], 1e9), "verdict": r["verdict"],
                      "slice": r["slice"], "text": r["text"]})
    items.sort(key=lambda x: x["std"])
    skip = set(a.skip.split(",")) if a.skip else set()
    items = [x for x in items if x["slice"] not in skip]
    req = [s for s in (a.require.split(",") if a.require else []) if s]
    if req:
        rset = set(req)
        items = [x for x in items if x["slice"] in rset] + \
            [x for x in items if x["slice"] not in rset]

    # 贪心：从最平的开始累加，总时长最接近 target 且在 [lo, hi]；
    # 同句不同版本（E10/总集篇等）只取一次——参考音色里不能重复句子
    def norm(s: str) -> str:
        import re as _re
        return _re.sub(r"[\s。、，．,.！？!?…「」『』（）()【】\[\]・～~]+", "", s or "")

    seen: list[str] = []
    uniq = []
    for x in items:
        tn = norm(x["text"])
        # 12 字滚动重叠：截断版与完整版同句（E10 版 vs 总集篇版实测踩坑）
        if any(tn[i:i + 12] in s for s in seen for i in range(max(0, len(tn) - 11)))\
                or any(s[i:i + 12] in tn for s in seen for i in range(max(0, len(s) - 11))):
            continue
        seen.append(tn)
        uniq.append(x)
    items = uniq

    # 贪心：从最平的开始累加，总时长最接近 target 且在 [lo, hi]
    best = None
    for k in range(1, min(5, len(items)) + 1):
        sel = items[:k]
        total = sum(x["dur"] for x in sel)
        if total > a.hi:
            break
        score = abs(total - a.target)
        if best is None or score < best[0]:
            best = (score, sel, total)
    if best is None or best[2] < a.lo:
        print(f"[WARN] 确认集最平组合仅 {best[2] if best else 0:.1f}s（< {a.lo}s），"
              f"仍按最长组合拼装；等 round3 裁定扩池后可重拼")
    sel, total = best[1], best[2]
    print("选用组合：")
    for x in sel:
        print(f"  {x['slice'][-24:]}  {x['dur']:.2f}s  std={x['std']:.1f}  "
              f"[{x['verdict']}]  {x['text'][:36]}")

    # 拼接（线性交叉淡化；各切片已是 48k mono）
    clip = []
    for x in sel:
        y, sr = sf.read(x["file"], dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        clip.append(y)
    n_x = int(XFADE * sr)
    out = clip[0]
    for y in clip[1:]:
        if len(out) >= n_x and len(y) >= n_x:
            fade = np.linspace(0, 1, n_x)
            out = np.concatenate([out[:-n_x],
                                  out[-n_x:] * (1 - fade) + y[:n_x] * fade,
                                  y[n_x:]])
        else:
            out = np.concatenate([out, y])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sf.write(OUT, out, sr)
    print(f"timbre_deadpan.wav 提案：{len(out)/sr:.2f}s，{len(sel)} 条拼接 -> {OUT}")
    print("（提案待盲听点头；不满意换 --target 或指定剔除切片重拼）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
