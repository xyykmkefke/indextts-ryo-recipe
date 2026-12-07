# -*- coding: utf-8 -*-
"""ryo_rank.py · 用盲听确认的凉锚点对全量候选做声纹排序。

方法：每条候选的 CAMPPlus 嵌入 vs 8 条锚点嵌入取**最大余弦**（max 而非均值：
锚点覆盖不同语域，取最像的那条）。输出 voice-ryo/corpus/ryo_ranked.tsv
（sim 降序），供下一轮盲听抽样与 M3 语料筛选。

用法：python tools/ryo_rank.py
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RYO = ROOT / "voice-ryo"
WORK = ROOT / "work"
ANCH = RYO / "corpus" / "anchors" / "ryo"
CAND = RYO / "corpus" / "candidates.tsv"
OUT = RYO / "corpus" / "ryo_ranked.tsv"

sys.path.insert(0, str(ROOT / "voice-ryo" / "src"))
import score as SC  # noqa: E402


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", default="corpus/anchors/ryo",
                    help="逗号分隔的锚点目录（相对 voice-ryo）")
    ap.add_argument("--out", default="corpus/ryo_ranked.tsv")
    a = ap.parse_args()
    emb = SC.SpkEmbedder()
    anchors = []
    for d in a.anchors.split(","):
        for p in sorted((RYO / d.strip()).glob("*.wav")):
            anchors.append(emb.embed(str(p))[0].cpu().numpy())
    A = np.stack(anchors)
    print(f"锚点 {len(A)} 条")

    with open(CAND, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t")
                if r["note"] in ("PASS", "WARN(lead/tail)")
                and r["text"]
                and (not r.get("turn_sim") or float(r["turn_sim"]) >= 0.5)]
    print(f"候选 {len(rows)} 条，计算声纹 ...")
    out = []
    for r in rows:
        v = emb.embed(str(RYO / r["file"]))[0].cpu().numpy()
        sim = float((A @ v).max())
        out.append({"sim": round(sim, 4), "file": r["file"], "src_tag": r["src_tag"],
                    "src_stem": r["src_stem"], "slice": r["slice"], "dur": r["dur"], "f0_med": r["f0_med"],
                    "f0_std": r["f0_std"], "text_src": r.get("text_src", ""),
                    "turn_sim": r.get("turn_sim", ""), "text": r["text"]})
    out.sort(key=lambda x: -x["sim"])
    with open(RYO / a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(out)
    sims = np.array([o["sim"] for o in out])
    print(f"sim 分布：max {sims.max():.3f} | p95 {np.percentile(sims, 95):.3f} | "
          f"p75 {np.percentile(sims, 75):.3f} | 中位 {np.median(sims):.3f}")
    for thr in (0.80, 0.75, 0.70, 0.65):
        print(f"  ≥{thr}: {(sims >= thr).sum()} 条")
    print(f"排序 -> {RYO / a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
