# -*- coding: utf-8 -*-
"""spk_probe.py · 声纹聚类可靠性实测：CAMPPlus 嵌入 + k-means，看簇是否对应角色。

回答的问题：声纹能不能把凉从旁白/其他角色里分出来？
方法：对 candidates.tsv 里所有过 QC 的切片算 CAMPPlus 嵌入（与引擎 spk 条件
同模型），按余弦距离 k-means，输出每簇规模 + 样本文本，供人工判断簇是否"干净"。
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score as SC  # noqa: E402
import store as S  # noqa: E402

ROOT = S.ROOT


def main(k: int = 6) -> int:
    import numpy as np

    rows = [r for r in csv.DictReader(open(ROOT / "corpus" / "candidates.tsv",
                                         encoding="utf-8"), delimiter="\t")
            if r["note"].startswith("PASS") and r["text"]]
    emb = SC.SpkEmbedder()
    print(f"计算 {len(rows)} 条嵌入 ...")
    X = np.stack([emb.embed(str(ROOT / r["file"])).cpu().numpy()[0] for r in rows])
    # 余弦 k-means
    rng = np.random.default_rng(42)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(50):
        lab = np.argmax(X @ C.T, axis=1)
        new = np.array([X[lab == i].mean(0) if (lab == i).any() else C[i] for i in range(k)])
        new /= np.linalg.norm(new, axis=1, keepdims=True)
        if np.allclose(new, C, atol=1e-4):
            break
        C = new
    lab = np.argmax(X @ C.T, axis=1)
    sim = (X * C[lab]).sum(1)
    order = np.argsort(-np.bincount(lab, minlength=k))
    for ci in order:
        idx = np.where(lab == ci)[0]
        f0 = [float(rows[i]["f0_med"] or 0) for i in idx]
        print(f"\n== 簇 {ci}: {len(idx)} 条  F0中位 {np.median(f0):.0f}Hz  "
              f"簇内平均余弦 {sim[idx].mean():.3f}")
        for i in idx[np.argsort(-sim[idx])][:6]:
            print(f"   {sim[i]:.3f}  {rows[i]['file'].split(chr(92))[-1]:<24} "
                  f"{rows[i]['text'][:40]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 6))
