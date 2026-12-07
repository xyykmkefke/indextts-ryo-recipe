# -*- coding: utf-8 -*-
"""spk_turn_check.py · 切片内多人发言检测（前后半段声纹相似度）。

背景：slice 按静音切（间隙 <0.28s 的对话会被合并），切片不保证单说话人。
方法：PASS 切片前后半段各算 CAMPPlus 嵌入，余弦低 = 疑似说话人切换/重叠。
输出：控制台统计 + <slices>/<ep>/turn.csv（sim 列，供 corpus.py 桥接与短名单过滤）。
判读：同单人前后半段典型 >0.90；<0.75 疑似多人，<0.60 基本确认多人。
阈值是经验值，最终以盲听为准（P4）。

用法：python tools/spk_turn_check.py S01E01_vocals [S01E02_vocals ...]
"""
from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

SRC = Path(r"<RYO_ROOT>\voice-ryo\src")
SLICES = Path(r"<RYO_ROOT>\work\slices")
sys.path.insert(0, str(SRC))
import score as SC  # noqa: E402


def check_ep(emb: SC.SpkEmbedder, ep: str, thr_warn: float = 0.50) -> None:
    epdir = SLICES / ep
    qc = list(csv.DictReader(open(epdir / "qc.csv", encoding="utf-8-sig")))
    tmp = Path(tempfile.gettempdir())
    sims = []
    for r in qc:
        if r["verdict"] != "PASS":
            continue
        p = epdir / r["file"]
        y, sr = sf.read(p, dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        h = len(y) // 2
        if h < sr:  # <1s 前后半太短，跳过标记
            sims.append((r["file"], None))
            continue
        # 两半都要有足够语音，否则嵌入无意义（半静音/纯音乐会拉出假低 sim）
        f1, f2 = tmp / f"{p.stem}_a.wav", tmp / f"{p.stem}_b.wav"  # 唯一文件名：embed 按路径缓存，固定名会复用首条结果
        sf.write(f1, y[:h], sr)
        sf.write(f2, y[h:], sr)
        voiced = [float(np.mean(np.abs(seg) > 0.01)) for seg in (y[:h], y[h:])]
        if min(voiced) < 0.4:
            sims.append((r["file"], None))
            continue
        ea, eb = emb.embed(str(f1))[0], emb.embed(str(f2))[0]
        ea, eb = ea.cpu().numpy(), eb.cpu().numpy()
        s = float(np.dot(ea, eb) / (np.linalg.norm(ea) * np.linalg.norm(eb) + 1e-9))
        sims.append((r["file"], s))
    with open(epdir / "turn.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["file", "turn_sim"])
        w.writerows(sims)  # None = 两半语音不足，不参与判定
    v = np.array([s for _, s in sims if s is not None])
    if not len(v):
        print(f"{ep}: 无有效判定样本（两半语音不足）")
        return
    bad = (v < thr_warn).sum()
    print(f"{ep}: PASS {len(sims)} 条，有效判定 {len(v)}，turn_sim 中位 {np.median(v):.3f}，"
          f"<{thr_warn} 疑似多人 {bad} 条（{bad / len(v) * 100:.1f}%），"
          f"明细 -> {epdir / 'turn.csv'}")


def main() -> int:
    emb = SC.SpkEmbedder()
    for ep in sys.argv[1:]:
        check_ep(emb, ep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
