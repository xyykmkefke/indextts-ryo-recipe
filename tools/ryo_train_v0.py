# -*- coding: utf-8 -*-
"""ryo_train_v0.py · 锁定 M3 训练集 v0 = 用户裁定通过的确认集。

round4 的「top 减确认」设计有缺陷（把最像的减掉，剩下的全是弱势混杂层），
作废。训练池改为：确认集全部（round2 通过 56 + round3 通过 4 = 60 条）。
产出 corpus/ryo_train_v0/：
  train_ledger.tsv   按集排序的台账（idx/来源/裁定/保留文本）
  review_all.wav     全部切片按序拼接的复查音频（句间 0.25s），一次听完
  manifest.tsv       训练契约：音频路径\\t保留文本（asr-pub 口径）

用法：python tools/ryo_train_v0.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
RYO = ROOT / "voice-ryo"
CONF = RYO / "corpus" / "ryo_confirmed"
OUT = RYO / "corpus" / "ryo_train_v0"
GAP = 0.25


def ep_key(r: dict) -> tuple:
    tag = r["file"]  # round2_004_e02.wav / round3_004_recap1.wav
    order = {"e01": 1, "e02": 2, "e03": 3, "e04": 4, "e05": 5, "e06": 6, "e07": 7,
             "e08": 8, "e09": 9, "e10": 10, "e11": 11, "e12": 12}
    for k, v in order.items():
        if f"_{k}_" in tag or tag.endswith(f"_{k}.wav"):
            return (0, v, tag)
    return (1, 0, tag)  # recap 排 TV 后


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    OUT.mkdir(exist_ok=True)
    rows = list(csv.DictReader(open(CONF / "confirmed.tsv", encoding="utf-8"),
                               delimiter="\t"))
    rows.sort(key=ep_key)
    with open(OUT / "train_ledger.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["idx", "file", "round", "verdict", "dur", "src_tag", "text"])
        for i, r in enumerate(rows, 1):
            w.writerow([i, r["file"], r["file"].split("_")[0], r["verdict"],
                        r["dur"], r["src_tag"], r["text"]])
    # 复查音频：全部通过筛选的切片（round2 + round3）按序拼接
    sr = 48000
    chunks = []
    for r in rows:
        y, s = sf.read(CONF / r["file"], dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        if s != sr:
            import librosa
            y = librosa.resample(y, orig_sr=s, target_sr=sr)
        chunks.append(y)
        chunks.append(np.zeros(int(GAP * sr), dtype="float32"))
    review = np.concatenate(chunks)
    sf.write(OUT / "review_passed.wav", review, sr)
    # 训练契约
    with open(OUT / "manifest.tsv", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(f"{r['file']}\t{r['text']}\n")
    print(f"训练集 v0：{len(rows)} 条 / {sum(float(r['dur']) for r in rows)/60:.1f} min")
    print(f"通过切片汇总 review_passed.wav {len(review)/sr/60:.1f} min；"
          f"契约 manifest.tsv -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
