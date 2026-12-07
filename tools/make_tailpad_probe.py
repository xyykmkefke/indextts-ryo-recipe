# -*- coding: utf-8 -*-
"""make_tailpad_probe.py (.venv) · 造2条"末尾补0.4s静音"的训练wav + 对应tsv, 供 extract 验证。
"""
import os, wave
import numpy as np

ROOT = "<RYO_ROOT>"
SRC_TSV = f"{ROOT}/voice-ryo/train/m3/audio_list.v5.tsv"
OUT = f"{ROOT}/work/tailpad_probe"
os.makedirs(OUT, exist_ok=True)

lines = [l.rstrip("\n").split("\t", 1) for l in open(SRC_TSV, encoding="utf-8") if l.strip()]
pick = lines[:2]
rows = []
for i, (p, text) in enumerate(pick):
    with wave.open(p, "rb") as wf:
        sr, ch, n, sw = wf.getframerate(), wf.getnchannels(), wf.getnframes(), wf.getsampwidth()
        raw = wf.readframes(n)
    if sw != 2:
        raise RuntimeError(f"{p} 非16bit: sampwidth={sw}")
    y = np.frombuffer(raw, dtype="<i2")
    if ch > 1:
        y = y.reshape(-1, ch).mean(1).astype("<i2")
    pad = np.zeros(int(0.4 * sr), dtype="<i2")
    y2 = np.concatenate([y, pad])
    dst = f"{OUT}/utt{i}_pad.wav"
    with wave.open(dst, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(y2.tobytes())
    rows.append(f"{dst}\t{text}")
    print(f"{i}: {p} +0.4s -> {dst}")

with open(f"{OUT}/tailpad.tsv", "w", encoding="utf-8") as f:
    f.write("\n".join(rows) + "\n")
print("TSV写毕:", f"{OUT}/tailpad.tsv")