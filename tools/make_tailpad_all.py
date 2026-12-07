# -*- coding: utf-8 -*-
"""make_tailpad_all.py (标准库 wave, 不依赖 numpy) · 36条训练wav末尾补0.4s静音。
不覆盖原素材: 新wav在 work/tailpad_all/, 新tsv在 voice-ryo/train/m3/audio_list_tailpad.tsv。
"""
import os
import wave

ROOT = "<RYO_ROOT>"
SRC = f"{ROOT}/voice-ryo/train/m3/audio_list.v5.tsv"
OUTW = f"{ROOT}/work/tailpad_all"
DST_TSV = f"{ROOT}/voice-ryo/train/m3/audio_list_tailpad.tsv"
PAD_SEC = 0.4
os.makedirs(OUTW, exist_ok=True)

lines = [l.rstrip("\n").split("\t", 1) for l in open(SRC, encoding="utf-8") if l.strip()]
rows = []
for i, (p, text) in enumerate(lines):
    with wave.open(p, "rb") as wf:
        sr, ch, sw, n = wf.getframerate(), wf.getnchannels(), wf.getsampwidth(), wf.getnframes()
        frames = wf.readframes(n)
    pad = b"\x00" * (int(PAD_SEC * sr) * sw * ch)
    dst = f"{OUTW}/tp_{i:02d}.wav".replace("\\", "/")
    with wave.open(dst, "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(sw)
        wf.setframerate(sr)
        wf.writeframes(frames + pad)
    rows.append(f"{dst}\t{text}")

with open(DST_TSV, "w", encoding="utf-8") as f:
    f.write("\n".join(rows) + "\n")
print(f"生成 {len(rows)} 条补静音wav -> {OUTW}")
print(f"新tsv -> {DST_TSV}")