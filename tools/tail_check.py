# -*- coding: utf-8 -*-
"""tail_check.py (.venv) · 量化"尾部截断": 末尾20ms淡出前是否仍在发声。
判据: 取 [末尾60ms, 末尾20ms] 窗口RMS, 若 > 峰值-20dB => 淡出前还在响, 判"截断"。
用法: python tools/tail_check.py work/probe_punct work/probe_seg work/v1_clean
不依赖 soundfile。
"""
import glob, os, sys, wave
import numpy as np


def read_wav(fp):
    with wave.open(fp, "rb") as wf:
        sr, ch, n = wf.getframerate(), wf.getnchannels(), wf.getnframes()
        raw = wf.readframes(n)
    y = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if ch > 1:
        y = y.reshape(-1, ch).mean(1)
    return y, sr


def tail_verdict(fp, thresh_db=-20.0):
    y, sr = read_wav(fp)
    if len(y) < int(0.1 * sr):
        return None
    peak = float(np.max(np.abs(y))) + 1e-12
    peak_db = 20 * np.log10(peak)
    a = int(0.06 * sr)   # 末尾前60ms
    b = int(0.02 * sr)   # 末尾前20ms(淡出区起点)
    seg = y[-a:-b]
    rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
    rms_db = 20 * np.log10(rms + 1e-12)
    rel = rms_db - peak_db
    cut = rel > thresh_db
    return {"dur": round(len(y) / sr, 2), "peak_db": round(peak_db, 1),
            "pre_fade_db": round(rms_db, 1), "rel_db": round(rel, 1), "cut": cut}


for d in sys.argv[1:]:
    print("=" * 68)
    print(f"DIR {d}")
    n = ncut = 0
    for fp in sorted(glob.glob(f"{os.path.join('<RYO_ROOT>', d)}/*.wav")):
        r = tail_verdict(fp)
        if r is None:
            continue
        n += 1
        ncut += 1 if r["cut"] else 0
        mark = "  <== 截断" if r["cut"] else ""
        print(f"  {os.path.basename(fp):16s} {r['dur']:5.2f}s 淡出前{r['rel_db']:+6.1f}dB{mark}")
    print(f"  小结: {ncut}/{n} 条判为尾部截断")
    print()
print("TAIL CHECK DONE")