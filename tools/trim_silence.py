# -*- coding: utf-8 -*-
"""trim_silence.py (.venv) · 裁掉尾部多余静音, 保留 keep_ms 自然尾。
用法: python tools/trim_silence.py in.wav [out.wav] [--keep 120] [--thr 0.03]
threshold 为相对峰值比例。输出 16bit mono。
"""
import sys, wave
import numpy as np


def read_wav(fp):
    with wave.open(fp, "rb") as wf:
        sr, ch, n = wf.getframerate(), wf.getnchannels(), wf.getnframes()
        raw = wf.readframes(n)
    y = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if ch > 1:
        y = y.reshape(-1, ch).mean(1)
    return y, sr


def write_wav(fp, y, sr):
    data = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    with wave.open(fp, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(data)


def main():
    src = sys.argv[1]
    args = sys.argv[2:]
    keep_ms, thr = 120.0, 0.03
    out = src.replace(".wav", "_trim.wav")
    rest = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--keep":
            keep_ms = float(args[i + 1]); i += 2; continue
        if a == "--thr":
            thr = float(args[i + 1]); i += 2; continue
        rest.append(a); i += 1
    if rest:
        out = rest[0]
    y, sr = read_wav(src)
    peak = float(np.max(np.abs(y))) + 1e-12
    thr_abs = peak * thr
    idx = np.where(np.abs(y) > thr_abs)[0]
    last = int(idx[-1]) if len(idx) else len(y) - 1
    end = min(len(y), last + int(keep_ms / 1000.0 * sr))
    y2 = y[:end]
    write_wav(out, y2, sr)
    print(f"trim {src} {len(y) / sr:.2f}s -> {len(y2) / sr:.2f}s  ({out})")


if __name__ == "__main__":
    main()