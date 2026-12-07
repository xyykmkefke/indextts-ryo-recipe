# -*- coding: utf-8 -*-
"""analyze_dips.py (.venv) · 10ms能量包络找"断续": 局部深谷(前后100ms峰值-15dB以上) + 首尾硬切检查。
用法: python tools/analyze_dips.py work/v1_clean
"""
import glob, os, sys, wave
import numpy as np


def read_wav(fp):
    """读16bit PCM wav -> (float[-1,1], sr)。不依赖 soundfile。"""
    with wave.open(fp, "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw != 2:
        raise RuntimeError("only 16bit PCM supported, got sampwidth=" + str(sw))
    y = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if ch > 1:
        y = y.reshape(-1, ch).mean(1)
    return y, sr

ROOT = "<RYO_ROOT>"
THR_DB = 15.0      # 相对前后窗峰值的降幅
WIN = 0.10         # 前后参考窗(秒)

for d in (sys.argv[1:] or ["work/v1_clean"]):
    print("=" * 70)
    print(f"DIR {d}")
    for fp in sorted(glob.glob(f"{ROOT}/{d}/*.wav")):
        y, sr = read_wav(fp)
        name = os.path.basename(fp)
        if len(y) < 2:
            print(f"[{name}] 空")
            continue
        hop = int(0.01 * sr)
        nfr = len(y) // hop
        rms = np.array([np.sqrt(np.mean(y[k * hop:(k + 1) * hop] ** 2) + 1e-12) for k in range(nfr)])
        db = 20 * np.log10(rms + 1e-12)
        global_pk = float(np.percentile(db, 97))
        w = int(WIN / 0.01)
        dips = []
        for k in range(w, nfr - w):
            around = max(np.max(db[k - w:k]), np.max(db[k + 1:k + 1 + w]))
            drop = around - db[k]
            if drop > THR_DB and db[k] < global_pk - 25:
                dips.append((k, drop))
        # 合并相邻帧成段
        segs = []
        for k, drop in dips:
            if segs and k - segs[-1][1] <= 2:
                segs[-1] = (segs[-1][0], k, max(segs[-1][2], drop))
            else:
                segs.append((k, k, drop))
        # 首尾是否硬切(第一个/最后一个采样点相对峰值)
        pk = float(np.max(np.abs(y))) + 1e-12
        head = abs(y[0]) / pk
        tail = abs(y[-1]) / pk
        print(f"\n[{name}] {len(y) / sr:.2f}s  峰值{global_pk:.1f}dB  首点{head:.3f} 尾点{tail:.3f}")
        if len(segs) == 0:
            print("  无 >15dB 深谷(能量连续)")
        for a, b, drop in segs:
            print(f"  深谷 {a * 0.01:5.2f}-{(b + 1) * 0.01:5.2f}s 长{(b - a + 1) * 0.01:.2f}s 降{drop:.0f}dB")
    print()
print("DIPS DONE")