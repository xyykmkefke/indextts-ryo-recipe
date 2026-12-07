# -*- coding: utf-8 -*-
"""refine2_edges.py (index-tts venv) · 对指定条再收紧头/尾(更严语音边界: flat<0.3 + 连续>=5帧 + 余量0.03)。
E04_W35 头尾都收; 其余只收尾。输出 work/refine2.json; <1.9s 标 drop。
"""
import librosa, numpy as np, soundfile as sf, json, os

ROOT = "<RYO_ROOT>"
D = f"{ROOT}/work/final_dataset"
FILES = ["final_e05_W15_L206-208.wav", "final_e09_W03_L72-72.wav", "final_e09_W07_L122-122.wav",
         "final_e09_W14_L184-185.wav", "final_e09_W17_L228-228.wav", "final_e12_W11_L348-348.wav",
         "final_e04_W35_L431-433.wav"]
HEADTAIL = {"final_e04_W35_L431-433.wav"}
nfft = 512; hop = 160
res = {}
for fn in FILES:
    fp = f"{D}/{fn}"
    if not os.path.exists(fp):
        res[fn] = {"status": "missing"}; continue
    y, sr = sf.read(fp, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    rms = librosa.feature.rms(y=y, frame_length=nfft, hop_length=hop)[0]
    flat = librosa.feature.spectral_flatness(y=y, n_fft=nfft, hop_length=hop)[0]
    n = min(len(rms), len(flat)); rms = rms[:n]; flat = flat[:n]
    base = rms[rms > 0.005]
    th = max(0.008, 0.25 * float(np.median(base)) if len(base) else 0.008)
    voice = (rms > th) & (flat < 0.30)
    # 找连续>=5帧的语音段
    runs = []; i = 0
    while i < n:
        if voice[i]:
            j = i
            while j < n and voice[j]:
                j += 1
            if j - i >= 5:
                runs.append((i, j))
            i = j
        else:
            i += 1
    if not runs:
        res[fn] = {"status": "no_voice", "new": round(len(y) / sr, 2)}; continue
    last_end = runs[-1][1] * hop / sr + 0.03
    e = min(len(y) / sr, last_end)
    s = 0.0
    if fn in HEADTAIL:
        s = max(0.0, runs[0][0] * hop / sr - 0.03)
    nd = e - s
    if nd < 1.9:
        res[fn] = {"status": "drop", "new": round(nd, 2)}; continue
    sf.write(fp, y[int(s * sr):int(e * sr)], sr)
    res[fn] = {"status": "ok", "new": round(nd, 2), "s": round(s, 2), "e": round(e, 2)}
json.dump(res, open(f"{ROOT}/work/refine2.json", "w", encoding="utf-8"), ensure_ascii=False)
for k, v in res.items():
    print(f"{k:<30} {v['status']:<8} ->{v.get('new')}s")