# -*- coding: utf-8 -*-
"""clean_edges.py (index-tts venv) · 对 10 条"末尾/开头混动静"做能量精切:
按帧计算 rms + 谱平坦度, 语音帧 = rms>阈 且 flat<0.4; 切到首/末语音帧(去头尾非谐波/杂音)。
输出 work/clean_edges.json; <2s 标 drop。
"""
import librosa, numpy as np, soundfile as sf, json, os

ROOT = "<RYO_ROOT>"
D = f"{ROOT}/work/final_dataset"
FILES = [
    "final_e02_W01_L32-32.wav", "final_e03_W03_L242-242.wav", "final_e04_W35_L431-433.wav",
    "final_e05_W15_L206-208.wav", "final_e09_W03_L72-72.wav", "final_e09_W07_L122-122.wav",
    "final_e09_W14_L184-185.wav", "final_e09_W17_L228-228.wav", "final_e11_W13_L172-172.wav",
    "final_e12_W11_L348-348.wav",
]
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
    voice = (rms > th) & (flat < 0.40)
    old = len(y) / sr
    if not voice.any():
        res[fn] = {"status": "no_voice", "old": round(old, 2), "new": round(old, 2)}; continue
    idx = np.where(voice)[0]
    s = max(0.0, idx[0] * hop / sr - 0.05)
    e = min(len(y) / sr, idx[-1] * hop / sr + nfft / sr + 0.08)
    nd = e - s
    if nd < 2.0:
        res[fn] = {"status": "drop", "old": round(old, 2), "new": round(nd, 2)}; continue
    sf.write(fp, y[int(s * sr):int(e * sr)], sr)
    res[fn] = {"status": "ok", "old": round(old, 2), "new": round(nd, 2), "s": round(s, 2), "e": round(e, 2)}
json.dump(res, open(f"{ROOT}/work/clean_edges.json", "w", encoding="utf-8"), ensure_ascii=False)
for k, v in res.items():
    print(f"{k:<32} {v['status']:<8} {v.get('old')}s->{v.get('new')}s")