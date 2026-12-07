# -*- coding: utf-8 -*-
"""probe_tail.py (index-tts venv) · 针对"提前停止符导致末尾吞音"的参数对照。
用用户听过的 B 句(去标点), df1.6, 测默认 / 低温 / min_new_tokens / 换种子 的尾部完整度。
输出末尾200ms的10ms RMS, 便于看"断"在哪一帧。
"""
import os, sys, random, wave
import numpy as np

IT = "<INDEX_TTS_ROOT>"
PRJ = "<RYO_ROOT>"
os.chdir(IT)
sys.path.insert(0, IT)
import torch
from indextts.infer_v2_5 import IndexTTS2

TEXT = "ふーんで今日は練習するの"   # B 去标点版


def read_wav(fp):
    with wave.open(fp, "rb") as wf:
        sr, ch, n = wf.getframerate(), wf.getnchannels(), wf.getnframes()
        raw = wf.readframes(n)
    y = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if ch > 1:
        y = y.reshape(-1, ch).mean(1)
    return y, sr


def tail_report(fp):
    y, sr = read_wav(fp)
    peak = float(np.max(np.abs(y))) + 1e-12
    peak_db = 20 * np.log10(peak)
    # 末尾 200ms / 10ms 帧 RMS
    n = min(len(y), int(0.20 * sr))
    hop = int(0.01 * sr)
    seg = y[-n:]
    frames = [20 * np.log10(np.sqrt(np.mean(seg[k:k + hop] ** 2) + 1e-12) + 1e-12)
              for k in range(0, len(seg) - hop, hop)]
    rel = [round(float(f - peak_db), 0) for f in frames]
    # 淡出前 60~20ms 相对峰值
    a, b = int(0.06 * sr), int(0.02 * sr)
    rms = float(np.sqrt(np.mean(y[-a:-b] ** 2) + 1e-12))
    pre = round(20 * np.log10(rms + 1e-12) - peak_db, 1)
    return round(len(y) / sr, 2), pre, rel


tts = IndexTTS2(cfg_path=f"{IT}/checkpoints/config.yaml", model_dir=f"{IT}/checkpoints",
                use_bf16=True, use_cuda_kernel=False, use_qwen_emo=False)
ref = f"{PRJ}/voice-ryo/characters/ryo/prompts/timbre_deadpan.wav"
outdir = f"{PRJ}/work/probe_tail"
os.makedirs(outdir, exist_ok=True)

CASES = [
    ("base_s42", 42, {}),
    ("temp05_s42", 42, dict(temperature=0.5)),
    ("temp10_s42", 42, dict(temperature=1.0)),
    ("min80_s42", 42, dict(min_new_tokens=80)),
    ("base_s43", 43, {}),
    ("base_s44", 44, {}),
]
for tag, seed, kw in CASES:
    out = f"{outdir}/{tag}.wav"
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    try:
        tts.infer(ref, TEXT, out, lang="ja", verbose=False, duration_factor=1.6, **kw)
    except Exception as exc:  # noqa: BLE001
        print(f"  {tag:12s} FAIL {type(exc).__name__}: {exc}", flush=True)
        continue
    dur, pre, rel = tail_report(out)
    print(f"  {tag:12s} 总长{dur:5.2f}s 淡出前{pre:+6.1f}dB 末尾200ms相对dB{rel}", flush=True)

print("\nTAIL PROBE DONE")