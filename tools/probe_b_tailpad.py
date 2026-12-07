# -*- coding: utf-8 -*-
"""probe_b_tailpad.py (index-tts venv) · B句(痛点句)用当前 gpt.pth(tailpad) 多测 5 种子, df1.6。
输出 work/probe_b_tailpad/s{seed}.wav, 打印时长与末尾淡出前相对dB。
"""
import os, sys, random, wave
import numpy as np

IT = "<INDEX_TTS_ROOT>"
PRJ = "<RYO_ROOT>"
os.chdir(IT)
sys.path.insert(0, IT)
import torch
from indextts.infer_v2_5 import IndexTTS2

TEXT = "ふーんで今日は練習するの"


def read_wav(fp):
    with wave.open(fp, "rb") as wf:
        sr, ch, n = wf.getframerate(), wf.getnchannels(), wf.getnframes()
        raw = wf.readframes(n)
    y = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if ch > 1:
        y = y.reshape(-1, ch).mean(1)
    return y, sr


def pre_rel(fp):
    y, sr = read_wav(fp)
    peak = float(np.max(np.abs(y))) + 1e-12
    a, b = int(0.06 * sr), int(0.02 * sr)
    rms = float(np.sqrt(np.mean(y[-a:-b] ** 2) + 1e-12))
    return round(20 * np.log10(rms + 1e-12) - 20 * np.log10(peak), 1)


tts = IndexTTS2(cfg_path=f"{IT}/checkpoints/config.yaml", model_dir=f"{IT}/checkpoints",
                use_bf16=True, use_cuda_kernel=False, use_qwen_emo=False)
ref = f"{PRJ}/voice-ryo/characters/ryo/prompts/timbre_deadpan.wav"
outdir = f"{PRJ}/work/probe_b_tp02"
os.makedirs(outdir, exist_ok=True)
for seed in (42, 43, 44, 45, 46):
    out = f"{outdir}/s{seed}.wav"
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    tts.infer(ref, TEXT, out, lang="ja", verbose=False, duration_factor=1.6)
    y, sr = read_wav(out)
    print(f"  s{seed} {len(y) / sr:5.2f}s 淡出前{pre_rel(out):+6.1f}dB", flush=True)
print("B TAILPAD DONE")