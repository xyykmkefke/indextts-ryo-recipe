# -*- coding: utf-8 -*-
"""verify_cover.py (index-tts venv) · 覆盖率验证第1步: 合成 4句 × min{50,70} × seed{42,43,44}。
输出 work/verify_cover/{tid}_m{min}_s{seed}.wav, 并打印 时长/尾静音/淡出前dB。
"""
import os, sys, random, wave
import numpy as np

IT = "<INDEX_TTS_ROOT>"
PRJ = "<RYO_ROOT>"
os.chdir(IT)
sys.path.insert(0, IT)
import torch
from indextts.infer_v2_5 import IndexTTS2

TEXTS = [("t1", "私は うまい"), ("t2", "結束バンドだよ"),
         ("t3", "嬉しくないし"), ("t4", "少し気が大きくなった")]
MINS = [50, 70]
SEEDS = [42, 43, 44]


def read_wav(fp):
    with wave.open(fp, "rb") as wf:
        sr, ch, n = wf.getframerate(), wf.getnchannels(), wf.getnframes()
        raw = wf.readframes(n)
    y = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if ch > 1:
        y = y.reshape(-1, ch).mean(1)
    return y, sr


def stats(fp):
    y, sr = read_wav(fp)
    peak = float(np.max(np.abs(y))) + 1e-12
    thr = peak * 0.03
    idx = np.where(np.abs(y) > thr)[0]
    last = int(idx[-1]) if len(idx) else len(y) - 1
    tail = (len(y) - last) / sr
    a, b = int(0.06 * sr), int(0.02 * sr)
    rms = float(np.sqrt(np.mean(y[-a:-b] ** 2) + 1e-12))
    pre = 20 * np.log10(rms + 1e-12) - 20 * np.log10(peak)
    return round(len(y) / sr, 2), round(tail, 2), round(pre, 1)


tts = IndexTTS2(cfg_path=f"{IT}/checkpoints/config.yaml", model_dir=f"{IT}/checkpoints",
                use_bf16=True, use_cuda_kernel=False, use_qwen_emo=False)
ref = f"{PRJ}/voice-ryo/characters/ryo/prompts/timbre_deadpan.wav"
outdir = f"{PRJ}/work/verify_cover"
os.makedirs(outdir, exist_ok=True)

for tid, text in TEXTS:
    for mn in MINS:
        for seed in SEEDS:
            out = f"{outdir}/{tid}_m{mn}_s{seed}.wav"
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            try:
                tts.infer(ref, text, out, lang="ja", verbose=False,
                          duration_factor=1.6, min_new_tokens=mn)
            except Exception as exc:  # noqa: BLE001
                print(f"  {tid}_m{mn}_s{seed} FAIL {type(exc).__name__}: {exc}", flush=True)
                continue
            dur, tail, pre = stats(out)
            print(f"  {tid}_m{mn}_s{seed} {dur:5.2f}s 尾静音{tail:4.2f}s 淡出前{pre:+6.1f}dB", flush=True)

print("\nCOVER STEP1 DONE")