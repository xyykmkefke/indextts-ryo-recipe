# -*- coding: utf-8 -*-
"""probe_hitrate.py (index-tts venv) · 验证"多采样+尾部判据"的命中率。
多条规范句 × 多个种子(42..46), df1.6, 统计每句有几个 take 尾部完整(淡出前 < -20dB)。
若每句在 5 个 take 内至少 1 个完整 => 多采样方案可落地。
"""
import os, sys, random, wave
import numpy as np

IT = "<INDEX_TTS_ROOT>"
PRJ = "<RYO_ROOT>"
os.chdir(IT)
sys.path.insert(0, IT)
import torch
from indextts.infer_v2_5 import IndexTTS2

TEXTS = {
    "W1": "私は うまい",
    "W2": "結束バンドだよ",
    "W3": "嬉しくないし",
    "W4": "少し気が大きくなった",
}
SEEDS = [42, 43, 44, 45, 46]
THRESH = -20.0


def read_wav(fp):
    with wave.open(fp, "rb") as wf:
        sr, ch, n = wf.getframerate(), wf.getnchannels(), wf.getnframes()
        raw = wf.readframes(n)
    y = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if ch > 1:
        y = y.reshape(-1, ch).mean(1)
    return y, sr


def pre_fade_rel(fp):
    y, sr = read_wav(fp)
    peak = float(np.max(np.abs(y))) + 1e-12
    a, b = int(0.06 * sr), int(0.02 * sr)
    rms = float(np.sqrt(np.mean(y[-a:-b] ** 2) + 1e-12))
    return round(20 * np.log10(rms + 1e-12) - 20 * np.log10(peak), 1)


tts = IndexTTS2(cfg_path=f"{IT}/checkpoints/config.yaml", model_dir=f"{IT}/checkpoints",
                use_bf16=True, use_cuda_kernel=False, use_qwen_emo=False)
ref = f"{PRJ}/voice-ryo/characters/ryo/prompts/timbre_deadpan.wav"
outdir = f"{PRJ}/work/probe_hit"
os.makedirs(outdir, exist_ok=True)

summary = {}
for tag, text in TEXTS.items():
    oks = []
    for seed in SEEDS:
        out = f"{outdir}/{tag}_s{seed}.wav"
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        tts.infer(ref, text, out, lang="ja", verbose=False, duration_factor=1.6)
        rel = pre_fade_rel(out)
        ok = rel < THRESH
        oks.append(ok)
        print(f"  {tag} seed{seed}: 淡出前{rel:+6.1f}dB {'完整' if ok else '截断'}", flush=True)
    n_ok = sum(oks)
    summary[tag] = n_ok
    print(f"  >>> {tag}: {n_ok}/5 take 尾部完整", flush=True)

print("\n== 汇总 ==", flush=True)
for tag, n_ok in summary.items():
    print(f"  {tag}: {n_ok}/5 {'OK' if n_ok >= 1 else '全截断!!'}", flush=True)
all_ok = all(n >= 1 for n in summary.values())
print("HITRATE DONE  每句至少1个完整:" , all_ok, flush=True)