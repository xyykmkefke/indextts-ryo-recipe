# -*- coding: utf-8 -*-
"""probe_punct.py (index-tts venv) · 验证"去标点是否能消除逗号处长停顿"。
对同一句: 原样(含、) vs 删标点 vs 标点换空格, 对比最长静音/首静音。
"""
import os, sys, random, wave
import numpy as np

IT = "<INDEX_TTS_ROOT>"
PRJ = "<RYO_ROOT>"
os.chdir(IT)
sys.path.insert(0, IT)
import torch
from indextts.infer_v2_5 import IndexTTS2


def gaps(path):
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    y = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if ch > 1:
        y = y.reshape(-1, ch).mean(1)
    w = int(0.05 * sr)
    fr = [float(np.sqrt(np.mean(y[k:k + w] ** 2))) for k in range(0, len(y) - w, w)]
    if not fr:
        return 0.0, 0.0, 0.0, 0.0
    mx = max(fr) or 1.0
    gap = mg = pos = 0.0
    for i, r in enumerate(fr):
        if r < 0.05 * mx:
            gap += 0.05
            if gap > mg:
                mg, pos = gap, i * 0.05
        else:
            gap = 0.0
    head = next((i * 0.05 for i, r in enumerate(fr) if r >= 0.05 * mx), 0.0)
    return round(len(y) / sr, 2), round(mg, 2), round(pos, 2), round(head, 2)


tts = IndexTTS2(cfg_path=f"{IT}/checkpoints/config.yaml", model_dir=f"{IT}/checkpoints",
                use_bf16=True, use_cuda_kernel=False, use_qwen_emo=False)
ref = f"{PRJ}/voice-ryo/characters/ryo/prompts/timbre_deadpan.wav"
outdir = f"{PRJ}/work/probe_punct"
os.makedirs(outdir, exist_ok=True)

CASES = [
    ("A_orig", "大丈夫、一人が矢散られたら私がベースでポン持ってするから"),
    ("A_del", "大丈夫一人が矢散られたら私がベースでポン持ってするから"),
    ("A_sp", "大丈夫 一人が矢散られたら私がベースでポン持ってするから"),
    ("B_orig", "ふーん、で、今日は練習するの"),
    ("B_del", "ふーんで今日は練習するの"),
    ("B_sp", "ふーん で 今日は練習するの"),
]
for tag, t in CASES:
    out = f"{outdir}/{tag}.wav"
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    tts.infer(ref, t, out, lang="ja", verbose=False, duration_factor=1.6)
    dur, mg, pos, head = gaps(out)
    print(f"  {tag:6s} 总长{dur:5.2f}s 最长静音{mg:4.2f}s@{pos:4.2f}s 首静音{head:4.2f}s | {t}", flush=True)

print("\nPUNCT PROBE DONE")