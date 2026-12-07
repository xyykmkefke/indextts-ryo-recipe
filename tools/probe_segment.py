# -*- coding: utf-8 -*-
"""probe_segment.py (index-tts venv) · 验证"断"是否来自 infer 内部分段+interval_silence。
对同一句: 默认(max_tokens=120, interval_silence=200) vs 不切(9999, 0), 对比断点。
只读当前 gpt.pth(应先切到 v1)。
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
    """返回 (总长s, 最长静音s, 静音起点s)，门限=峰值5%。"""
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
        return 0.0, 0.0, 0.0
    mx = max(fr) or 1.0
    gap = mg = pos = 0.0
    for i, r in enumerate(fr):
        if r < 0.05 * mx:
            gap += 0.05
            if gap > mg:
                mg, pos = gap, i * 0.05
        else:
            gap = 0.0
    return round(len(y) / sr, 2), round(mg, 2), round(pos, 2)


tts = IndexTTS2(cfg_path=f"{IT}/checkpoints/config.yaml", model_dir=f"{IT}/checkpoints",
                use_bf16=True, use_cuda_kernel=False, use_qwen_emo=False)
print("low_vram =", tts.low_vram, flush=True)
cap = tts.gpt.text_pos_embedding.emb.num_embeddings
print("token capacity =", cap, flush=True)
lp = "<|ja|> "

TESTS = [
    ("A", "大丈夫、一人が矢散られたら私がベースでポン持ってするから"),
    ("B", "ふーん、で、今日は練習するの"),
]
for tag, t in TESTS:
    segs = tts.split_text_by_tokens(t, 120, lp)
    print(f"\n[{tag}] {len(t)}字  token切段={len(segs)} -> {segs}", flush=True)
    if tts.low_vram and len(t) > 40:
        print(f"   low_vram punct40 -> {tts.split_text_by_punctuation(t, 40)}", flush=True)

ref = f"{PRJ}/voice-ryo/characters/ryo/prompts/timbre_deadpan.wav"
outdir = f"{PRJ}/work/probe_seg"
os.makedirs(outdir, exist_ok=True)
SETTINGS = [("default", dict(max_text_tokens_per_segment=120, interval_silence=200)),
            ("nosplit", dict(max_text_tokens_per_segment=9999, interval_silence=0))]

for tag, t in TESTS:
    for sname, kw in SETTINGS:
        out = f"{outdir}/{tag}_{sname}.wav"
        random.seed(42); np.random.seed(42); torch.manual_seed(42)
        tts.infer(ref, t, out, lang="ja", verbose=False, duration_factor=1.2, **kw)
        dur, mg, pos = gaps(out)
        print(f"  {tag}/{sname:7s} 总长{dur:5.2f}s 最长静音{mg:4.2f}s@{pos:4.2f}s", flush=True)

print("\nPROBE DONE")