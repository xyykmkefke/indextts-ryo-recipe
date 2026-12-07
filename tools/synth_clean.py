# -*- coding: utf-8 -*-
"""synth_clean.py (index-tts venv) · 用规范短陈述句、裸 infer 整句、df1.2, 合成到 work/<tag>/。
读当前 gpt.pth(调用前由 bash 切好 v1 或 v9)。公平对比 v1 vs v9(只差模型, 同参考/同 seed/同 df)。
"""
import sys, os, random
import numpy as np, torch, soundfile as sf

IT = "<INDEX_TTS_ROOT>"
PRJ = "<RYO_ROOT>"
tag = sys.argv[1]
os.chdir(IT); sys.path.insert(0, IT)
from indextts.infer_v2_5 import IndexTTS2

tts = IndexTTS2(cfg_path=f"{IT}/checkpoints/config.yaml", model_dir=f"{IT}/checkpoints",
                use_bf16=True, use_cuda_kernel=False, use_qwen_emo=False)
ref = f"{PRJ}/voice-ryo/characters/ryo/prompts/timbre_deadpan.wav"
texts = ["私は うまい", "結束バンドだよ", "無理強いするもんじゃない", "嬉しくないし", "少し気が大きくなった"]
outdir = f"{PRJ}/work/{tag}"; os.makedirs(outdir, exist_ok=True)
print(f"=== {tag} (gpt={os.path.getmtime(IT+'/checkpoints/gpt.pth')}) ===", flush=True)
for i, t in enumerate(texts, 1):
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    out = f"{outdir}/W{i}.wav"
    tts.infer(ref, t, out, lang="ja", verbose=False, duration_factor=1.2)
    y, sr = sf.read(out)
    if y.ndim > 1:
        y = y.mean(1)
    w = int(0.05 * sr); fr = [float(np.sqrt(np.mean(y[k:k + w] ** 2))) for k in range(0, len(y) - w, w)]
    mx = max(fr) or 1; gap = 0; mg = 0; mgpos = 0
    for idx, r in enumerate(fr):
        if r < 0.05 * mx:
            gap += 0.05
            if gap > mg:
                mg = gap; mgpos = idx * 0.05
        else:
            gap = 0
    print(f"W{i} {len(y)/sr:5.2f}s 断点{mg:.2f}s@{mgpos:.2f}s | {t}", flush=True)
print("DONE", flush=True)