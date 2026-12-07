# -*- coding: utf-8 -*-
"""multi_t2.py (index-tts venv) · 验证"t2 是概率性崩": 同一文本(t2)换5个随机种子采样, 看能否挑出对的。
用当前 gpt.pth(v8e) + UVR 域参考 + duration_factor=1.1。
"""
import sys, os, csv, random
import numpy as np, torch

IT = "<INDEX_TTS_ROOT>"
PRJ = "<RYO_ROOT>"
os.chdir(IT); sys.path.insert(0, IT)
from indextts.infer_v2_5 import IndexTTS2

man = list(csv.DictReader(open(f"{PRJ}/work/final_dataset_uvr/manifest.csv", encoding="utf-8-sig")))
cand = [r for r in man if 2.0 < float(r["dur"]) < 4.5 and float(r.get("noise", "1") or 1) < 0.001]
cand.sort(key=lambda r: float(r.get("noise", "1") or 1))
ref_abs = f"{PRJ}/work/final_dataset_uvr/{cand[0]['file']}"
text = "無理強いするもんじゃない"
outdir = f"{PRJ}/work/synth_t2v"; os.makedirs(outdir, exist_ok=True)
tts = IndexTTS2(cfg_path=f"{IT}/checkpoints/config.yaml", model_dir=f"{IT}/checkpoints",
                use_bf16=True, use_cuda_kernel=False, use_qwen_emo=False)
for k in range(1, 6):
    torch.manual_seed(k); random.seed(k); np.random.seed(k)
    tts.infer(ref_abs, text, f"{outdir}/t2v_{k}.wav", lang="ja", verbose=False, duration_factor=1.1)
    print("sample", k, flush=True)
with open(f"{outdir}/texts.tsv", "w", encoding="utf-8") as f:
    for k in range(1, 6):
        f.write(f"t2v_{k}\t{text}\n")
print("MULTI_T2_DONE", flush=True)