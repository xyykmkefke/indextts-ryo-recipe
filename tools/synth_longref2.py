# -*- coding: utf-8 -*-
"""synth_longref2.py (index-tts venv) · 按 #775 官方解法: 长句用 max_text_tokens_per_segment=50 强制分段合成, 放慢df1.2。
验证分段后长句是否完整(不再后半坍塌)。输出 v8f_long_seg.wav。
"""
import sys, os, csv
import numpy as np, soundfile as sf

IT = "<INDEX_TTS_ROOT>"
PRJ = "<RYO_ROOT>"
os.chdir(IT); sys.path.insert(0, IT)
from indextts.infer_v2_5 import IndexTTS2

man = list(csv.DictReader(open(f"{PRJ}/work/final_dataset_uvr/manifest.csv", encoding="utf-8-sig")))
e01 = sorted([r for r in man if r["ep"] == "e01"], key=lambda r: int(r["line_start"]))
segs, tot, sr = [], 0.0, 16000
for r in e01:
    y, s = sf.read(f"{PRJ}/work/final_dataset_uvr/{r['file']}")
    if y.ndim > 1:
        y = y.mean(1)
    segs.append(y); sr = s; tot += len(y) / s
    if tot >= 10.0:
        break
refpath = f"{PRJ}/work/ref_long_e01.wav"
sf.write(refpath, np.concatenate(segs), sr)
longrow = [r for r in e01 if r["file"].startswith("e01_W01")][0]
text = longrow["ja_text"]
print("参考", round(tot, 2), "s; 分段合成(max_text_tokens=50, df1.2)", flush=True)

outdir = f"{PRJ}/work/synth_long"; os.makedirs(outdir, exist_ok=True)
tts = IndexTTS2(cfg_path=f"{IT}/checkpoints/config.yaml", model_dir=f"{IT}/checkpoints",
                use_bf16=True, use_cuda_kernel=False, use_qwen_emo=False)
tts.infer(refpath, text, f"{outdir}/v8f_long_seg.wav", lang="ja", verbose=True,
          duration_factor=1.2, max_text_tokens_per_segment=50)
with open(f"{outdir}/texts_seg.tsv", "w", encoding="utf-8") as f:
    f.write(f"v8f_long_seg\t{text}\n")
print("SYNTH_LONG_SEG_DONE", flush=True)