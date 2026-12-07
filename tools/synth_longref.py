# -*- coding: utf-8 -*-
"""synth_longref.py (index-tts venv) · 按正确合成方式重测: 10-12s连续凉参考 + 完整长句 + duration_factor=1.3放慢。
从 final_dataset_uvr 的 e01 连续条拼 ~10-12s 参考; 合成 e01_W01 的完整长句; 输出 work/synth_long/v8f_long.wav。
"""
import sys, os, csv
import numpy as np, soundfile as sf

IT = "<INDEX_TTS_ROOT>"
PRJ = "<RYO_ROOT>"
os.chdir(IT); sys.path.insert(0, IT)
from indextts.infer_v2_5 import IndexTTS2

man = list(csv.DictReader(open(f"{PRJ}/work/final_dataset_uvr/manifest.csv", encoding="utf-8-sig")))
e01 = [r for r in man if r["ep"] == "e01"]
e01.sort(key=lambda r: int(r["line_start"]))
segs, tot, sr = [], 0.0, 16000
for r in e01:
    y, s = sf.read(f"{PRJ}/work/final_dataset_uvr/{r['file']}")
    if y.ndim > 1:
        y = y.mean(1)
    segs.append(y); sr = s; tot += len(y) / s
    if tot >= 10.0:
        break
ref = np.concatenate(segs)
refpath = f"{PRJ}/work/ref_long_e01.wav"
sf.write(refpath, ref, sr)
print("参考时长", round(tot, 2), "s ->", refpath, flush=True)

longrow = sorted([r for r in e01 if r["file"].startswith("e01_W01")], key=lambda r: int(r["line_start"]))[0]
text = longrow["ja_text"]
print("合成长句:", text, flush=True)

outdir = f"{PRJ}/work/synth_long"; os.makedirs(outdir, exist_ok=True)
tts = IndexTTS2(cfg_path=f"{IT}/checkpoints/config.yaml", model_dir=f"{IT}/checkpoints",
                use_bf16=True, use_cuda_kernel=False, use_qwen_emo=False)
tts.infer(refpath, text, f"{outdir}/v8f_long.wav", lang="ja", verbose=False, duration_factor=1.3)
with open(f"{outdir}/texts.tsv", "w", encoding="utf-8") as f:
    f.write(f"v8f_long\t{text}\n")
print("SYNTH_LONG_DONE", flush=True)