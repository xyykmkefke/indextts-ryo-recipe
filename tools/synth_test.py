# -*- coding: utf-8 -*-
"""synth_test.py (index-tts venv) · v8 合成门禁: 用 final_dataset 最长干净条作声纹参考, 合成3条凉台词。"""
import sys, os, csv

IT = "<INDEX_TTS_ROOT>"
PRJ = "<RYO_ROOT>"
os.chdir(IT)                      # 推理内部相对路径依赖
sys.path.insert(0, IT)
from indextts.infer_v2_5 import IndexTTS2

man = list(csv.DictReader(open(f"{PRJ}/work/final_dataset/manifest.csv", encoding="utf-8-sig")))
cand = [r for r in man if r["origin"] == "orig"]
ref = max(cand, key=lambda r: float(r["dur"]))["file"]
ref_abs = f"{PRJ}/work/final_dataset/{ref}"

texts = ["私は うまい", "無理強いうもんじゃない", "怖いなら これに入って演奏したら"]
outdir = f"{PRJ}/work/synth_v8"
os.makedirs(outdir, exist_ok=True)

tts = IndexTTS2(cfg_path=f"{IT}/checkpoints/config.yaml", model_dir=f"{IT}/checkpoints", use_bf16=True)
print("ref:", ref)
for i, t in enumerate(texts, 1):
    out = f"{outdir}/t{i}.wav"
    tts.infer(ref_abs, t, out, lang="ja", verbose=False)
    print("synth ->", out)
with open(f"{outdir}/texts.tsv", "w", encoding="utf-8") as f:
    for i, t in enumerate(texts, 1):
        f.write(f"t{i}\t{t}\n")
print("SYNTH_DONE")