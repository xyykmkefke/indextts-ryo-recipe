# -*- coding: utf-8 -*-
"""synth_test2.py (index-tts venv) · 复测: 选干净短参考音 + 5条正确凉台词, 排除测试误差。"""
import sys, os, csv

IT = "<INDEX_TTS_ROOT>"
PRJ = "<RYO_ROOT>"
os.chdir(IT); sys.path.insert(0, IT)
from indextts.infer_v2_5 import IndexTTS2

man = list(csv.DictReader(open(f"{PRJ}/work/final_dataset/manifest.csv", encoding="utf-8-sig")))
cand = [r for r in man if 2.0 < float(r["dur"]) < 4.5 and float(r["noise"]) < 0.001]
cand.sort(key=lambda r: float(r["noise"]))
ref = cand[0]["file"]
ref_abs = f"{PRJ}/work/final_dataset/{ref}"
print("ref(干净短):", ref, "noise", cand[0]["noise"])

texts = ["私は うまい", "無理強いするもんじゃない", "怖いなら これに入って演奏したら",
         "うれしくないし", "結束バンドだよ"]
outdir = f"{PRJ}/work/synth_v8b"; os.makedirs(outdir, exist_ok=True)
tts = IndexTTS2(cfg_path=f"{IT}/checkpoints/config.yaml", model_dir=f"{IT}/checkpoints", use_bf16=True)
for i, t in enumerate(texts, 1):
    tts.infer(ref_abs, t, f"{outdir}/t{i}.wav", lang="ja", verbose=False)
    print("synth", i)
with open(f"{outdir}/texts.tsv", "w", encoding="utf-8") as f:
    for i, t in enumerate(texts, 1):
        f.write(f"t{i}\t{t}\n")
print("SYNTH2_DONE")