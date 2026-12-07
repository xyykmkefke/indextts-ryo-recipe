# -*- coding: utf-8 -*-
"""synth_ab.py (index-tts venv) · 对照: 用当前 gpt.pth(=v1) + 与 synth_test2 完全相同的参考/文本/参数, 合成到 work/synth_v1base。
若 v1 在同条件下 CER 正常 -> v8 崩是权重(域)问题; 若 v1 也崩 -> 参考/推理问题。
"""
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
print("ref(同v8对照):", ref)

texts = ["私は うまい", "無理強いするもんじゃない", "怖いなら これに入って演奏したら",
         "うれしくないし", "結束バンドだよ"]
outdir = f"{PRJ}/work/synth_v1base"; os.makedirs(outdir, exist_ok=True)
tts = IndexTTS2(cfg_path=f"{IT}/checkpoints/config.yaml", model_dir=f"{IT}/checkpoints", use_bf16=True)
for i, t in enumerate(texts, 1):
    tts.infer(ref_abs, t, f"{outdir}/t{i}.wav", lang="ja", verbose=False)
    print("synth", i)
with open(f"{outdir}/texts.tsv", "w", encoding="utf-8") as f:
    for i, t in enumerate(texts, 1):
        f.write(f"t{i}\t{t}\n")
print("V1BASE_DONE")