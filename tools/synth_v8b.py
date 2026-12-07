# -*- coding: utf-8 -*-
"""synth_v8b.py (index-tts venv) · v8b 门禁(修正版):
显式 use_cuda_kernel=False(避开 BigVGAN 的 ninja 依赖), use_qwen_emo=False;
输出到全新目录 work/synth_v8b2/、全新文件名 v8b2_t{i}.wav, 杜绝任何缓存混淆。
"""
import sys, os, csv

IT = "<INDEX_TTS_ROOT>"
PRJ = "<RYO_ROOT>"
os.chdir(IT); sys.path.insert(0, IT)
from indextts.infer_v2_5 import IndexTTS2

man = list(csv.DictReader(open(f"{PRJ}/work/final_dataset_uvr/manifest.csv", encoding="utf-8-sig")))
cand = [r for r in man if 2.0 < float(r["dur"]) < 4.5 and float(r.get("noise", "1") or 1) < 0.001]
if not cand:
    cand = [r for r in man if 2.0 < float(r["dur"]) < 4.5]
cand.sort(key=lambda r: float(r.get("noise", "1") or 1))
ref = cand[0]["file"]
ref_abs = f"{PRJ}/work/final_dataset_uvr/{ref}"
print("ref(UVR域):", ref, flush=True)

texts = ["私は うまい", "無理強いするもんじゃない", "怖いなら これに入って演奏したら",
         "嬉しくないし", "結束バンドだよ"]
outdir = f"{PRJ}/work/synth_v8b2"
os.makedirs(outdir, exist_ok=True)
tts = IndexTTS2(cfg_path=f"{IT}/checkpoints/config.yaml", model_dir=f"{IT}/checkpoints",
                use_bf16=True, use_cuda_kernel=False, use_qwen_emo=False)
for i, t in enumerate(texts, 1):
    tts.infer(ref_abs, t, f"{outdir}/v8b2_t{i}.wav", lang="ja", verbose=False)
    print("synth", i, flush=True)
with open(f"{outdir}/texts.tsv", "w", encoding="utf-8") as f:
    for i, t in enumerate(texts, 1):
        f.write(f"v8b2_t{i}\t{t}\n")
print("V8B_SYNTH_DONE", flush=True)