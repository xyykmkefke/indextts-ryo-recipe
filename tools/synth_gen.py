# -*- coding: utf-8 -*-
"""synth_gen.py (index-tts venv) · 通用合成门禁, 支持 duration_factor 调速。
用法: python synth_gen.py <prefix> <outdir> [duration_factor]
  duration_factor>1 放慢(降cps), <1 加快; 默认1.0
参考取自 work/final_dataset_uvr(匹配UVR训练域), 输出独立前缀名避免缓存。
"""
import sys, os, csv

IT = "<INDEX_TTS_ROOT>"
PRJ = "<RYO_ROOT>"
prefix = sys.argv[1]
outdir = sys.argv[2]
df = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
os.chdir(IT); sys.path.insert(0, IT)
from indextts.infer_v2_5 import IndexTTS2

man = list(csv.DictReader(open(f"{PRJ}/work/final_dataset_uvr/manifest.csv", encoding="utf-8-sig")))
cand = [r for r in man if 2.0 < float(r["dur"]) < 4.5 and float(r.get("noise", "1") or 1) < 0.001]
if not cand:
    cand = [r for r in man if 2.0 < float(r["dur"]) < 4.5]
cand.sort(key=lambda r: float(r.get("noise", "1") or 1))
ref = cand[0]["file"]
ref_abs = f"{PRJ}/work/final_dataset_uvr/{ref}"
print("prefix", prefix, "df", df, "ref", ref, flush=True)

texts = ["私は うまい", "無理強いするもんじゃない", "怖いなら これに入って演奏したら",
         "嬉しくないし", "結束バンドだよ"]
outabs = f"{PRJ}/work/{outdir}"
os.makedirs(outabs, exist_ok=True)
tts = IndexTTS2(cfg_path=f"{IT}/checkpoints/config.yaml", model_dir=f"{IT}/checkpoints",
                use_bf16=True, use_cuda_kernel=False, use_qwen_emo=False)
for i, t in enumerate(texts, 1):
    tts.infer(ref_abs, t, f"{outabs}/{prefix}_t{i}.wav", lang="ja", verbose=False, duration_factor=df)
    print("synth", i, flush=True)
with open(f"{outabs}/texts.tsv", "w", encoding="utf-8") as f:
    for i, t in enumerate(texts, 1):
        f.write(f"{prefix}_t{i}\t{t}\n")
print("SYNTH_GEN_DONE", flush=True)