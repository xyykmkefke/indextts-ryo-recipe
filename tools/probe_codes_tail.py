# -*- coding: utf-8 -*-
"""probe_codes_tail.py (.venv) · 查 v1 训练 codes 末尾是否有静音 code(52)。
若有 => 模型学到"说完→静音→stop"; 若无 => 学的是"末音 code 后直接 stop" => 尾音截断根源。
统计: 每条 codes 末尾30帧里 52 的个数, 以及与 duration 的比例。
"""
import json, os
import numpy as np

ROOT = "<RYO_ROOT>"
D = f"{ROOT}/voice-ryo/train/m3/processed_data_v1/audio_list.v5"
SIL = 52

rows = []
for mf in ("metadata_train.jsonl", "metadata_valid.jsonl"):
    fp = f"{D}/{mf}"
    if not os.path.isfile(fp):
        continue
    with open(fp, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

print(f"样本 {len(rows)} 条")
tail52 = []
ratios = []
for i, r in enumerate(rows):
    c = np.load(r["codes"])
    dur = float(r["duration"])
    t30 = c[-30:]
    n52 = int((t30 == SIL).sum())
    tail52.append(n52)
    ratios.append(len(c) / dur)
    if i < 12:
        print(f"  dur{dur:5.2f}s codes{len(c):4d} 末尾30帧静音{n52:2d}  "
              f"codes/s={len(c) / dur:5.1f}  末10码={c[-10:].tolist()}")

tail52 = np.array(tail52)
print("\n== 汇总 ==")
print(f"  末尾30帧含静音码: 均值 {tail52.mean():.1f}, 中位 {np.median(tail52):.0f}, "
      f"最大 {tail52.max()}, 为0的条数 {int((tail52 == 0).sum())}/{len(tail52)}")
print(f"  codes/秒: 均值 {np.mean(ratios):.2f}, 中位 {np.median(ratios):.2f}")
print("CODES TAIL DONE")