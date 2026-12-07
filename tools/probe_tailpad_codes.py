# -*- coding: utf-8 -*-
"""probe_tailpad_codes.py (.venv) · 对比补静音前后 codes 长度与末尾是否出现静音过渡码。
"""
import numpy as np

ROOT = "<RYO_ROOT>"
NEW = f"{ROOT}/work/tailpad_probe/processed/tailpad/codes"
OLD = f"{ROOT}/voice-ryo/train/m3/processed_data_v1/audio_list.v5/codes"
SIL = 52

for i in (0, 1):
    cn = np.load(f"{NEW}/utt_{i:05d}.npy")
    co = np.load(f"{OLD}/utt_{i:05d}.npy")
    print(f"\nutt{i}: 原 {len(co)} 码 -> 补静音后 {len(cn)} 码 (差 {len(cn) - len(co)})")
    print(f"  原末20: {co[-20:].tolist()}")
    print(f"  新末20: {cn[-20:].tolist()}")
    print(f"  新末尾30帧 静音码52数: {int((cn[-30:] == SIL).sum())}")
    # 末尾最长连续相同码
    last = cn[-1]
    run = 1
    for v in cn[-2::-1]:
        if v == last:
            run += 1
        else:
            break
    print(f"  新末尾连续同码: 值{int(last)} 连续{run}帧")
    print(f"  新末10码取值种类: {sorted(set(cn[-10:].tolist()))}")
print("\nTAILPAD CODES DONE")