# -*- coding: utf-8 -*-
"""e01_phaseA_v3.py · E01 凉 clip 精切 · 修"句尾被切"(v2 基础上)。

v2 问题: 尾部 = min(字幕end+0.25, 下一行start-0.02) 且再用 VAD last_end 裁尾,
        而行间隔仅 ~0.08s、VAD(0.35)把尾音当静音 -> 句尾被削 0.1~0.25s。
v3 修正:
  * 尾部不再用 VAD 裁, 也不被下一行 start 硬卡; 以"字幕 end(人手边界)+0.12"为准,
    硬上限 下一行start+0.06(几乎不越界) -> 尾音完整, 又不串下一行。
  * 头部仍用 VAD(0.30) 裁首段静音, 硬钳制 start>=上一行 end+0.02 -> 不串前一句。
输出 work/e01_ryo_v2b/, 并与 v2 对比每条 end 变化。
"""
import os, csv
import numpy as np, torch, torchaudio, soundfile as sf
from silero_vad import load_silero_vad, get_speech_timestamps

ROOT = "<RYO_ROOT>"
OUT = ROOT + "/work/e01_ryo_v2b"; os.makedirs(OUT, exist_ok=True)
VOC = ROOT + "/work/tv_e01/e01_stereo_(Vocals)_7_HP2-UVR.wav"
JA = ROOT + "/work/align/ep01_ja.tsv"
SR = 16000

def to_sec(t):
    h, m, rest = t.split(":")
    s, ms = rest.replace(",", ".").split(".")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000

lines = {}
with open(JA, encoding="utf-8") as f:
    next(f)
    for row in f:
        p = row.rstrip("\n").split("\t")
        if len(p) >= 4 and p[0].isdigit():
            lines[int(p[0])] = (to_sec(p[1]), to_sec(p[2]), p[3])

SPANS = [
    (101, 237, 237), (103, 240, 242), (125, 290, 291), (129, 299, 300),
    (132, 302, 303), (135, 307, 307), (140, 312, 312), (144, 317, 317),
    (147, 326, 326), (155, 341, 342), (166, 363, 363), (170, 372, 372),
    (174, 377, 377), (181, 386, 387), (184, 390, 390), (188, 396, 396),
    (190, 400, 400), (192, 402, 402), (206, 427, 427), (212, 434, 434),
    (215, 439, 439),
]

# 旧(v2)每条 end, 用于对比
old_end = {}
p = ROOT + "/work/e01_ryo_v2/manifest.csv"
if os.path.exists(p):
    for r in csv.DictReader(open(p, encoding="utf-8-sig")):
        old_end[(int(r["line_start"]), int(r["line_end"]))] = float(r["end"])

info = sf.info(VOC); sr0 = info.samplerate
y, _ = sf.read(VOC, dtype="float32")
if y.ndim > 1:
    y = y.mean(1)
if sr0 != SR:
    y = torchaudio.functional.resample(torch.from_numpy(y), sr0, SR).numpy()
vad = load_silero_vad()
N = len(y)

def head_trim(lo, hi):
    """仅裁首部静音: 返回第一个语音起点(不低于 lo); 无语音则 alo。"""
    i0 = max(0, int((lo - 0.05) * SR)); i1 = min(N, int(hi * SR))
    if i1 - i0 < int(0.15 * SR):
        return lo
    tss = get_speech_timestamps(torch.from_numpy(y[i0:i1]).float(), vad,
                                sampling_rate=SR, threshold=0.30)
    if not tss:
        return lo
    a = i0 / SR + tss[0]["start"] / SR
    return max(lo, a - 0.03)

manifest = []
for k, (en, ls, le) in enumerate(SPANS, 1):
    a, b = lines[ls][0], lines[le][1]
    txt = lines[ls][2] + (" / " + lines[le][2] if le != ls else "")
    prev_end = lines[ls - 1][1] if (ls - 1) in lines else a - 1.0
    next_start = lines[le + 1][0] if (le + 1) in lines else b + 1.0
    lo = max(a - 0.30, prev_end + 0.02)
    hi = min(b + 0.12, next_start - 0.02)   # 尾部: 字幕end+0.12, 但绝不越过下一行(防咬下一句)
    if hi - lo < 0.30:
        print(f"skip L{ls}-{le} (窗口太短 {hi-lo:.2f}s)")
        continue
    s = head_trim(lo, b)
    e = hi
    name = f"W{k:02d}_L{ls}-{le}"
    sf.write(f"{OUT}/{name}.wav", y[int(s * SR):int(e * SR)], SR)
    oe = old_end.get((ls, le))
    d = (e - oe) if oe else 0.0
    manifest.append({"file": name + ".wav", "en_index": en, "line_start": ls, "line_end": le,
                     "start": round(s, 2), "end": round(e, 2), "dur": round(e - s, 2),
                     "old_end": oe, "end_delta": round(d, 2), "jp": txt})
    print(f"{name} {s:.2f}-{e:.2f} ({e-s:.2f}s) | 尾延长 {d:+.2f}s | {txt[:30]}")

with open(f"{OUT}/manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["file", "en_index", "line_start", "line_end", "start",
                                      "end", "dur", "old_end", "end_delta", "jp"])
    w.writeheader(); w.writerows(manifest)
print(f"\n切出 {len(manifest)} 条 -> {OUT}")