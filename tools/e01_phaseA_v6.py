# -*- coding: utf-8 -*-
"""e01_phaseA_v6.py · 用 Mel-Band Roformer 人声重切 E01(对比 7_HP2-UVR 纯净度)。

逻辑完全同 v4(行段精切 + 头部VAD裁静音 + 安全静音尾),仅:
  VOC 换成 roformer 人声, OUT 换 e01_ryo_v6, 切 v4 同样的 20 个凉行段。
目的: 同片段 A/B, 看 Roformer 对 BGM 残留的抑制是否更好。
"""
import os, csv
import numpy as np, torch, torchaudio, soundfile as sf
from silero_vad import load_silero_vad, get_speech_timestamps

ROOT = "<RYO_ROOT>"
OUT = ROOT + "/work/e01_ryo_v6"; os.makedirs(OUT, exist_ok=True)
VOC = ROOT + "/work/tv_e01/roformer_out/e01_stereo_(vocals)_vocals_mel_band_roformer.wav"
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
    ("W01", 101, 237, 237), ("W02", 103, 240, 242), ("W03", 125, 290, 291), ("W04", 129, 299, 300),
    ("W06", 135, 307, 307), ("W07", 140, 312, 312), ("W08", 144, 317, 317),
    ("W09", 147, 326, 326), ("W10", 155, 341, 342), ("W11", 166, 363, 363), ("W12", 170, 372, 372),
    ("W13", 174, 377, 377), ("W14", 181, 386, 387), ("W15", 184, 390, 390), ("W16", 188, 396, 396),
    ("W17", 190, 400, 400), ("W18", 192, 402, 402), ("W19", 206, 427, 427), ("W20", 212, 434, 434),
    ("W21", 215, 439, 439),
]

info = sf.info(VOC); sr0 = info.samplerate
y, _ = sf.read(VOC, dtype="float32")
if y.ndim > 1:
    y = y.mean(1)
if sr0 != SR:
    y = torchaudio.functional.resample(torch.from_numpy(y), sr0, SR).numpy()
vad = load_silero_vad()
N = len(y); DUR = N / SR

def vad_segs(lo, hi, th=0.30):
    i0 = max(0, int(lo * SR)); i1 = min(N, int(hi * SR))
    if i1 - i0 < int(0.1 * SR):
        return []
    tss = get_speech_timestamps(torch.from_numpy(y[i0:i1]).float(), vad, sampling_rate=SR, threshold=th)
    return [(i0 / SR + t["start"] / SR, i0 / SR + t["end"] / SR) for t in tss]

def head_start(lo, hi):
    ss = vad_segs(lo, hi)
    return max(lo, ss[0][0] - 0.03) if ss else lo

def tail_end(e0):
    ss = vad_segs(e0 - 0.03, min(DUR, e0 + 0.22))
    onset = next((s for s, _ in ss if s >= e0 - 0.05), None)
    if onset is None:
        return min(DUR, e0 + 0.12)
    return max(e0, min(onset - 0.03, e0 + 0.12))

manifest = []
for tag, en, ls, le in SPANS:
    a, b = lines[ls][0], lines[le][1]
    txt = lines[ls][2] + (" / " + lines[le][2] if le != ls else "")
    prev_end = lines[ls - 1][1] if (ls - 1) in lines else a - 1.0
    next_start = lines[le + 1][0] if (le + 1) in lines else b + 1.0
    lo = max(a - 0.30, prev_end + 0.02)
    e0 = min(b + 0.12, next_start - 0.02)
    if e0 - lo < 0.30:
        print(f"skip L{ls}-{le}"); continue
    s = head_start(lo, b)
    e = tail_end(e0)
    name = f"{tag}_L{ls}-{le}"
    sf.write(f"{OUT}/{name}.wav", y[int(s * SR):int(e * SR)], SR)
    manifest.append({"file": name + ".wav", "en_index": en, "line_start": ls, "line_end": le,
                     "start": round(s, 2), "end": round(e, 2), "dur": round(e - s, 2), "jp": txt})
    print(f"{name} {s:.2f}-{e:.2f} ({e-s:.2f}s) | {txt[:28]}")

with open(f"{OUT}/manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["file", "en_index", "line_start", "line_end", "start", "end", "dur", "jp"])
    w.writeheader(); w.writerows(manifest)
print(f"\n切出 {len(manifest)} 条 -> {OUT}")