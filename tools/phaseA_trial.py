# -*- coding: utf-8 -*-
"""phaseA_trial.py · Phase A 试点(精简, 无CTC): Silero VAD + 邻句硬钳制。
验证核心: "按原始字幕时间切会咬到下一句" vs "硬钳制后不咬"。
用 index-tts venv(torch/torchaudio/silero_vad) 跑。
"""
import csv, os, bisect
import numpy as np, torch, torchaudio, soundfile as sf
from silero_vad import load_silero_vad, get_speech_timestamps

ROOT = "<RYO_ROOT>"
OUT = ROOT + "/work/phaseA_trial"; os.makedirs(OUT, exist_ok=True)
TSV = ROOT + "/voice-ryo/out/recap_part1_dialogue.tsv"
VOC = ROOT + "/work/recap_uvr_out/part1_(Vocals)_7_HP2-UVR.wav"
N = 300
SR = 16000

segs = []
for r in csv.DictReader(open(TSV, encoding="utf-8"), delimiter="\t"):
    segs.append((float(r["start"]), float(r["end"]), r["jp"]))
segs = segs[:N]

info = sf.info(VOC); sr0 = info.samplerate
endmax = segs[-1][1] + 3
y, _ = sf.read(VOC, start=0, frames=int(endmax * sr0), dtype="float32")
if y.ndim > 1:
    y = y.mean(1)
if sr0 != SR:
    y = torchaudio.functional.resample(torch.from_numpy(y), sr0, SR).numpy()
print(f"音频载入 {len(y)/SR:.1f}s @ {SR}Hz | segs {len(segs)}")

vad = load_silero_vad()

def vregions(a, b, pad_pre=0.1, pad_post=0.6):
    i0 = max(0, int((a - pad_pre) * SR)); i1 = min(len(y), int((b + pad_post) * SR))
    if i1 - i0 < int(0.2 * SR):
        return []
    tss = get_speech_timestamps(torch.from_numpy(y[i0:i1]).float(), vad,
                                 sampling_rate=SR, threshold=0.35)
    return [(i0 / SR + t["start"] / SR, i0 / SR + t["end"] / SR) for t in tss]

def vad_snap(s, e, next_start):
    regs = vregions(s, e)
    if not regs:
        return s, e
    best = None
    for a, b in regs:
        if a <= e and b >= s:
            if best is None or (b - a) > (best[1] - best[0]):
                best = (a, b)
    if best is None:
        return s, e
    ns = max(s - 0.3, min(s, best[0])); ne = min(e + 0.6, max(e, best[1]))
    if next_start is not None:
        ne = min(ne, next_start - 0.05)
    if ne <= ns:
        return s, e
    return ns, ne

ALL_S = sorted(x[0] for x in segs); ALL_E = sorted(x[1] for x in segs)
def nb_after(t):
    i = bisect.bisect_right(ALL_S, t); return ALL_S[i] if i < len(ALL_S) else None
def pb_before(t):
    i = bisect.bisect_left(ALL_E, t); return ALL_E[i - 1] if i > 0 else None

res = []; raw_bite = 0; adj_bite = 0
for i, (st, en, tx) in enumerate(segs):
    ns_ = segs[i + 1][0] if i + 1 < len(segs) else None
    s, e = vad_snap(st, en, next_start=ns_)
    s = max(0, s - 0.05); e = min(len(y) / SR, e + 0.05)
    nb = nb_after(st + 0.01)
    if nb is not None and e > nb:
        e = nb - 0.05
    pb = pb_before(en - 0.01)
    if pb is not None and s < pb:
        s = pb + 0.05
    if ns_ is not None:
        if en > ns_ - 0.01:
            raw_bite += 1
        if e > ns_ - 0.01:
            adj_bite += 1
    res.append((i, round(s, 3), round(e, 3), round(e - s, 3), tx))

print(f"处理 {len(segs)} 句 | 原始字幕结束时间侵入下句: {raw_bite} | 硬钳制后侵入下句: {adj_bite}")
saved = 0
for i, s, e, d, tx in res:
    if 0.6 <= d <= 12 and saved < 24:
        seg = y[int(s * SR):int(e * SR)]
        if len(seg) > SR * 0.4:
            sf.write(f"{OUT}/{i:03d}.wav", seg, SR); saved += 1
print(f"存 {saved} 条clip -> {OUT}")
print("样例(原start/end -> 钳制后s/e/dur):")
for i, s, e, d, tx in res[:8]:
    print(f"  #{i} -> {s}-{e} ({d}s) | {tx[:30]}")