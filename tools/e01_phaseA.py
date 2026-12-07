# -*- coding: utf-8 -*-
"""e01_phaseA.py · E01 完整链路试点: 用语义对齐出的凉句(=字幕合并句S号) 的精确时间,
从 E01 UVR 人声跑 Phase A(VAD snap + 邻句硬钳制) 切干净 clip。输出 work/e01_ryo_clips/。
用 index-tts venv(silero_vad/torch) 跑。
"""
import re, os
import numpy as np, torch, torchaudio, soundfile as sf
from silero_vad import load_silero_vad, get_speech_timestamps
import bisect

ROOT = "<RYO_ROOT>"
OUT = ROOT + "/work/e01_ryo_clips"; os.makedirs(OUT, exist_ok=True)
VOC = ROOT + "/work/tv_e01/e01_stereo_(Vocals)_7_HP2-UVR.wav"
SR = 16000

# 1) E01 字幕合并句(与对齐时一致)
p = ROOT + "/参考/ぼっち・ざ・ろっく/字幕/kitsunekko/acg_bluray_ja/Bocchi the Rock S01E01-[1080p][BDRIP][x265.FLAC].ja[cc].srt"
raw = open(p, encoding="utf-8-sig").read().replace("\r", "")
def ts(t):
    h, m, rest = t.split(":"); s, ms = rest.replace(",", ".").split(".")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000
lines = []
for b in re.split(r"\n\n", raw.strip()):
    ls = [x for x in b.split("\n") if x.strip()]; tl = next((x for x in ls if "-->" in x), None)
    if not tl: continue
    i = ls.index(tl); a, bb = [y.strip() for y in tl.split("-->")]
    t = re.sub(r"<[^>]+>", "", " ".join(ls[i+1:])); t = re.sub(r"\{[^}]*\}", "", t).strip()
    if t: lines.append([ts(a), ts(bb), t])
STOP = set("。！？!?…")
subs = []
for st, en, tx in lines:
    if subs and (st - subs[-1][1]) <= 0.6 and subs[-1][2][-1] not in STOP:
        subs[-1][1] = en; subs[-1][2] = subs[-1][2].rstrip("、") + " " + tx
    else: subs.append([st, en, tx])

# 2) 语义对齐出的凉句 S 号(去重; 高/中置信)
targets = [136, 160, 165, 167, 169, 170, 173, 182, 189, 196, 200, 206, 207, 209, 210, 213, 214, 228, 233, 234]

# 3) 载入 E01 UVR 人声 -> 16k mono
info = sf.info(VOC); sr0 = info.samplerate
y, _ = sf.read(VOC, dtype="float32")
if y.ndim > 1: y = y.mean(1)
if sr0 != SR: y = torchaudio.functional.resample(torch.from_numpy(y), sr0, SR).numpy()
vad = load_silero_vad()
ALL_S = sorted(x[0] for x in subs); ALL_E = sorted(x[1] for x in subs)

def vregions(a, b):
    i0 = max(0, int((a - 0.1) * SR)); i1 = min(len(y), int((b + 0.6) * SR))
    if i1 - i0 < int(0.2 * SR): return []
    tss = get_speech_timestamps(torch.from_numpy(y[i0:i1]).float(), vad, sampling_rate=SR, threshold=0.35)
    return [(i0 / SR + t["start"] / SR, i0 / SR + t["end"] / SR) for t in tss]

def vad_snap(s, e, ns):
    regs = vregions(s, e)
    if not regs: return s, e
    best = max((r for r in regs if r[0] <= e and r[1] >= s), key=lambda r: r[1] - r[0], default=None)
    if best is None: return s, e
    a = max(s - 0.3, min(s, best[0])); b = min(e + 0.6, max(e, best[1]))
    if ns is not None: b = min(b, ns - 0.05)
    return (s, e) if b <= a else (a, b)

def nb_after(t):
    i = bisect.bisect_right(ALL_S, t); return ALL_S[i] if i < len(ALL_S) else None
def pb_before(t):
    i = bisect.bisect_left(ALL_E, t); return ALL_E[i - 1] if i > 0 else None

n = 0
for tnum in targets:
    st, en, jp = subs[tnum - 1]
    ns = subs[tnum][0] if tnum < len(subs) else None
    s, e = vad_snap(st, en, ns)
    s = max(0, s - 0.05); e = min(len(y) / SR, e + 0.05)
    nb = nb_after(st + 0.01)
    if nb is not None and e > nb: e = nb - 0.05
    pb = pb_before(en - 0.01)
    if pb is not None and s < pb: s = pb + 0.05
    if e - s < 0.4: continue
    sf.write(f"{OUT}/S{tnum:03d}.wav", y[int(s * SR):int(e * SR)], SR)
    n += 1
    print(f"S{tnum:03d} {s:.2f}-{e:.2f} ({e-s:.2f}s) | {jp[:30]}")
print(f"\n切出 {n} 条凉clip -> {OUT}")