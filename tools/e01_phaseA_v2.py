# -*- coding: utf-8 -*-
"""e01_phaseA_v2.py · E01 凉 clip 精切(修正"合并句混入他人")。

与 v1 的差别:
  v1 按"字幕合并句(S号)"切 -> 合并句把相邻不同角色台词并在一起, 大量混入 Bocchi/Nijika。
  v2 按"凉本人的连续字幕行段"切:
     * 每个凉句 = 精确的个体字幕行区间 [line_start, line_end](人工核对自 ep01_ja.tsv)
     * 边界硬钳制到邻居行: 绝不越过上一行的 end / 下一行的 start, 从根上杜绝混入他人
     * 段内再用 silero-VAD 裁掉首尾静音(只在段内裁, 不外扩)

用 index-tts venv 跑(torch/torchaudio/silero_vad/soundfile)。
输出 work/e01_ryo_v2/ + manifest.csv
"""
import os, csv
import numpy as np, torch, torchaudio, soundfile as sf
from silero_vad import load_silero_vad, get_speech_timestamps

ROOT = "<RYO_ROOT>"
OUT = ROOT + "/work/e01_ryo_v2"; os.makedirs(OUT, exist_ok=True)
VOC = ROOT + "/work/tv_e01/e01_stereo_(Vocals)_7_HP2-UVR.wav"
JA = ROOT + "/work/align/ep01_ja.tsv"
SR = 16000

# --- 1) 载入个体字幕行 {line_no: (start, end, text)} ---
def to_sec(t):
    h, m, rest = t.split(":")
    s, ms = rest.replace(",", ".").split(".")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000

lines = {}
with open(JA, encoding="utf-8") as f:
    next(f)
    for row in f:
        parts = row.rstrip("\n").split("\t")
        if len(parts) < 4:
            continue
        ln = int(parts[0]); lines[ln] = (to_sec(parts[1]), to_sec(parts[2]), parts[3])

# --- 2) 人工核对出的凉句行段(en_index, line_start, line_end) ---
SPANS = [
    (101, 237, 237),   # うれしくないし (I don't, actually)
    (103, 240, 242),   # 時間まで練習しとけって…買い出し行った (manager 长句)
    (125, 290, 291),   # 私は うまい + 笑声 (I'm very good)
    (129, 299, 300),   # 大丈夫 / ひとりがヤジられたら…ポムッてするから
    (132, 302, 303),   # 流血沙汰もロックだから / ロックだから
    (135, 307, 307),   # 私 友達 虹夏だけだから
    (140, 312, 312),   # 私は よしあし分かるけど
    (144, 317, 317),   # 無理強いするもんじゃない
    (147, 326, 326),   # ふだんは何弾くの？
    (155, 341, 342),   # 私もオススメに… / 見たことあるけど すごく うまかった
    (166, 363, 363),   # あっ あっ 立った
    (170, 372, 372),   # 怖いなら これに入って演奏したら？
    (174, 377, 377),   # 少し気が大きくなった
    (181, 386, 387),   # ひとり…ひとりぼっち… / ぼっちちゃんは？
    (184, 390, 390),   # 喜んでるし
    (188, 396, 396),   # 結束バンドだよ
    (190, 400, 400),   # プッ 傑作
    (192, 402, 402),   # なんで？ かわいいよね
    (206, 427, 427),   # ＭＣ スベってたね エヘッ
    (212, 434, 434),   # 目覚ましい成長
    (215, 439, 439),   # え？ ごめん 眠い
]

# --- 3) 载入 UVR 人声 -> 16k mono ---
info = sf.info(VOC); sr0 = info.samplerate
y, _ = sf.read(VOC, dtype="float32")
if y.ndim > 1:
    y = y.mean(1)
if sr0 != SR:
    y = torchaudio.functional.resample(torch.from_numpy(y), sr0, SR).numpy()
vad = load_silero_vad()
N = len(y)

def vad_trim(lo, hi):
    """在 [lo,hi] 窗口内用 VAD 裁首尾静音, 绝不外扩。"""
    i0 = max(0, int((lo - 0.05) * SR)); i1 = min(N, int((hi + 0.05) * SR))
    if i1 - i0 < int(0.2 * SR):
        return lo, hi
    tss = get_speech_timestamps(torch.from_numpy(y[i0:i1]).float(), vad,
                                sampling_rate=SR, threshold=0.35)
    if not tss:
        return lo, hi
    a = i0 / SR + tss[0]["start"] / SR
    b = i0 / SR + tss[-1]["end"] / SR
    return max(lo, a - 0.05), min(hi, b + 0.05)

manifest = []
for k, (en, ls, le) in enumerate(SPANS, 1):
    a, b, txt = lines[ls][0], lines[le][1], lines[ls][2] + (" / " + lines[le][2] if le != ls else "")
    prev_end = lines[ls - 1][1] if (ls - 1) in lines else a - 1.0
    next_start = lines[le + 1][0] if (le + 1) in lines else b + 1.0
    # 硬钳制: 不外扩进邻居行
    lo = max(a - 0.25, prev_end + 0.02)
    hi = min(b + 0.25, next_start - 0.02)
    if hi - lo < 0.30:
        print(f"skip L{ls}-{le} (窗口太短 {hi-lo:.2f}s)"); continue
    s, e = vad_trim(lo, hi)
    name = f"W{k:02d}_L{ls}-{le}"
    sf.write(f"{OUT}/{name}.wav", y[int(s * SR):int(e * SR)], SR)
    manifest.append({"file": name + ".wav", "en_index": en, "line_start": ls, "line_end": le,
                     "start": round(s, 2), "end": round(e, 2), "dur": round(e - s, 2), "jp": txt})
    print(f"{name} {s:.2f}-{e:.2f} ({e-s:.2f}s) | {txt[:34]}")

with open(f"{OUT}/manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["file", "en_index", "line_start", "line_end", "start", "end", "dur", "jp"])
    w.writeheader(); w.writerows(manifest)
print(f"\n切出 {len(manifest)} 条凉clip -> {OUT}")