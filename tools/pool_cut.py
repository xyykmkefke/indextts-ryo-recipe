# -*- coding: utf-8 -*-
"""pool_cut.py · 逐集"凉 anchor 单行精切"(铺全季复用)。

对每条凉 anchor 行(alignment), 复刻 E01 v6 规则切出该行语音:
  头: lo=max(行.start-0.30, 上一行.end+0.02); s=首语音起点(VAD th0.30)
  尾: e0=min(行.end+0.12, 下一行.start-0.02); e=安全静音尾(遇下一句人声即停)
即"单行完整句"可干净切出; 跨多行长句只切到 anchor 末行(缺口由 pool_verify 的 pre_gap 标记).
用法(index-tts venv): python pool_cut.py 2 3 ... | all
输出: work/pool_eXX/Wxx_L{anchor}.wav + manifest.csv
字段: file,en_index,anchor,conf,ja_text,s,e,dur,noise,pre_gap,next_gap
"""
import os, sys, csv, glob
import numpy as np, torch, torchaudio, soundfile as sf
from silero_vad import load_silero_vad, get_speech_timestamps

ROOT = "<RYO_ROOT>"
SR = 16000

def to_sec(t):
    h, m, rest = t.split(":")
    s, ms = rest.replace(",", ".").split(".")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000

def load_ja(ep_al):
    d = {}
    for row in open(f"{ROOT}/work/align/{ep_al}_ja.tsv", encoding="utf-8"):
        p = row.rstrip("\n").split("\t")
        if p and p[0].isdigit():
            d[int(p[0])] = (to_sec(p[1]), to_sec(p[2]), p[3])
    return d

def load_align(ep_al):
    out = []
    for row in csv.DictReader(open(f"{ROOT}/work/align/{ep_al}_alignment.tsv", encoding="utf-8"), delimiter="\t"):
        if row["confidence"] in ("high", "med") and row["ja_line_no"] not in ("", "0"):
            out.append((int(row["en_index"]), int(row["ja_line_no"]), row["confidence"], row["ja_text"]))
    return out

def find_roformer(ep_tv):
    g = glob.glob(f"{ROOT}/work/tv_{ep_tv}/roformer_out/*mel_band_roformer*.wav")
    return g[0] if g else None

vad = load_silero_vad()

def process(num):
    ep_tv = f"e{num:02d}"; ep_al = f"ep{num:02d}"
    voc = find_roformer(ep_tv)
    if not voc:
        print(f"[{ep_tv}] 无人声, 跳过"); return
    ja = load_ja(ep_al); aligns = load_align(ep_al)
    info = sf.info(voc); sr0 = info.samplerate
    y, _ = sf.read(voc, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    if sr0 != SR:
        y = torchaudio.functional.resample(torch.from_numpy(y), sr0, SR).numpy()
    N = len(y); DUR = N / SR

    def vs(lo, hi, th=0.30):
        i0 = max(0, int(lo * SR)); i1 = min(N, int(hi * SR))
        if i1 - i0 < int(0.1 * SR):
            return []
        ts = get_speech_timestamps(torch.from_numpy(y[i0:i1]).float(), vad, sampling_rate=SR, threshold=th)
        return [(i0 / SR + t["start"] / SR, i0 / SR + t["end"] / SR) for t in ts]

    outdir = f"{ROOT}/work/pool_{ep_tv}"; os.makedirs(outdir, exist_ok=True)
    rows = []
    for k, (en, ln, conf, ja_text) in enumerate(aligns, 1):
        if ln not in ja:
            continue
        a, b = ja[ln][0], ja[ln][1]
        prev_end = ja[ln - 1][1] if (ln - 1) in ja else a - 1.0
        next_start = ja[ln + 1][0] if (ln + 1) in ja else b + 1.0
        pre_gap = round(a - prev_end, 3)
        next_gap = round(next_start - b, 3)
        lo = max(a - 0.30, prev_end + 0.02)
        ss = vs(lo, b); s = max(lo, ss[0][0] - 0.03) if ss else lo
        e0 = min(b + 0.12, next_start - 0.02)
        if e0 - s < 0.35:
            continue
        ss2 = vs(e0 - 0.03, min(DUR, e0 + 0.22))
        onset = next((x for x, _ in ss2 if x >= e0 - 0.05), None)
        e = min(DUR, e0 + 0.12) if onset is None else max(e0, min(onset - 0.03, e0 + 0.12))
        dur = e - s
        if dur < 0.8 or dur > 15:
            continue
        seg = y[int(s * SR):int(e * SR)]
        cwin = int(0.025 * SR)
        crms = np.array([np.sqrt(np.mean(seg[i:i + cwin] ** 2)) + 1e-12
                         for i in range(0, max(1, len(seg) - cwin), int(0.01 * SR))])
        noise = float(np.percentile(crms, 10)) if len(crms) else 0.0
        name = f"W{k:02d}_L{ln}"
        sf.write(f"{outdir}/{name}.wav", seg, SR)
        rows.append({"file": name + ".wav", "en_index": en, "anchor": ln, "conf": conf,
                     "ja_text": ja_text, "s": round(s, 2), "e": round(e, 2), "dur": round(dur, 2),
                     "noise": round(noise, 5), "pre_gap": pre_gap, "next_gap": next_gap})
    with open(f"{outdir}/manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "en_index", "anchor", "conf", "ja_text", "s", "e", "dur", "noise", "pre_gap", "next_gap"])
        w.writeheader(); w.writerows(rows)
    print(f"[{ep_tv}] 切出 {len(rows)} 条 -> {outdir}")

if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args != ["all"]:
        nums = [int(a) for a in args]
    else:
        nums = sorted(int(os.path.basename(p)[2:4]) for p in glob.glob(f"{ROOT}/work/align/ep??_alignment.tsv"))
    for num in nums:
        if os.path.exists(f"{ROOT}/work/align/ep{num:02d}_alignment.tsv"):
            process(num)
        else:
            print(f"[e{num:02d}] 无 alignment, 跳过")