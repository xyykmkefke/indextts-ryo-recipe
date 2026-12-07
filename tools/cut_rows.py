# -*- coding: utf-8 -*-
"""cut_rows.py · 通用"按行段精切"(铺全季/子代理复用)。

输入: work/final_eXX/rows.tsv  列= en_index, line_start, line_end [, ja_text, conf]
      work/tv_eXX/roformer_out/*.wav (人声) + work/align/epXX_ja.tsv (个体行时间)
切法(同 E01 v6): 头=lo与首语音; 尾=e0=min(行段末end+0.12, 下一行start-0.02) + 安全静音尾。
输出: work/final_eXX/Wxx_L{ls}-{le}.wav + manifest.csv(含 noise/dur/pre_gap/next_gap)
用法(index-tts venv): python cut_rows.py e02
"""
import os, sys, csv, glob
import numpy as np, torch, torchaudio, soundfile as sf
from silero_vad import load_silero_vad, get_speech_timestamps

ROOT = "<RYO_ROOT>"
SR = 16000
vad = load_silero_vad()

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

def run(ep_tv):
    ep_al = "ep" + ep_tv[1:]
    rowsf = f"{ROOT}/work/final_{ep_tv}/rows.tsv"
    if not os.path.exists(rowsf):
        print(f"[{ep_tv}] 无 rows.tsv, 跳过"); return
    voc = glob.glob(f"{ROOT}/work/tv_{ep_tv}/roformer_out/*mel_band_roformer*.wav")
    if not voc:
        voc = glob.glob(f"{ROOT}/work/tv_{ep_tv}/uvr_out/*7_HP2-UVR*.wav")
    if not voc:
        print(f"[{ep_tv}] 无人声, 跳过"); return
    voc = voc[0]
    ja = load_ja(ep_al)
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

    rows = list(csv.DictReader(open(rowsf, encoding="utf-8-sig"), delimiter="\t"))
    outdir = f"{ROOT}/work/final_{ep_tv}"; os.makedirs(outdir, exist_ok=True)
    out = []
    for k, r in enumerate(rows, 1):
        ls = int(r["line_start"]); le = int(r["line_end"])
        if ls not in ja or le not in ja:
            continue
        a = ja[ls][0]; b = ja[le][1]
        prev_end = ja[ls - 1][1] if (ls - 1) in ja else a - 1.0
        next_start = ja[le + 1][0] if (le + 1) in ja else b + 1.0
        pre_gap = round(a - prev_end, 3); next_gap = round(next_start - b, 3)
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
        jt = r.get("ja_text", "") or (ja[ls][2] + ("/" + ja[le][2] if le != ls else ""))
        name = f"W{k:02d}_L{ls}-{le}"
        sf.write(f"{outdir}/{name}.wav", seg, SR)
        out.append({"file": name + ".wav", "en_index": r.get("en_index", ""), "line_start": ls,
                    "line_end": le, "ja_text": jt, "s": round(s, 2), "e": round(e, 2),
                    "dur": round(dur, 2), "noise": round(noise, 5), "pre_gap": pre_gap, "next_gap": next_gap})
    with open(f"{outdir}/manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "en_index", "line_start", "line_end", "ja_text", "s", "e", "dur", "noise", "pre_gap", "next_gap"])
        w.writeheader(); w.writerows(out)
    print(f"[{ep_tv}] 切出 {len(out)} 条 -> {outdir}")

if __name__ == "__main__":
    for a in sys.argv[1:]:
        run(a if a.startswith("e") else f"e{int(a):02d}")