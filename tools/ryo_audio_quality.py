# -*- coding: utf-8 -*-
"""quote 音频音质深挖：以 36 条已验收的 v1 确认集为「音质基准」，
对 confirmed.round5_raw.tsv 中全部 53 条 verdict=='quote_pass'（含此前因文本
不对齐被剔除的 22 条）逐条量化音质，并输出 TSV 报告。

本任务只评估音质、不论文本是否对齐。

指标（对准 UVR 分离人声的「沙哑/卡痰」问题）：
  - high_db  : 高频能量比 10log10(E[4-8k]/E[0.5-4k])，UVR 磨平会偏低（越亮越高）
  - centroid : 谱质心 Hz，沙哑/闷偏低
  - rolloff  : 85% 谱滚降 Hz，高频延伸差偏低
  - flatness : 谱平坦度，气息噪声/沙哑偏高（越低越干净）
  - snr      : 帧能量估噪（90分位/10分位 dB），越高越干净
  - hnr      : 谐噪比 dB，用自相关峰值近似（越沙哑/卡痰越低），新增
  - contrast : 谱对比度均值（librosa.feature.spectral_contrast），新增
               谐波结构越清晰、噪声/沙哑越少则越高

分级（相对 36 条确认集分布）：
  - A：谱带 high_db/cent/roll 均落在确认集 p10~p90、flat<=p75(低)、
       snr>=p25(高)、hnr>=p10(不沙哑)、contrast>=p10(结构清晰) → 音质干净
  - B：谱带至少 2 项在 p10~p90、flat 未超 p90、snr>=p25
  - C：其余

用 index-tts venv(librosa/soundfile) 运行：
  "<INDEX_TTS_ROOT>/.venv/Scripts/python.exe" tools/ryo_audio_quality.py
"""
import csv
import os
import sys

import librosa
import numpy as np

ROOT = "<RYO_ROOT>"
CONFDIR = ROOT + "/voice-ryo/corpus/ryo_confirmed"
RAW = CONFDIR + "/confirmed.round5_raw.tsv"
OUTDIR = ROOT + "/voice-ryo/out"
OUTTSV = OUTDIR + "/quote_audio_quality.tsv"

KEYS = ["high_db", "cent", "roll", "flat", "snr", "hnr", "contrast"]


def hnr_autocorr(y, sr):
    """基于帧自相关的谐噪比近似：HNR = 10log10(r/(1-r))，r 为基音周期内归一化自相关峰值。
    仅统计有声帧（能量高于 p30），返回 dB 均值。"""
    frame_len = int(0.04 * sr)
    hop = int(0.02 * sr)
    frames = librosa.util.frame(y, frame_length=frame_len, hop_length=hop)
    if frames.shape[1] == 0:
        return 0.0
    frames = frames - frames.mean(axis=0, keepdims=True)

    nfft = 1 << int(np.ceil(np.log2(2 * frame_len)))
    spec = np.fft.rfft(frames, n=nfft, axis=0)
    ps = np.abs(spec) ** 2
    ac = np.fft.irfft(ps, n=nfft, axis=0)          # 自相关，ac[0]=帧能量
    ac0 = ac[0] + 1e-12
    norm = ac / ac0

    min_lag = max(1, int(sr / 400))                # 上限 400Hz
    max_lag = min(frame_len - 1, int(sr / 60))     # 下限 60Hz
    if max_lag <= min_lag:
        return 0.0
    seg = norm[min_lag:max_lag, :]
    peak = seg.max(axis=0)

    energy = np.sum(frames ** 2, axis=0)
    thr = np.percentile(energy, 30)
    voiced = energy >= thr
    peak_v = np.clip(peak[voiced], 1e-4, 0.999)
    if peak_v.size == 0:
        return 0.0
    hnr = 10 * np.log10(peak_v / (1 - peak_v))
    return float(np.mean(hnr))


def feats(path):
    y, sr = librosa.load(path, sr=22050, mono=True, duration=12.0)
    if len(y) < int(sr * 0.4):
        return None
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    P = S ** 2

    def band(a, b):
        m = (freqs >= a) & (freqs < b)
        return P[m].sum() + 1e-9

    high_db = 10 * np.log10(band(4000, 8000) / band(500, 4000))
    cent = float(librosa.feature.spectral_centroid(S=S, sr=sr).mean())
    roll = float(librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85).mean())
    flat = float(librosa.feature.spectral_flatness(S=S).mean())
    rms = librosa.feature.rms(S=S)[0]
    noise = np.percentile(rms, 10)
    sig = np.percentile(rms, 90)
    snr = 20 * np.log10((sig + 1e-9) / (noise + 1e-9))
    hnr = hnr_autocorr(y, sr)
    contrast = float(librosa.feature.spectral_contrast(S=S, sr=sr).mean())
    return dict(high_db=high_db, cent=cent, roll=roll, flat=flat, snr=snr,
                hnr=hnr, contrast=contrast)


def pct(vals, q):
    return float(np.percentile(vals, q))


def main():
    rows = list(csv.DictReader(open(RAW, encoding="utf-8"), delimiter="\t"))
    conf = [r for r in rows if r.get("verdict") != "quote_pass"]
    quotes = [r for r in rows if r.get("verdict") == "quote_pass"]
    print(f"确认集 {len(conf)} 条（音质基准），quote {len(quotes)} 条待评估")

    cfeat = []
    for r in conf:
        f = feats(os.path.join(CONFDIR, r["file"]))
        if f:
            cfeat.append(f)
    base = {k: [f[k] for f in cfeat] for k in KEYS}
    base_stat = {k: (pct(base[k], 10), pct(base[k], 25), pct(base[k], 50),
                     pct(base[k], 75), pct(base[k], 90)) for k in KEYS}
    print("\n=== 确认集音质基准（p10 / p25 / 中位 / p75 / p90）===")
    for k in KEYS:
        p = base_stat[k]
        print(f"  {k:9s}: {p[0]:8.2f} / {p[1]:8.2f} / {p[2]:8.2f} / {p[3]:8.2f} / {p[4]:8.2f}")

    def grade(f):
        ok = 0
        for k in ["high_db", "cent", "roll"]:
            p10, _, _, _, p90 = base_stat[k]
            if p10 <= f[k] <= p90:
                ok += 1
        _, _, _, f75, f90 = base_stat["flat"]
        _, s25, _, _, _ = base_stat["snr"]
        h10 = base_stat["hnr"][0]
        c10 = base_stat["contrast"][0]
        flat_ok = f["flat"] <= f75
        flat_bad = f["flat"] > f90
        snr_ok = f["snr"] >= s25
        hnr_ok = f["hnr"] >= h10
        contrast_ok = f["contrast"] >= c10
        if ok == 3 and flat_ok and snr_ok and hnr_ok and contrast_ok:
            return "A"
        if ok >= 2 and not flat_bad and snr_ok:
            return "B"
        return "C"

    res = []
    for r in quotes:
        f = feats(os.path.join(CONFDIR, r["file"]))
        if not f:
            continue
        res.append((grade(f), r, f))

    order = {"A": 0, "B": 1, "C": 2}
    res.sort(key=lambda x: (order[x[0]], -x[2]["hnr"], -x[2]["high_db"]))

    for g in ["A", "B", "C"]:
        sub = [x for x in res if x[0] == g]
        print(f"\n=== {g} 级（{len(sub)} 条）===")
        for gg, r, f in sub:
            print(f"  [{g}] {r['file']:18s} high={f['high_db']:5.1f} cent={f['cent']:6.0f} "
                  f"roll={f['roll']:6.0f} flat={f['flat']:.4f} snr={f['snr']:5.1f} "
                  f"hnr={f['hnr']:5.1f} con={f['contrast']:5.1f}  {r['text'][:24]}")

    # 输出 TSV 报告
    os.makedirs(OUTDIR, exist_ok=True)
    cols = ["file", "verdict", "high_db", "cent", "roll", "flat", "snr",
            "hnr", "contrast", "grade", "text"]
    with open(OUTTSV, "w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp, delimiter="\t")
        w.writerow(cols)
        for g, r, f in res:
            w.writerow([r["file"], r["verdict"],
                        f"{f['high_db']:.2f}", f"{f['cent']:.1f}", f"{f['roll']:.1f}",
                        f"{f['flat']:.5f}", f"{f['snr']:.2f}", f"{f['hnr']:.2f}",
                        f"{f['contrast']:.2f}", g, r["text"]])

    a = [x for x in res if x[0] == "A"]
    b = [x for x in res if x[0] == "B"]
    c = [x for x in res if x[0] == "C"]
    print(f"\n==== 汇总：A {len(a)} 条 / B {len(b)} 条 / C {len(c)} 条 （共 {len(res)} 条 quote）====")
    print("A级文件与文本：")
    for gg, r, f in a:
        print(f"  {r['file']}\t{r['text']}")
    print(f"\n报告已写入：{OUTTSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())