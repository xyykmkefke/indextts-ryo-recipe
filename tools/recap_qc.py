# -*- coding: utf-8 -*-
"""recap_qc.py · 对 302 段候选做质检：无杂音(flat/hnr) + 内容对齐(CER) + 时长 + 去重。
不依赖声纹判归属（归属已在台词库确定）；ASR-CER 兼作"是否混入他人台词"的检测。
用法：.venv-uvr\\Scripts\\python.exe tools\\recap_qc.py
"""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
import sys
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SEG = ROOT / "work" / "recap_seg"
CLEAN = ROOT / "work" / "recap_clean"
STRIP = re.compile(r"[\s\W_]+", re.UNICODE)


def norm(s: str) -> str:
    return STRIP.sub("", s or "")


def cer(ref: str, hyp: str) -> float:
    ref, hyp = norm(ref), norm(hyp)
    if not ref:
        return 1.0
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, hc in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[-1] / len(ref)


def feats(path):
    y, sr = librosa.load(path, sr=22050, mono=True)
    if len(y) < int(sr * 0.3):
        return None
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    P = S ** 2
    fq = librosa.fft_frequencies(sr=22050, n_fft=2048)

    def band(a, b):
        m = (fq >= a) & (fq < b)
        return P[m].sum() + 1e-9

    hf = 10 * np.log10(band(4000, 8000) / band(500, 4000))
    flat = float(librosa.feature.spectral_flatness(S=S).mean())
    fl, hop = int(0.04 * sr), int(0.02 * sr)
    fr = librosa.util.frame(y, frame_length=fl, hop_length=hop)
    fr = fr - fr.mean(0, keepdims=True)
    nn = 1 << int(np.ceil(np.log2(2 * fl)))
    ac = np.fft.irfft(np.abs(np.fft.rfft(fr, n=nn, axis=0)) ** 2, n=nn, axis=0)
    sg = (ac / (ac[0] + 1e-12))[int(sr / 400):min(int(sr / 60), fl - 1), :]
    pk = np.clip(sg.max(0), 1e-4, 0.999)
    e = (fr ** 2).sum(0)
    v = e >= np.percentile(e, 30)
    hnr = float(np.mean(10 * np.log10(pk[v] / (1 - pk[v])))) if v.any() else -9
    return flat, hnr, hf


def roll12_dup(text, seen):
    t = norm(text)
    grams = {t[i:i + 12] for i in range(0, max(1, len(t) - 12 + 1))} if len(t) >= 12 else {t}
    for s in seen:
        sg = {s[i:i + 12] for i in range(0, max(1, len(s) - 12 + 1))} if len(s) >= 12 else {s}
        if grams & sg:
            return True
    return False


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    CLEAN.mkdir(parents=True, exist_ok=True)
    idx = list(csv.DictReader(open(SEG / "_index.tsv", encoding="utf-8"), delimiter="\t"))
    asr = {}
    for line in open(SEG / "_asr.jsonl", encoding="utf-8"):
        try:
            d = json.loads(line)
            asr[os.path.basename(d["file"])] = d.get("text", "")
        except Exception:  # noqa: BLE001
            pass
    # 去重基准：36 确认集
    seen = [norm(r["text"]) for r in csv.DictReader(
        open(ROOT / "voice-ryo/corpus/ryo_confirmed/confirmed.tsv", encoding="utf-8"),
        delimiter="\t") if r.get("verdict") != "quote_pass"]

    recs = []
    for r in idx:
        f = r["file"]
        a = feats(SEG / f)
        if not a:
            continue
        flat, hnr, hf = a
        txt = asr.get(f, "")
        c = cer(r["jp"], txt) if txt.strip() else 1.0
        recs.append(dict(file=f, part=r["part"], start=r["start"], dur=float(r["dur"]),
                         ratio=float(r["ratio"]), jp=r["jp"], txt=txt, cer=round(c, 3),
                         flat=round(flat, 4), hnr=round(hnr, 2), hf=round(hf, 1)))

    fl = np.array([x["flat"] for x in recs]); hn = np.array([x["hnr"] for x in recs])
    ce = np.array([x["cer"] for x in recs])
    print(f"候选 {len(recs)} 段 | flat中位 {np.median(fl):.3f} hnr中位 {np.median(hn):.2f} CER中位 {np.median(ce):.2f}")
    print("空ASR:", sum(1 for x in recs if not x['txt'].strip()))

    # 阈值
    DUR_MIN, CER_MAX, FLAT_MAX, HNR_MIN = 1.2, 0.35, 0.09, 1.8
    passed = []
    seen_local = list(seen)
    for x in sorted(recs, key=lambda z: z["ratio"], reverse=True):
        if x["dur"] < DUR_MIN:
            continue
        if not x["txt"].strip():
            continue
        if x["cer"] > CER_MAX:
            continue
        if x["flat"] > FLAT_MAX or x["hnr"] < HNR_MIN:
            continue
        if roll12_dup(x["jp"], seen_local):
            continue
        seen_local.append(norm(x["jp"]))
        passed.append(x)

    with open(ROOT / "voice-ryo/out/recap_final_candidates.tsv", "w", encoding="utf-8") as fo:
        fo.write("file\tpart\tstart\tdur\tratio\tcer\tflat\thnr\tjp\ttxt\n")
        for x in passed:
            fo.write("\t".join(str(x[k]) for k in
                               ("file", "part", "start", "dur", "ratio", "cer", "flat", "hnr", "jp", "txt")) + "\n")
    for x in passed:
        shutil.copyfile(SEG / x["file"], CLEAN / x["file"])

    print(f"\n=== 通过质检(无杂音+内容对齐+去重): {len(passed)} / {len(recs)} 段 ===")
    tot = sum(x["dur"] for x in passed) / 60
    print(f"净时长 {tot:.1f} min | 时长>=2s的 {sum(1 for x in passed if x['dur']>=2)} 段")
    print("样例:")
    for x in passed[:12]:
        print(f"  {x['file']} ({x['dur']}s r={x['ratio']} cer={x['cer']} flat={x['flat']}) | {x['jp'][:30]} | asr={x['txt'][:26]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())