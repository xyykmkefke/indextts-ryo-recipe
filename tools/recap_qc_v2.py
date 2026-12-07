# -*- coding: utf-8 -*-
"""recap_qc_v2.py · 修正版质检（修复旧漏斗三漏洞）
① 音质只算「有效发声段」(去静音/间奏帧)，不在整段上平均
② hnr/flat 阈值按 v1 确认集分布校准(hnr放宽)，而非拍脑袋
③ 短句不再按<2.5s硬切：靠「ASR内容对齐 + 非纯应答」判是否完整句，时长下限仅 1s

产物：voice-ryo/out/recap_full_final_v2.tsv + work/recap_full_clean2/*.wav
用法：.venv-uvr\\Scripts\\python.exe tools\\recap_qc_v2.py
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
SEG = ROOT / "work" / "recap_full"
CLEAN = ROOT / "work" / "recap_full_clean2"
STRIP = re.compile(r"[\s\W_]+", re.UNICODE)
PURE = {"はい", "ええ", "えっ", "え", "うん", "あっ", "へえ", "ん", "ふん", "はあ", "は?", "うん?"}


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


def feats_voiced(p):
    y, sr = librosa.load(p, sr=22050, mono=True)
    if len(y) < sr * 0.5:
        return None
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    rms = librosa.feature.rms(S=S)[0]
    if len(rms) < 3:
        return None
    vm = rms >= np.percentile(rms, 35)  # 去最低35%帧(静音/间奏)
    if vm.sum() < 2:
        vm = rms >= np.median(rms)
    flat = float(librosa.feature.spectral_flatness(S=S)[0][vm].mean())
    fl, hop = int(0.04 * sr), int(0.02 * sr)
    fr = librosa.util.frame(y, frame_length=fl, hop_length=hop)
    fr = fr - fr.mean(0, keepdims=True)
    enf = (fr ** 2).sum(0)
    hv = enf >= np.percentile(enf, 40) if len(enf) >= 2 else np.ones_like(enf, dtype=bool)
    frv = fr[:, hv]
    nn = 1 << int(np.ceil(np.log2(2 * fl)))
    ac = np.fft.irfft(np.abs(np.fft.rfft(frv, n=nn, axis=0)) ** 2, n=nn, axis=0)
    sg = (ac / (ac[0] + 1e-12))[int(sr / 400):min(int(sr / 60), fl - 1), :]
    pk = np.clip(sg.max(0), 1e-4, 0.999)
    hnr = float(np.mean(10 * np.log10(pk / (1 - pk)))) if frv.shape[1] else -9
    return flat, hnr


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    CLEAN.mkdir(parents=True, exist_ok=True)
    # 校准：v1 确认集(36)分布
    conf = list(csv.DictReader(open(ROOT / "voice-ryo/corpus/ryo_confirmed/confirmed.pre_round5.tsv",
                                     encoding="utf-8"), delimiter="\t"))
    cf, ch = [], []
    for r in conf:
        a = feats_voiced(ROOT / "voice-ryo/corpus/ryo_confirmed" / r["file"])
        if a:
            cf.append(a[0]); ch.append(a[1])
    FLAT_MAX, HNR_MIN = float(np.percentile(cf, 95)), float(np.percentile(ch, 10))
    print(f"按确认集校准(发声段): flat<=p95={FLAT_MAX:.3f}, hnr>=p10={HNR_MIN:.2f}")

    idx = list(csv.DictReader(open(SEG / "_index.tsv", encoding="utf-8"), delimiter="\t"))
    asr = {}
    for line in open(SEG / "_asr.jsonl", encoding="utf-8"):
        try:
            d = json.loads(line)
            asr[os.path.basename(d["file"])] = d.get("text", "")
        except Exception:  # noqa: BLE001
            pass
    seen = [norm(r["text"]) for r in csv.DictReader(
        open(ROOT / "voice-ryo/corpus/ryo_confirmed/confirmed.tsv", encoding="utf-8"),
        delimiter="\t") if r.get("verdict") != "quote_pass"]

    def dup(t, sl):
        n = norm(t)
        for s in sl:
            if len(n) >= 12 and len(s) >= 12 and any(n[i:i + 12] in s for i in range(0, len(n) - 12, 6)):
                return True
        return False

    k_dur = k_pure = k_asr = k_audio = k_dup = 0
    passed = []
    seen2 = list(seen)
    for r in idx:
        dur = float(r["dur"]); jp = r["jp"]; jn = norm(jp); txt = asr.get(r["file"], "")
        if dur < 1.0:
            k_dur += 1; continue
        if len(jn) < 3 or jn in PURE:  # 纯应答/超短
            k_pure += 1; continue
        if not txt.strip() or cer(jp, txt) > 0.40:
            k_asr += 1; continue
        a = feats_voiced(SEG / r["file"])
        if not a:
            k_audio += 1; continue
        flat, hnr = a
        if flat > FLAT_MAX or hnr < HNR_MIN:
            k_audio += 1; continue
        if dup(jp, seen2):
            k_dup += 1; continue
        seen2.append(jn)
        passed.append({**r, "flat": round(flat, 4), "hnr": round(hnr, 2), "cer": round(cer(jp, txt), 3), "txt": txt})
    for x in passed:
        shutil.copyfile(SEG / x["file"], CLEAN / x["file"])
    with open(ROOT / "voice-ryo/out/recap_full_final_v2.tsv", "w", encoding="utf-8") as f:
        f.write("file\tpart\tstart\tdur\tflat\thnr\tcer\tjp\n")
        for x in passed:
            f.write("\t".join(str(x[k]) for k in ("file", "part", "start", "dur", "flat", "hnr", "cer", "jp")) + "\n")
    tot = sum(float(x["dur"]) for x in passed) / 60
    print(f"\n候选 {len(idx)} 条 → 质检通过 {len(passed)} 条 / {tot:.1f} min")
    print(f" 剔除: 太短<1s {k_dur} | 纯应答 {k_pure} | ASR-CER>0.4 {k_asr} | 音质 {k_audio} | 去重 {k_dup}")
    print("样例:")
    for x in passed[:10]:
        print(f"  {x['file']}({x['dur']}s flat={x['flat']} hnr={x['hnr']} cer={x['cer']})|{x['jp'][:30]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())