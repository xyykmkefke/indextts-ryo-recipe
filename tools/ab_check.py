# -*- coding: utf-8 -*-
"""ab_check.py · UVR 分离质量 A/B 量化检查（SOURCES §3.3）。

对同一时间窗的 原始混音 vs 分离人声 做：
  1. 高频比（2–8 kHz 能量 / 0.3–2 kHz 能量）：凉「略沙哑」的能量在 2–8k，
     磨平 = 分离人声的高频比相对混音塌陷
  2. 残余 BGM：人声在无对话段（BGM 独奏窗）的残留能量
  3. 输出 A/B 试听片段（原始窗 + 人声窗）到 work/ab/
判读靠耳朵，这里只给量化参考。用 index-tts venv 跑（librosa）。

用法：python tools/ab_check.py <mix.wav> <vocals.wav> <start_s> <dur_s> [--name E01]
"""
from __future__ import annotations

import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent


def band_ratio(y: np.ndarray, sr: int) -> float:
    S = np.abs(librosa.stft(y, n_fft=2048)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    hi = S[(freqs >= 2000) & (freqs < 8000)].sum()
    lo = S[(freqs >= 300) & (freqs < 2000)].sum()
    return float(10 * np.log10((hi + 1e-9) / (lo + 1e-9)))


def rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(y**2)) + 1e-9)


def main() -> int:
    mix_p, voc_p, start, dur = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
    name = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else "ab"
    ym, sr = librosa.load(mix_p, sr=None, mono=True, offset=start, duration=dur)
    yv, _ = librosa.load(voc_p, sr=None, mono=True, offset=start, duration=dur)
    out = ROOT / "work" / "ab"
    out.mkdir(exist_ok=True)
    sf.write(out / f"{name}_mix.wav", ym, sr)
    sf.write(out / f"{name}_vocals.wav", yv, sr)
    r_m, r_v = band_ratio(ym, sr), band_ratio(yv, sr)
    print(f"窗 [{start:.0f}s +{dur:.0f}s]")
    print(f"高频比  混音 {r_m:+.2f} dB | 人声 {r_v:+.2f} dB | 塌陷 {r_v - r_m:+.2f} dB"
          f"  （塌陷 > -3 dB 视为明显磨平，需 A/B 听感确认）")
    print(f"RMS     混音 {20*np.log10(rms(ym)):+.1f} dBFS | 人声 {20*np.log10(rms(yv)):+.1f} dBFS")
    # 无对话窗（提前 60s）看 BGM 残留
    yb, _ = librosa.load(voc_p, sr=None, mono=True, offset=max(0, start - 60), duration=dur)
    print(f"BGM 残留（前 60s 同长窗人声 RMS）: {20*np.log10(rms(yb)):+.1f} dBFS"
          f"  （比对话窗低 10 dB 以上为干净）")
    print(f"试听片段 -> {out}\\{name}_mix.wav / {name}_vocals.wav")
    return 0


if __name__ == "__main__":
    sys.exit(main())
