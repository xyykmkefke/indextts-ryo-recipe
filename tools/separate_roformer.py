# -*- coding: utf-8 -*-
"""separate_roformer.py · 用 MelBand Roformer 全量重分离 TV 正篇人声
（替代 UVR-HP2，音色保真更高、更不沙哑；SOURCES §3.3「略沙哑不得磨平」）。

输入  work/uvr_in/S01Exx.wav      48k 立体声母带
输出  work/roformer_out/S01Exx_vocals.wav   仅人声
不覆盖 work/uvr_out 的 HP2 产物，便于 A/B。

用法：.venv-uvr\\Scripts\\python.exe tools\\separate_roformer.py [--ep S01E01] [--model ...]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / "work" / "uvr_in"
OUT = ROOT / "work" / "roformer_out"
SEP = ROOT / ".venv-uvr" / "Scripts" / "audio-separator.exe"
MODEL = "vocals_mel_band_roformer.ckpt"


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", help="只处理某集，如 S01E03")
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    files = sorted(IN.glob("S01E*.wav"))
    if a.ep:
        files = [f for f in files if a.ep in f.name]
    print(f"待分离 {len(files)} 集，模型 {a.model}", flush=True)
    for f in files:
        dst = OUT / f"{f.stem}_vocals.wav"
        if dst.exists():
            print(f"[skip] {f.stem}（已存在）", flush=True)
            continue
        t0 = time.time()
        cmd = [str(SEP), str(f), "--model_filename", a.model,
               "--output_dir", str(OUT), "--output_format", "WAV",
               "--single_stem", "Vocals", "--log_level", "WARNING"]
        print(f"[RUN] {f.stem} ...", flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode != 0:
            print(f"[FAIL] {f.stem}: {r.stderr.strip()[-500:]}", flush=True)
            continue
        prods = [p for p in OUT.glob(f"{f.stem}*")
                 if "vocal" in p.name.lower() and p.name != dst.name]
        if prods:
            prods[0].replace(dst)
        print(f"[OK] {f.stem}  {(time.time() - t0) / 60:.1f}min -> {dst.name}", flush=True)
    print("ROFORMER_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())