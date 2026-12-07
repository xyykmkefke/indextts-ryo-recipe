# -*- coding: utf-8 -*-
"""separate.py · TV 正篇人声分离驱动（UVR 口径：HP2_all_vocals，SOURCES §3.3）。

在独立的 .venv-uvr 里跑（不碰 index-tts venv / 工坊 venv）。
输入  work/uvr_in/S01Exx.wav      48k 立体声母带（extract 立体声，不做 mono 下混）
输出  work/uvr_out/S01Exx_vocals.wav   仅保留人声（instrumental 丢掉，省空间）
可选  --keep-inst 同时保留伴奏，用于 A/B 听感核对（SOURCES §3.3 略沙哑不得磨平）

用法：.venv-uvr\\Scripts\\python.exe tools\\separate.py [--ep S01E01] [--keep-inst]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / "work" / "uvr_in"
OUT = ROOT / "work" / "uvr_out"
SEP = ROOT / ".venv-uvr" / "Scripts" / "audio-separator.exe"
MODEL = "HP2_all_vocals.ckpt"  # 规范指定；偏离需记 PROJECT.md §11


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", help="只处理某一集，如 S01E03")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--keep-inst", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    files = sorted(IN.glob("S01E*.wav"))
    if a.ep:
        files = [f for f in files if a.ep in f.name]
    todo = [f for f in files if not (OUT / f"{f.stem}_vocals.wav").exists()]
    print(f"待分离 {len(todo)}/{len(files)} 集，模型 {a.model}", flush=True)
    for f in todo:
        t0 = time.time()
        cmd = [str(SEP), str(f), "--model_filename", a.model,
               "--output_dir", str(OUT), "--output_format", "WAV",
               "--output_suffix", "sep", "--log_level", "WARNING"]
        if not a.keep_inst:
            cmd.append("--single_stem")  # 只出人声
            cmd.append("Vocals")
        print(f"[RUN] {f.stem} ...", flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
        if r.returncode != 0:
            print(f"[FAIL] {f.stem}: {r.stderr.strip()[-600:]}", flush=True)
            continue
        # audio-separator 输出名 <stem>_(Vocals)_sep.wav → 统一为 <stem>_vocals.wav
        produced = list(OUT.glob(f"{f.stem}*"))
        voc = [p for p in produced if "Vocal" in p.name or "(Vocals)" in p.name]
        if voc:
            voc[0].replace(OUT / f"{f.stem}_vocals.wav")
        print(f"[OK] {f.stem}  {(time.time() - t0) / 60:.1f} min  "
              f"-> {sorted(p.name for p in OUT.glob(f.stem + '*'))}", flush=True)
    print("SEPARATE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
