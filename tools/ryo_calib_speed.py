# -*- coding: utf-8 -*-
"""ryo_calib_speed.py · 语速校准：同句多档 speed 实测 cps，选定 profile 值。

用法：python tools/ryo_calib_speed.py [--speeds 0.55,0.60,0.65]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "voice-ryo" / "src"))
import soundfile as sf  # noqa: E402

from engine import InprocEngine  # noqa: E402

TEXT = "金ないの？…仕方ないな、貸してあげる。"
NCHAR = 16  # 去标点后有效字数（日常 cps 口径）


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--speeds", default="0.55,0.60,0.65")
    ap.add_argument("--text", default=TEXT)
    a = ap.parse_args()
    speeds = [float(s) for s in a.speeds.split(",")]

    eng = InprocEngine()
    eng._load()
    print("模型就绪，开始校准")
    nchar = len([c for c in a.text if c not in "。、，．,.！？!?…「」『』（）()・～~ "])
    out_dir = ROOT / "voice-ryo" / "train" / "m3" / "speed_calib"
    out_dir.mkdir(exist_ok=True)
    for sp in speeds:
        out = out_dir / f"calib_speed_{sp:.2f}.wav"
        eng.synth(text=a.text, lang="ja", out_path=out,
                  spk_prompt=str(ROOT / "voice-ryo" / "characters" / "ryo" / "prompts" / "timbre_deadpan.wav"),
                  seed=42, params={"duration_factor": round(1.0 / sp, 4)})
        d = sf.info(out).duration
        cps = nchar / d
        print(f"speed={sp:.2f}  duration_factor={1/sp:.3f}  {d:.2f}s  {cps:.1f} cps")
    print(f"目标：凉语料实测 4.4–4.8 cps（NCHAR={nchar}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
