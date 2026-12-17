#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""asr_worker.py · ASR 工人（在工坊自己的 venv 下运行，勿用 index-tts venv）。

score.py（index-tts venv）通过子进程调用本脚本：wav → 一行 JSON（stdout）。
之所以跨 venv：faster-whisper 只装在工坊 venv，torch/campplus 只装在
index-tts venv——两个 venv 各干各的，不混用（README-本地 约定）。

模型：<WHISPER_MODEL 或本地模型目录>（默认 medium，本地，不联网）；ja；initial_prompt 取
工坊 config/asr_lexicon.yaml 的 prompt（角色词典偏置，README-本地 实测
CER 15.4%→7.7%）。

用法：
  工坊venv\\Scripts\\python.exe src\\asr_worker.py <wav> [wav2 ...]
输出：每文件一行 {"file": ..., "text": ...}
"""
from __future__ import annotations

import glob
import json
import os
import sys

MODEL_DIR = os.environ.get("WHISPER_DIR", os.path.join(os.path.expanduser("~"), ".cache", "whisper"))
FORGE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LEXICON = os.path.join(FORGE_ROOT, "config", "asr_lexicon.yaml")

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
# venv 内 nvidia 运行库（cublas/cudnn），与 tools/pipeline.py 同一套路
for p in glob.glob(os.path.join(os.path.dirname(sys.executable), "..", "Lib",
                                "site-packages", "nvidia", "*", "bin")):
    try:
        os.add_dll_directory(p)
        os.environ["PATH"] = p + os.pathsep + os.environ["PATH"]
    except Exception:  # noqa: BLE001
        pass

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass


def _prompt() -> str | None:
    try:
        import yaml
        with open(LEXICON, encoding="utf-8") as f:
            d = yaml.safe_load(f) or {}
        return (d.get("prompt") or "").strip() or None
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: asr_worker.py <wav> [wav2 ...]", file=sys.stderr)
        return 2
    from faster_whisper import WhisperModel

    local = os.path.join(MODEL_DIR, "medium")
    model = WhisperModel(local if os.path.isdir(local) else "medium",
                          device="cuda", compute_type="float16", download_root=MODEL_DIR)
    prompt = _prompt()
    for path in sys.argv[1:]:
        segs, _ = model.transcribe(path, language="ja", vad_filter=True, beam_size=5,
                                   condition_on_previous_text=False,
                                   initial_prompt=prompt)
        text = "".join(s.text for s in segs).strip()
        print(json.dumps({"file": path, "text": text}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
