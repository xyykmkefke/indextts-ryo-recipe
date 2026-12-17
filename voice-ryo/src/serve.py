#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""serve.py · IndexTTS 旁挂 HTTP 服务（M1，DESIGN §8 默认形态）。

模型常驻显存、voice-ryo 代码不引 torch——升级引擎不动项目代码。
只暴露一个接口：

  POST /infer
  { "text", "lang", "spk_prompt", "seed",
    "duration_factor", "emo_audio_prompt"?, "emo_alpha"? }
  -> audio/wav（字节流）

服务端职责：设种（每次请求前 manual_seed）+ 推理。业务逻辑（指纹、
store、档案映射）全部留在客户端（src/engine.py HttpEngine）。

用法（index-tts venv；模型加载 ~25s，等 "ready" 再发请求）：
  python src/serve.py --port 8120
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import tempfile
import time
from pathlib import Path

ENGINE_DIR = Path(os.environ.get("INDEXTTS_ROOT", "<INDEX_TTS_ROOT>"))

sys.path.insert(0, str(ENGINE_DIR))
os.chdir(ENGINE_DIR)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import Response  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

app = FastAPI(title="voice-ryo engine sidecar", version="0.1")
_tts = None
_READY = time.time()


class InferReq(BaseModel):
    text: str
    lang: str = "ja"
    spk_prompt: str
    seed: int
    duration_factor: float = Field(default=1.0, ge=0.5, le=2.0)
    emo_audio_prompt: str | None = None
    emo_alpha: float = Field(default=1.0, ge=0.0, le=1.0)


def _reseed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@app.on_event("startup")
def _load() -> None:
    global _tts
    from indextts.infer_v2_5 import IndexTTS2
    t0 = time.perf_counter()
    _tts = IndexTTS2(cfg_path=str(ENGINE_DIR / "checkpoints" / "config.yaml"),
                     model_dir=str(ENGINE_DIR / "checkpoints"),
                     use_bf16=True, use_qwen_emo=False)
    print(f"engine ready in {time.perf_counter() - t0:.1f}s", flush=True)


@app.get("/health")
def health() -> dict:
    return {"ok": True, "model_loaded": _tts is not None,
            "uptime_s": round(time.time() - _READY, 1)}


@app.post("/infer")
def infer(req: InferReq) -> Response:
    if _tts is None:
        raise HTTPException(503, "model not loaded yet")
    _reseed(req.seed)
    kw = {"duration_factor": req.duration_factor}
    if req.emo_audio_prompt:
        kw["emo_audio_prompt"] = req.emo_audio_prompt
        kw["emo_alpha"] = req.emo_alpha
    fd, tmp = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        _tts.infer(spk_audio_prompt=req.spk_prompt, text=req.text,
                   output_path=tmp, lang=req.lang, verbose=False, **kw)
        return Response(Path(tmp).read_bytes(), media_type="audio/wav")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"{type(exc).__name__}: {exc}") from exc
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8120)
    a = ap.parse_args()
    import uvicorn
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
