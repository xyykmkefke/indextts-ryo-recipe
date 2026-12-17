# -*- coding: utf-8 -*-
"""voice-ryo 合成引擎适配器（M1 骨架）。

实现 DESIGN §5.2 的 ZeroShotEngine 的 inproc 直连形态：
  - 引擎：<index-tts>（IndexTTS 2.5，独立 venv，勿混用）
  - 档案→infer 参数映射：DESIGN §5.2 映射表（2026-12-06 实测定版）
      neutral      → 不传任何情绪参数（引擎以音色参考为情绪源，alpha 强制 1.0）
      情绪档       → emo_audio_prompt + emo_alpha
      speed        → duration_factor = 1/speed
      seed         → 适配器外部设种（bit 级复现，scripts/08 实测）
  - 采样项（temperature 等）不进档案，用引擎默认。
  - 模型懒加载：全部命中缓存时不加载。
  - HTTP 旁挂模式（DESIGN 默认形态）M1 后补，本模块先保 inproc 可用。

用法见 cli.py。
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path
from typing import Any

ENGINE_DIR = Path(os.environ.get("INDEXTTS_ROOT", "<INDEX_TTS_ROOT>"))
MODEL_VER = "2.5"


def _reseed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _resolve(base: Path, p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else (base / q).resolve()


def map_register(profile: dict, profile_dir: Path, register: str) -> dict:
    """档案档位 → infer 关键参数。未定义 register 直接报错，不静默降级（DESIGN §5.1）。"""
    pool = (profile.get("emotion_pool") or {})
    if register not in pool:
        raise SystemExit(f"[FAIL] 未定义的档位: {register!r}（可选: {', '.join(pool)}）")
    entry = pool[register]
    kw: dict[str, Any] = {}
    if entry.get("prompt"):
        prompt_path = _resolve(profile_dir, entry["prompt"])
        if not prompt_path.is_file():
            raise SystemExit(
                f"[FAIL] 档位 {register!r} 的参考音频未入库: {prompt_path}\n"
                f"       （素材属 M2/M3；临时请用 --emotion neutral，或等 prompts/ 落盘）")
        kw["emo_audio_prompt"] = str(prompt_path)
        kw["emo_alpha"] = float(entry.get("alpha", 1.0))
    # neutral（prompt: null）：不传情绪参数 —— DESIGN §5.2 映射表 A 路径
    speed = float((entry.get("overrides") or {}).get("speed",
                                                     (profile["identity"]).get("speed", 1.0)))
    kw["duration_factor"] = round(1.0 / speed, 4)
    return kw


class InprocEngine:
    """IndexTTS2 直连。synth() 返回生成耗时；路径已由 store 决定。"""

    name = "zeroshot-inproc"

    def __init__(self, use_bf16: bool = True):
        self.use_bf16 = use_bf16
        self._tts = None

    def _load(self):
        if self._tts is not None:
            return
        sys.path.insert(0, str(ENGINE_DIR))
        prev_cwd = os.getcwd()
        os.chdir(ENGINE_DIR)  # checkpoints/hf_cache 按相对路径解析
        try:
            from indextts.infer_v2_5 import IndexTTS2
            self._tts = IndexTTS2(
                cfg_path=str(ENGINE_DIR / "checkpoints" / "config.yaml"),
                model_dir=str(ENGINE_DIR / "checkpoints"),
                use_bf16=self.use_bf16,
                use_qwen_emo=False,  # profile 不用 emo_text，省 1.19 GiB
            )
        finally:
            os.chdir(prev_cwd)

    def synth(self, *, text: str, lang: str, out_path: Path,
              spk_prompt: str, seed: int, params: dict) -> float:
        """params = map_register() 的输出（不含 seed/text/lang/spk）。"""
        import time

        self._load()
        _reseed(seed)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        self._tts.infer(
            spk_audio_prompt=str(spk_prompt), text=text,
            output_path=str(out_path), lang=lang, verbose=False,
            **params,
        )
        return time.perf_counter() - t0

    # infer 没有 seed 形参：设种由 _reseed() 在每次 infer 前完成
    # （scripts/08 实测同 seed 重跑 bit 级一致）。


def _weights_tag() -> str:
    """微调权重标识：size + mtime，避免把 5GB 权重读进缓存键。
    换权重（v1→v2）后指纹变化，不再命中旧 take；路径未配置时返回 unknown，
    保持与脱敏占位路径兼容（真实部署替换 <INDEX_TTS_ROOT> 后生效）。"""
    p = ENGINE_DIR / "checkpoints" / "gpt.pth"
    try:
        st = p.stat()
    except OSError:
        return "unknown"
    return f"{st.st_size}:{int(st.st_mtime)}"


def fingerprint(text: str, params: dict, engine: str, profile_ver: str, seed: int,
                spk_prompt: str) -> str:
    """P5 内容寻址：sha256(text + synth_params + engine + profile_ver + seed + weights)。
    spk_prompt 进 params_json（M1 支持临时参考音频覆盖；正式化后由 profile_ver 覆盖）。
    pause 等时间轴属性不进指纹（06 卡死）；weights 只取 size+mtime，不读权重内容。"""
    import hashlib

    blob = json.dumps({
        "text": text, "params": params, "engine": engine,
        "profile_ver": profile_ver, "seed": seed, "spk": str(spk_prompt),
        "weights": _weights_tag(),
    }, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class HttpEngine:
    """旁挂 HTTP 模式（DESIGN §8 默认形态）：模型在 serve.py 常驻，本进程不引 torch。
    参数与服务端 InferReq 一一对应；设种在服务端每次请求前完成。"""

    name = "zeroshot-http"

    def __init__(self, base_url: str = "http://127.0.0.1:8120"):
        self.base = base_url.rstrip("/")

    def health(self) -> bool:
        import urllib.request

        try:
            with urllib.request.urlopen(f"{self.base}/health", timeout=5) as r:
                import json as _j
                return bool(_j.load(r).get("model_loaded"))
        except Exception:  # noqa: BLE001
            return False

    def synth(self, *, text: str, lang: str, out_path: Path,
              spk_prompt: str, seed: int, params: dict) -> float:
        import json as _j
        import time
        import urllib.request

        payload = {"text": text, "lang": lang, "spk_prompt": str(spk_prompt),
                   "seed": seed, **params}
        req = urllib.request.Request(
            f"{self.base}/infer", data=_j.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=600) as r:
            data = r.read()
        if not data[:4] == b"RIFF":
            raise RuntimeError(f"服务端返回非 wav：{data[:120]!r}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(data)
        return time.perf_counter() - t0
