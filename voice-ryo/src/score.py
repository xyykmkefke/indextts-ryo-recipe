# -*- coding: utf-8 -*-
"""score.py · take 自动打分（M2 前半）。

指标（DESIGN §4.2 scores 表）：
  cer      工坊 venv faster-whisper(medium, ja) 转写 vs lines.text 的字符级编辑距离
  spk_sim  CAMPPlus 192 维说话人嵌入与参考音频余弦（与引擎 spk 条件同模型同口径）
  f0_mean/f0_std  librosa.pyin（70–400 Hz，有声帧）
  lufs     ffmpeg ebur128 integrated

原则：P4 打分只做排序和淘汰，不替人做采用；P7 指标存原始值，权重改了可重算。
综合排名 rank() 按 config/select.yaml 的语域权重合成。

运行环境：index-tts venv（torch/librosa/soundfile）。
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store as S  # noqa: E402

ROOT = S.ROOT
SELECT_CFG = ROOT / "config" / "select.yaml"
PROFILE = ROOT / "characters" / "ryo" / "profile.yaml"
FORGE_PY = (ROOT.parent / ".venv" / "Scripts" / "python.exe")  # 工坊 venv
ASR_WORKER = Path(__file__).resolve().parent / "asr_worker.py"

_PUNCT = re.compile(r"[\s。、，．,.！？!?…「」『』（）()【】\[\]・～~ー]+")


def norm_text(s: str) -> str:
    return _PUNCT.sub("", s)


def cer(ref: str, hyp: str) -> float:
    """字符级编辑距离 / ref 长度（标点与空白先剔除——韵律符号不计错）。"""
    r, h = norm_text(ref), norm_text(hyp)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i]
        for j, hc in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1] / len(r)


# ---------------- 各指标 ----------------

def f0_stats(path: Path) -> tuple[float, float]:
    """返回 (中位 F0, F0 标准差)，Hz；无声帧剔除。"""
    import librosa
    import numpy as np

    y, _ = librosa.load(str(path), sr=16000)
    f0, _, _ = librosa.pyin(y, fmin=70, fmax=400, sr=16000, frame_length=1024)
    v = f0[~np.isnan(f0)]
    if v.size == 0:
        return 0.0, 0.0
    return round(float(np.median(v)), 1), round(float(np.std(v)), 1)


def measure_lufs(path: Path) -> tuple[float | None, float | None]:
    """ffmpeg ebur128：返回 (integrated LUFS, true peak dBFS)。"""
    ff = shutil.which("ffmpeg")
    if not ff:
        return None, None
    p = subprocess.run([ff, "-nostdin", "-hide_banner", "-i", str(path),
                        "-filter_complex", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    i_lufs = tpeak = None
    for line in (p.stderr or "").splitlines():
        s = line.split("]", 1)[-1].strip()
        m = re.match(r"I:\s*(-?[0-9.]+)\s*LUFS", s)
        if m:
            i_lufs = float(m.group(1))
        m = re.search(r"Peak:\s*(-?[0-9.]+)\s*dBFS", s)
        if m and tpeak is None:
            tpeak = float(m.group(1))
    return i_lufs, tpeak


class SpkEmbedder:
    """CAMPPlus 说话人嵌入（与引擎 spk 条件同模型同口径：fbank80@16k，均值去除）。"""

    def __init__(self):
        import sys as _sys
        import torch

        ENGINE = Path(os.environ.get("INDEXTTS_ROOT", "<INDEX_TTS_ROOT>"))
        _sys.path.insert(0, str(ENGINE))
        from indextts.s2mel.modules.campplus.DTDNN import CAMPPlus

        ckpt = ENGINE / "checkpoints" / "hf_cache" / "campplus_cn_common.bin"
        self.torch = torch
        self.model = CAMPPlus(feat_dim=80, embedding_size=192)
        self.model.load_state_dict(torch.load(str(ckpt), map_location="cpu"))
        self.model.eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self._cache: dict[str, "torch.Tensor"] = {}

    def embed(self, wav: str) -> "torch.Tensor":
        if wav in self._cache:
            return self._cache[wav]
        import torchaudio

        audio, sr = torchaudio.load(wav)          # (ch, n)
        if audio.size(0) > 1:
            audio = audio.mean(dim=0, keepdim=True)
        audio_16k = torchaudio.transforms.Resample(sr, 16000)(audio)
        feat = torchaudio.compliance.kaldi.fbank(
            audio_16k.to(self.device), num_mel_bins=80, dither=0, sample_frequency=16000)
        feat = feat - feat.mean(dim=0, keepdim=True)
        with self.torch.no_grad():
            emb = self.model(feat.unsqueeze(0))    # [1,192]
        emb = self.torch.nn.functional.normalize(emb, dim=-1)
        self._cache[wav] = emb
        return emb

    def sim(self, wav_a: str, wav_b: str) -> float:
        import torch

        with torch.no_grad():
            cos = float((self.embed(wav_a) * self.embed(wav_b)).sum())
        return round(max(-1.0, min(1.0, cos)), 4)


def asr_texts(wavs: list[str]) -> dict[str, str]:
    """批量转写（一次子进程，模型只加载一次）。"""
    if not wavs:
        return {}
    cmd = [str(FORGE_PY), str(ASR_WORKER)] + wavs
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    out: dict[str, str] = {}
    for line in (p.stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
            out[d["file"]] = d["text"]
        except (json.JSONDecodeError, KeyError):
            continue
    if not out:
        print(f"[WARN] ASR 无输出：{(p.stderr or '')[-200:]}", file=sys.stderr)
    return out


# ---------------- 打分主流程 ----------------

def score_all(conn, limit: int | None = None, force: bool = False) -> int:
    sql = ("SELECT t.id, t.sha256, t.path, l.text, l.params_json"
           " FROM takes t JOIN lines l ON l.id = t.line_id"
           " LEFT JOIN scores s ON s.take_id = t.id"
           " WHERE (? = 1 OR s.take_id IS NULL) ORDER BY t.id")
    args: list = [int(force)]
    if limit:
        sql += " LIMIT ?"
        args.append(limit)
    rows = conn.execute(sql, args).fetchall()

    if not rows:
        print("没有待打分的 take（全部已有分数；--force 重算）")
        return 0

    # 预取每个 take 的参考音频（params_json 里的 spk）
    spk_of: dict[int, str] = {}
    texts: dict[int, str] = {}
    for r in rows:
        texts[r["id"]] = r["text"]
        try:
            spk_of[r["id"]] = json.loads(r["params_json"]).get("spk", "")
        except Exception:  # noqa: BLE001
            spk_of[r["id"]] = ""

    print(f"待打分 {len(rows)} take：CER(ASR) / F0 / spk_sim / LUFS ...")
    embedder = SpkEmbedder()
    asr_out = asr_texts([r["path"] for r in rows])

    t0 = time.perf_counter()
    for k, r in enumerate(rows, 1):
        path = Path(r["path"])
        if not path.is_file():
            print(f"[SKIP] 文件缺失 {r['sha256'][:12]}")
            continue
        hyp = asr_out.get(r["path"], "")
        row_cer = round(cer(r["text"], hyp), 4)
        f_med, f_std = f0_stats(path)
        lufs, _ = measure_lufs(path)
        spk = spk_of[r["id"]]
        sim = embedder.sim(spk, str(path)) if spk and Path(spk).is_file() else None
        conn.execute(
            "INSERT INTO scores(take_id, cer, spk_sim, f0_std, f0_mean, lufs, created_at)"
            " VALUES(?,?,?,?,?,?,?)"
            " ON CONFLICT(take_id) DO UPDATE SET cer=excluded.cer, spk_sim=excluded.spk_sim,"
            " f0_std=excluded.f0_std, f0_mean=excluded.f0_mean, lufs=excluded.lufs,"
            " created_at=excluded.created_at",
            (r["id"], row_cer, sim, f_std, f_med, lufs,
             time.strftime("%Y-%m-%d %H:%M:%S")))
        print(f"  [{k}/{len(rows)}] {r['sha256'][:12]} cer={row_cer} f0={f_med}±{f_std}Hz "
              f"lufs={lufs} spk_sim={sim}")
    conn.commit()
    print(f"打分完成 {time.perf_counter() - t0:.0f}s（db: {S.DB}）")
    return 0


# ---------------- 排名（P4：只排序，不采用） ----------------

def _load_yaml(p: Path) -> dict:
    import yaml
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def rank_line(conn, line_id: int) -> list[dict]:
    """一行各 take 的综合分。分数原始值来自 scores，权重来自 select.yaml。"""
    sel = (_load_yaml(SELECT_CFG).get("select") or {})
    prof = (_load_yaml(PROFILE).get("emotion_pool") or {})
    line = conn.execute("SELECT text, register FROM lines WHERE id=?", (line_id,)).fetchone()
    if line is None:
        raise SystemExit(f"[FAIL] line #{line_id} 不存在")
    reg = line["register"]
    cfg = sel.get(reg) or {"weights": {"spk_sim": 0.4, "f0": 0.4, "cer": 0.2},
                           "f0_mode": "penalty"}
    f0_max = float((prof.get(reg) or {}).get("f0_std_max", 30))

    rows = conn.execute(
        "SELECT t.id, t.sha256, t.take_idx, t.seed, t.dur_sec, s.cer, s.spk_sim, s.f0_std"
        " FROM takes t LEFT JOIN scores s ON s.take_id = t.id"
        " WHERE t.line_id=? ORDER BY t.take_idx", (line_id,)).fetchall()
    out = []
    for r in rows:
        cer_v = r["cer"] if r["cer"] is not None else 1.0
        spk_v = r["spk_sim"] if r["spk_sim"] is not None else 0.0
        f0_v = r["f0_std"] if r["f0_std"] is not None else 0.0
        if cfg.get("f0_mode", "penalty") == "penalty":
            f0c = min(1.0, f0_max / max(f0_v, 1e-6))
        else:
            f0c = min(1.0, f0_v / f0_max)
        w = cfg.get("weights", {})
        comp = (float(w.get("spk_sim", 0)) * max(0.0, spk_v)
                + float(w.get("f0", 0)) * f0c
                + float(w.get("cer", 0)) * max(0.0, 1.0 - cer_v))
        out.append({"sha": r["sha256"][:12], "take_idx": r["take_idx"], "seed": r["seed"],
                    "cer": round(cer_v, 3), "spk_sim": spk_v, "f0_std": f0_v,
                    "f0_comp": round(f0c, 3), "score": round(comp, 4),
                    "scored": r["cer"] is not None, "path_row": r})
    out.sort(key=lambda x: -x["score"])
    return out
