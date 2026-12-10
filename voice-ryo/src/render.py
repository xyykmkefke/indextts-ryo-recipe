# -*- coding: utf-8 -*-
"""render.py · 计划渲染（M2 前半）：选 take → 拼接 → 响度归一 → 导出。

选 take（P4：采用必须人工标记，可回滚）：
  默认   每行取最新 accept；无 accept 的行报错（--skip-missing 跳过）
  --auto 无 accept 时改用综合分最高的 take（排名来自 score.rank_line），
         报告里逐行标注 auto/accepted，事后仍可 accept 覆盖重渲

拼接（config/narration.yaml 唯一口径）：
  行间插入 pause_after_ms 静音（默认 200ms）；pause=0 的接缝做 120ms
  线性交叉淡化（splice.crossfade_ms）；淡化长度夹在段时长的 40% 以内

响度（loudness 组）：
  先量 ebur128 integrated，增益到 -16 LUFS；true peak 超过 -1 dBFS 时
  以峰值天花板优先（宁低勿削）

输出：out/<plan名>.wav（22.05k mono s24）+ out/<plan名>.report.json
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score as SC  # noqa: E402
import store as S  # noqa: E402

ROOT = S.ROOT
NARRATION = ROOT / "config" / "narration.yaml"
SR_TARGET = 22050


def _yaml(p: Path) -> dict:
    import yaml
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def pick_take(conn, line_id: int, auto: bool) -> tuple[dict | None, str]:
    """返回 (take 行, 模式)。accepted 优先；无则 auto 用最高分，否则 None。"""
    acc = conn.execute(
        "SELECT t.* FROM accepts a JOIN takes t ON t.id = a.take_id"
        " WHERE a.line_id=? ORDER BY a.id DESC LIMIT 1", (line_id,)).fetchone()
    if acc:
        return dict(acc), "accepted"
    if not auto:
        return None, "missing"
    for r in SC.rank_line(conn, line_id):
        row = conn.execute("SELECT * FROM takes WHERE sha256 LIKE ?",
                           (r["sha"] + "%",)).fetchone()
        if row and Path(row["path"]).is_file():
            return dict(row), "auto"
    return None, "missing"


def _load_mono(wav_path: str) -> "object":
    """读 take → 22.05k mono float32。"""
    import numpy as np
    import soundfile as sf

    wav, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR_TARGET:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR_TARGET)
    return np.asarray(wav, dtype=np.float32)


def _crossfade(a, b, xf: int):
    import numpy as np

    if xf <= 0 or a.size == 0 or b.size == 0:
        return np.concatenate([a, b])
    xf = min(xf, a.size, b.size)
    w = np.linspace(0, 1, xf, dtype=np.float32)
    return np.concatenate([a[:-xf], a[-xf:] * (1 - w) + b[:xf] * w, b[xf:]])


def render_plan(plan_path: Path, out_wav: Path | None = None, *, auto: bool = False,
                skip_missing: bool = False) -> int:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    narr = _yaml(NARRATION)
    default_pause = int(narr["pause"]["default_ms"])
    crossfade_ms = int(narr["splice"]["crossfade_ms"])
    fade_max_ratio = float(narr["splice"]["fade_max_ratio"])
    lufs_target = float(narr["loudness"]["target_lufs"])
    peak_ceiling = float(narr["loudness"]["peak_ceiling_dbfs"])
    xf = int(crossfade_ms / 1000 * SR_TARGET)

    import numpy as np

    conn = S.connect()
    report: dict = {"plan": str(plan_path),
                    "rendered_at": time.strftime("%Y-%m-%d %H:%M:%S"), "lines": []}
    audio = None
    n_used = 0

    for l in plan["lines"]:
        text = l["text"].strip()
        register = l.get("register", "neutral")
        line_id = l.get("line_id")
        if line_id is None:
            # 旧 plan 兼容：无 line_id 时回退到 text+register 取最新行
            line_row = conn.execute(
                "SELECT id FROM lines WHERE text=? AND register=? ORDER BY id DESC LIMIT 1",
                (text, register)).fetchone()
            line_id = int(line_row["id"]) if line_row else None
        take, mode = (None, "missing")
        if line_id is not None:
            take, mode = pick_take(conn, int(line_id), auto)
        if take is None:
            if skip_missing:
                report["lines"].append({"idx": l["idx"], "text": text, "mode": "skipped"})
                print(f"  [SKIP] line{l['idx']} 无可用 take")
                continue
            raise SystemExit(f"[FAIL] line{l['idx']}（{text}）没有 take：先 run，"
                             f"或 --auto 用最高分，或 --skip-missing")

        wav = _load_mono(take["path"])
        # 两级增益第一级：单 take 峰值归一到 -3 dBFS（引擎个别 take 出厂贴顶，
        # 不预压会卡死整体 LUFS 的余量；只降不升，避免放大底噪）
        import numpy as np
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if peak > 10 ** (-3 / 20):
            wav = wav * (10 ** (-3 / 20) / peak)
            mode = mode + "+pk"  # 仅报告标注，不改变选片
        # 淡化长度夹紧：不超过该段时长的 fade_max_ratio（40%）
        pause_ms = int(l.get("pause_after_ms", default_pause))
        if audio is None:
            audio = wav
        elif pause_ms > 0:
            audio = np.concatenate([audio, np.zeros(int(pause_ms / 1000 * SR_TARGET),
                                                    dtype=np.float32), wav])
        else:
            xf_eff = min(xf, int(fade_max_ratio * min(audio.size, wav.size)))
            audio = _crossfade(audio, wav, xf_eff)
        n_used += 1
        report["lines"].append({"idx": l["idx"], "text": text, "mode": mode,
                                "take": take["sha256"][:12],
                                "take_idx": take["take_idx"],
                                "dur_sec": take["dur_sec"], "pause_after_ms": pause_ms})
        print(f"  line{l['idx']:>3} [{mode}] take{take['take_idx']} "
              f"{take['sha256'][:12]} {take['dur_sec']}s +{pause_ms}ms")

    if audio is None:
        raise SystemExit("[FAIL] 没有任何可渲染的行")

    out_wav = out_wav or (ROOT / "out" / (plan_path.stem + ".wav"))
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_wav.with_suffix(".tmp.wav")
    import soundfile as sf
    sf.write(str(tmp), audio, SR_TARGET, subtype="PCM_24")

    # 响度归一：量 integrated LUFS → 增益；true peak 触顶则以峰值天花板优先
    i0, peak0 = SC.measure_lufs(tmp)
    gain = 0.0
    if i0 is not None:
        gain = lufs_target - i0
        if peak0 is not None and peak0 + gain > peak_ceiling:
            gain = peak_ceiling - peak0
    ff = shutil.which("ffmpeg")
    if ff and abs(gain) > 0.05:
        p = subprocess.run([ff, "-y", "-nostdin", "-hide_banner", "-i", str(tmp),
                            "-af", f"volume={gain:.2f}dB", "-ar", str(SR_TARGET),
                            "-c:a", "pcm_s24le", str(out_wav)],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
        if p.returncode != 0:
            raise SystemExit("[FAIL] 响度归一失败：" + (p.stderr or "")[-200:])
    else:
        shutil.move(str(tmp), str(out_wav))
    tmp.unlink(missing_ok=True)

    i1, peak1 = SC.measure_lufs(out_wav)
    info = sf.info(str(out_wav))
    report["output"] = {
        "path": str(out_wav), "duration_sec": round(info.frames / info.samplerate, 2),
        "lufs_before": i0, "peak_before": peak0, "gain_db": round(gain, 2),
        "lufs_after": i1, "peak_after": peak1,
        "target_lufs": lufs_target, "peak_ceiling": peak_ceiling,
        "lines_used": n_used,
    }
    rep_path = out_wav.with_suffix(".report.json")
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"\n导出 {out_wav}（{report['output']['duration_sec']}s，{n_used} 行）"
          f" LUFS {i0} → {i1}（增益 {gain:+.1f} dB，峰值 {peak1} dBFS）")
    tol = float(narr["loudness"].get("tolerance_lu", 1.0))
    if i1 is not None and abs(i1 - lufs_target) > tol:
        # LONGFORM L6：峰值贴上限时提示降 2–3 dB，而不是硬压削波
        print(f"[WARN] LUFS 距目标 {i1 - lufs_target:+.1f} LU（容差 ±{tol}）：峰值已贴天花板，"
              f"建议对个别贴顶 take 降 2–3 dB 后重渲，或接受较低响度")
    print(f"报告 {rep_path}")
    return 0
