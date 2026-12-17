# -*- coding: utf-8 -*-
"""
voice-ryo 本地流水线（Windows / RTX 4060）

一条龙：
  python pipeline.py run                 # inbox 全量
  python pipeline.py run "path/to/video.mkv"

单步：
  probe   探针：声道/字幕/时长/判定
  extract 抽整轨：5.1 取中置 FC，2.0 原样（标记 UVR_PENDING）
  subs    导出日文字幕
  slice   静音切 3–10s
  qc      片段质检
  pitch   按中位 F0 分堆
  asr     日文转写（GPU，faster-whisper）

约定：只写 probe/ audio/ subs/ work/ manifest.csv，不动原件。
"""
import argparse
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "参考", "ぼっち・ざ・ろっく")
INBOX = os.path.join(SRC, "inbox")
PROBE = os.path.join(SRC, "probe")
AUDIO = os.path.join(SRC, "audio")
SUBS = os.path.join(SRC, "subs")
WORK = os.path.join(ROOT, "work")
SLICES = os.path.join(WORK, "slices")
ASR = os.path.join(WORK, "asr")
MANIFEST = os.path.join(ROOT, "manifest.csv")
LEXICON = os.path.join(ROOT, "config", "asr_lexicon.yaml")
MODEL_DIR = os.environ.get("WHISPER_DIR", os.path.join(os.path.expanduser("~"), ".cache", "whisper"))

MEDIA_EXT = (".mkv", ".mp4", ".m4v", ".ts", ".mov", ".flac", ".wav")
COMMENTARY = ("commentary", "コメンタリー", "副音声", "comment")
SDH = ("バリアフリー", "聴覚", "sdh", "hearing")
JA_LANG = ("jpn", "ja", "japanese")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _find_tool(name):
    # 优先环境变量（FFMPEG / FFPROBE），其次 PATH，最后 FFMPEG_DIR 下探测
    env = os.environ.get(name.upper())
    if env and (os.path.isfile(env) or shutil.which(env)):
        return env
    w = shutil.which(name)
    if w:
        return w
    ffdir = os.environ.get("FFMPEG_DIR")
    if ffdir:
        for cand in glob.glob(os.path.join(ffdir, "ffmpeg-*", "bin", name + ".exe")):
            return cand
    return name


FFMPEG = _find_tool("ffmpeg")
FFPROBE = _find_tool("ffprobe")


def run(cmd, text=True):
    p = subprocess.run(cmd, capture_output=True, text=text,
                       encoding="utf-8" if text else None,
                       errors="replace" if text else None)
    return p


def ffprobe_json(path):
    p = run([FFPROBE, "-v", "error", "-print_format", "json",
             "-show_streams", "-show_format", path])
    if p.returncode != 0:
        raise RuntimeError("ffprobe 失败: " + (p.stderr or "")[-200:])
    return json.loads(p.stdout)


# ---------------- probe ----------------

def pick_audio(tracks):
    usable = [t for t in tracks if not t["commentary"]]
    if not usable:
        return None
    usable.sort(key=lambda t: (-t["channels"], not t["default"]))
    return usable[0]


def probe_one(path):
    info = ffprobe_json(path)
    streams = info.get("streams") or []
    fmt = info.get("format") or {}
    audio, subs = [], []
    for s in streams:
        tags = s.get("tags") or {}
        blob = " ".join([str(tags.get("title", "")), str(tags.get("handler_name", ""))]).lower()
        if s.get("codec_type") == "audio":
            audio.append({
                "index": s["index"], "codec": s.get("codec_name", "?"),
                "channels": int(s.get("channels") or 0),
                "layout": s.get("channel_layout", "?"),
                "sr": int(s.get("sample_rate") or 0),
                "lang": (tags.get("language") or "").lower(),
                "commentary": any(w in blob for w in COMMENTARY),
                "default": bool((s.get("disposition") or {}).get("default")),
            })
        elif s.get("codec_type") == "subtitle":
            subs.append({"index": s["index"], "codec": s.get("codec_name", "?"),
                         "lang": (tags.get("language") or "").lower(),
                         "sdh": any(w in blob for w in SDH)})

    best = pick_audio(audio)
    ja = [x for x in subs if x["lang"] in JA_LANG]
    sub = sorted(ja, key=lambda x: x["sdh"])[0] if ja else (subs[0] if subs else None)

    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    fps = None
    if v and v.get("avg_frame_rate", "0/0") != "0/0":
        try:
            n, d = v["avg_frame_rate"].split("/")
            fps = round(float(n) / float(d), 3)
        except Exception:
            pass

    codes = []
    if not audio:
        verdict = "REJECT"; codes.append("NO_AUDIO")
    elif best is None:
        verdict = "REJECT"; codes.append("COMMENTARY_ONLY")
    elif best["channels"] >= 6:
        verdict = "READY_5.1"; codes.append("CENTER_READY")
    else:
        verdict = "NEED_UVR"; codes.append("UVR_PENDING")
    if sub is None:
        codes.append("NO_SUB")
    elif sub["sdh"]:
        codes.append("SUB_SDH_FILTER")
    if fps and abs(fps - 25.0) < 0.01:
        codes.append("PAL_SUSPECT")

    stem = os.path.splitext(os.path.basename(path))[0]
    row = {
        "stem": stem, "file": os.path.abspath(path),
        "size_gb": round(int(fmt.get("size") or 0) / 1024 ** 3, 2),
        "duration_s": round(float(fmt.get("duration") or 0), 1),
        "fps": fps or "",
        "audio_codec": best["codec"] if best else "",
        "audio_channels": best["channels"] if best else 0,
        "audio_layout": best["layout"] if best else "",
        "audio_sr": best["sr"] if best else 0,
        "has_51": "yes" if (best and best["channels"] >= 6) else "no",
        "sub_lang": (sub["lang"] if sub else ""),
        "sub_codec": (sub["codec"] if sub else ""),
        "sub_sdh": "yes" if (sub and sub["sdh"]) else "no",
        "verdict": verdict, "codes": "|".join(codes),
        "probed_at": time.strftime("%Y-%m-%d %H:%M"),
    }
    os.makedirs(PROBE, exist_ok=True)
    with open(os.path.join(PROBE, stem + ".json"), "w", encoding="utf-8") as f:
        json.dump({"row": row, "picked_audio": best,
                   "audio_tracks": audio, "subtitle": sub}, f, ensure_ascii=False, indent=2)
    return row


FIELDS = ["stem", "file", "size_gb", "duration_s", "fps", "audio_codec", "audio_channels",
          "audio_layout", "audio_sr", "has_51", "sub_lang", "sub_codec", "sub_sdh",
          "verdict", "codes", "probed_at"]


def upsert(rows):
    exist = {}
    if os.path.exists(MANIFEST):
        with open(MANIFEST, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                exist[r["stem"]] = r
    for r in rows:
        exist[r["stem"]] = r
    with open(MANIFEST, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for k in sorted(exist):
            w.writerow({f: exist[k].get(f, "") for f in FIELDS})


def iter_media(target=None):
    if target:
        if os.path.isfile(target):
            return [target]
        if os.path.isdir(target):
            # 目录目标：递归扫媒体文件（源可留在别的盘，不搬进 inbox）
            hits = []
            for root, _dirs, names in os.walk(target):
                for n in sorted(names):
                    if os.path.splitext(n)[1].lower() in MEDIA_EXT:
                        hits.append(os.path.join(root, n))
            return hits
        return []
    if not os.path.isdir(INBOX):
        return []
    return [os.path.join(INBOX, n) for n in sorted(os.listdir(INBOX))
            if os.path.splitext(n)[1].lower() in MEDIA_EXT]


def load_probe(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    p = os.path.join(PROBE, stem + ".json")
    if not os.path.exists(p):
        probe_one(path)
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# ---------------- extract / subs ----------------

def measure(path):
    p = run([FFMPEG, "-hide_banner", "-nostdin", "-i", path,
             "-af", "astats=metadata=1:reset=0", "-f", "null", "-"])
    peak = rms = None
    for line in (p.stderr or "").splitlines():
        s = line.split("] ", 1)[-1].strip()
        if s.startswith("Peak level dB"):
            peak = float(s.split(":")[-1])
        elif s.startswith("RMS level dB"):
            rms = float(s.split(":")[-1])
    return peak, rms


def extract_one(path, force=False):
    d = load_probe(path)
    best, row = d.get("picked_audio"), d["row"]
    if not best:
        print(f"[SKIP] {row['stem']} 无可用语轨")
        return
    os.makedirs(AUDIO, exist_ok=True)
    out = os.path.join(AUDIO, row["stem"] + ".wav")
    if os.path.exists(out) and not force:
        print(f"[SKIP] {row['stem']} 已抽出")
        return
    idx = [t["index"] for t in d["audio_tracks"]].index(best["index"])
    af = "pan=mono|c0=FC" if best["channels"] >= 6 else "aformat=channel_layouts=mono"
    p = run([FFMPEG, "-y", "-hide_banner", "-nostdin", "-i", path,
             "-map", f"0:a:{idx}", "-af", af, "-ar", "48000", "-c:a", "pcm_s24le", out])
    if p.returncode != 0:
        print("[FAIL] " + (p.stderr or "").strip().splitlines()[-1][:160])
        return
    peak, rms = measure(out)
    warn = []
    if peak is not None and peak > -1.0:
        warn.append(f"峰值 {peak:.1f}dBFS")
    if rms is not None and rms < -40:
        warn.append(f"RMS {rms:.1f}dBFS 偏低")
    print(f"[{'WARN' if warn else 'OK'}] {row['stem']} ch={best['channels']} -> mono 48k "
          f"peak={peak} rms={rms} {'; '.join(warn)}")


def extract_subs(path, force=False):
    d = load_probe(path)
    sub, row = d.get("subtitle"), d["row"]
    if not sub:
        print(f"[SKIP] {row['stem']} 无字幕轨")
        return
    os.makedirs(SUBS, exist_ok=True)
    out = os.path.join(SUBS, f"{row['stem']}.{sub['lang'] or 'und'}.ass")
    if os.path.exists(out) and not force:
        print(f"[SKIP] {row['stem']} 字幕已导出")
        return
    # PGS/VOBSUB 是位图字幕，无法转文本：转写走 ASR（本来就在流水线里）
    if (sub.get("codec") or "").lower() in ("hdmv_pgs_subtitle", "pgssub", "dvd_subtitle", "vobsub"):
        print(f"[SKIP] {row['stem']} 日文轨为 PGS 图形字幕，无法导出文本，转写走 ASR")
        return
    os.makedirs(SUBS, exist_ok=True)
    out = os.path.join(SUBS, f"{row['stem']}.{sub['lang'] or 'und'}.ass")
    if os.path.exists(out) and not force:
        print(f"[SKIP] {row['stem']} 字幕已导出")
        return
    # 直接用流序号定位字幕流（流 index 是绝对序号，与 -map 0:N 对应）
    p = run([FFMPEG, "-y", "-hide_banner", "-nostdin", "-i", path,
             "-map", f"0:{sub['index']}", "-c:s", "ass", out])
    if p.returncode != 0:
        print("[FAIL] 字幕导出失败 " + (p.stderr or "")[-120:])
        return
    print(f"[OK] {row['stem']} -> {os.path.basename(out)} "
          f"{'（SDH 轨，需过滤歌词与音效）' if sub['sdh'] else ''}")


# ---------------- slice ----------------

def total_dur(path):
    p = run([FFPROBE, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", path])
    return float(p.stdout.strip())


def silences(path, thr, sil):
    p = run([FFMPEG, "-hide_banner", "-nostdin", "-i", path,
             "-af", f"silencedetect=noise={thr}dB:d={sil}", "-f", "null", "-"])
    spans = []
    for m in re.finditer(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)", p.stderr or ""):
        e, dd = float(m.group(1)), float(m.group(2))
        spans.append((e - dd, e))
    for m in re.finditer(r"silence_start:\s*([0-9.]+)", p.stderr or ""):
        s = float(m.group(1))
        if not spans or s > spans[-1][1]:
            spans.append((s, None))
    return spans


def slice_one(wav, mn=3.0, mx=10.0, pad=0.08, thr=-35, sil=0.28):
    stem = os.path.splitext(os.path.basename(wav))[0]
    outdir = os.path.join(SLICES, stem)
    os.makedirs(outdir, exist_ok=True)
    total = total_dur(wav)
    # 峰值 headroom：母带过热（5.1 中置常见 -0.7dBFS）时切片整体下压到
    # -3dBFS，否则 QC 的 -1.0dBFS 削波门槛会把好切片全判 CLIP（Recap 实测踩坑）
    peak, _ = measure(wav)
    gain = 0.0
    if peak is not None and peak > -3.0:
        gain = round(-3.0 - peak, 2)
    af = [f"volume={gain}dB"] if gain < 0 else []
    sp = silences(wav, thr, sil)
    # 有声段 = 静音补集
    segs, cur = [], 0.0
    for s, e in sp:
        e = total if e is None else e
        if s > cur:
            segs.append((cur, s))
        cur = max(cur, e)
    if cur < total:
        segs.append((cur, total))

    rows, n = [], 0
    for s, e in segs:
        a, b = max(0.0, s - pad), min(total, e + pad)
        if b - a < mn:
            continue
        parts = [(a, b, "")] if b - a <= mx else []
        if not parts:
            k = int((b - a) // mx) + 1
            step = (b - a) / k
            for i in range(k):
                x, y = a + i * step, min(b, a + (i + 1) * step)
                if y - x >= mn:
                    parts.append((x, y, "over"))
        for x, y, flag in parts:
            n += 1
            name = f"{stem}_{n:04d}.wav"
            cmd = [FFMPEG, "-y", "-hide_banner", "-nostdin", "-ss", f"{x:.3f}",
                   "-to", f"{y:.3f}", "-i", wav, "-ar", "48000", "-c:a", "pcm_s24le"]
            if af:
                cmd += ["-af", ",".join(af)]
            cmd.append(os.path.join(outdir, name))
            p = run(cmd)
            if p.returncode == 0:
                rows.append({"file": name, "start": round(x, 2), "end": round(y, 2),
                             "dur": round(y - x, 2), "flag": flag, "gain_db": gain})
    with open(os.path.join(outdir, "segments.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["file", "start", "end", "dur", "flag", "gain_db"])
        w.writeheader(); w.writerows(rows)
    note = f" headroom {gain:+.1f}dB" if gain < 0 else ""
    print(f"{stem}: 总 {total:.1f}s 切出 {len(rows)} 段{note} -> {outdir}")


# ---------------- qc ----------------

def qc_dir(d):
    import numpy as np
    # 目录名可能含 glob 元字符（如 [D34F52CB]），必须 escape，否则匹配 0 个文件
    files = sorted(glob.glob(os.path.join(glob.escape(d), "*.wav")))
    rows, bad = [], 0
    for p in files:
        x = np.frombuffer(run([FFMPEG, "-nostdin", "-v", "error", "-i", p,
                               "-f", "f32le", "-ac", "1", "-ar", "48000", "-"],
                              text=False).stdout, dtype=np.float32)
        if x.size == 0:
            rows.append({"file": os.path.basename(p), "verdict": "FAIL", "codes": "EMPTY"}); bad += 1; continue
        peak = float(np.abs(x).max())
        peak_db = 20 * np.log10(max(peak, 1e-9))
        clip = float((np.abs(x) >= 0.999).mean())
        dc = float(abs(x.mean()))
        fr = 1200
        n = (x.size // fr) * fr
        frames = x[:n].reshape(-1, fr).astype(np.float64)
        rms = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-12)
        noise, speech = float(np.percentile(rms, 10)), float(np.percentile(rms, 90))
        snr = speech - noise
        thr = peak_db - 45
        idx = np.where(rms > thr)[0]
        lead = float(idx[0] * fr / 48000 * 1000) if idx.size else 0
        tail = float((len(rms) - 1 - idx[-1]) * fr / 48000 * 1000) if idx.size else 0
        voiced = float((rms > noise + 8).mean())
        codes = []
        if peak_db > -1.0 or clip > 0.001: codes.append("CLIP")
        if snr < 15: codes.append("LOWSNR")
        if dc > 0.01: codes.append("DC")
        if lead > 300: codes.append("LEAD")
        if tail > 400: codes.append("TAIL")
        if x.size / 48000 < 1.0: codes.append("SHORT")
        if voiced < 0.2: codes.append("SILENT")
        verdict = "PASS" if not codes else ("WARN" if set(codes) <= {"LEAD", "TAIL"} else "FAIL")
        if verdict != "PASS": bad += 1
        rows.append({"file": os.path.basename(p), "verdict": verdict,
                     "dur": round(x.size / 48000, 2), "peak_db": round(peak_db, 1),
                     "clip": round(clip, 4), "dc": round(dc, 4), "snr_db": round(snr, 1),
                     "lead_ms": round(lead), "tail_ms": round(tail),
                     "voiced": round(voiced, 2), "codes": "|".join(codes)})
    with open(os.path.join(d, "qc.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["file", "verdict", "dur", "peak_db", "clip", "dc",
                                          "snr_db", "lead_ms", "tail_ms", "voiced", "codes"])
        w.writeheader(); w.writerows(rows)
    print(f"{os.path.basename(d)}: {len(rows)} 条 PASS {len(rows)-bad} 非PASS {bad}")


# ---------------- pitch ----------------

def f0_track(x, sr=48000):
    import numpy as np
    fr, hop = int(0.04 * sr), int(0.01 * sr)
    if x.size < fr * 4:
        return np.array([])
    n = 1 + (x.size - fr) // hop
    idx = np.arange(fr)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx].astype(np.float64)
    frames -= frames.mean(axis=1, keepdims=True)
    rdb = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-12)
    keep = rdb > np.percentile(rdb, 10) + 10
    f0 = []
    lo, hi = int(sr / 400), int(sr / 70)
    for f, k in zip(frames, keep):
        if not k:
            continue
        spec = np.fft.rfft(f * np.hanning(fr), 2 * fr)
        ac = np.fft.irfft(spec * np.conj(spec))[:fr]
        if ac[0] <= 0:
            continue
        seg = ac[lo:hi]
        if seg.size == 0:
            continue
        lag = lo + int(np.argmax(seg))
        if ac[lag] / ac[0] < 0.3:
            continue
        f0.append(sr / lag)
    return np.array(f0)


def pitch_dir(d, k=3):
    import numpy as np
    files = sorted(glob.glob(os.path.join(glob.escape(d), "*.wav")))
    rows = []
    for p in files:
        x = np.frombuffer(run([FFMPEG, "-nostdin", "-v", "error", "-i", p,
                               "-f", "f32le", "-ac", "1", "-ar", "48000", "-"],
                              text=False).stdout, dtype=np.float32)
        f0 = f0_track(x)
        rows.append({"file": os.path.basename(p),
                     "f0_med": round(float(np.median(f0)), 1) if f0.size else 0.0,
                     "f0_std": round(float(f0.std()), 1) if f0.size else 0.0})
    valid = [r for r in rows if r["f0_med"] > 0]
    if valid:
        v = np.array([r["f0_med"] for r in valid])
        kk = min(k, len(v))
        centers = np.quantile(v, np.linspace(0.1, 0.9, kk))
        for _ in range(50):
            lab = np.argmin(np.abs(v[:, None] - centers[None, :]), axis=1)
            new = np.array([v[lab == i].mean() if (lab == i).any() else centers[i] for i in range(kk)])
            if np.allclose(new, centers):
                break
            centers = new
        order = np.argsort(centers)
        m = {o: i for i, o in enumerate(order)}
        for r, l in zip(valid, lab):
            r["cluster"] = f"C{m[l]}"
        for i in order:
            mem = [r for r in valid if r["cluster"] == f"C{m[i]}"]
            print(f"  C{m[i]}: {len(mem)} 条 中位 {centers[i]:.0f}Hz")
    for r in rows:
        r.setdefault("cluster", "-")
    with open(os.path.join(d, "pitch.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["file", "f0_med", "f0_std", "cluster"])
        w.writeheader(); w.writerows(rows)
    print(f"pitch.csv 写出 {len(rows)} 条（最低簇通常对应凉，需人工确认）")


# ---------------- asr ----------------

def load_lexicon():
    try:
        import yaml
    except ImportError:
        return "", []
    if not os.path.exists(LEXICON):
        return "", []
    with open(LEXICON, encoding="utf-8") as f:
        d = yaml.safe_load(f) or {}
    return (d.get("prompt") or "").strip(), [(str(a), str(b)) for a, b in (d.get("rules") or [])]


def asr_dir(target, model="medium"):
    import glob as g
    # CUDA dll
    for p in g.glob(os.path.join(os.path.dirname(sys.executable), "..", "Lib", "site-packages", "nvidia", "*", "bin")):
        try:
            os.add_dll_directory(p)
            os.environ["PATH"] = p + os.pathsep + os.environ["PATH"]
        except Exception:
            pass
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from faster_whisper import WhisperModel
    prompt, rules = load_lexicon()
    os.makedirs(ASR, exist_ok=True)
    if os.path.isfile(target):
        files = [target]
    else:
        files = sorted(g.glob(os.path.join(glob.escape(target), "*.wav"))) or \
                sorted(g.glob(os.path.join(glob.escape(target), "**", "*.wav"), recursive=True))
    if not files:
        print("没有音频")
        return
    t0 = time.time()
    local = os.path.join(MODEL_DIR, model)
    src = local if os.path.isdir(local) else model
    m = WhisperModel(src, device="cuda", compute_type="float16", download_root=MODEL_DIR)
    print(f"模型 {model} 就绪 {time.time()-t0:.1f}s")
    for p in files:
        stem = os.path.splitext(os.path.basename(p))[0]
        out = os.path.join(ASR, stem + ".jsonl")
        if os.path.exists(out):
            continue
        t = time.time()
        segs, info = m.transcribe(p, language="ja", vad_filter=True, beam_size=5,
                                  condition_on_previous_text=False, word_timestamps=True,
                                  initial_prompt=prompt or None)
        rows = []
        for i, s in enumerate(segs):
            raw = s.text.strip()
            txt = raw
            for a, b in rules:
                txt = txt.replace(a, b)
            dur = max(s.end - s.start, 1e-3)
            rows.append({"i": i, "start": round(s.start, 2), "end": round(s.end, 2),
                         "text": txt, "raw": raw, "logprob": round(s.avg_logprob, 3),
                         "nsp": round(s.no_speech_prob, 3), "cps": round(len(txt) / dur, 2)})
        with open(out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{stem}: {len(rows)} 段 {time.time()-t:.2f}s")


# ---------------- CLI ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "probe", "extract", "subs", "slice", "qc", "pitch", "asr"])
    ap.add_argument("target", nargs="?", default=None)
    ap.add_argument("--model", default="medium")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()

    if a.cmd == "probe":
        files = iter_media(a.target)
        if not files:
            print("inbox 为空")
            return
        rows = [probe_one(p) for p in files]
        upsert(rows)
        for r in rows:
            print(f"[{r['verdict']}] {r['stem']} {r['audio_codec']} {r['audio_channels']}ch "
                  f"{r['audio_sr']}Hz 字幕:{r['sub_lang'] or '-'} {r['codes']}")
    elif a.cmd == "extract":
        for p in (iter_media(a.target) or []):
            extract_one(p, a.force)
    elif a.cmd == "subs":
        for p in (iter_media(a.target) or []):
            extract_subs(p, a.force)
    elif a.cmd == "slice":
        t = a.target or AUDIO
        # target 可以是目录（展开其中的 *.wav）或单个 wav 文件（E01 曾传文件被
        # 当目录拼 glob 静默跳过）；目录名含 [..] 时必须 escape（同 qc/pitch）
        if os.path.isfile(t):
            files = [t]
        else:
            files = sorted(glob.glob(os.path.join(glob.escape(t), "*.wav")))
        for w in files:
            slice_one(w)
    elif a.cmd == "qc":
        t = a.target or SLICES
        # target 允许两种：切片目录本身（直通），或包含多个切片目录的父目录
        if os.path.isdir(t) and glob.glob(os.path.join(glob.escape(t), "*.wav")):
            dirs = [t]
        else:
            dirs = sorted(glob.glob(os.path.join(glob.escape(t), "*")))
        for d in dirs:
            if os.path.isdir(d):
                qc_dir(d)
    elif a.cmd == "pitch":
        t = a.target or SLICES
        if os.path.isdir(t) and glob.glob(os.path.join(glob.escape(t), "*.wav")):
            dirs = [t]
        else:
            dirs = sorted(glob.glob(os.path.join(glob.escape(t), "*")))
        for d in dirs:
            if os.path.isdir(d):
                print(f"-- {os.path.basename(d)}")
                pitch_dir(d, a.k)
    elif a.cmd == "asr":
        asr_dir(a.target or SLICES, a.model)
    else:  # run
        files = iter_media(a.target)
        if not files:
            print(f"inbox 为空：{INBOX}")
            return
        rows = [probe_one(p) for p in files]
        upsert(rows)
        for r in rows:
            print(f"[{r['verdict']}] {r['stem']} {r['audio_channels']}ch {r['codes']}")
        for p in files:
            extract_one(p)
            extract_subs(p)
        for w in sorted(glob.glob(os.path.join(AUDIO, "*.wav"))):
            slice_one(w)
        for d in sorted(glob.glob(os.path.join(SLICES, "*"))):
            if os.path.isdir(d):
                qc_dir(d)
                pitch_dir(d, a.k)
        asr_dir(SLICES, a.model)


if __name__ == "__main__":
    main()

