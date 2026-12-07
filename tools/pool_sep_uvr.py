# -*- coding: utf-8 -*-
"""pool_sep_uvr.py · 用 7_HP2-UVR 重新分离 E01–E12(回 v1 音源域,为 v8b 重训)。
提取 48k 立体声 -> audio-separator(7_HP2-UVR.pth) -> uvr_out/(Vocals)_7_HP2-UVR.wav -> 删源。
幂等(已存在跳过)。结束打印 ALL_UVR_DONE。
"""
import os, glob, subprocess, time

ROOT = r"<RYO_ROOT>"
MKVDIR = r"D:/QK Download/bctr/BOCCHI THE ROCK! - S01 v2 - (BD Remux 1080p H.264 FLAC)-realpinkgirl321"
FFMPEG = r"D:/tools/ffmpeg-9.1-essentials_build/bin/ffmpeg.exe"
SEP = os.path.join(ROOT, ".venv-uvr", "Scripts", "audio-separator.exe")
MODEL = "7_HP2-UVR.pth"

for ep in range(1, 13):
    tag = f"e{ep:02d}"
    tvdir = os.path.join(ROOT, "work", f"tv_{tag}")
    vocout = os.path.join(tvdir, "uvr_out")
    os.makedirs(vocout, exist_ok=True)
    if glob.glob(os.path.join(vocout, "*7_HP2-UVR*.wav")):
        print(f"[{tag}] UVR 已存在, 跳过", flush=True); continue
    mkvs = [m for m in glob.glob(os.path.join(MKVDIR, f"*S01E{ep:02d}*")) if m.lower().endswith(".mkv")]
    if not mkvs:
        print(f"[{tag}] 无 MKV", flush=True); continue
    src = os.path.join(tvdir, f"{tag}_stereo.wav")
    print(f"[{tag}] 提取 {os.path.basename(mkvs[0])}", flush=True)
    r = subprocess.run([FFMPEG, "-y", "-i", mkvs[0], "-vn", "-ac", "2", "-ar", "48000",
                        "-c:a", "pcm_s16le", src], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if not os.path.exists(src):
        print(f"[{tag}] FFMPEG 失败 {r.stderr[-200:]}", flush=True); continue
    print(f"[{tag}] 7_HP2-UVR 分离中 ...", flush=True); t = time.time()
    r = subprocess.run([SEP, src, "--model_filename", MODEL, "--output_dir", vocout,
                        "--output_format", "WAV", "--single_stem", "Vocals", "--log_level", "ERROR"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    prods = glob.glob(os.path.join(vocout, "*7_HP2-UVR*.wav"))
    if not prods:
        print(f"[{tag}] 分离失败 {r.stderr[-300:]}", flush=True); continue
    print(f"[{tag}] 完成 {(time.time()-t)/60:.1f}min -> {os.path.basename(prods[0])}", flush=True)
    try:
        os.remove(src)
    except OSError:
        pass
print("ALL_UVR_DONE", flush=True)