# -*- coding: utf-8 -*-
"""pool_sep_all.py · 批量: 从 MKV 提取 48k 立体声 -> Mel-Band Roformer 分离人声。
用于铺全季时一次性把 E02–E12 的源音频和分离人声备好(最耗时的前置)。
- 提取后若分离成功, 删除源 wav(体积大、可从 MKV 重提取, 省磁盘)。
- 幂等: 若目标人声已存在则跳过该集。
日志: 每集完成打印 -> 可看进度; 结束打印 ALL_SEP_DONE。
"""
import os, glob, subprocess, time, sys

ROOT = r"<RYO_ROOT>"
MKVDIR = r"D:/QK Download/bctr/BOCCHI THE ROCK! - S01 v2 - (BD Remux 1080p H.264 FLAC)-realpinkgirl321"
FFMPEG = r"D:/tools/ffmpeg-9.1-essentials_build/bin/ffmpeg.exe"
SEP = os.path.join(ROOT, ".venv-uvr", "Scripts", "audio-separator.exe")
MODEL = "vocals_mel_band_roformer.ckpt"

EPISODES = list(range(2, 13))

for ep in EPISODES:
    tag = f"e{ep:02d}"
    tvdir = os.path.join(ROOT, "work", f"tv_{tag}")
    vocout = os.path.join(tvdir, "roformer_out")
    os.makedirs(vocout, exist_ok=True)

    if glob.glob(os.path.join(vocout, "*mel_band_roformer*.wav")):
        print(f"[{tag}] vocals 已存在, 跳过", flush=True)
        continue

    mkvs = glob.glob(os.path.join(MKVDIR, f"*S01E{ep:02d}*"))
    mkvs = [m for m in mkvs if m.lower().endswith(".mkv")]
    if not mkvs:
        print(f"[{tag}] 找不到 MKV!", flush=True)
        continue
    mkv = mkvs[0]
    src = os.path.join(tvdir, f"{tag}_stereo.wav")

    print(f"[{tag}] 提取 {os.path.basename(mkv)}", flush=True)
    r = subprocess.run([FFMPEG, "-y", "-i", mkv, "-vn", "-ac", "2", "-ar", "48000",
                        "-c:a", "pcm_s16le", src], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if not os.path.exists(src):
        print(f"[{tag}] FFMPEG 失败: {r.stderr[-300:]}", flush=True)
        continue

    print(f"[{tag}] Roformer 分离中 ...", flush=True)
    t = time.time()
    r = subprocess.run([SEP, src, "--model_filename", MODEL, "--output_dir", vocout,
                        "--output_format", "WAV", "--single_stem", "Vocals",
                        "--log_level", "ERROR"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    prods = glob.glob(os.path.join(vocout, "*vocals*mel_band_roformer*.wav"))
    if not prods:
        print(f"[{tag}] 分离失败: {r.stderr[-400:]}", flush=True)
        continue
    print(f"[{tag}] 完成 {(time.time() - t) / 60:.1f}min -> {os.path.basename(prods[0])}", flush=True)
    try:
        os.remove(src)   # 删源 wav 省盘(可从 MKV 重提取)
    except OSError:
        pass

print("ALL_SEP_DONE", flush=True)