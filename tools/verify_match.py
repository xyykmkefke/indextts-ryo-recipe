# -*- coding: utf-8 -*-
"""verify_match.py (.venv) · 覆盖率验证第2步: 对 work/verify_cover/*.wav 做ASR,
判 "去标点后 == 目标" 且 "尾静音>=0.3s", 统计每句命中数。
"""
import glob, os, re, sys, wave
import numpy as np

for p in glob.glob(os.path.join(os.path.dirname(sys.executable), "..", "Lib", "site-packages",
                                "nvidia", "*", "bin")):
    try:
        os.add_dll_directory(p)
    except OSError:
        pass
    os.environ["PATH"] = p + os.pathsep + os.environ["PATH"]
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from faster_whisper import WhisperModel

ROOT = "<RYO_ROOT>"
TARGET = {"t1": "私はうまい", "t2": "結束バンドだよ",
          "t3": "嬉しくないし", "t4": "少し気が大きくなった"}
PUNCT = re.compile(r"[\s\u3000、。,.!?！？…・「」『』（）()]")


def norm(s):
    return PUNCT.sub("", s)


def tail_sec(fp):
    with wave.open(fp, "rb") as wf:
        sr, ch, n = wf.getframerate(), wf.getnchannels(), wf.getnframes()
        raw = wf.readframes(n)
    y = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if ch > 1:
        y = y.reshape(-1, ch).mean(1)
    peak = float(np.max(np.abs(y))) + 1e-12
    idx = np.where(np.abs(y) > peak * 0.03)[0]
    last = int(idx[-1]) if len(idx) else len(y) - 1
    return (len(y) - last) / sr


m = WhisperModel(os.environ.get("WHISPER_MODEL", "medium"), device="cuda", compute_type="float16")
hits = {k: 0 for k in TARGET}
total = {k: 0 for k in TARGET}
for fp in sorted(glob.glob(f"{ROOT}/work/verify_cover/*.wav")):
    name = os.path.basename(fp)
    mt = re.match(r"(t\d)_m(\d+)_s(\d+)", name)
    if not mt:
        continue
    tid = mt.group(1)
    segs, info = m.transcribe(fp, language="ja", vad_filter=False, beam_size=5,
                              word_timestamps=False, condition_on_previous_text=False)
    asr = norm("".join(s.text for s in segs))
    ok_text = asr == TARGET[tid]
    ts = tail_sec(fp)
    ok_tail = ts >= 0.30
    total[tid] += 1
    if ok_text and ok_tail:
        hits[tid] += 1
    mark = ""
    if not ok_text:
        mark += " [文本不符]"
    if not ok_tail:
        mark += f" [尾静音{ts:.2f}s]"
    print(f"  {name:18s} ASR={asr}  {'命中' if (ok_text and ok_tail) else mark}", flush=True)

print("\n== 每句命中(文本对+尾静音>=0.3s) ==", flush=True)
for tid in TARGET:
    print(f"  {tid} {TARGET[tid]}: {hits[tid]}/{total[tid]}", flush=True)
print("VERIFY MATCH DONE", flush=True)