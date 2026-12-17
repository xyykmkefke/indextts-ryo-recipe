# -*- coding: utf-8 -*-
"""asr_words.py (.venv) · 对 final_tofix 每条做词级ASR, 输出词时间给 cut_refix 用。"""
import glob, os, sys, csv, json
for p in glob.glob(os.path.join(os.path.dirname(sys.executable), "..", "Lib", "site-packages", "nvidia", "*", "bin")):
    try:
        os.add_dll_directory(p)
    except OSError:
        pass
    os.environ["PATH"] = p + os.pathsep + os.environ["PATH"]
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from faster_whisper import WhisperModel

ROOT = "<RYO_ROOT>"
rows = list(csv.DictReader(open(f"{ROOT}/work/final_tofix.tsv", encoding="utf-8-sig"), delimiter="\t"))
m = WhisperModel(os.environ.get("WHISPER_MODEL", "medium"), device="cuda", compute_type="float16")
out = {}
for r in rows:
    fp = f"{ROOT}/work/{r['src']}"
    segs, info = m.transcribe(fp, language="ja", vad_filter=False, beam_size=5,
                              word_timestamps=True, condition_on_previous_text=False)
    ws = [[round(w.start, 3), round(w.end, 3), w.word] for s in segs for w in s.words]
    out[r["key"]] = {"words": ws, "dur": round(info.duration, 3)}
json.dump(out, open(f"{ROOT}/work/refix_words.json", "w", encoding="utf-8"), ensure_ascii=False)
print("asr_words done:", len(out))