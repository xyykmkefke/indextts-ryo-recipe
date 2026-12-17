# -*- coding: utf-8 -*-
"""pool_verify.py · 对池候选做词级 ASR 完整度/串味校验(铺全季复用)。

对 work/pool_eXX/ 的每条 clip 跑 faster-whisper(medium) 词级转写, 与 manifest 的 ja_text 比对,
输出 verify.csv(原 manifest + asr, last_gap, len_ratio, flag)。
flag: 
  TAILCUT  : 末词紧贴裁剪边界(尾静音<0.03s) -> 可能尾被切
  LONG     : ASR 字数远多于 ja_text(>1.7x) -> 可能并进邻句/他人
  SHORT    : ASR 字数远少于 ja_text(<0.5x) -> 可能切不全
  PREADJ   : pre_gap<0.15 且本行非句首 -> 可能缺前文(长句片段), 需人工看
用法(.venv): python pool_verify.py e02 e03 ...  (对 work/pool_eXX)
"""
import os, sys, glob, csv
for p in glob.glob(os.path.join(os.path.dirname(sys.executable), "..", "Lib", "site-packages", "nvidia", "*", "bin")):
    try:
        os.add_dll_directory(p)
    except OSError:
        pass
    os.environ["PATH"] = p + os.pathsep + os.environ["PATH"]
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from faster_whisper import WhisperModel

ROOT = "<RYO_ROOT>"
model = WhisperModel(os.environ.get("WHISPER_MODEL", "medium"), device="cuda", compute_type="float16")

def run(ep_tv):
    d = f"{ROOT}/work/final_{ep_tv}"
    man = f"{d}/manifest.csv"
    if not os.path.exists(man):
        print(f"[{ep_tv}] 无 manifest"); return
    rows = list(csv.DictReader(open(man, encoding="utf-8-sig")))
    out = []
    for r in rows:
        fp = f"{d}/{r['file']}"
        segs, info = model.transcribe(fp, language="ja", vad_filter=False, beam_size=5,
                                       word_timestamps=True, condition_on_previous_text=False)
        ws = [w for s in segs for w in s.words]
        asr = "".join(w.word for w in ws)
        dur = info.duration
        lw = ws[-1].end if ws else 0.0
        last_gap = dur - lw
        jt = r.get("ja_text", "") or ""
        ratio = len(asr) / max(len(jt), 1)
        try:
            preadj = float(r.get("pre_gap", "1")) < 0.15
        except ValueError:
            preadj = False
        flags = []
        if last_gap < 0.03:
            flags.append("TAILCUT")
        if ratio > 1.7:
            flags.append("LONG")
        if ratio < 0.5:
            flags.append("SHORT")
        if preadj:
            flags.append("PREADJ")
        r2 = dict(r); r2["asr"] = asr; r2["last_gap"] = round(last_gap, 2)
        r2["len_ratio"] = round(ratio, 2); r2["flag"] = "|".join(flags)
        out.append(r2)
    with open(f"{d}/verify.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)
    nflag = sum(1 for r in out if r["flag"])
    print(f"[{ep_tv}] verify {len(out)} 条, 带标记 {nflag}")

if __name__ == "__main__":
    for a in sys.argv[1:]:
        run(a if a.startswith("e") else f"e{int(a):02d}")