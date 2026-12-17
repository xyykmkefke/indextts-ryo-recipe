# -*- coding: utf-8 -*-
"""analyze_gaps.py (.venv) · 词级ASR定位"断": 逐句输出 总长 / 词时间 / 词间隙 / 首尾静音。
用法: python tools/analyze_gaps.py work/v1_clean [work/v9_clean ...]
不靠整体CER, 只看"静音落在哪个词之后、多长", 以及末尾是否吞字。
"""
import glob, os, sys
for p in glob.glob(os.path.join(os.path.dirname(sys.executable), "..", "Lib", "site-packages", "nvidia", "*", "bin")):
    try:
        os.add_dll_directory(p)
    except OSError:
        pass
    os.environ["PATH"] = p + os.pathsep + os.environ["PATH"]
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from faster_whisper import WhisperModel

ROOT = "<RYO_ROOT>"
TEXTS = {1: "私は うまい", 2: "結束バンドだよ", 3: "無理強いするもんじゃない",
         4: "嬉しくないし", 5: "少し気が大きくなった"}
GAP_WARN = 0.30   # 词间静音超过此值视为"断"
TAIL_WARN = 0.35  # 末尾静音超过此值视为"吞/拖尾"

m = WhisperModel(os.environ.get("WHISPER_MODEL", "medium"), device="cuda", compute_type="float16")
dirs = sys.argv[1:] or ["work/v1_clean"]
for d in dirs:
    print("=" * 70)
    print(f"DIR {d}")
    for fp in sorted(glob.glob(f"{ROOT}/{d}/*.wav")):
        name = os.path.splitext(os.path.basename(fp))[0]
        try:
            idx = int(name.lstrip("Ww"))
        except ValueError:
            idx = None
        segs, info = m.transcribe(fp, language="ja", vad_filter=False, beam_size=5,
                                  word_timestamps=True, condition_on_previous_text=False)
        ws = [(round(w.start, 3), round(w.end, 3), w.word) for s in segs for w in s.words]
        dur = round(info.duration, 3)
        asr = "".join(w[2] for w in ws)
        print(f"\n[{name}] 总长 {dur:.2f}s  参考文本: {TEXTS.get(idx, '?')}")
        print(f"  ASR: {asr}")
        if not ws:
            print("  !! 无词")
            continue
        head = ws[0][0]
        tail = dur - ws[-1][1]
        print(f"  首静音 {head:.2f}s | 尾静音 {tail:.2f}s" + ("  <== 尾部可疑" if tail > TAIL_WARN else ""))
        for k, (st, en, wd) in enumerate(ws):
            nxt = ws[k + 1][0] if k + 1 < len(ws) else None
            gap = (nxt - en) if nxt is not None else None
            mark = ""
            if gap is not None and gap > GAP_WARN:
                mark = f"  <== 断 {gap:.2f}s"
            gs = f" gap={gap:.2f}" if gap is not None else ""
            print(f"    {st:6.2f}-{en:6.2f}  {wd}{gs}{mark}")
    print()
print("ANALYZE DONE")