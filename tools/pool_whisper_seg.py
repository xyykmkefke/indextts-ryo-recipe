# -*- coding: utf-8 -*-
"""(验证)whisper 整集语义断句 + 用【时间重叠】为凉 anchor 找完整句边界。
之前纯文本匹配会错配; 改为按 anchor 字幕行时间 [a,b] 与 whisper 段时间的重叠取最大,
这样 anchor 所在的那句 whisper segment(完整语义句, 解决字幕拆行)即完整句边界。
缓存 whisper_seg.tsv, 有则复用不重转录。
用法(.venv): python pool_whisper_seg.py e02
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

def to_sec(t):
    h, m, rest = t.split(":")
    s, ms = rest.replace(",", ".").split(".")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000

def load_ja(ep):
    d = {}
    for row in open(f"{ROOT}/work/align/{ep}_ja.tsv", encoding="utf-8"):
        p = row.rstrip("\n").split("\t")
        if p and p[0].isdigit():
            d[int(p[0])] = (to_sec(p[1]), to_sec(p[2]), p[3])
    return d

def load_align(ep):
    out = []
    for row in csv.DictReader(open(f"{ROOT}/work/align/{ep}_alignment.tsv", encoding="utf-8"), delimiter="\t"):
        if row["confidence"] in ("high", "med") and row["ja_line_no"] not in ("", "0"):
            out.append((int(row["en_index"]), int(row["ja_line_no"]), row["confidence"], row["ja_text"]))
    return out

ep_tv = sys.argv[1]
ep_al = "ep" + ep_tv[1:]
outdir = f"{ROOT}/work/pool_{ep_tv}"; os.makedirs(outdir, exist_ok=True)
segfile = f"{outdir}/whisper_seg.tsv"

if os.path.exists(segfile):
    seglist = []
    for row in csv.DictReader(open(segfile, encoding="utf-8-sig"), delimiter="\t"):
        seglist.append((float(row["start"]), float(row["end"]), row["text"]))
    print(f"[{ep_tv}] 复用 whisper_seg.tsv ({len(seglist)} 段)")
else:
    model = WhisperModel(os.environ.get("WHISPER_MODEL", "medium"), device="cuda", compute_type="float16")
    voc = glob.glob(f"{ROOT}/work/tv_{ep_tv}/roformer_out/*mel_band_roformer*.wav")[0]
    segs, info = model.transcribe(voc, language="ja", vad_filter=True, beam_size=5, word_timestamps=False)
    seglist = [(round(s.start, 2), round(s.end, 2), s.text.strip()) for s in segs]
    with open(segfile, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow(["start", "end", "text"])
        for s in seglist:
            w.writerow(s)
    print(f"[{ep_tv}] whisper 断句 {len(seglist)} 段 -> whisper_seg.tsv")

ja = load_ja(ep_al); aligns = load_align(ep_al)
def ov(s, a, b):
    return max(0.0, min(b, s[1]) - max(a, s[0]))
print("=== 时间匹配预览: anchor行[a-b] -> 完整句 seg ===")
for en, ln, conf, ja_text in aligns:
    a, b = ja[ln][0], ja[ln][1]
    best = max(seglist, key=lambda s: ov(s, a, b))
    o = ov(best, a, b)
    tag = "" if o > 0 else "  !!无重叠"
    print(f"L{ln} 行[{a:.1f}-{b:.1f}] -> seg[{best[0]}-{best[1]}]({best[1]-best[0]:.1f}s) 重叠{o:.1f}s | 「{best[2][:32]}」{tag}")