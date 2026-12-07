# -*- coding: utf-8 -*-
"""ryo_apply_clip_verdicts.py · 按 clips 编号应用终审修正（第三轮人工精修）。

编号 = clips/ 目录的 NNN（与 review_passed.wav 顺序一致，保持稳定不复位）。
动作：del=整条删除；drop_tail=去尾；drop_head=去头；drop_head_tail=去头去尾。
裁剪一律从【原始切片】按字幕行界重切（不在已裁剪 wav 上二次裁，避免累计损失），
保留句无有效文本则整条剔除。

用法：python tools/ryo_apply_clip_verdicts.py
"""
from __future__ import annotations

import csv
import re as _re
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
RYO = ROOT / "voice-ryo"
CONF = RYO / "corpus" / "ryo_confirmed"
PAD_S, PAD_E = 0.15, 0.15

SPEC = {1: "del", 6: "del", 7: "del", 22: "del", 33: "del", 50: "del",
        26: "drop_tail", 36: "drop_tail", 41: "drop_tail", 46: "drop_tail",
        48: "drop_tail", 31: "drop_head_tail"}


def sub_lines(tag: str) -> list:
    sys.path.insert(0, str(ROOT / "tools"))
    from ryo_anchors import matched_sub_lines
    return matched_sub_lines(tag, 0, 1e9)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rows = list(csv.DictReader(open(CONF / "confirmed.tsv", encoding="utf-8"),
                               delimiter="\t"))
    order = [f"e{i:02d}" for i in range(1, 13)]
    def key(r):
        for k, v in [(k, i) for i, k in enumerate(order, 1)]:
            if f"_{k}_" in r["file"] or r["file"].endswith(f"_{k}.wav"):
                return (0, v, r["file"])
        return (1, 0, r["file"])
    rows.sort(key=key)
    for no, r in enumerate(rows, 1):
        r["clip"] = str(no)

    # 当前 candidates（原始切片路径/起点）
    cand_by_slice = {}
    with open(RYO / "corpus" / "candidates.tsv", encoding="utf-8") as f:
        for c in csv.DictReader(f, delimiter="\t"):
            cand_by_slice[c["slice"]] = c

    out_rows, n_del, n_cut = [], 0, 0
    for r in rows:
        no = int(r["clip"])
        act = SPEC.get(no)
        if act is None:
            out_rows.append(r)
            continue
        cand = cand_by_slice.get(r["slice"])
        if cand is None:
            print(f"[SKIP] clip{no}: 台账缺 {r['slice']}")
            out_rows.append(r)
            continue
        if act == "del":
            n_del += 1
            (CONF / r["file"]).unlink(missing_ok=True)
            print(f"[DEL] clip{no:<3} {r['text'][:36]}")
            continue
        # 裁剪：原始切片 → 原裁定 kept → 新动作
        y, sr = sf.read(RYO / cand["file"], dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        odur = len(y) / sr
        cstart = float(cand["start"])
        lines = sub_lines(r["src_tag"])
        rel = [(a - cstart, b - cstart, x) for a, b, x in lines
               if a < cstart + odur - 0.1 and b > cstart + 0.1]
        # 原裁定 kept（重放 apply 逻辑）
        v = r["verdict"]
        if v in ("clean", "keep_all"):
            kept = rel
        elif v == "tail":
            kept = rel[:-1]
        elif v == "drop_head":
            kept = rel[1:]
        elif v == "keep_first":
            k = max(1, min(len(rel) - 1, sum(1 for x in rel if x[1] <= odur / 2)))
            kept = rel[:k]
        elif v == "keep_latter":
            k = max(1, min(len(rel) - 1, sum(1 for x in rel if x[1] <= odur / 2)))
            kept = rel[k:]
        elif v == "head_only":
            kept = rel[:1]
        elif v == "tail_only":
            kept = rel[-1:]
        elif v == "middle_only":
            kept = rel[1:-1]
        else:
            kept = rel
        # 新动作
        if act == "drop_tail":
            kept = kept[:-1]
        elif act == "drop_head":
            kept = kept[1:]
        elif act == "drop_head_tail":
            kept = kept[1:-1]
        if not kept:
            n_del += 1
            (CONF / r["file"]).unlink(missing_ok=True)
            print(f"[DEL] clip{no:<3} 裁剪后无保留句")
            continue
        text = _re.sub(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]", "",
                       " ".join(x[2] for x in kept)).strip()
        if not _re.sub(r"[\s。、，．,.！？!?…「」『』（）()【】\[\]・～~]+", "", text):
            n_del += 1
            (CONF / r["file"]).unlink(missing_ok=True)
            print(f"[DEL] clip{no:<3} 保留句无有效文本")
            continue
        a = max(0.0, kept[0][0] - PAD_S)
        b = min(odur, kept[-1][1] + PAD_E)
        cut = y[int(a * sr):int(b * sr)]
        if len(cut) < sr:
            n_del += 1
            (CONF / r["file"]).unlink(missing_ok=True)
            print(f"[DEL] clip{no:<3} 裁后 <1s")
            continue
        sf.write(CONF / r["file"], cut, sr)
        r["dur"] = round(len(cut) / sr, 2)
        r["text"] = text
        r["verdict"] = f"{v}+{act}" if not v.startswith(v + "+") else r["verdict"]
        n_cut += 1
        print(f"[CUT] clip{no:<3} {odur:.2f}->{r['dur']}s  {text[:40]}")
        out_rows.append(r)

    with open(CONF / "confirmed.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(out_rows)
    total = sum(float(r["dur"]) for r in out_rows)
    print(f"完成：整删 {n_del}，精修 {n_cut}，剩余 {len(out_rows)} 条 / {total/60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
