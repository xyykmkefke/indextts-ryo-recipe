# -*- coding: utf-8 -*-
"""ryo_apply_verdicts.py · 应用第二轮盲听裁定 → 凉确认集（训练池种子）。

输入 corpus/ryo_round2/{round2.tsv, verdicts.tsv}（idx = ryo_ranked.tsv 的
sim 降序位次）。裁定语义（用户约定：未点名 = 是凉）：
  reject      整条不要（含混杂/杂音/交错）
  tail        末句不是凉 → 按字幕句界去尾（保留 1..n-1 句）
  drop_head   开头不是凉 → 从第 2 句起保留
  keep_first  后半不是凉 → 保留时间前半（按句界最近分割）
  keep_latter 前半不是凉 → 保留时间后半
  head_only   只有开头是凉 → 只留第 1 句
  middle_only 只有中间是凉 → 留 2..n-1 句
句界来自 ACG srt（TV）/ Kitauji ass（总集篇），无字幕行时按时长比例兜底。
输出 corpus/ryo_confirmed/（wav + confirmed.tsv）。

用法：python tools/ryo_apply_verdicts.py
"""
from __future__ import annotations

import csv
import re as _re
import shutil
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
RYO = ROOT / "voice-ryo"
WORK = ROOT / "work"
R2 = RYO / "corpus" / "ryo_round2"
CONF = RYO / "corpus" / "ryo_confirmed"
PAD_END, PAD_START = 0.15, 0.15  # 0.3s 实测会带进被丢句的起音（字幕行≠句，语气词常见）

sys.path.insert(0, str(ROOT / "tools"))
from ryo_anchors import matched_sub_lines  # noqa: E402


def cut_lines(sr: int, lines: list, dur: float) -> tuple:
    """按保留句集合返回 (a_s, b_s) 秒区间；lines 为相对切片的秒（已减 cstart）。"""
    a = max(0.0, lines[0][0] - PAD_START)
    b = min(dur, lines[-1][1] + PAD_END)
    return a, b


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--round-dir", default="corpus/ryo_round2",
                    help="裁定目录（verdicts.tsv + 盲听清单 tsv）")
    ap.add_argument("--ranked", default="corpus/ryo_ranked.tsv",
                    help="本轮盲听清单 idx 所对应的排序文件")
    ap.add_argument("--merge", action="store_true",
                    help="合并模式：保留 confirmed.tsv 旧条目，追加新确认")
    ap.add_argument("--rebuild", action="store_true",
                    help="重建已入条目的 wav（参数变更后用，如 PAD 调整）；配合 --merge 用")
    a = ap.parse_args()
    R2 = RYO / a.round_dir
    round_tag = R2.name.replace("ryo_", "")
    CONF.mkdir(parents=True, exist_ok=True)
    ranked = list(csv.DictReader(open(RYO / a.ranked, encoding="utf-8"), delimiter="\t"))
    verdicts = {int(r["idx"]): r["verdict"]
                for r in csv.DictReader(open(R2 / "verdicts.tsv", encoding="utf-8"),
                                        delimiter="\t")}
    listing = [p for p in R2.glob("*.tsv") if p.name != "verdicts.tsv"][0]
    r2_n = sum(1 for _ in open(listing, encoding="utf-8")) - 1
    prev = []
    if a.merge and (CONF / "confirmed.tsv").is_file():
        prev = list(csv.DictReader(open(CONF / "confirmed.tsv", encoding="utf-8"),
                                   delimiter="\t"))
    # 盲听清单的 idx 经 exclude 过滤后与排序文件行号错位 → 按 slice 名回映射
    listing_rows = list(csv.DictReader(open(listing, encoding="utf-8"), delimiter="\t"))
    idx2slice = {int(r["idx"]): r["slice"] for r in listing_rows}
    verdict_by_slice = {idx2slice[i]: v for i, v in verdicts.items() if i in idx2slice}
    in_scope = set(idx2slice.values())
    # 本轮范围内的旧条目视为被本轮取代（rebuild/重跑时防重复追加）
    prev = [r for r in prev if r["slice"] not in in_scope]
    done_slices = {r["slice"] for r in prev}
    ledger = []
    n_ok = n_rej = n_trim = 0
    seq = len(prev)
    cand_by_slice = {}
    with open(RYO / "corpus" / "candidates.tsv", encoding="utf-8") as f:
        for c in csv.DictReader(f, delimiter="\t"):
            cand_by_slice[c["slice"]] = c
    for lr in listing_rows:
        i = int(lr["idx"])
        sl = lr["slice"]
        v = verdict_by_slice.get(sl)
        if v is None:
            v = "clean"   # 盲听清单内未点名 = 默认是凉（round2 规则；round3 未听行已显式标 pending）
        if v == "pending":
            continue          # 用户尚未听完本轮，不默认 clean
        if sl in done_slices and not a.rebuild:
            continue          # 合并模式：已入过确认集（--rebuild 时重建以应用新参数）
        cand = cand_by_slice.get(sl)
        if cand is None:
            print(f"[SKIP] idx{i}: 当前台账未含 {sl}")
            continue
        r = cand  # ★音频路径/时长/文本以当前台账为准：旧 ranked 文件名已随重建移位
        src = RYO / r["file"]
        y, sr = sf.read(src, dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        dur = len(y) / sr
        lines = matched_sub_lines(r["src_tag"], 0, 1e9)  # 全集句表
        cstart = float(cand["start"])
        rel = [(a - cstart, b - cstart, x) for a, b, x in lines
               if a < cstart + dur - 0.1 and b > cstart + 0.1]
        a_s, b_s = 0.0, dur
        if v in ("keep_all", "clean"):
            pass
        elif v == "reject":
            n_rej += 1
            continue
        elif not rel:
            # 无句界：按比例兜底
            if v == "tail":
                a_s, b_s = 0.0, dur * 0.8
            elif v == "drop_head":
                a_s, b_s = dur * 0.2, dur
            elif v in ("keep_first",):
                a_s, b_s = 0.0, dur * 0.5
            elif v in ("keep_latter",):
                a_s, b_s = dur * 0.5, dur
            elif v == "head_only":
                a_s, b_s = 0.0, dur * 0.4
            elif v == "middle_only":
                a_s, b_s = dur * 0.3, dur * 0.7
            elif v == "tail_only":
                a_s, b_s = dur * 0.6, dur
            n_trim += 1
            kept = rel
        else:
            n = len(rel)
            kept = None
            if v == "tail" and n >= 2:
                kept = rel[:-1]
            elif v == "drop_head" and n >= 2:
                kept = rel[1:]
            elif v == "keep_first":
                k = max(1, min(n - 1, sum(1 for x in rel if x[1] <= dur / 2)))
                kept = rel[:k]
            elif v == "keep_latter":
                k = max(1, min(n - 1, sum(1 for x in rel if x[1] <= dur / 2)))
                kept = rel[k:]
            elif v == "head_only":
                kept = rel[:1]
            elif v == "tail_only":
                kept = rel[-1:]
            elif v == "middle_only" and n >= 3:
                kept = rel[1:-1]
            else:
                n_rej += 1
                continue
            if not kept:
                n_rej += 1
                continue
            a_s, b_s = cut_lines(sr, kept, dur)
            if not _re.sub(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]|\s", "",
                           "".join(x[2] for x in kept)):
                n_rej += 1      # 保留句全是语气词/控制符，无有效文本不进训练
                continue
            n_trim += 1
        cut = y[int(a_s * sr):int(b_s * sr)]
        if len(cut) < sr * 1.0:  # 裁完 <1s 丢弃
            n_rej += 1
            continue
        name = f"{round_tag}_{i:03d}_{r['src_tag']}.wav"
        sf.write(CONF / name, cut, sr)
        n_ok += 1
        ledger.append({"idx": i, "file": name, "verdict": v or "clean",
                       "dur": round(len(cut) / sr, 2), "sim": lr.get("sim", ""),
                       "src_tag": r["src_tag"], "slice": r["slice"],
                       "orig_dur": r["dur"],
                       "text": _re.sub(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]", "",
                                       " ".join(x[2] for x in (kept if v not in (None, "clean", "keep_all") else rel)))})
    with open(CONF / "confirmed.tsv", "w", encoding="utf-8", newline="") as f:
        allrows = prev + ledger
        if not allrows:
            print(f"[DBG] n_ok={n_ok} n_rej={n_rej} n_trim={n_trim} ranked={len(ranked)} "
                  f"verdicts={len(verdicts)}")
            return 1
        w = csv.DictWriter(f, fieldnames=list(allrows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(allrows)
    total = sum(float(x["dur"]) for x in allrows)
    print(f"确认集：本轮新增 {n_ok}（裁剪 {n_trim}），本轮剔除 {n_rej}；"
          f"累计 {len(allrows)} 条 / {total/60:.1f} min -> {CONF}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
