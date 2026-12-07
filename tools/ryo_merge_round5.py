# -*- coding: utf-8 -*-
"""ryo_merge_round5.py · 扩池落库桥接（HANDOVER §4.4 第 2–4 步）。

把 ryo_round5/quote_new.tsv 中经用户终审保留的候选，转换为 ryo_confirmed 批次，
与现有 confirmed.tsv 合并，然后重生训练契约：
  - corpus/ryo_confirmed/confirmed.tsv      （旧 36 条 + 保留 quote，统一列格式）
  - corpus/ryo_confirmed/<q_eXX_XXXX.wav>   （从 ryo_round5/quote_clips 复制）
  - corpus/ryo_train_v0/manifest.tsv        （相对名\\t文本）
  - train/m3/audio_list.tsv                 （绝对路径\\t文本，喂 extract_codec_v25.py）

编号约定：quote_review.wav 的听取顺序 = quote_new.tsv 数据行顺序（1..N）。
  --drop "1,5,9"  表示剔除这几个编号（用户终审报的不合格编号）。
  不加 --apply 时只 dry-run（不写任何正式文件）。

用法：
  python tools/ryo_merge_round5.py                # dry-run，全部保留
  python tools/ryo_merge_round5.py --drop "3,17"  # dry-run，看剔除后规模
  python tools/ryo_merge_round5.py --drop "3,17" --apply   # 真正落库
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RYO = ROOT / "voice-ryo"
CONF = RYO / "corpus" / "ryo_confirmed"
R5 = RYO / "corpus" / "ryo_round5"
CLIPS = R5 / "quote_clips"
TRAIN_V0 = RYO / "corpus" / "ryo_train_v0"
AUDIO_LIST = RYO / "train" / "m3" / "audio_list.tsv"

CONF_FIELDS = ["idx", "file", "verdict", "dur", "sim", "src_tag", "slice",
               "orig_dur", "text", "clip"]
# ASS/PGS 双向控制符（LTR/RTL 隔离与嵌入），会污染训练文本
CTRL = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]")


def clean_text(s: str) -> str:
    """清洗控制符，并把多行 sub_text（' | ' 分隔）压成空格。"""
    s = CTRL.sub("", s or "")
    parts = [p.strip() for p in s.split("|")]
    return " ".join(p for p in parts if p)


def load_confirmed() -> list[dict]:
    return list(csv.DictReader(open(CONF / "confirmed.tsv", encoding="utf-8"),
                               delimiter="\t"))


def load_quotes() -> list[dict]:
    return list(csv.DictReader(open(R5 / "quote_new.tsv", encoding="utf-8"),
                               delimiter="\t"))


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop", default="", help="逗号分隔的 quote_review 编号（1-based）")
    ap.add_argument("--apply", action="store_true", help="真正写文件（默认 dry-run）")
    a = ap.parse_args()

    drop = {int(x) for x in a.drop.replace("，", ",").split(",") if x.strip()}
    conf = load_confirmed()
    quotes = load_quotes()

    # 校验 drop 编号范围
    bad = [n for n in drop if n < 1 or n > len(quotes)]
    if bad:
        print(f"[ERROR] --drop 编号越界: {bad}（有效 1..{len(quotes)}）")
        return 2

    # 现有 idx 取最大，quote 用 900+ 续号避免与盲听位次冲突
    base_idx = 900
    new_conf_rows, kept_quote, dropped_quote = [], [], []
    for i, q in enumerate(quotes, 1):
        if i in drop:
            dropped_quote.append((i, q))
            continue
        text = clean_text(q["sub_text"])
        if len(text.replace(" ", "")) < 2:
            dropped_quote.append((i, q))
            print(f"  [跳过空文本] #{i} {q['file']}")
            continue
        kept_quote.append((i, q))
        new_conf_rows.append({
            "idx": str(base_idx + i),
            "file": q["file"],
            "verdict": "quote_pass",
            "dur": q["dur"],
            "sim": q["ratio"],
            "src_tag": q["ep"],
            "slice": q["file"],
            "orig_dur": q["dur"],
            "text": text,
            "clip": str(i),
        })

    all_rows = conf + new_conf_rows

    # ---- 报告 ----
    old_min = sum(float(r["dur"]) for r in conf) / 60
    new_min = sum(float(r["dur"]) for r in new_conf_rows) / 60
    tot_min = sum(float(r["dur"]) for r in all_rows) / 60
    print("=" * 60)
    print(f"确认集旧条目 : {len(conf)} 条 / {old_min:.2f} min")
    print(f"quote 候选   : 共 {len(quotes)}，保留 {len(kept_quote)}，剔除 {len(dropped_quote)}")
    print(f"quote 保留   : {new_min:.2f} min")
    print(f"合并后总计   : {len(all_rows)} 条 / {tot_min:.2f} min")
    print("=" * 60)
    # 分布
    from collections import Counter
    dist = Counter(r["src_tag"] for r in all_rows)
    print("按集分布:", dict(sorted(dist.items())))
    # 低 ratio 重点核对提醒（§5：ratio<0.6 优先核对）
    low = [(i, q) for (i, q) in kept_quote if float(q["ratio"]) < 0.6]
    if low:
        print(f"\n[提醒] 保留候选中 ratio<0.6 的有 {len(low)} 条（字幕对齐弱，建议重点听）：")
        for i, q in low:
            print(f"  #{i:<2} r={q['ratio']} {q['dur']}s  {clean_text(q['sub_text'])[:34]}")
    if dropped_quote:
        print(f"\n剔除编号: {sorted(i for i, _ in dropped_quote)}")

    if not a.apply:
        print("\n[dry-run] 未写任何文件。确认无误后加 --apply 落库。")
        return 0

    # ---- 落库（--apply）----
    # 1) 备份旧 confirmed.tsv
    backup = CONF / "confirmed.pre_round5.tsv"
    shutil.copyfile(CONF / "confirmed.tsv", backup)
    # 2) 复制保留 quote 的 wav 到 ryo_confirmed/
    copied = 0
    for i, q in kept_quote:
        src = CLIPS / q["file"]
        dst = CONF / q["file"]
        if src.exists() and not dst.exists():
            shutil.copyfile(src, dst)
            copied += 1
    # 3) 写 confirmed.tsv（统一列格式）
    with open(CONF / "confirmed.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CONF_FIELDS, delimiter="\t")
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k, "") for k in CONF_FIELDS})
    # 4) ryo_train_v0/manifest.tsv （相对名\t文本）
    TRAIN_V0.mkdir(exist_ok=True)
    with open(TRAIN_V0 / "manifest.tsv", "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(f"{r['file']}\t{r['text']}\n")
    # 5) train/m3/audio_list.tsv （绝对路径\t文本）
    AUDIO_LIST.parent.mkdir(parents=True, exist_ok=True)
    with open(AUDIO_LIST, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(f"{CONF / r['file']}\t{r['text']}\n")

    print(f"\n[APPLY] 备份 -> {backup.name}")
    print(f"[APPLY] 复制新 wav {copied} 条 -> {CONF}")
    print(f"[APPLY] confirmed.tsv = {len(all_rows)} 条")
    print(f"[APPLY] manifest.tsv / audio_list.tsv 已重生（{len(all_rows)} 条）")
    print("\n下一步（§4.4）：extract_codec_v25 → train_v25_m3 → 换 gpt.pth → 验收")
    return 0


if __name__ == "__main__":
    sys.exit(main())