# -*- coding: utf-8 -*-
"""corpus.py · 素材入库桥（M2 后半）：tools/pipeline.py 产物 → voice-ryo corpus/。

数据流：
  工坊 work/slices/<stem>/{*.wav, segments.csv, qc.csv, pitch.csv}
  工坊 work/asr/<slice名>.jsonl            （faster-whisper 转写，逐段）
      │
      ▼  本脚本（P1 口径收敛后 pipeline 为权威实现，48k/24bit 母带）
  voice-ryo/corpus/slices/<char>_<tag>_<idx>.wav   通过者（SOURCES §6 命名）
  voice-ryo/corpus/rejected/<理由码>/...           不合格者（不删，SOURCES §3.5）
  voice-ryo/corpus/candidates.tsv                  全量台账（qc/f0/文本/来源）
  voice-ryo/corpus/manifest.tsv                    asr-pub 契约：音频路径\t文本

规则（SOURCES §3.2/§3.4）：
  - 通用门槛已由 pipeline qc 判定：PASS 直进；仅 LEAD/TAIL 的 WARN 也进；
    其余 FAIL 归 rejected/<首个 code 映射后的理由码>
  - 时长窗 3–10 s（corpus.yaml slice），窗外标 out_window（进 rejected/too_short 等）
  - 无 ASR 文本的切片归 rejected/no_text（无法进训练集）
  - 同句去重：hash(规范化文本)，先到先得（5.1 总集篇先入库，TV 后到自动去重，
    符合「优先 5.1 版本」）
  - 剧场版总集篇与 TV 重复计数由此自然避免（SOURCES §3.3）

用法（哪个 venv 都行，只用标准库）：
  python src/corpus.py [--work 工坊根] [--force]
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store as S  # noqa: E402

ROOT = S.ROOT
FORGE = ROOT.parent                      # 角色语音工坊/
WORK = FORGE / "work"
CORPUS = ROOT / "corpus"
CAND_TSV = CORPUS / "candidates.tsv"
MANIFEST_TSV = CORPUS / "manifest.tsv"

CHAR = "ryo"

# pipeline QC 码 → SOURCES §3.5 剔除理由码
CODE_MAP = {
    "CLIP": "clipped", "LOWSNR": "bgm", "DC": "bgm", "SILENT": "bgm",
    "SHORT": "too_short", "LEAD": "lead", "TAIL": "tail", "EMPTY": "too_short",
}
_PUNCT = re.compile(r"[\s。、，．,.！？!?…「」『』（）()【】\[\]・～~]+")


def norm_text(s: str) -> str:
    return _PUNCT.sub("", s or "")


def tag_of(stem: str) -> str:
    """stem → 短标签（SOURCES §6 命名 {char}_{ep}_{idx:03d} 的 ep 段）。"""
    m = re.search(r"S01E(\d+)", stem)
    if m:
        return f"e{int(m.group(1)):02d}"
    m = re.search(r"Recap\s*Part\s*(\d+)", stem, re.I)
    if m:
        return f"recap{m.group(1)}"
    m = re.search(r"(NCOP|NCED\d*)", stem, re.I)
    if m:
        return m.group(1).lower()
    return re.sub(r"[^0-9a-z]+", "", stem.lower())[:8] or "x"


def read_csv(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def asr_text(slice_name: str) -> tuple[str, float | None]:
    """读 work/asr/<slice>.jsonl → 拼接文本、平均 logprob。"""
    p = WORK / "asr" / (slice_name + ".jsonl")
    if not p.is_file():
        return "", None
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        return "", None
    text = "".join(r.get("text", "") for r in rows).strip()
    lp = [r.get("logprob") for r in rows if r.get("logprob") is not None]
    return text, (sum(lp) / len(lp) if lp else None)


def subs_map(stem: str) -> dict[str, dict]:
    """读 work/slices/<stem>/subs.csv → {slice: 行}（外部日字对齐产物，PROJECT §11：字幕优先）。"""
    p = WORK / "slices" / stem / "subs.csv"
    if not p.is_file():
        return {}
    return {r["file"]: r for r in _read_tsv(p)}


def turn_map(stem: str) -> dict[str, float | None]:
    """读 work/slices/<stem>/turn.csv → {slice: turn_sim}（None=两半语音不足无法判定）。"""
    p = WORK / "slices" / stem / "turn.csv"
    if not p.is_file():
        return {}
    out: dict[str, float | None] = {}
    for r in _read_tsv(p):
        out[r["file"]] = float(r["turn_sim"]) if r.get("turn_sim") else None
    return out


def _read_tsv(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(WORK))
    ap.add_argument("--force", action="store_true", help="重新入库（覆盖重名）")
    a = ap.parse_args()
    work = Path(a.work)

    slice_dirs = sorted(d for d in glob.glob(str(work / "slices" / "*")) if os.path.isdir(d))
    if not slice_dirs:
        print(f"[FAIL] 没有切片目录：{work / 'slices'}")
        return 1
    (CORPUS / "slices").mkdir(parents=True, exist_ok=True)

    seen_text: dict[str, str] = {}      # 规范化文本 → 已占用的输出名
    if CAND_TSV.is_file() and not a.force:
        for r in read_csv(CAND_TSV):
            if r.get("text_norm"):
                seen_text[r["text_norm"]] = r["file"]

    cand_fields = ["file", "src_tag", "src_stem", "slice", "start", "end", "dur",
                   "qc", "qc_codes", "f0_med", "f0_std", "cluster", "logprob",
                   "text", "text_norm", "text_src", "turn_sim", "note"]
    cands: list[dict] = []
    n_pass = n_rej = n_dup = n_notxt = 0
    counters: dict[str, int] = {}

    for d in slice_dirs:
        stem = os.path.basename(d)
        tag = tag_of(stem)
        segs = {r["file"]: r for r in read_csv(Path(d) / "segments.csv")}
        qcs = {r["file"]: r for r in read_csv(Path(d) / "qc.csv")} \
            if (Path(d) / "qc.csv").is_file() else {}
        pitchs = {r["file"]: r for r in read_csv(Path(d) / "pitch.csv")} \
            if (Path(d) / "pitch.csv").is_file() else {}
        subs = subs_map(stem)
        turns = turn_map(stem)

        for name in sorted(segs):
            seg, qc = segs[name], qcs.get(name, {})
            src = Path(d) / name
            if not src.is_file():
                continue
            dur = float(seg.get("dur") or 0)
            verdict = qc.get("verdict", "?")
            codes = (qc.get("codes") or "").split("|") if qc.get("codes") else []
            asr_t, logprob = asr_text(Path(name).stem)
            subrow = subs.get(name, {})
            # 字幕优先（PROJECT §11 2026-12-06）：有字幕命中用 sub_text，ASR 兑底
            # 同时剥掉 ASS 带入的双向控制符（U+200E/200F/202A-202E/2066-2069），
            # 否则会进训练文本（实测 recap 切片文本中混入）
            text = re.sub(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]", "",
                          (subrow.get("sub_text") or "")).strip() or asr_t
            text_src = "subs" if subrow.get("sub_text") else ("asr" if asr_t else "")
            tsim = turns.get(name)
            pit = pitchs.get(name, {})

            # 判定顺序：文本 → 时长窗 → QC → 去重
            if not text:
                reason, note = "no_text", "无字幕/ASR 文本"
            elif dur < 3.0 or dur > 10.0:
                reason, note = "too_short" if dur < 3.0 else "out_window", f"时长 {dur:.1f}s"
            elif verdict == "PASS" or (verdict == "WARN" and set(codes) <= {"LEAD", "TAIL"}):
                reason, note = None, "PASS" if verdict == "PASS" else "WARN(lead/tail)"
            else:
                key = next((c for c in codes if c in CODE_MAP), "off_character")
                reason, note = CODE_MAP.get(key, key.lower()), (verdict + "|" + "|".join(codes))

            if reason is None and tsim is not None and tsim < 0.5:
                # 多说话人切片不得进训练集（宁源勿溢）；对话型切片归档留作情绪参考
                reason, note = "multi_spk", f"turn_sim {tsim:.2f} 疑似多说话人"

            tn = norm_text(text)
            if reason is None and tn and tn in seen_text:
                reason, note = "duplicate", f"同句已入库 {seen_text[tn]}"
                n_dup += 1
            if tn:
                seen_text.setdefault(tn, "")

            if reason:
                n_rej += 1
                counters[reason] = counters.get(reason, 0) + 1
                if reason in ("no_text", "duplicate", "out_window"):
                    continue          # 不搬文件，只记台账（去重/窗外属统计口径）
                dst_dir = CORPUS / "rejected" / reason
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / f"{tag}_{src.name}"
                if not dst.is_file() or a.force:
                    shutil.copy2(src, dst)
                cands.append({"file": str(dst.relative_to(ROOT)), "src_tag": tag,
                              "src_stem": stem, "slice": name,
                              "start": seg.get("start"), "end": seg.get("end"),
                              "dur": round(dur, 2), "qc": verdict,
                              "qc_codes": "|".join(codes), "f0_med": pit.get("f0_med", ""),
                              "f0_std": pit.get("f0_std", ""), "cluster": pit.get("cluster", ""),
                              "logprob": logprob, "text": text, "text_norm": tn,
                              "text_src": text_src,
                              "turn_sim": round(tsim, 3) if tsim is not None else "",
                              "note": note})
                continue

            counters["pass"] = counters.get("pass", 0) + 1
            n_pass += 1
            idx = counters["pass"]
            out = CORPUS / "slices" / f"{CHAR}_{tag}_{idx:03d}.wav"
            if out.is_file() and not a.force:
                continue
            shutil.copy2(src, out)
            if tn:
                seen_text[tn] = out.name
            cands.append({"file": str(out.relative_to(ROOT)), "src_tag": tag,
                          "src_stem": stem, "slice": name,
                          "start": seg.get("start"), "end": seg.get("end"),
                          "dur": round(dur, 2), "qc": verdict,
                          "qc_codes": "|".join(codes), "f0_med": pit.get("f0_med", ""),
                          "f0_std": pit.get("f0_std", ""), "cluster": pit.get("cluster", ""),
                          "logprob": logprob, "text": text, "text_norm": tn,
                          "text_src": text_src,
                          "turn_sim": round(tsim, 3) if tsim is not None else "",
                          "note": note})
        print(f"  {tag}: {len(segs)} 切片处理完")

    # 台账 + manifest（asr-pub 契约：路径\t文本；只收 pass 的）
    with open(CAND_TSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cand_fields, delimiter="\t")
        w.writeheader()
        w.writerows(cands)
    with open(MANIFEST_TSV, "w", encoding="utf-8") as f:
        for r in cands:
            if r["note"] in ("PASS", "WARN(lead/tail)") and r["text"]:
                f.write(f"{r['file']}\t{r['text']}\n")

    print(f"\n入库完成：通过 {n_pass}，拒收 {n_rej}（{counters}），同句去重 {n_dup}")
    print(f"  台账   {CAND_TSV}")
    print(f"  manifest {MANIFEST_TSV}（训练契约：路径\\t文本）")
    print("  下一步：按 pitch cluster + 人工盲听挑凉 → prompts/ 与 corpus 定稿")
    return 0


if __name__ == "__main__":
    sys.exit(main())
