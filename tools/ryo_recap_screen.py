# -*- coding: utf-8 -*-
"""ryo_recap_screen.py · recap 候选五道筛选流水线（纯筛选，绝不训练）。

从 voice-ryo/corpus/candidates.tsv 中取 recap PASS『像凉』起始候选集，叠加五道筛选：
  1) 音质    : librosa 谱平坦度 flat<=0.049 且 HNR>=2.2（复用 ryo_audio_quality.feats/hnr_autocorr）
  2) 归属    : 『台词表 ∪ 声纹』并集（满足其一即通过）
               - 台词表命中：候选 text 对 ryo_quote_match.QUOTES（按 1-12 话约 86 句凉台词）
                 展平后用其 norm() 做 difflib.SequenceMatcher 取最佳句，ratio >= 0.6 视为命中
               - 声纹命中：CAMPPlus 嵌入对 8 条锚点取 max-cos >= 0.75（复用 score.SpkEmbedder）
               并标注 ownership_source = quote / spk / both
  3) 单人    : turn_sim >= 0.5（空值按 unknown 处理，不通过并在 reasons 注明）
  4) 文本对齐: 工坊 .venv 的 asr_worker 转写，与 text 的 CER <= 0.3（复用 ryo_clean_quotes.cer）
  5) 去重    : 12 字滚动子串重叠，对 36 条确认集 text 及本批内部去重（复用 ryo_dedupe_sfx.overlap）
五道全通过 → final；把 final 的 wav 复制到 voice-ryo/corpus/ryo_recap_clean/。

运行（必须用 index-tts venv，含 librosa/torch/campplus；ASR 子进程自动切工坊 .venv）：
  "<INDEX_TTS_ROOT>/.venv/Scripts/python.exe" tools/ryo_recap_screen.py
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"<RYO_ROOT>")
RYO = ROOT / "voice-ryo"
CAND = RYO / "corpus" / "candidates.tsv"
CONFDIR = RYO / "corpus" / "ryo_confirmed"
CONF = CONFDIR / "confirmed.tsv"
ANCHDIR = RYO / "corpus" / "anchors" / "ryo"
OUTTSV = RYO / "out" / "recap_screen.tsv"
CLEANDIR = RYO / "corpus" / "ryo_recap_clean"
ASR_WORKER = RYO / "src" / "asr_worker.py"
FORGE_PY = ROOT / ".venv" / "Scripts" / "python.exe"

# ---- 关卡阈值 ----
FLAT_MAX = 0.049   # 谱平坦度上限（越低越干净）
HNR_MIN = 2.2      # 谐噪比下限（dB，越高越不沙哑）
SPK_MIN = 0.75     # 与锚点最大余弦（声纹归属）
QUOTE_RATIO_MIN = 0.6  # 台词表文本模糊匹配 ratio 下限（台词表归属）
TURN_MIN = 0.5     # 单人 turn_sim 下限
CER_MAX = 0.3      # 文本对齐字符错误率上限

# ---- 起始候选集条件（与任务定义一致）----
F0_LO, F0_HI = 120.0, 260.0
TEXT_MINLEN = 6
EXCLUDE_TEXT = "喜多郁代"

# ---- 文本归一化 / CER（复用 ryo_clean_quotes.cer 口径）----
_CER_PUNCT = re.compile(r"[\s\W_]+", flags=re.UNICODE)


def norm_cer(s: str) -> str:
    return _CER_PUNCT.sub("", s or "")


def cer(ref: str, hyp: str) -> float:
    r, h = norm_cer(ref), norm_cer(hyp)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hc in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[-1] / len(r)


# ---- 去重（复用 ryo_dedupe_sfx.norm/overlap）----
_DEDUP_PUNCT = re.compile(r"[\s。、，．,.！？!?…「」『』（）()【】\[\]・～~♪]+")


def norm_dup(s: str) -> str:
    return _DEDUP_PUNCT.sub("", s or "")


def overlap(a: str, b: str, n: int = 12) -> bool:
    if len(a) < n or len(b) < n:
        return a in b or b in a
    return any(a[i:i + n] in b for i in range(len(a) - n + 1)) or \
        any(b[i:i + n] in a for i in range(len(b) - n + 1))


def _f(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def build_start_set() -> list[dict]:
    rows = list(csv.DictReader(open(CAND, encoding="utf-8"), delimiter="\t"))
    sel = []
    for r in rows:
        if "recap" not in (r.get("src_tag") or ""):
            continue
        if "PASS" not in (r.get("note") or ""):
            continue
        f0 = _f(r.get("f0_med"))
        if f0 is None or not (F0_LO < f0 < F0_HI):
            continue
        text = r.get("text") or ""
        if EXCLUDE_TEXT in text or len(text) < TEXT_MINLEN:
            continue
        sel.append(r)
    return sel


def baseline() -> dict:
    """从确认集 verdict!='quote_pass' 的 36 条重算 flat p75 与 hnr p25 作为参考基准。"""
    import ryo_audio_quality as AQ  # 复用 feats()/hnr_autocorr()
    import numpy as np

    rows = list(csv.DictReader(open(CONF, encoding="utf-8"), delimiter="\t"))
    conf = [r for r in rows if r.get("verdict") != "quote_pass"]
    flats, hnrs = [], []
    for r in conf:
        p = CONFDIR / r["file"]
        if not p.is_file():
            continue
        f = AQ.feats(str(p))
        if not f:
            continue
        flats.append(f["flat"])
        hnrs.append(f["hnr"])
    base = {
        "n": len(flats),
        "flat_p75": float(np.percentile(flats, 75)) if flats else float("nan"),
        "hnr_p25": float(np.percentile(hnrs, 25)) if hnrs else float("nan"),
    }
    print(f"[基准] 确认集 {base['n']} 条重算：flat p75={base['flat_p75']:.5f} "
          f"(阈值 {FLAT_MAX}) | hnr p25={base['hnr_p25']:.3f} (阈值 {HNR_MIN})")
    return base


def audio_feats(wavs: list[str]) -> dict[str, dict | None]:
    import ryo_audio_quality as AQ
    out = {}
    for i, w in enumerate(wavs, 1):
        f = AQ.feats(w)
        out[w] = f
        if i % 20 == 0:
            print(f"  音质 {i}/{len(wavs)} ...")
    return out


def build_quote_table() -> tuple[list[tuple[int, str, str]], object]:
    """展平 ryo_quote_match.QUOTES 为 [(ep, quote, norm(quote))]，并返回其 norm()。"""
    import ryo_quote_match as QM
    table: list[tuple[int, str, str]] = []
    for ep, quotes in QM.QUOTES.items():
        for q in quotes:
            table.append((int(ep), q, QM.norm(q)))
    print(f"  台词表展平 {len(table)} 句（{len(QM.QUOTES)} 话）")
    return table, QM.norm


def quote_match_all(texts: list[str], table: list[tuple[int, str, str]],
                    qnorm) -> list[tuple[float, int | None, str]]:
    """对每条 text 求与台词表的最佳 difflib ratio，返回 (ratio, ep, quote)。"""
    out: list[tuple[float, int | None, str]] = []
    for i, t in enumerate(texts, 1):
        tn = qnorm(t)
        best_ratio, best_ep, best_q = 0.0, None, ""
        if tn:
            for ep, q, qn in table:
                if not qn:
                    continue
                r = difflib.SequenceMatcher(None, tn, qn).ratio()
                if r > best_ratio:
                    best_ratio, best_ep, best_q = r, ep, q
        out.append((best_ratio, best_ep, best_q))
        if i % 20 == 0:
            print(f"  台词表匹配 {i}/{len(texts)} ...")
    return out


def spk_sims(wavs: list[str]) -> dict[str, float]:
    sys.path.insert(0, str(RYO / "src"))
    import numpy as np
    import score as SC

    emb = SC.SpkEmbedder()
    anchors = [emb.embed(str(p))[0].cpu().numpy() for p in sorted(ANCHDIR.glob("*.wav"))]
    A = np.stack(anchors)
    print(f"  锚点 {len(A)} 条")
    out = {}
    for i, w in enumerate(wavs, 1):
        v = emb.embed(w)[0].cpu().numpy()
        out[w] = float((A @ v).max())
        if i % 20 == 0:
            print(f"  声纹 {i}/{len(wavs)} ...")
    return out


def asr_texts(wavs: list[str]) -> dict[str, str]:
    if not wavs:
        return {}
    cmd = [str(FORGE_PY), str(ASR_WORKER)] + wavs
    print(f"  ASR 子进程转写 {len(wavs)} 条（工坊 .venv）...")
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if p.returncode != 0:
        print(f"[WARN] ASR 返回码 {p.returncode}: {(p.stderr or '')[-300:]}")
    out = {}
    for line in (p.stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
            out[d["file"]] = d.get("text", "")
        except (json.JSONDecodeError, KeyError):
            continue
    if len(out) != len(wavs):
        print(f"[WARN] ASR 有效行 {len(out)} != {len(wavs)}，缺失按空处理")
    return out


def owner_source(quote_ok: bool, spk_ok: bool) -> str:
    if quote_ok and spk_ok:
        return "both"
    if quote_ok:
        return "quote"
    if spk_ok:
        return "spk"
    return ""


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-copy", action="store_true", help="只出报告，不复制 wav")
    args = ap.parse_args()

    start = build_start_set()
    print(f"起始候选集 {len(start)} 条")

    # 36 条确认集文本（用于去重）
    conf_rows = list(csv.DictReader(open(CONF, encoding="utf-8"), delimiter="\t"))
    conf_texts = [(r["file"], norm_dup(r["text"])) for r in conf_rows
                  if r.get("verdict") != "quote_pass"]

    baseline()

    wavs = [str(RYO / r["file"]) for r in start]
    for r, w in zip(start, wavs):
        if not Path(w).is_file():
            raise SystemExit(f"[FAIL] 候选 wav 缺失：{w}")

    print("== 关卡1 音质 ==")
    afeat = audio_feats(wavs)

    print("== 关卡2 归属：台词表 ∪ 声纹 ==")
    table, qnorm = build_quote_table()
    qmatch = quote_match_all([r.get("text", "") for r in start], table, qnorm)
    sims = spk_sims(wavs)

    print("== 关卡4 ASR 文本对齐 ==")
    asr = asr_texts(wavs)

    # ---- 逐条判定前四关 ----
    results = []
    for r, w, (qratio, qep, qquote) in zip(start, wavs, qmatch):
        f = afeat.get(w)
        flat = f["flat"] if f else None
        hnr = f["hnr"] if f else None
        sim = sims.get(w)
        ts = _f(r.get("turn_sim"))
        hyp = asr.get(w, "")
        c = cer(r.get("text", ""), hyp)

        q_ok = (flat is not None and hnr is not None
                and flat <= FLAT_MAX and hnr >= HNR_MIN)
        quote_ok = qratio >= QUOTE_RATIO_MIN
        spk_ok = sim is not None and sim >= SPK_MIN
        owner_ok = quote_ok or spk_ok
        osrc = owner_source(quote_ok, spk_ok)
        single_known = ts is not None
        single_ok = single_known and ts >= TURN_MIN
        asr_ok = c <= CER_MAX

        reasons = []
        if not q_ok:
            if flat is None:
                reasons.append("quality(音频读取失败)")
            else:
                reasons.append(f"quality(flat={flat:.4f},hnr={hnr:.2f})")
        if not owner_ok:
            sim_s = f"{sim:.3f}" if sim is not None else "无"
            reasons.append(f"owner(quote={qratio:.2f},spk={sim_s})")
        if not single_ok:
            reasons.append("single(unknown:turn_sim空)" if not single_known
                           else f"single(turn_sim={ts:.2f})")
        if not asr_ok:
            reasons.append(f"asr(cer={c:.2f})")

        results.append({
            "row": r, "wav": w, "f0": r.get("f0_med", ""), "dur": r.get("dur", ""),
            "turn_sim": r.get("turn_sim", ""), "spk_sim": sim, "cer": c,
            "flat": flat, "hnr": hnr,
            "quote_ratio": qratio, "matched_ep": qep, "matched_quote": qquote,
            "quote_ok": quote_ok, "spk_ok": spk_ok, "owner_ok": owner_ok,
            "owner_src": osrc,
            "pre_ok": q_ok and owner_ok and single_ok and asr_ok,
            "reasons": reasons,
        })

    # ---- 关卡5 去重（仅对前四关通过者；先到先得，含 36 条确认集）----
    seen = list(conf_texts)  # [(file, norm_text)]
    for x in results:
        if not x["pre_ok"]:
            continue
        tn = norm_dup(x["row"].get("text", ""))
        hit = next(((fn, ct) for fn, ct in seen if overlap(tn, ct)), None)
        if hit:
            x["dup_hit"] = hit[0]
            x["reasons"].append(f"dup(与{hit[0]}重叠)")
        else:
            x["dup_hit"] = None
            seen.append((x["row"]["file"], tn))

    # ---- 汇总 & 写报告 ----
    final = [x for x in results if x["pre_ok"] and x.get("dup_hit") is None]
    grade_pass = {id(x) for x in final}

    OUTTSV.parent.mkdir(parents=True, exist_ok=True)
    cols = ["file", "text", "f0", "dur", "turn_sim", "spk_sim", "quote_ratio",
            "matched_quote", "ownership_source", "cer", "flat", "hnr",
            "grade_pass", "reasons"]
    with open(OUTTSV, "w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp, delimiter="\t")
        w.writerow(cols)
        for x in results:
            gp = "PASS" if id(x) in grade_pass else "FAIL"
            w.writerow([
                x["row"]["file"], x["row"].get("text", ""), x["f0"], x["dur"],
                x["turn_sim"],
                f"{x['spk_sim']:.4f}" if x["spk_sim"] is not None else "",
                f"{x['quote_ratio']:.3f}",
                x["matched_quote"] if x["matched_ep"] is not None and x["quote_ok"] else "",
                x["owner_src"] if x["owner_ok"] else "",
                f"{x['cer']:.3f}",
                f"{x['flat']:.5f}" if x["flat"] is not None else "",
                f"{x['hnr']:.2f}" if x["hnr"] is not None else "",
                gp, "OK" if id(x) in grade_pass else ";".join(x["reasons"]),
            ])

    # ---- 复制 final wav（先清空旧 wav）----
    if not args.no_copy:
        CLEANDIR.mkdir(parents=True, exist_ok=True)
        for old in CLEANDIR.glob("*.wav"):
            old.unlink()
        for x in final:
            shutil.copyfile(x["wav"], CLEANDIR / Path(x["row"]["file"]).name)

    # ---- 关卡统计 ----
    def count(pred):
        return sum(1 for x in results if pred(x))

    n_start = len(results)
    n_q = count(lambda x: x["flat"] is not None and x["flat"] <= FLAT_MAX
                and x["hnr"] >= HNR_MIN)
    n_quote = count(lambda x: x["quote_ok"])
    n_spk = count(lambda x: x["spk_ok"])
    n_owner = count(lambda x: x["owner_ok"])
    n_owner_quote = count(lambda x: x["owner_ok"] and x["quote_ok"] and not x["spk_ok"])
    n_owner_spk = count(lambda x: x["owner_ok"] and x["spk_ok"] and not x["quote_ok"])
    n_owner_both = count(lambda x: x["owner_ok"] and x["quote_ok"] and x["spk_ok"])
    n_single = count(lambda x: _f(x["row"].get("turn_sim")) is not None
                     and _f(x["row"].get("turn_sim")) >= TURN_MIN)
    n_asr = count(lambda x: x["cer"] <= CER_MAX)
    n_pre = count(lambda x: x["pre_ok"])
    n_dup = count(lambda x: x["pre_ok"] and x.get("dup_hit") is not None)
    n_final = len(final)

    print("\n================ 关卡通过统计 ================")
    print(f"起始候选集                         : {n_start}")
    print(f"1) 音质  flat<= {FLAT_MAX} & hnr>= {HNR_MIN} : {n_q}")
    print(f"2) 归属  台词表(ratio>= {QUOTE_RATIO_MIN}) ∪ 声纹(max-cos>= {SPK_MIN}) : {n_owner}")
    print(f"     ├ 仅台词表命中                 : {n_owner_quote}")
    print(f"     ├ 仅声纹命中                   : {n_owner_spk}")
    print(f"     └ 两者皆命中(both)             : {n_owner_both}")
    print(f"     (台词表命中计 {n_quote} / 声纹命中计 {n_spk})")
    print(f"3) 单人  turn_sim>= {TURN_MIN}（空=unknown） : {n_single}")
    print(f"4) 文本  CER<= {CER_MAX}                : {n_asr}")
    print(f"   (前四关全过)                     : {n_pre}")
    print(f"5) 去重  (本批内部+确认集) 末通过      : {n_pre - n_dup}（去重剔除 {n_dup}）")
    print(f"最终 final                         : {n_final}")

    # final 清单（含归属来源）
    src_cn = {"quote": "台词表", "spk": "声纹", "both": "台词表+声纹"}
    print("\n---- final 清单（file | ownership_source | quote_ratio | text）----")
    for x in final:
        print(f"{x['row']['file']}\t{src_cn.get(x['owner_src'], x['owner_src'])}"
              f"(q={x['quote_ratio']:.2f})\t{x['row'].get('text', '')}")
    # final 归属来源分布
    f_quote = sum(1 for x in final if x["owner_src"] == "quote")
    f_spk = sum(1 for x in final if x["owner_src"] == "spk")
    f_both = sum(1 for x in final if x["owner_src"] == "both")
    print(f"\nfinal 归属分布：台词表 {f_quote} / 声纹 {f_spk} / both {f_both}（共 {n_final}）")
    print(f"\n报告：{OUTTSV}")
    if not args.no_copy:
        print(f"clean wav 目录：{CLEANDIR}（{n_final} 个）")
    return 0


if __name__ == "__main__":
    sys.exit(main())