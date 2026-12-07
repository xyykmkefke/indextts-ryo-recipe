# -*- coding: utf-8 -*-
"""扩池 quote 数据「文本-音频对齐」清洗（v2 崩坏根因修复）。

背景：quote 的 sub_text 是模糊匹配到的「半条字幕行」，音频实际是完整句甚至夹带他人插话，
      文本↔音频不对齐 → 训练学到噪声映射 → 生成崩坏。本脚本逐条 ASR 校验后清洗：
  - CER<=0.3           → 保留，用原 sub_text（文本音频基本一致）
  - 文本是音频子串(音频更长,同人延续) → 保留，用 ASR 文本补全（对齐）
  - 含他人插话('えっ'等) 或 严重错配 → 剔除

用法（.venv 需 faster-whisper；系统 python 无 soundfile 但本脚本只用标准库+subprocess）：
  ./.venv/Scripts/python.exe tools/ryo_clean_quotes.py            # dry-run 报告
  ./.venv/Scripts/python.exe tools/ryo_clean_quotes.py --apply    # 落库
"""
import csv
import json
import re
import shutil
import subprocess
import sys

ROOT = "<RYO_ROOT>"
RYO = ROOT + "/voice-ryo"
CONFDIR = RYO + "/corpus/ryo_confirmed"
CONF = CONFDIR + "/confirmed.tsv"
ASR = RYO + "/src/asr_worker.py"
AL = RYO + "/train/m3/audio_list.tsv"
MANIFEST = RYO + "/corpus/ryo_train_v0/manifest.tsv"
FIELDS = ["idx", "file", "verdict", "dur", "sim", "src_tag", "slice", "orig_dur", "text", "clip"]
# 明显属于「他人回应」的短感叹（凉说话语境里的抢话/应答），出现即判可疑
OTHER = ["えっ", "え？", "うん？", "へえ"]


def norm(s):
    return re.sub(r"[\s\W_]+", "", s or "", flags=re.UNICODE)


def cer(ref, hyp):
    ref, hyp = norm(ref), norm(hyp)
    if not ref:
        return 1.0
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, hc in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[-1] / len(ref)


def main():
    apply = "--apply" in sys.argv
    rows = list(csv.DictReader(open(CONF, encoding="utf-8"), delimiter="\t"))
    orig = [r for r in rows if r.get("verdict") != "quote_pass"]
    quotes = [r for r in rows if r.get("verdict") == "quote_pass"]
    wavs = [CONFDIR + "/" + r["file"] for r in quotes]
    print(f"原确认集 {len(orig)} 条，quote {len(quotes)} 条；ASR 校验中...")

    res = subprocess.run([sys.executable, ASR] + wavs, capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    asr = []
    for line in res.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                asr.append(json.loads(line).get("text", ""))
            except Exception:  # noqa: BLE001
                pass
    if len(asr) != len(quotes):
        print(f"[WARN] asr 返回 {len(asr)} != {len(quotes)}，按序补齐")
        asr = (asr + [""] * len(quotes))[:len(quotes)]

    keep, drop = [], []
    for r, a in zip(quotes, asr):
        sub = r["text"]
        c = cer(sub, a)
        has_other = any(w in (a or "") for w in OTHER)
        # 严格模式：只保留文本-音频严格一致(CER<=0.3)的，其余一律剔除，杜绝噪声映射导致重蹈覆辙
        if has_other:
            drop.append((r, c, a, "含他人插话"))
        elif c <= 0.3:
            keep.append((r, sub, c, "ok"))
        else:
            drop.append((r, c, a, "错配/音频超出文本"))

    print(f"\n保留 {len(keep)} / 剔除 {len(drop)}  (共 {len(quotes)})")
    print("\n--- 剔除 ---")
    for r, c, a, why in drop:
        print(f"  {r['file']} cer={c:.2f} {why}\n     sub={r['text']} | asr={a[:34]}")
    print("\n--- 保留中用过 ASR 补全的 ---")
    for r, t, c, why in keep:
        if why != "ok":
            print(f"  {r['file']} cer={c:.2f} -> {t[:40]}")

    if not apply:
        print("\n[dry-run] 未写文件。确认后加 --apply 落库。")
        return 0

    # ---- apply ----
    shutil.copyfile(CONF, CONFDIR + "/confirmed.round5_raw.tsv")
    new_conf = list(orig)
    for i, (r, t, c, why) in enumerate(keep, 1):
        nr = dict(r)
        nr["text"] = t
        nr["idx"] = str(900 + i)
        new_conf.append(nr)
    with open(CONF, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, delimiter="\t")
        w.writeheader()
        for r in new_conf:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    with open(AL, "w", encoding="utf-8") as f:
        for r in new_conf:
            f.write(f"{CONFDIR}/{r['file']}\t{r['text']}\n")
    with open(MANIFEST, "w", encoding="utf-8") as f:
        for r in new_conf:
            f.write(f"{r['file']}\t{r['text']}\n")
    dur = sum(float(r["dur"]) for r in new_conf) / 60
    print(f"\n[APPLY] 清洗后 confirmed = {len(new_conf)} 条（原 {len(orig)} + 保留 {len(keep)}），{dur:.2f} min")
    print("[APPLY] confirmed.round5_raw.tsv 已备份；audio_list/manifest 已重生")
    return 0


if __name__ == "__main__":
    sys.exit(main())