# -*- coding: utf-8 -*-
"""compile.py · 带标签台本 → plan.json（M1）。

实现 DESIGN §5.1 的计划编译与四步切分（切分参数唯一来源 config/narration.yaml）：
  1. 只在括号深度 0 的句末标点（。！？!?…\\n）切——引号/括号内部不切；
  2. 按字数上限合并（上限 = 语速 × 段时长上界，从 narration.yaml 反算，不手写）；
  3. 仍超长 → 在深度 0 的逗号顿号处再切；
  4. 找不到安全切点 → 整段保留并标 over，进 issues 交人工，禁止静默截断。

标签（DESIGN §5.1 语法）：
  [scene: 社团教室]     场景备注，进 plan 元数据
  [register: neutral]   档位，作用到下一条 register 为止；未定义直接报错
  行尾 [pause:0.4]      覆盖该行停顿（秒）；默认 200ms（narration.yaml）

输出 plan 字段：model_version / script_hash / lines[]（idx, text, register,
pause_after_ms, est_sec, flag）/ issues[]。pause 不进 take 指纹（P5/06 卡死）。

用法：
  python src/compile.py 台本.txt --lang ja -o plans/台本.plan.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import store as S  # noqa: E402  (借 ROOT)

ROOT = S.ROOT
NARRATION = ROOT / "config" / "narration.yaml"
PROFILE = ROOT / "characters" / "ryo" / "profile.yaml"
MODEL_VER = "2.5"

CUT_END = "。！？!?…"
CUT_MID = "，、,"
OPEN_BRA = "「『（(【［["
CLOSE_BRA = "」』）)】］]"

TAG_SCENE = re.compile(r"^\[scene:\s*(.+?)\]\s*$")
TAG_REG = re.compile(r"^\[register:\s*(.+?)\]\s*$")
TAG_PAUSE = re.compile(r"\[pause:\s*([0-9.]+)\]\s*$")


def _yaml(p: Path) -> dict:
    import yaml
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def depth_map(text: str) -> list[int]:
    depth, out = 0, []
    for ch in text:
        if ch in OPEN_BRA:
            depth += 1
        elif ch in CLOSE_BRA:
            depth = max(0, depth - 1)
        out.append(depth)
    return out


def split_sentences(text: str) -> list[str]:
    """第①步：深度 0 的句末标点后切。"""
    dm = depth_map(text)
    cuts = [i + 1 for i, ch in enumerate(text) if ch in CUT_END and dm[i] == 0]
    segs, last = [], 0
    for c in cuts:
        segs.append(text[last:c])
        last = c
    if last < len(text):
        segs.append(text[last:])
    return [s for s in segs if s.strip()]


def split_at_commas(seg: str, limit: int) -> tuple[list[str], list[bool]]:
    """第③步：深度 0 的逗号顿号处切，窗口内取最后一个逗号（片段不超限）。
    窗口内无逗号 → 找不到安全切点，整段保留并标 over（第④步）。"""
    if len(seg) <= limit:
        return [seg], [False]
    dm = depth_map(seg)
    commas = [i + 1 for i, ch in enumerate(seg) if ch in CUT_MID and dm[i] == 0]
    out, flags, last = [], [], 0
    while len(seg) - last > limit:
        candidates = [c for c in commas if last < c <= last + limit]
        if not candidates:
            # 无安全切点：剩余整段保留，标 over（禁止静默截断）
            out.append(seg[last:])
            flags.append(True)
            return out, flags
        c = max(candidates)
        out.append(seg[last:c])
        flags.append(False)
        last = c
    out.append(seg[last:])
    flags.append(False)
    return out, flags


def compile_script(src: Path, lang: str) -> dict:
    if not src.is_file():
        raise SystemExit(f"[FAIL] 台本不存在: {src}")
    narr = _yaml(NARRATION)
    prof = _yaml(PROFILE)
    pool = set((prof.get("emotion_pool") or {}).keys())

    lim = narr["limits"]
    max_chars = int(lim["est_cps"][lang] * lim["segment_seconds"][1])  # 反算，不手写
    pause_default = int(narr["pause"]["default_ms"])
    pause_max = int(narr["pause"]["max_ms"])
    cps = float(lim["est_cps"][lang])

    raw = src.read_text(encoding="utf-8")
    lines_out, issues = [], []
    register, scene = "neutral", ""
    idx = 0
    for ln in raw.splitlines():
        line = ln.strip()
        if not line or line.startswith("#"):
            continue
        m = TAG_SCENE.match(line)
        if m:
            scene = m.group(1)
            continue
        m = TAG_REG.match(line)
        if m:
            register = m.group(1).strip()
            if register not in pool:
                raise SystemExit(f"[FAIL] 未定义的档位: {register!r}（可选: {', '.join(sorted(pool))}）")
            continue
        pause_ms = pause_default
        m = TAG_PAUSE.search(line)
        if m:
            pause_ms = int(float(m.group(1)) * 1000)
            line = TAG_PAUSE.sub("", line).strip()
            if pause_ms > pause_max:
                issues.append({"idx": idx, "type": "pause_over_max",
                               "detail": f"{pause_ms}ms > {pause_max}ms，已钳到上限"})
                pause_ms = pause_max

        # 四步切分：①句末 → ②合并 → ③逗号 → ④over
        segs = split_sentences(line)
        merged, cur = [], ""
        for s in segs:  # ② 按上限合并
            if not cur or len(cur) + len(s) <= max_chars:
                cur += s
            else:
                merged.append(cur)
                cur = s
        if cur:
            merged.append(cur)

        for seg in merged:
            pieces, over_flags = split_at_commas(seg, max_chars)
            for j, (p, is_over) in enumerate(zip(pieces, over_flags)):
                idx += 1
                if is_over:
                    issues.append({"idx": idx, "type": "over",
                                   "detail": f"{len(p)} 字 > 上限 {max_chars}，无安全切点，整段保留交人工"})
                lines_out.append({
                    "idx": idx, "text": p.strip(), "register": register,
                    "pause_after_ms": pause_ms if j == len(pieces) - 1 else 0,
                    "est_sec": round(len(p) / cps, 2),
                    "flag": "over" if is_over else "",
                })

    return {
        "model_version": MODEL_VER,
        "profile": {"path": str(PROFILE), "sha12": hashlib.sha256(PROFILE.read_bytes()).hexdigest()[:12]},
        "script": {"path": str(src), "sha12": hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]},
        "lang": lang, "scene": scene, "max_chars": max_chars,
        "compiled_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "lines": lines_out, "issues": issues,
    }


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser(description="带标签台本 → plan.json")
    ap.add_argument("script")
    ap.add_argument("--lang", default="ja")
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()

    src = Path(a.script)
    plan = compile_script(src, a.lang)
    out = Path(a.out) if a.out else ROOT / "plans" / f"{src.stem}.plan.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"编译完成：{len(plan['lines'])} 行（上限 {plan['max_chars']} 字/{a.lang}）-> {out}")
    for l in plan["lines"]:
        tail = f"  [{l['flag']}]" if l["flag"] else ""
        print(f"  {l['idx']:3d} [{l['register']}] {l['est_sec']:5.1f}s "
              f"pause={l['pause_after_ms']}ms  {l['text']}{tail}")
    for i in plan["issues"]:
        print(f"  [ISSUE] {i['type']} line{i['idx']}: {i['detail']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
