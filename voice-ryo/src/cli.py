#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vls · voice-ryo CLI（M1）。

DESIGN §6 命令集（M1 范围）：
  vls plan 台本.txt [--lang ja] [-o plan.json]     带标签台本 → plan（四步切分）
  vls run plan.json [--takes N] [--engine inproc|http] [--spk wav]
  vls synth "台词" [--emotion neutral] [...]        单句直合成（不走 plan）
  vls batch 台词文件 [--takes N] [...]               按行合成（M1 验收集用）
  vls accept <sha前缀> [--note ...]                  人工采用某 take
  vls takes / vls accepts                           台账查询

约束（DESIGN §6）：幂等（hash 命中即跳过）；run 支持 http（旁挂服务须先起
src/serve.py）与 inproc 两种引擎；全部可重复执行。

必须用 index-tts 的 venv 跑（torch 在那边）：
  C:\\Users\\ASUS\\Desktop\\index-tts\\.venv\\Scripts\\python.exe src\\cli.py ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compile as C  # noqa: E402
import engine as E  # noqa: E402
import render as R  # noqa: E402
import score as SC  # noqa: E402
import store as S  # noqa: E402

ROOT = S.ROOT
PROFILE = ROOT / "characters" / "ryo" / "profile.yaml"
PROFILE_DIR = PROFILE.parent


def load_profile() -> tuple[dict, str]:
    import yaml
    with open(PROFILE, encoding="utf-8") as f:
        prof = yaml.safe_load(f)
    ver = hashlib.sha256(PROFILE.read_bytes()).hexdigest()[:12]
    return prof, ver


def resolve_spk(prof: dict, override: str | None) -> Path:
    if override:
        p = Path(override)
        if not p.is_file():
            raise SystemExit(f"[FAIL] --spk 不存在: {p}")
        return p.resolve()
    primary = (prof.get("timbre") or {}).get("primary")
    if primary:
        p = E._resolve(PROFILE_DIR, primary)
        if p.is_file():
            return p
        print(f"[WARN] 音色参考 {primary} 尚不存在（素材未入库），"
              f"需要 --spk 指定临时音频")
    raise SystemExit("[FAIL] 没有可用的音色参考：给 --spk <wav>")


def make_engine(mode: str, url: str):
    if mode == "http":
        eng = E.HttpEngine(url)
        if not eng.health():
            raise SystemExit(f"[FAIL] 旁挂服务未就绪（{url}）。先启动：\n"
                             f"  python src/serve.py --port {url.rsplit(':', 1)[-1]}")
        return eng
    return E.InprocEngine()


def do_synthesize(items: list[dict], *, lang: str, takes: int, seed_base: int,
                  spk: Path, prof: dict, profile_ver: str, eng,
                  plan_id: str) -> int:
    """items: [{text, register, pause_after_ms?}]。pause 只属时间轴，不进指纹。"""
    conn = S.connect()
    run_id = S.start_run(conn, plan_id, eng.name)
    n_new = n_hit = 0
    ok = True
    t0 = time.perf_counter()
    try:
        for it in items:
            text, register = it["text"], it.get("register", "neutral")
            params = E.map_register(prof, PROFILE_DIR, register)
            params_json = json.dumps({**params, "spk": str(spk)}, ensure_ascii=False,
                                      sort_keys=True)
            line_id = S.get_line(conn, text, register, lang, params_json)
            it["line_id"] = line_id  # 回填精确行号，render 依赖它消歧同文本多行
            for i in range(takes):
                seed = seed_base + i
                sha = E.fingerprint(text, params, eng.name, profile_ver, seed, str(spk))
                out = S.take_path(sha)
                hit = S.find_take(conn, sha)
                if hit and out.is_file():
                    print(f"[CACHE] {sha[:12]} take{i} seed={seed} "
                          f"{hit['dur_sec']}s -> {out}")
                    n_hit += 1
                    continue
                gen = eng.synth(text=text, lang=lang, out_path=out,
                                spk_prompt=str(spk), seed=seed, params=params)
                dur = S.wav_duration(out)
                S.record_take(conn, line_id=line_id, sha=sha, path=str(out),
                              engine=eng.name, model_ver=E.MODEL_VER,
                              profile_ver=profile_ver, seed=seed, take_idx=i,
                              dur_sec=dur, gen_sec=round(gen, 1))
                print(f"[NEW]   {sha[:12]} take{i} seed={seed} {dur}s "
                      f"(合成 {gen:.1f}s) -> {out}")
                n_new += 1
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        raise
    finally:
        S.finish_run(conn, run_id, ok=ok, cost_sec=time.perf_counter() - t0,
                     n_lines=len(items), n_new=n_new, n_hit=n_hit)
    print(f"\n完成：{len(items)} 行 × {takes} take，新合成 {n_new}，缓存命中 {n_hit}"
          f"（run #{run_id}，db: {S.DB}）")
    return 0 if ok else 1


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser(prog="vls", description="voice-ryo CLI（M1）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("plan", help="带标签台本 → plan.json")
    p0.add_argument("script")
    p0.add_argument("--lang", default="ja")
    p0.add_argument("-o", "--out", default=None)

    p1 = sub.add_parser("run", help="执行 plan.json")
    p1.add_argument("plan")
    p1.add_argument("--takes", type=int, default=None)
    p1.add_argument("--engine", choices=["inproc", "http"], default="inproc")
    p1.add_argument("--url", default="http://127.0.0.1:8120")
    p1.add_argument("--spk", default=None)
    p1.add_argument("--seed", type=int, default=42)

    p2 = sub.add_parser("synth", help="合成一句台词的 N 个 take")
    p2.add_argument("text")
    p2.add_argument("--emotion", default="neutral")
    p2.add_argument("--takes", type=int, default=None)
    p2.add_argument("--lang", default=None)
    p2.add_argument("--spk", default=None)
    p2.add_argument("--engine", choices=["inproc", "http"], default="inproc")
    p2.add_argument("--url", default="http://127.0.0.1:8120")
    p2.add_argument("--seed", type=int, default=42)

    p3 = sub.add_parser("batch", help="按行合成文件里的句子（同档同参数）")
    p3.add_argument("file")
    p3.add_argument("--emotion", default="neutral")
    p3.add_argument("--takes", type=int, default=1)
    p3.add_argument("--lang", default=None)
    p3.add_argument("--spk", default=None)
    p3.add_argument("--seed", type=int, default=42)

    p4 = sub.add_parser("accept", help="人工采用某 take（可回滚：再 accept 另一条即可）")
    p4.add_argument("sha_prefix")
    p4.add_argument("--by", default="user")
    p4.add_argument("--note", default="")

    p5 = sub.add_parser("accepts", help="最近的采用记录")
    p5.add_argument("--limit", type=int, default=20)

    p6 = sub.add_parser("takes", help="列出最近的 take")
    p6.add_argument("--limit", type=int, default=20)

    p7 = sub.add_parser("score", help="给无分数的 take 打分（CER/F0/spk_sim/LUFS）")
    p7.add_argument("--limit", type=int, default=None)
    p7.add_argument("--force", action="store_true", help="重算全部")

    p8 = sub.add_parser("rank", help="看一行的 take 排名（综合分，只排序不采用）")
    p8.add_argument("--line", type=int, required=True)

    p9 = sub.add_parser("render", help="渲染 plan：选 take → 拼接 → -16 LUFS 导出")
    p9.add_argument("plan")
    p9.add_argument("--out", default=None)
    p9.add_argument("--auto", action="store_true", help="无 accept 时用最高分 take")
    p9.add_argument("--skip-missing", action="store_true")

    a = ap.parse_args()
    prof, profile_ver = load_profile()

    if a.cmd == "plan":
        src = Path(a.script)
        plan = C.compile_script(src, a.lang)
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

    if a.cmd == "accept":
        conn = S.connect()
        row = S.find_take_by_prefix(conn, a.sha_prefix)
        S.record_accept(conn, take_row=row, accepted_by=a.by, note=a.note)
        print(f"[OK] 已采用 {row['sha256'][:12]} take{row['take_idx']} "
              f"（line #{row['line_id']}，seed={row['seed']}）")
        return 0

    if a.cmd == "accepts":
        conn = S.connect()
        for r in S.latest_accepts(conn, a.limit):
            print(f"#{r['id']} {r['sha256'][:12]} take{r['take_idx']} "
                  f"{r['accepted_at']}  {r['text']}  {('— ' + r['note']) if r['note'] else ''}")
        return 0

    if a.cmd == "takes":
        conn = S.connect()
        rows = conn.execute(
            "SELECT t.sha256, l.text, l.register, t.seed, t.take_idx, t.dur_sec,"
            " t.engine, t.model_ver FROM takes t JOIN lines l ON l.id=t.line_id"
            " ORDER BY t.id DESC LIMIT ?", (a.limit,)).fetchall()
        for r in rows:
            print(f"{r['sha256'][:12]} [{r['register']}] take{r['take_idx']} "
                  f"seed={r['seed']} {r['dur_sec']}s  {r['text']}")
        print(f"共 {len(rows)} 条（store: {S.STORE}）")
        return 0

    if a.cmd == "score":
        conn = S.connect()
        return SC.score_all(conn, limit=a.limit, force=a.force)

    if a.cmd == "rank":
        conn = S.connect()
        rows = SC.rank_line(conn, a.line)
        if not rows:
            print("该行没有 take")
            return 0
        for i, r in enumerate(rows, 1):
            mark = "" if r["scored"] else "（未打分，先 score）"
            print(f"  #{i} {r['sha']} take{r['take_idx']} seed={r['seed']} "
                  f"综合={r['score']} cer={r['cer']} spk_sim={r['spk_sim']} "
                  f"f0_std={r['f0_std']} f0组件={r['f0_comp']}{mark}")
        return 0

    if a.cmd == "render":
        pf = Path(a.plan)
        if not pf.is_file():
            raise SystemExit(f"[FAIL] plan 不存在: {pf}")
        out = Path(a.out) if a.out else None
        return R.render_plan(pf, out, auto=a.auto, skip_missing=a.skip_missing)

    lang = getattr(a, "lang", None) or (prof["identity"].get("lang") or "ja")
    spk = resolve_spk(prof, a.spk)

    if a.cmd == "synth":
        takes = a.takes if a.takes is not None else int((prof.get("synth") or {}).get("takes", 4))
        eng = make_engine(a.engine, a.url)
        plan_id = f"adhoc:{hashlib.sha256(a.text.encode('utf-8')).hexdigest()[:8]}"
        return do_synthesize([{"text": a.text, "register": a.emotion}], lang=lang,
                             takes=takes, seed_base=a.seed, spk=spk, prof=prof,
                             profile_ver=profile_ver, eng=eng, plan_id=plan_id)

    if a.cmd == "batch":
        f = Path(a.file)
        if not f.is_file():
            raise SystemExit(f"[FAIL] 文件不存在: {f}")
        texts = [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines()
                 if ln.strip() and not ln.startswith("#")]
        print(f"批量：{len(texts)} 句 × {a.takes} take，档位 {a.emotion}，参考 {spk.name}")
        eng = make_engine("inproc", a.url)
        plan_id = f"batch:{f.name}"
        items = [{"text": t, "register": a.emotion} for t in texts]
        return do_synthesize(items, lang=lang, takes=a.takes, seed_base=a.seed,
                             spk=spk, prof=prof, profile_ver=profile_ver,
                             eng=eng, plan_id=plan_id)

    # run plan
    pf = Path(a.plan)
    if not pf.is_file():
        raise SystemExit(f"[FAIL] plan 不存在: {pf}")
    plan = json.loads(pf.read_text(encoding="utf-8"))
    lang = plan.get("lang", "ja")
    takes = a.takes if a.takes is not None else int((prof.get("synth") or {}).get("takes", 4))
    eng = make_engine(a.engine, a.url)
    print(f"执行 plan {pf.name}：{len(plan['lines'])} 行 × {takes} take，引擎 {eng.name}")
    if plan["issues"]:
        print(f"[WARN] plan 带 {len(plan['issues'])} 个 issue（含 over 行，见 plan 文件）")
    rc = do_synthesize(plan["lines"], lang=lang, takes=takes, seed_base=a.seed,
                       spk=spk, prof=prof, profile_ver=profile_ver, eng=eng,
                       plan_id=str(pf))
    if any("line_id" in l for l in plan["lines"]):
        # 落库后把 line_id 回填 plan（保持 JSON 可读，旧 plan 无此字段仍兼容）
        pf.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())
