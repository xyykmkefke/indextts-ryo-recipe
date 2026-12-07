# -*- coding: utf-8 -*-
"""pool_orchestrate.py · 编排: 等分离全部完成后, 自动逐集切句+词级校验+汇总。
- 先轮询等待 E02–E12 的 Roformer 人声全部就绪(最多 ~60min, 有界);
- 就绪后逐集: cut_rows(index-tts venv) -> pool_verify(.venv);
- 最后 pool_collect 汇总筛选。
避免切句与分离抢 CPU。日志: pool_orchestrate.log, 结束打印 ALL_DONE。
"""
import os, sys, glob, time, subprocess

ROOT = "<RYO_ROOT>"
IDX = r"<INDEX_TTS_ROOT>/.venv/Scripts/python.exe"
VENV = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
SYS = sys.executable
EPS = [f"e{i:02d}" for i in range(2, 13)]

def has_voc(ep):
    return bool(glob.glob(f"{ROOT}/work/tv_{ep}/roformer_out/*mel_band_roformer*.wav"))

def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = (r.stdout or "").strip().splitlines()[-1:] or [""]
    print("  $", " ".join(os.path.basename(c) for c in cmd[:2]), "->", (tail[0] if tail else ""), flush=True)
    if r.returncode != 0:
        print("  !! FAIL:", (r.stderr or "")[-300:], flush=True)

# 1) 等全部人声就绪
for _ in range(120):   # 120*30s = 60min 上限
    miss = [ep for ep in EPS if not has_voc(ep)]
    if not miss:
        break
    print("等待分离完成, 缺:", miss, flush=True)
    time.sleep(30)

miss = [ep for ep in EPS if not has_voc(ep)]
print("人声就绪(缺 %s), 开始切句..." % miss, flush=True)

# 2) 逐集切句+校验
for ep in EPS:
    if not os.path.exists(f"{ROOT}/work/final_{ep}/rows.tsv"):
        print(f"[{ep}] 无 rows.tsv, 跳过", flush=True); continue
    if not has_voc(ep):
        print(f"[{ep}] 无人声, 跳过", flush=True); continue
    print(f"[{ep}] cut_rows + verify ...", flush=True)
    run([IDX, f"{ROOT}/tools/cut_rows.py", ep])
    run([VENV, f"{ROOT}/tools/pool_verify.py", ep])

# 3) 汇总
print("汇总 pool_collect ...", flush=True)
run([SYS, f"{ROOT}/tools/pool_collect.py"])
print("ALL_DONE", flush=True)