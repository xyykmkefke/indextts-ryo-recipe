# -*- coding: utf-8 -*-
"""pool_finalize.py · 对 E02–E12 统一重跑 切句+词级校验, 再汇总筛选全季。
E02 用当前已修正的 25 行段, 其余用子代理 rows.tsv。幂等, 可重复跑。
用法: python pool_finalize.py
"""
import subprocess, os, sys

ROOT = "<RYO_ROOT>"
IDX = r"<INDEX_TTS_ROOT>/.venv/Scripts/python.exe"
VENV = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
SYS = sys.executable
EPS = [f"e{i:02d}" for i in range(2, 13)]

def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (r.stdout or "").strip().splitlines()
    print("   ", os.path.basename(os.path.dirname(cmd[0])) + "/" + os.path.basename(cmd[1]) if len(cmd) > 1 else cmd[0],
          "->", out[-1] if out else "", flush=True)
    if r.returncode != 0:
        print("    FAIL:", (r.stderr or "")[-200:], flush=True)

for ep in EPS:
    if not os.path.exists(f"{ROOT}/work/final_{ep}/rows.tsv"):
        print(f"[{ep}] 无 rows.tsv, 跳过", flush=True); continue
    print(f"[{ep}] 切句 + 词级校验 ...", flush=True)
    run([IDX, f"{ROOT}/tools/cut_rows.py", ep])
    run([VENV, f"{ROOT}/tools/pool_verify.py", ep])

print("=== 汇总全季 ===", flush=True)
r = subprocess.run([SYS, f"{ROOT}/tools/pool_collect.py"], capture_output=True, text=True,
                   encoding="utf-8", errors="replace")
print(r.stdout, flush=True)
if r.stderr:
    print("collect stderr:", r.stderr[-300:], flush=True)
print("ALL_CUT_DONE", flush=True)