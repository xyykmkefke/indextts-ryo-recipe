# -*- coding: utf-8 -*-
"""apply_feedback.py · 应用用户试听反馈: 弃/待修/保留 三类, 执行删除+生成清单。
key 统一 = ep/<ep>_<file>。prefix: 候选=pool_final, 噪声=pool_noisy_long。
输出: work/pool_final/final_keep.tsv(保留), work/final_tofix.tsv(待修+建议)
用法: python apply_feedback.py
"""
import csv, os

ROOT = "<RYO_ROOT>"
PF = f"{ROOT}/work/pool_final"
PN = f"{ROOT}/work/pool_noisy_long"

DROP = set("""final_e03/final_e03_W12_L449-449.wav
final_e04/final_e04_W23_L388-388.wav
final_e05/final_e05_W22_L325-325.wav
final_e07/final_e07_W08_L471-471.wav
final_e09/final_e09_W05_L107-107.wav
final_e09/final_e09_W15_L198-198.wav
final_e09/final_e09_W36_L348-348.wav
final_e10/final_e10_W08_L257-257.wav
final_e10/final_e10_W09_L269-269.wav
final_e10/final_e10_W14_L422-422.wav
final_e11/final_e11_W14_L177-177.wav
final_e12/final_e12_W09_L336-337.wav
final_e12/final_e12_W12_L379-379.wav
final_e12/final_e12_W17_L421-422.wav
final_e02/final_e02_W09_L118-119.wav
final_e02/final_e02_W15_L193-193.wav
final_e02/final_e02_W20_L367-369.wav
final_e02/final_e02_W22_L376-376.wav
final_e03/final_e03_W05_L268-268.wav
final_e03/final_e03_W07_L320-320.wav
final_e04/final_e04_W01_L27-28.wav
final_e04/final_e04_W05_L74-77.wav
final_e08/final_e08_W05_L180-180.wav
final_e08/final_e08_W08_L233-233.wav
final_e08/final_e08_W09_L249-249.wav
final_e08/final_e08_W10_L253-253.wav
final_e09/final_e09_W16_L217-217.wav
final_e09/final_e09_W26_L289-289.wav
final_e09/final_e09_W28_L302-302.wav
final_e10/final_e10_W10_L335-335.wav
final_e10/final_e10_W11_L338-340.wav
final_e10/final_e10_W12_L346-347.wav
final_e10/final_e10_W13_L417-417.wav
final_e11/final_e11_W01_L9-9.wav
final_e11/final_e11_W07_L83-83.wav
final_e11/final_e11_W08_L103-103.wav
final_e11/final_e11_W09_L114-115.wav
final_e11/final_e11_W10_L135-135.wav
final_e11/final_e11_W17_L199-199.wav
final_e11/final_e11_W22_L275-275.wav
final_e12/final_e12_W01_L133-133.wav
final_e12/final_e12_W08_L332-333.wav""".split())

NOTE = {}
for line in """final_e02/final_e02_W03_L40-40.wav	ええ～？ 不是
final_e04/final_e04_W08_L188-188.wav	最后混了一点动静
final_e04/final_e04_W12_L232-232.wav	最后混了一点动静
final_e04/final_e04_W14_L239-239.wav	最后混了一点动静
final_e04/final_e04_W15_L254-254.wav	最后混了一点动静
final_e04/final_e04_W16_L313-314.wav	最后混了一点动静
final_e04/final_e04_W21_L381-381.wav	あっ はい 不是
final_e04/final_e04_W24_L390-391.wav	最后混了一点动静
final_e04/final_e04_W30_L416-416.wav	最后混了一点动静
final_e04/final_e04_W31_L419-420.wav	最后混了一点动静
final_e04/final_e04_W32_L423-423.wav	あっ はい 不是
final_e04/final_e04_W33_L426-426.wav	最后混了一点动静
final_e04/final_e04_W34_L429-429.wav	最后混了一点动静
final_e04/final_e04_W35_L431-433.wav	最后混了一点动静
final_e04/final_e04_W36_L435-435.wav	最后混了一点动静
final_e08/final_e08_W12_L324-327.wav	そういえば 郁代 ぐあっ！ 去掉最好
final_e09/final_e09_W25_L286-287.wav	えっ？ 不是
final_e10/final_e10_W16_L428-429.wav	えっ？ 不是
final_e10/final_e10_W18_L438-438.wav	最后混了一点动静
final_e12/final_e12_W03_L284-289.wav	特殊演绎""".strip().split("\n"):
    k, n = line.split("\t")
    NOTE[k] = n

def load(tsv, prefix, kind):
    out = []
    for r in csv.DictReader(open(tsv, encoding="utf-8-sig"), delimiter="\t"):
        ep = r["ep"]
        fn = f'{ep}_{r["file"]}'
        out.append({"key": f"{ep}/{fn}", "src": f"{prefix}/{fn}", "ep": ep, "file": r["file"],
                    "kind": kind, "dur": r["dur"], "noise": r["noise"],
                    "ja_text": r.get("ja_text", ""), "asr": r.get("asr", "")})
    return out

items = load(f"{PF}/all_keep.tsv", "pool_final", "候选") + load(f"{PN}/noisy_long.tsv", "pool_noisy_long", "噪声")
keep, tofix, dropped = [], [], []
matched = set()
for it in items:
    k = it["key"]
    if k in DROP:
        dropped.append(it); matched.add(k)
        p = f"{ROOT}/work/{it['kind'] and ('pool_final' if it['kind']=='候选' else 'pool_noisy_long')}/{it['key'].split('/')[1]}"
        if os.path.exists(p):
            os.remove(p)
    elif k in NOTE:
        it2 = dict(it); it2["note"] = NOTE[k]; tofix.append(it2); matched.add(k)
    else:
        keep.append(it)

unmatched = (DROP | set(NOTE)) - matched

def dump(path, rows, fields):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t"); w.writeheader(); w.writerows(rows)

dump(f"{PF}/final_keep.tsv", keep, ["key", "src", "ep", "file", "kind", "dur", "noise", "ja_text", "asr"])
dump(f"{ROOT}/work/final_tofix.tsv", tofix, ["key", "src", "ep", "file", "kind", "note", "dur", "noise", "ja_text", "asr"])

print(f"总输入 {len(items)}")
print(f"弃用 {len(dropped)}  | 保留 {len(keep)}  | 待修 {len(tofix)}")
if unmatched:
    print("!! 未匹配 key:", unmatched)
from collections import Counter
print("待修按建议:", dict(Counter(t["note"] for t in tofix)))
print("保留按类:", dict(Counter(k["kind"] for k in keep)))