# -*- coding: utf-8 -*-
"""gen_final_html.py · 读 final_dataset/manifest.csv 生成终审试听页 work/listen_final.html。"""
import csv, os, html

ROOT = "<RYO_ROOT>"
OUT = f"{ROOT}/work/listen_final.html"
rows = list(csv.DictReader(open(f"{ROOT}/work/final_dataset/manifest.csv", encoding="utf-8-sig")))

def epkey(ep):
    try:
        return int(ep.replace("final_", "")[1:])
    except ValueError:
        return 999

def nzcls(nz):
    try:
        v = float(nz)
    except (ValueError, TypeError):
        return ""
    return "nz-high" if v > 0.003 else ("nz-mid" if v > 0.001 else "nz-low")

byep = {}
for r in rows:
    byep.setdefault(r["ep"], []).append(r)
sec = []
for ep in sorted(byep, key=epkey):
    lst = sorted(byep[ep], key=lambda x: x["file"])
    sec.append(f'<details open><summary>{ep.replace("final_", "").upper()} · {len(lst)} 条</summary><div class="grp">')
    for r in lst:
        jt = html.escape(r["ja_text"]); asr = html.escape(r["asr"]); fn = r["file"]
        sec.append(
            f'<div class="item" data-key="{html.escape(fn)}" data-text="{jt} {asr} {html.escape(fn)}">'
            f'<input type="checkbox" class="drop">'
            f'<audio controls preload="none" src="final_dataset/{html.escape(fn)}"></audio>'
            f'<span class="fn">{html.escape(fn)}</span>'
            f'<span class="dur">{r["dur"]}s</span>'
            f'<span class="nz {nzcls(r["noise"])}">{r["noise"]}</span>'
            f'<span class="tag">{html.escape(r["origin"])}</span>'
            f'<span class="jt">{jt}</span><span class="asr">{asr}</span>'
            f'<input type="text" class="note" placeholder="建议…"></div>')
    sec.append("</div></details>")

body = f"""<h1>凉 · 最终候选（{len(rows)} 条）</h1>
<div id="bar"><b>{len(rows)} 条</b> &nbsp;勾弃 <span id="cnt">0</span>
&nbsp;<input id="search" placeholder="搜索…">&nbsp;<button onclick="exp()">导出弃用+建议</button>
<span class="hint">(origin=orig原切 / refix精修)</span></div>
{''.join(sec)}
<textarea id="out" placeholder="导出后复制给我"></textarea>
<script>
function upd(){{document.getElementById('cnt').textContent=document.querySelectorAll('.drop:checked').length;}}
document.addEventListener('change',function(e){{if(e.target.classList.contains('drop'))upd();}});
function exp(){{var L=[];document.querySelectorAll('.item').forEach(function(it){{var d=it.querySelector('.drop').checked;var n=it.querySelector('.note').value.trim();if(!d&&!n)return;L.push(it.dataset.key+'\\t'+(d?'弃':'')+'\\t'+n);}});document.getElementById('out').value=L.join('\\n');alert(L.length?('已导出 '+L.length+' 条'):'无');}}
document.getElementById('search').addEventListener('input',function(){{var q=this.value.trim();document.querySelectorAll('.item').forEach(function(it){{it.style.display=(!q||it.dataset.text.indexOf(q)>=0)?'':'none';}});}});
</script>"""
css = """body{font-family:system-ui,"Microsoft YaHei",sans-serif;margin:16px;background:#fafafa}
h1{font-size:19px}#bar{position:sticky;top:0;background:#ffffffee;padding:8px;border-bottom:1px solid #ddd;z-index:9}
#bar .hint{color:#888;font-size:12px}#search{padding:4px;width:200px}
details{margin:6px 0;border:1px solid #e3e3e3;border-radius:6px;background:#fff}
summary{cursor:pointer;padding:6px 10px;font-weight:600;background:#eef1f5;border-radius:6px}
.grp{padding:2px 8px}.item{display:flex;align-items:center;gap:8px;padding:5px 2px;border-bottom:1px solid #f0f0f0;flex-wrap:wrap}
audio{height:30px;width:210px}.fn{font-family:Consolas,monospace;font-size:12px;color:#555;min-width:190px}
.dur{font-size:12px;min-width:50px}.nz{font-size:12px;min-width:56px;font-family:monospace}
.nz-low{color:#2a8f2a}.nz-mid{color:#d68910}.nz-high{color:#c0392b;font-weight:700}
.tag{font-size:11px;color:#7a6}.jt{flex:1;font-size:14px;min-width:190px}.asr{flex:1;font-size:12px;color:#888;min-width:150px}
.note{width:220px;padding:3px 6px;font-size:12px;border:1px solid #ccc;border-radius:4px}
.drop{width:18px;height:18px;accent-color:#c0392b}#out{width:100%;height:80px;margin-top:14px;font-family:monospace;font-size:12px}
button{padding:4px 10px;cursor:pointer}"""
doc = ('<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>凉终审</title>'
       f'<style>{css}</style></head><body>{body}</body></html>')
open(OUT, "w", encoding="utf-8").write(doc)
print(f"生成 {OUT}  {len(rows)} 条")