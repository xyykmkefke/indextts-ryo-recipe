# -*- coding: utf-8 -*-
"""gen_refix_html.py · 生成精修版试听 work/listen_refix.html(仅 refixed 有wav的19条; skip特殊演绎除外)。"""
import csv, os, html

ROOT = "<RYO_ROOT>"
OUT = f"{ROOT}/work/listen_refix.html"
rows = list(csv.DictReader(open(f"{ROOT}/work/pool_refixed/refixed.tsv", encoding="utf-8-sig"), delimiter="\t"))
rows = [r for r in rows if not r["status"].startswith("skip")]

def epkey(k):
    try:
        return int(k.split("/")[0].replace("final_", "")[1:])
    except ValueError:
        return 999

byep = {}
for r in rows:
    byep.setdefault(r["key"].split("/")[0], []).append(r)

sec = []
for ep in sorted(byep, key=epkey):
    lst = byep[ep]
    sec.append(f'<details open><summary>{ep.replace("final_", "").upper()} · {len(lst)} 条</summary><div class="grp">')
    for r in lst:
        fn = os.path.basename(r["src"])
        src = f"pool_refixed/{fn}"
        jt = html.escape(r.get("ja_text", "")); asr = html.escape(r.get("asr", ""))
        st = html.escape(r["status"])
        sec.append(
            f'<div class="item" data-key="{html.escape(fn)}" data-text="{jt} {asr} {html.escape(fn)}">'
            f'<input type="checkbox" class="drop">'
            f'<audio controls preload="none" src="{html.escape(src)}"></audio>'
            f'<span class="fn">{html.escape(fn)}</span>'
            f'<span class="dur">{r["new_dur"]}s</span>'
            f'<span class="st">{st}</span>'
            f'<span class="jt">{jt}</span><span class="asr">{asr}</span>'
            f'<input type="text" class="note" placeholder="还需怎么改…">'
            f'</div>')
    sec.append("</div></details>")

body = f"""
<h1>凉 · 精修版试听（{len(rows)} 条）</h1>
<div id="bar"><b>精修版</b> &nbsp; 勾弃 <span id="cnt">0</span>
&nbsp; <input id="search" placeholder="搜索…"> &nbsp;
<button onclick="exp()">导出弃用+建议</button>
<span class="hint">(听:末尾动静/气口是否已去干净;不行就在建议写清楚)</span></div>
{''.join(sec)}
<textarea id="out" placeholder="导出后复制给我"></textarea>
<script>
function upd(){{document.getElementById('cnt').textContent=document.querySelectorAll('.drop:checked').length;}}
document.addEventListener('change',function(e){{if(e.target.classList.contains('drop'))upd();}});
function exp(){{var L=[];document.querySelectorAll('.item').forEach(function(it){{var d=it.querySelector('.drop').checked;var n=it.querySelector('.note').value.trim();if(!d&&!n)return;L.push(it.dataset.key+'\\t'+(d?'弃':'')+'\\t'+n);}});document.getElementById('out').value=L.join('\\n');alert(L.length?('已导出 '+L.length+' 条'):'无勾选/建议');}}
document.getElementById('search').addEventListener('input',function(){{var q=this.value.trim();document.querySelectorAll('.item').forEach(function(it){{it.style.display=(!q||it.dataset.text.indexOf(q)>=0)?'':'none';}});}});
</script>
"""
css = """body{font-family:system-ui,"Microsoft YaHei",sans-serif;margin:16px;background:#fafafa}
h1{font-size:19px}#bar{position:sticky;top:0;background:#ffffffee;padding:8px;border-bottom:1px solid #ddd;z-index:9}
#bar .hint{color:#888;font-size:12px}#search{padding:4px;width:200px}
details{margin:6px 0;border:1px solid #e3e3e3;border-radius:6px;background:#fff}
summary{cursor:pointer;padding:6px 10px;font-weight:600;background:#eef1f5;border-radius:6px}
.grp{padding:2px 8px}.item{display:flex;align-items:center;gap:8px;padding:5px 2px;border-bottom:1px solid #f0f0f0;flex-wrap:wrap}
audio{height:30px;width:220px}.fn{font-family:Consolas,monospace;font-size:12px;color:#555;min-width:200px}
.dur{font-size:12px;min-width:52px}.st{font-size:11px;min-width:90px;color:#c0392b}
.jt{flex:1;font-size:14px;min-width:200px}.asr{flex:1;font-size:12px;color:#888;min-width:150px}
.note{width:230px;padding:3px 6px;font-size:12px;border:1px solid #ccc;border-radius:4px}
.drop{width:18px;height:18px;accent-color:#c0392b}#out{width:100%;height:80px;margin-top:14px;font-family:monospace;font-size:12px}
button{padding:4px 10px;cursor:pointer}"""
doc = ('<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>凉精修试听</title>'
       f'<style>{css}</style></head><body>{body}</body></html>')
open(OUT, "w", encoding="utf-8").write(doc)
print(f"生成 {OUT}  {len(rows)} 条")