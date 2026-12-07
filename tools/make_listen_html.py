# -*- coding: utf-8 -*-
"""make_listen_html.py · 生成试听 HTML(work/listen.html)。
含: pool_final(正式候选) + pool_noisy_long(噪声长句)。
每条可播放 / 看时长噪声日文ASR / 勾弃 / 填修改建议; 支持搜索过滤 + 导出(弃+建议)。
导出格式: ep/文件 <TAB> 弃|空 <TAB> 建议  (复制给助手批量处理)
用法: python make_listen_html.py
"""
import csv, html

ROOT = "<RYO_ROOT>"
OUT = f"{ROOT}/work/listen.html"

def load(tsv, src_prefix, kind, use_dst=False):
    rows = list(csv.DictReader(open(tsv, encoding="utf-8-sig"), delimiter="\t"))
    items = []
    for r in rows:
        ep = r["ep"]
        fn = r["dst"] if use_dst else f'{r["ep"]}_{r["file"]}'
        key = f"{ep}/{fn}"
        try:
            dur = float(r["dur"]); nz = float(r["noise"])
        except (ValueError, KeyError):
            dur = 0.0; nz = 0.0
        items.append({"ep": ep, "src": f"{src_prefix}/{fn}", "key": key, "kind": kind,
                      "fn": fn, "dur": dur, "nz": nz, "jt": r.get("ja_text", ""),
                      "asr": r.get("asr", ""), "flag": r.get("flag", "")})
    return items

keep = load(f"{ROOT}/work/pool_final/all_keep.tsv", "pool_final", "候选", use_dst=False)
noisy = load(f"{ROOT}/work/pool_noisy_long/noisy_long.tsv", "pool_noisy_long", "噪声长句", use_dst=True)

def epkey(ep):
    try:
        return int(ep.replace("final_", "")[1:])
    except ValueError:
        return 999

def nzcls(nz):
    if nz > 0.003:
        return "nz-high"
    if nz > 0.001:
        return "nz-mid"
    return "nz-low"

def render_group(items, title_prefix):
    byep = {}
    for it in items:
        byep.setdefault(it["ep"], []).append(it)
    out = []
    for ep in sorted(byep, key=epkey):
        lst = sorted(byep[ep], key=lambda x: x["fn"])
        ttl = ep.replace("final_", "").upper()
        out.append(f'<details open><summary>{title_prefix}{ttl} · {len(lst)} 条</summary><div class="grp">')
        for it in lst:
            jt = html.escape(it["jt"]); asr = html.escape(it["asr"]); flag = html.escape(it["flag"])
            out.append(
                f'<div class="item" data-key="{html.escape(it["key"])}" data-text="{jt} {asr} {html.escape(it["fn"])}">'
                f'<input type="checkbox" class="drop" title="标记弃用">'
                f'<audio controls preload="none" src="{html.escape(it["src"])}"></audio>'
                f'<span class="fn">{html.escape(it["fn"])}</span>'
                f'<span class="dur">{it["dur"]:.2f}s</span>'
                f'<span class="nz {nzcls(it["nz"])}">{it["nz"]:.4f}</span>'
                f'<span class="jt">{jt}</span>'
                + (f'<span class="flag">{flag}</span>' if flag else "")
                + f'<span class="asr">{asr}</span>'
                f'<input type="text" class="note" placeholder="修改建议…(如:只留后半/要延长/混了他人)">'
                f'</div>')
        out.append("</div></details>")
    return "\n".join(out)

body = f"""
<h1>山田凉 · 试听清单</h1>
<div id="bar">
  <b>候选 {len(keep)} 条 · 噪声长句 {len(noisy)} 条</b>
  &nbsp; 已勾弃 <span id="cnt">0</span>
  &nbsp; <input id="search" placeholder="搜索日文/ASR/文件名…">
  &nbsp; <button onclick="exportReview()">导出弃用+建议</button>
  <span class="hint">(播放后:该弃→勾左侧框;要改→右侧填建议;最后导出复制给我)</span>
</div>
<h2>① 正式候选（{len(keep)}）</h2>
{render_group(keep, "")}
<h2>② 噪声长句（{len(noisy)}，已弃但因背景噪；轻噪可能救回）</h2>
{render_group(noisy, "")}
<textarea id="out" placeholder="导出后:每行 = 文件 &lt;TAB&gt; 弃|空 &lt;TAB&gt; 建议;复制给助手即可"></textarea>
<script>
function upd(){{var n=document.querySelectorAll('.drop:checked').length;document.getElementById('cnt').textContent=n;}}
document.addEventListener('change',function(e){{if(e.target.classList.contains('drop'))upd();}});
function exportReview(){{
  var lines=[];
  document.querySelectorAll('.item').forEach(function(it){{
    var drop=it.querySelector('.drop').checked;
    var note=it.querySelector('.note').value.trim();
    if(!drop && !note)return;
    lines.push(it.dataset.key+'\\t'+(drop?'弃':'')+'\\t'+note);
  }});
  var t=document.getElementById('out');t.value=lines.join('\\n');
  if(lines.length)alert('已导出 '+lines.length+' 条(弃/建议)到页面底部文本框,复制给助手即可');
  else alert('还没勾弃或填建议');
}}
document.getElementById('search').addEventListener('input',function(){{
  var q=this.value.trim();
  document.querySelectorAll('.item').forEach(function(it){{it.style.display=(!q||it.dataset.text.indexOf(q)>=0)?'':'none';}});
}});
</script>
"""

css = """
body{font-family:system-ui,"Microsoft YaHei",sans-serif;margin:16px;background:#fafafa;color:#222}
h1{font-size:20px} h2{font-size:16px;margin:18px 0 6px}
#bar{position:sticky;top:0;background:#ffffffee;padding:8px;border-bottom:1px solid #ddd;z-index:9;backdrop-filter:blur(4px)}
#bar .hint{color:#888;font-size:12px}
#search{padding:4px 8px;width:220px}
details{margin:6px 0;border:1px solid #e3e3e3;border-radius:6px;background:#fff}
summary{cursor:pointer;padding:6px 10px;font-weight:600;background:#f2f4f7;border-radius:6px}
.grp{padding:2px 8px}
.item{display:flex;align-items:center;gap:8px;padding:5px 2px;border-bottom:1px solid #f0f0f0;flex-wrap:wrap}
.item:last-child{border-bottom:none}
audio{height:30px;width:220px}
.fn{font-family:Consolas,monospace;font-size:12px;color:#555;min-width:170px}
.dur{font-size:12px;color:#333;min-width:52px}
.nz{font-size:12px;min-width:60px;font-family:monospace}
.nz-low{color:#2a8f2a}.nz-mid{color:#d68910}.nz-high{color:#c0392b;font-weight:700}
.jt{flex:1;font-size:14px;min-width:200px}
.asr{flex:1;font-size:12px;color:#888;min-width:160px}
.flag{font-size:11px;color:#c0392b}
.note{width:250px;padding:3px 6px;font-size:12px;border:1px solid #ccc;border-radius:4px}
.note:focus{outline:2px solid #6aa9ff}
.drop{width:18px;height:18px;accent-color:#c0392b}
#out{width:100%;height:90px;margin-top:14px;font-family:monospace;font-size:12px}
button{padding:4px 10px;cursor:pointer}
"""

doc = ('<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>凉试听</title>'
       f'<style>{css}</style></head><body>{body}</body></html>')
with open(OUT, "w", encoding="utf-8") as f:
    f.write(doc)
print(f"生成 {OUT}  候选{len(keep)} + 噪声{len(noisy)} = {len(keep)+len(noisy)} 条")