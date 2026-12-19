"""Build the static site: overview, club ranking and one profile page per player."""
from __future__ import annotations

import html
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.offline

from . import charts as C
from . import data as D
from . import metrics as M
from . import rating as R
from . import venn as V
from . import advanced as A
from . import explorer as EX
from . import radar as RD
from . import ladder as LD
from . import impact as IM
from . import clutch as CL
from . import positions as PS

CSS = """
:root{--bg:#f7f7f5;--card:#ffffff;--text:#191919;--muted:#666666;--line:rgba(0,0,0,.09);--accent:#257de0;--win:#257de0;--loss:#ec4647;--track:#ececec;--pitch:rgba(0,0,0,.28)}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#111111;--card:#191919;--text:#efefef;--muted:#9c9c9c;--line:rgba(255,255,255,.1);--accent:#338ced;--win:#338ced;--loss:#eb6263;--track:#2a2a2a;--pitch:rgba(255,255,255,.3)}}
:root[data-theme="dark"]{--bg:#111111;--card:#191919;--text:#efefef;--muted:#9c9c9c;--line:rgba(255,255,255,.1);--accent:#338ced;--win:#338ced;--loss:#eb6263;--track:#2a2a2a;--pitch:rgba(255,255,255,.3)}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 Inter,system-ui,-apple-system,Segoe UI,sans-serif}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
.wrap{max-width:1180px;margin:0 auto;padding:20px 16px 64px}
nav{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:22px;align-items:center}
nav a{padding:6px 12px;border-radius:999px;border:1px solid var(--line);color:var(--text);font-size:13px;background:var(--card)}
nav a.on{background:var(--text);color:var(--bg);border-color:var(--text)}nav a:hover{text-decoration:none;border-color:var(--muted)}
nav .brand{font-weight:700;margin-right:8px;border:0;background:none;padding-left:0}
header{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:12px;margin-bottom:20px}
h1{margin:0;font-size:28px;letter-spacing:-.02em}h2{font-size:16px;margin:0 0 4px}h3{font-size:13px;margin:14px 0 6px;color:var(--muted);text-transform:uppercase;letter-spacing:.05em}
.sub{color:var(--muted);font-size:13px}
.pill{display:inline-block;padding:2px 10px;border-radius:999px;border:1px solid var(--line);font-size:12px;color:var(--muted);margin:0 6px 4px 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px;margin-bottom:16px}
.kpi,.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;min-width:0}
.kpi .v{font-size:26px;font-weight:650;letter-spacing:-.02em;font-variant-numeric:tabular-nums}.kpi .l{color:var(--muted);font-size:12px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.full{grid-column:1/-1}
@media (max-width:820px){.grid{grid-template-columns:1fr}}
.card .sub{margin-bottom:8px}
.form span{display:inline-flex;width:22px;height:22px;border-radius:6px;align-items:center;justify-content:center;color:#fff;font-size:11px;font-weight:700;margin-right:3px}
.form .W{background:var(--win)}.form .L{background:var(--loss)}.form .D{background:#9c9c9c}
.tbl{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}th{color:var(--muted);font-weight:600;font-size:12px}
td.n,th.n{text-align:right}ul.ins{margin:0;padding-left:18px}ul.ins li{margin:6px 0}
.rk1{font-weight:700}.rk{display:inline-block;min-width:22px;text-align:center;border-radius:6px;font-size:11px;padding:0 4px;margin-left:6px;background:var(--track);color:var(--muted)}
.rk.top{background:var(--accent);color:#fff}
.bars .row{display:grid;grid-template-columns:minmax(150px,1.4fr) 64px minmax(120px,2fr) 40px;gap:10px;align-items:center;padding:5px 0;border-bottom:1px solid var(--line);font-size:13px}
.bars .val{text-align:right;font-variant-numeric:tabular-nums;color:var(--muted)}.bars .pc{text-align:right;font-weight:650;font-variant-numeric:tabular-nums}
.track{position:relative;height:12px;background:var(--track);border-radius:4px;overflow:hidden}
.track i{position:absolute;left:0;top:0;bottom:0;border-radius:4px}
.track b{position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:var(--muted);opacity:.6}
@media (max-width:560px){.bars .row{grid-template-columns:1fr 52px 1fr 34px}}
.cats{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px}
.cat{border:1px solid var(--line);border-radius:10px;padding:10px 12px}.cat .v{font-size:22px;font-weight:650}.cat .l{font-size:12px;color:var(--muted)}
.leaders{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.leader{border:1px solid var(--line);border-radius:10px;padding:12px}.leader .l{font-size:12px;color:var(--muted)}.leader .who{font-weight:650;margin-top:2px}.leader .v{font-size:22px;font-weight:650;font-variant-numeric:tabular-nums}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:middle}
.hero{display:flex;flex-wrap:wrap;gap:20px;align-items:center}
.ovr{width:92px;height:92px;border-radius:18px;display:flex;flex-direction:column;align-items:center;justify-content:center;color:#fff}
.ovr .v{font-size:34px;font-weight:750;line-height:1}.ovr .l{font-size:10px;text-transform:uppercase;letter-spacing:.08em;opacity:.9}
.pitch{width:100%;height:auto;display:block}.pt-line{stroke:var(--pitch);stroke-width:1.5}.pt-third{stroke:var(--pitch);stroke-width:1;stroke-dasharray:4 5}
.pt-h{fill:var(--muted);font-size:13px;text-anchor:middle;font-weight:600}.pt-big{fill:var(--text);font-size:28px;font-weight:700;text-anchor:middle}.pt-s{fill:var(--muted);font-size:11px;text-anchor:middle}
footer{color:var(--muted);font-size:12px;margin-top:24px}
.rt{display:inline-flex;align-items:center;justify-content:center;min-width:36px;height:26px;padding:0 5px;border-radius:3px;
  font-family:'Barlow Condensed','Arial Narrow','Roboto Condensed',sans-serif;font-weight:700;font-size:16px;letter-spacing:.01em;font-variant-numeric:tabular-nums;text-shadow:0 1px 0 rgba(0,0,0,.12)}
.rt.lg{min-width:58px;height:58px;font-size:28px;border-radius:4px}
.rt.xl{min-width:76px;height:76px;font-size:38px;border-radius:5px}
.scale{display:flex;align-items:flex-start;gap:10px;flex-wrap:wrap;margin:6px 0 16px}
.scale .st{display:flex;flex-direction:column;align-items:center;gap:6px;font-size:11px;color:var(--muted)}
.scale .st .rt{min-width:40px;height:40px;font-size:19px}
.scale .st i{font-style:normal;height:14px;white-space:nowrap}
.ovr .v.cond{font-family:'Barlow Condensed','Arial Narrow',sans-serif;font-size:42px}
.comps{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px}
@media (max-width:1000px){.comps{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:560px){.comps{grid-template-columns:1fr}}
.comp{border:1px solid var(--line);border-radius:12px;overflow:hidden;display:flex;flex-direction:column;min-width:0}
.comp .ph{position:relative;aspect-ratio:4/3;background:var(--track);overflow:hidden}
.comp .ph img{width:100%;height:100%;object-fit:cover;object-position:50% 18%;display:block}
.comp .ph .ini{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:40px;font-weight:700;color:var(--muted)}
.comp .rank{position:absolute;top:8px;left:8px;background:rgba(0,0,0,.6);color:#fff;font-size:11px;font-weight:700;border-radius:999px;padding:2px 8px}
.comp .sim{position:absolute;bottom:8px;right:8px}
.comp .bd{padding:10px 12px 12px}.comp .nm{font-weight:700;font-size:15px}.comp .tg{font-size:12px;color:var(--muted);margin:2px 0 8px;min-height:32px}
.cmp{display:grid;grid-template-columns:70px 1fr;gap:4px 8px;align-items:center;font-size:11px;color:var(--muted)}
.cmp .tw{display:flex;flex-direction:column;gap:2px}.cmp .tw span{display:block;height:5px;border-radius:3px}
.comp .sh{font-size:11px;color:var(--muted);margin-top:8px}.comp .cr{font-size:10px;color:var(--muted);margin-top:6px}
.tl{display:grid;grid-template-columns:repeat(10,minmax(0,1fr));gap:8px}
@media (max-width:900px){.tl{grid-template-columns:repeat(5,minmax(0,1fr))}}
.tl-card{border:1px solid var(--line);border-radius:10px;padding:10px 6px 8px;text-align:center;cursor:default;outline:none;transition:transform .12s,border-color .12s;min-width:0}
.tl-card:hover,.tl-card:focus{transform:translateY(-2px);border-color:var(--muted)}
.tl-card .d{font-size:11px;color:var(--muted)}.tl-card .o{font-size:12px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin:2px 0 6px}
.tl-card .s{font-size:11px;font-weight:700;margin-top:6px}.tl-card .s.W{color:var(--win)}.tl-card .s.L{color:var(--loss)}.tl-card .s.D{color:var(--muted)}
.tl-card .ga{font-size:11px;color:var(--muted);height:14px}
.tl-card template{display:none}
#tip{position:fixed;z-index:50;pointer-events:none;opacity:0;transition:opacity .1s;background:var(--card);color:var(--text);border:1px solid var(--line);border-radius:12px;box-shadow:0 10px 30px rgba(0,0,0,.18);padding:12px 14px;width:290px;font-size:12px}
#tip.on{opacity:1}#tip .hd{display:flex;align-items:center;gap:10px;margin-bottom:8px}#tip .hd .t{font-weight:650;font-size:13px}
#tip .sec{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.05em;margin:8px 0 3px}
#tip .ln{display:grid;grid-template-columns:1fr auto 48px;gap:8px;padding:2px 0}#tip .ln .c{color:var(--muted)}#tip .ln .v{text-align:right;font-weight:650;font-variant-numeric:tabular-nums}
#tip .pos{color:var(--win)}#tip .neg{color:var(--loss)}
.bands{display:flex;height:14px;border-radius:5px;overflow:hidden;gap:2px;margin:8px 0 6px}.bands i{display:block;height:100%}
.vn-wrap{max-width:760px;margin:4px auto 8px}.vn{width:100%;height:auto;display:block;cursor:crosshair}
.vn-n{fill:var(--text);font-size:20px;font-weight:700;text-anchor:middle;font-variant-numeric:tabular-nums;pointer-events:none}
td.wrap{white-space:normal;min-width:150px}
.vn-w{fill:var(--muted);font-size:11px;text-anchor:middle;pointer-events:none}.vn-lab.empty .vn-n{fill:var(--muted);opacity:.5;font-size:18px}
.vn-lab{outline:none}.vn-lab.on .vn-n,.vn-lab:focus .vn-n{text-decoration:underline}
.vn-name{fill:var(--text);font-size:16px;font-weight:650}.vn-fill{fill:var(--text);opacity:.14}
.vn-hl{display:none;pointer-events:none}.vn-hl.on{display:inline}
#tip.wide{width:400px}#tip .vn-t{font-size:12px;margin-top:4px}#tip .vn-t th,#tip .vn-t td{padding:4px 5px}#tip .vn-t .rt{min-width:30px;height:20px;font-size:13px}
#tip .hd .dot{margin-right:3px}
.mx-ctl{display:flex;flex-wrap:wrap;gap:12px;align-items:flex-end;margin-top:10px}
.mx-sel{display:flex;flex-direction:column;gap:4px;min-width:0;flex:1 1 300px;max-width:440px}
.mx-sel select{font:inherit;color:var(--text);background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 10px;width:100%}
.mx-chips{display:flex;flex-wrap:wrap;gap:6px}
.mx-chip{font:inherit;font-size:13px;color:var(--text);background:var(--card);border:1px solid var(--line);border-radius:999px;padding:5px 12px;cursor:pointer}
.mx-chip[aria-pressed="true"]{border-color:var(--c,var(--text));box-shadow:inset 0 0 0 1px var(--c,var(--text))}
.mx-chip[aria-pressed="false"]{opacity:.5}.mx-chip[aria-pressed="false"] .dot{background:var(--track)!important}
.mx-chip.mx-all{color:var(--muted)}
.mx-row{display:grid;grid-template-columns:minmax(140px,1.2fr) 92px minmax(120px,2fr) minmax(150px,1fr);gap:10px;align-items:center;padding:7px 0;border-bottom:1px solid var(--line);font-size:13px}
.mx-v{text-align:right;font-weight:650;font-variant-numeric:tabular-nums;white-space:nowrap}
.mx-tr{position:relative;height:14px;background:var(--track);border-radius:4px}.mx-tr i{position:absolute;top:0;bottom:0;border-radius:4px}
.mx-tr b{position:absolute;top:-3px;bottom:-3px;width:1px;background:var(--muted)}
.mx-pc{display:inline-block;min-width:40px;text-align:center;color:#fff;font-weight:700;font-size:12px;border-radius:4px;padding:1px 6px}
@media (max-width:640px){.mx-row{grid-template-columns:1fr 80px;}.mx-tr{grid-column:1/-1}.mx-q{grid-column:1/-1}}
.toprow{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px;margin-bottom:16px;align-items:stretch}
.toprow .kpis{margin-bottom:0;grid-template-columns:repeat(3,minmax(0,1fr));grid-auto-rows:1fr;height:100%}
.toprow .kpi{display:flex;flex-direction:column;justify-content:center}
.toprow .kpi .v{font-size:30px}
@media (max-width:560px){.toprow .kpis{grid-template-columns:repeat(2,minmax(0,1fr))}}
.rd-w{fill:transparent;cursor:help;outline:none}.rd-w:hover,.rd-w:focus{fill:var(--text);fill-opacity:.07}
.rd-t.sm{font-size:9px}.rd-ax.sm{font-size:11px}
@media (max-width:900px){.toprow{grid-template-columns:1fr}}
.rd{width:100%;height:auto;display:block;max-width:620px;margin:0 auto;overflow:visible}
.rd-rim{fill:none;stroke:var(--track);stroke-width:22}.rd-bg{fill:var(--card)}
.rd-b1{fill:var(--track);opacity:.55}.rd-b2{fill:var(--card)}
.rd-spoke{stroke:var(--line);stroke-width:1}
.rd-med{fill:none;stroke:var(--muted);stroke-width:1.5;stroke-dasharray:5 4}
.rd-poly{fill-opacity:.38;stroke-width:2.5;stroke-linejoin:round;transition:opacity .15s}
.rd-v{stroke:var(--card);stroke-width:1.5;cursor:default}
.rd-t{font-size:9px;fill:var(--muted);text-anchor:middle;paint-order:stroke;stroke:var(--card);stroke-width:3px;pointer-events:none;font-variant-numeric:tabular-nums}
.rd-ax{font-size:12px;font-weight:650;fill:var(--text)}
.rd.focus .rd-p{opacity:.12}.rd.focus .rd-p.on{opacity:1}.rd.focus .rd-p.on .rd-poly{fill-opacity:.5}
.rd-legend{display:flex;flex-wrap:wrap;gap:8px;justify-content:center;margin-top:8px}
.rd-legend button{font:inherit;font-size:13px;color:var(--text);background:var(--card);border:1px solid var(--line);border-radius:999px;padding:4px 12px;cursor:pointer}
.rd-legend button:hover,.rd-legend button:focus{border-color:var(--muted)}
.stars{font-size:22px;letter-spacing:1px;white-space:nowrap}.stars b{color:#f2a600;font-weight:400}.stars i{font-style:normal;color:var(--track)}
.stars b.half{background:linear-gradient(90deg,#f2a600 50%,var(--track) 50%);-webkit-background-clip:text;background-clip:text;color:transparent}
.hero-stars{margin-left:auto;display:flex;flex-direction:column;align-items:center;gap:2px;padding:10px 14px;border:1px solid var(--line);border-radius:12px;background:var(--card);cursor:help;outline:none}
.hero-stars:hover,.hero-stars:focus{border-color:var(--muted)}.hero-stars .l{font-size:10px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}
.hero-stars .n{font-size:12px;color:var(--muted)}
.hov{cursor:help;outline:none}
.hero-name{flex:1 1 320px;min-width:0}@media (min-width:900px){.hero{flex-wrap:nowrap}}
.cl-main{display:inline-flex;flex-direction:column;align-items:center;gap:4px}
.cl-row{display:grid;grid-template-columns:minmax(130px,1fr) minmax(140px,2fr) 50px 150px 110px;gap:12px;align-items:center;padding:7px 0;border-bottom:1px solid var(--line);font-size:13px}
.cl-bar{position:relative;height:12px;background:var(--track);border-radius:4px}.cl-bar i{position:absolute;top:0;bottom:0;border-radius:3px}
.cl-bar b{position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:var(--muted)}
.cl-top{display:flex;flex-wrap:wrap;gap:28px;align-items:center;margin:6px 0 4px}.cl-facts{display:flex;gap:36px;flex-wrap:wrap}
.cl-facts .big{font-size:26px;font-weight:650;font-variant-numeric:tabular-nums}
.cg{width:240px;height:auto;display:block}.cg-n{font-size:34px;font-weight:750;text-anchor:middle;fill:var(--text);font-variant-numeric:tabular-nums}
.cg-t{font-size:10px;fill:var(--muted);text-anchor:middle}.cg-tier{text-align:center;font-weight:700;font-size:15px;margin-top:-2px}
.cg-chip{display:inline-flex;align-items:center;justify-content:center;min-width:40px;height:32px;border-radius:16px;color:#fff;font-weight:750;font-size:16px}
@media (max-width:640px){.cl-row{grid-template-columns:1fr 60px}.cl-bar{grid-column:1/-1}}
.cl-row .n{text-align:right;font-variant-numeric:tabular-nums}
.pos-wrap{display:grid;grid-template-columns:minmax(260px,400px) 1fr;gap:20px;align-items:start}
@media (max-width:760px){.pos-wrap{grid-template-columns:1fr}}
.posp{width:100%;height:auto;display:block}.pt-bg{fill:var(--track);opacity:.5;stroke:var(--pitch);stroke-width:1.5}
.pos-c{font-size:13px;font-weight:700;text-anchor:middle;pointer-events:none}.pos-f{font-size:11px;font-weight:600;text-anchor:middle;pointer-events:none;font-variant-numeric:tabular-nums}
.pos-m rect{transition:transform .12s}.pos-m:hover rect,.pos-m:focus rect{stroke:var(--text);stroke-width:2}
.pos-row{display:grid;grid-template-columns:32px 1fr 48px;gap:8px;align-items:center;padding:6px 0;border-bottom:1px solid var(--line);font-size:13px}
.pos-fit{text-align:center;border-radius:4px;font-weight:700;padding:2px 0;font-variant-numeric:tabular-nums}
#tip .ln .c br+.c{display:block}
.legend{display:flex;flex-wrap:wrap;gap:10px;font-size:12px;color:var(--muted)}.legend span{display:inline-flex;align-items:center;gap:5px}.legend b{width:10px;height:10px;border-radius:3px;display:inline-block}
"""

TIP_JS = """<div id="tip" role="tooltip"></div><script>
(function(){
  var tip=document.getElementById('tip');
  function show(card){
    var h=card.getAttribute('data-tip'); if(!h){var t=card.querySelector('template'); if(!t) return; h=t.innerHTML;}
    tip.innerHTML=h; tip.classList.toggle('wide', card.classList.contains('hov')); tip.classList.add('on');
    var r=card.getBoundingClientRect(), w=tip.offsetWidth, h=tip.offsetHeight;
    var x=Math.min(Math.max(8, r.left+r.width/2-w/2), window.innerWidth-w-8);
    var y=r.top-h-10; if(y<8) y=r.bottom+10;
    tip.style.left=x+'px'; tip.style.top=y+'px';
  }
  function hide(){tip.classList.remove('on');}
  document.querySelectorAll('.tl-card, .hov').forEach(function(c){
    c.addEventListener('mouseenter',function(){show(c)}); c.addEventListener('focus',function(){show(c)});
    c.addEventListener('mouseleave',hide); c.addEventListener('blur',hide);
  });
  window.addEventListener('scroll',hide,{passive:true});
})();
</script>"""


def rt_chip(r: float, large: bool | str = False) -> str:
    if r is None or (isinstance(r, float) and np.isnan(r)):
        return "<span class='rt' style='background:var(--track);color:var(--muted)'>–</span>"
    bg, fg, name = R.band(r)
    size = " xl" if large == "xl" else (" lg" if large else "")
    txt = "10" if r >= 9.95 else f"{r:.1f}"
    return f"<span class='rt{size}' style='background:{bg};color:{fg}' title='{name}'>{txt}</span>"


def scale_strip() -> str:
    """The 3.0 → 10 rating scale, with lowest / starting / highest markers."""
    marks = {3.0: "Lowest", 6.5: "Start", 10.0: "Highest"}
    tiles = "".join(f"<div class='st'><i>{marks.get(v, '')}</i>{rt_chip(v)}</div>"
                    for v in (3.0, 4.0, 5.0, 6.0, 6.5, 7.0, 8.0, 9.0, 10.0))
    return f"<div class='scale' aria-label='Rating scale 3.0 to 10'>{tiles}</div>"


def comps_card(md, pid: str, name: str, line: str, color: str) -> str:
    from . import comps as CP
    img_dir, meta = md.out_dir / "img", md.out_dir / "img" / "photos.json"
    pct = md.pct.loc[pid]
    d = md.ours_rows[md.ours_rows.player_id == pid]
    counts = d.line.value_counts()
    line_mix = {ln: n / counts.sum() for ln, n in counts.items() if ln in CP.WEIGHTS}
    hz = md.heights.loc[pid] if pid in md.heights.index else None
    height = float(hz.height) if hz is not None else np.nan
    peer_pp = md.pool[(md.pool.line == line) & (md.pool.gp >= 3)]
    mix_txt = ", ".join(f"{ln} {v * 100:.0f}%" for ln, v in sorted(line_mix.items(), key=lambda kv: -kv[1]))
    zone_txt = (f"{hz.def_share * 100:.0f}% own third · {hz.mid_share * 100:.0f}% middle · {hz.att_share * 100:.0f}% final third"
                if hz is not None else "no zone data")

    cards = []
    for i, c in enumerate(CP.comps(pct, line_mix, height), 1):
        ph = CP.fetch_photo(c["name"], c["title"], img_dir, meta)
        initials = "".join(w[0] for w in c["name"].split()[:2])
        img = (f"<img src='img/{ph['file']}' alt='{html.escape(c['name'])}' loading='lazy'>" if ph
               else f"<div class='ini'>{html.escape(initials)}</div>")
        bars = ""
        for key in c["show"]:
            me, them = pct.get(key, np.nan), c["profile"][key]
            mt = M.BY_KEY.get(key)
            per_game = f"{mval(mt, md.ours.at[pid, key])} per game (peer median {mval(mt, peer_pp[key].median())})" if mt else ""
            tip = f"{CP.LABEL[key]}: {name} {fmt(me, 0)}th pctl, {per_game} · {c['name']} ~{them}th pctl"
            bars += (f"<span>{CP.LABEL[key].split(' /')[0]}</span><div class='tw' title='{html.escape(tip)}'>"
                     f"<span style='width:{0 if np.isnan(me) else max(3, me)}%;background:{color}'></span>"
                     f"<span style='width:{max(3, them)}%;background:#9c9c9c'></span></div>")
        bars += (f"<span>Pitch height</span><div class='tw' title='{html.escape(name)} operates {CP.height_word(height)} "
                 f"({fmt(height, 0)}) · {html.escape(c['name'])} {CP.height_word(c['height'])} ({c['height']})'>"
                 f"<span style='width:{0 if np.isnan(height) else max(3, height)}%;background:{color}'></span>"
                 f"<span style='width:{max(3, c['height'])}%;background:#9c9c9c'></span></div>")
        why = ("Closest on: " + ", ".join(CP.LABEL[k] for k in c["closest"])
               + (f" · Biggest gap: {CP.LABEL[c['biggest']]}" if c["biggest"] else ""))
        credit = (f"<div class='cr'>Photo: <a href='{html.escape(ph['page'])}' target='_blank' rel='noopener'>Wikipedia</a></div>"
                  if ph and ph.get("page") else "")
        sim_bg = R.band(5 + c["sim"] / 20)[0]
        breakdown = (f"Stat gap {c['stat_d']:.0f} · height gap {c['h_d']:.0f} · position penalty {c['role_d']:.0f} "
                     f"(lower is closer)")
        cards.append(
            f"<div class='comp'><div class='ph'>{img}<span class='rank'>#{i}</span>"
            f"<span class='sim rt' style='background:{sim_bg};color:#fff' title='{html.escape(breakdown)}'>{c['sim']:.0f}%</span></div>"
            f"<div class='bd'><div class='nm'>{html.escape(c['name'])}</div>"
            f"<div class='tg'>{CP.ROLE_NAME[c['role']]} · operates {CP.height_word(c['height'])}</div>"
            f"<div class='cmp'>{bars}</div><div class='sh'>{html.escape(why)}</div>{credit}</div></div>")
    return f"""
<div class="card full"><h2>Real-world player comps</h2>
<div class="sub">Matched on <b>per-game stats as percentiles</b> (13 stats, weighted for a {line}), <b>where they operate</b>
and <b>position</b>. {html.escape(name)} has played {mix_txt}; wins and loses the ball {zone_txt}, so operates
<b>{CP.height_word(height)}</b> (pitch height {fmt(height, 0)}/100).</div>
<div class="sub"><span class="dot" style="background:{color}"></span>{html.escape(name)}: percentile vs Pro Clubs {line}s
<span class="dot" style="background:#9c9c9c;margin-left:8px"></span>real player: estimated percentile vs real players at their position.
Hover a bar for per-game numbers, or the match % for the score breakdown. Real-player figures are estimates from public scouting data, not a live feed.</div>
<div class="comps">{''.join(cards)}</div></div>"""


def timeline(d: pd.DataFrame, n: int = 10) -> str:
    """Last n matches, oldest → newest, each a rating card with a hover breakdown."""
    last = d.sort_values("match_timestamp").tail(n)
    cards = []
    for _, g in last.iterrows():
        res = "W" if g.outcome == "win" else "L" if g.outcome == "loss" else "D"
        parts = sorted(g.fc_parts.items(), key=lambda kv: kv[1][0], reverse=True)
        pos = [p for p in parts if p[1][0] > 0][:5]
        neg = sorted([p for p in parts if p[1][0] < 0], key=lambda kv: kv[1][0])[:4]

        def ln(lab, v, cnt, cls):
            c = f"×{cnt:.0f}" if cnt and lab != "Clean sheet" else ""
            return (f"<div class='ln'><span>{html.escape(lab)}</span><span class='c'>{c}</span>"
                    f"<span class='v {cls}'>{v:+.2f}</span></div>")
        bg, fg, band_name = R.band(g.fc_rating)
        ga = " ".join(x for x in ("⚽" * int(g.goals), "🅰" * int(g.assists)) if x)
        tip = (f"<div class='hd'>{rt_chip(g.fc_rating, True)}<div><div class='t'>{band_name}</div>"
               f"<div class='sub'>vs {html.escape(str(g.opp))} · {res} {g.goals_for}-{g.goals_against}<br>"
               f"{g.when.strftime('%a %b %d, %I:%M %p')} · {g.line}</div></div></div>"
               f"<div class='sub'>Starts at 6.50 → {g.fc_rating:.1f}</div>"
               f"<div class='sec'>Lifted by</div>{''.join(ln(l, v, c, 'pos') for l, (v, c) in pos) or '<div class=sub>—</div>'}"
               f"<div class='sec'>Dragged down by</div>{''.join(ln(l, v, c, 'neg') for l, (v, c) in neg) or '<div class=sub>—</div>'}"
               f"<div class='sec'>Line</div><div class='sub'>{int(g.goals)}G {int(g.assists)}A · {int(g.shots)} shots · "
               f"{int(g.passes_made)}/{int(g.pass_attempts)} passes · EA rating {g.rating:.1f}"
               f"{' · reduced (no hidden counters)' if g.fc_reduced else ''}</div>")
        cards.append(
            f"<div class='tl-card' tabindex='0' aria-label='{html.escape(str(g.opp))} {res} {g.goals_for}-{g.goals_against}, rating {g.fc_rating:.1f}'>"
            f"<div class='d'>{g.when.strftime('%b %d')}</div><div class='o'>{html.escape(str(g.opp))}</div>"
            f"{rt_chip(g.fc_rating, True)}<div class='s {res}'>{res} {g.goals_for}-{g.goals_against}</div>"
            f"<div class='ga'>{ga}</div><template>{tip}</template></div>")
    return f"<div class='tl'>{''.join(cards)}</div>"


def band_strip(ratings: pd.Series) -> str:
    total = len(ratings) or 1
    segs, leg = "", ""
    for lo, bg, fg, name in reversed(R.BANDS):
        hi = min((b[0] for b in R.BANDS if b[0] > lo), default=10.01)
        n = int(((ratings >= lo) & (ratings < hi)).sum())
        rng = f"{lo:.1f}+" if lo == 9.0 else (f"<{hi:.1f}" if lo == 0 else f"{lo:.1f}–{hi - 0.1:.1f}")
        if n:
            segs += f"<i style='width:{n / total * 100:.2f}%;background:{bg}' title='{name} ({rng}): {n} games'></i>"
        leg += f"<span><b style='background:{bg}'></b>{rng} {name} · {n}</span>"
    return f"<div class='bands'>{segs}</div><div class='legend'>{leg}</div>"

THEME_JS = """<script>
(function(){
  function dark(){var t=document.documentElement.dataset.theme;if(t)return t==='dark';return matchMedia('(prefers-color-scheme: dark)').matches;}
  function apply(){
    if(!window.Plotly)return;
    var d=dark(), ink=d?'#efefef':'#191919', ring=d?'#191919':'#ffffff';
    document.querySelectorAll('.js-plotly-plot').forEach(function(el){
      Plotly.relayout(el,{'font.color':ink});
      var idx=[],cols=[];
      (el.data||[]).forEach(function(tr,i){if(tr.type!=='heatmap'&&tr.marker&&tr.marker.line&&tr.marker.line.width>0){idx.push(i);cols.push(ring);}});
      if(idx.length)Plotly.restyle(el,{'marker.line.color':cols},idx);
    });
  }
  window.addEventListener('load',apply);
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change',apply);
})();
</script>"""


def slug(name: str) -> str:
    return "player-" + re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") + ".html"


def fmt(v, places=1, pct=False) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{v:.{places}f}" + ("%" if pct else "")


def mval(m: M.Metric, v) -> str:
    return fmt(v, m.places, m.pct)


def table(df: pd.DataFrame, num_cols=frozenset(), raw_cols=frozenset()) -> str:
    head = "".join(f"<th class='{'n' if c in num_cols else ''}'>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join(
        "<tr>" + "".join(
            f"<td class='{'n' if c in num_cols else ''}'>{r[c] if c in raw_cols else html.escape(str(r[c]))}</td>"
            for c in df.columns) + "</tr>" for _, r in df.iterrows())
    return f"<div class='tbl'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def pct_color(p: float) -> str:
    """Diverging red <-> gray <-> blue by percentile."""
    if np.isnan(p):
        return "#9c9c9c"
    lo, mid, hi = np.array([236, 70, 71]), np.array([190, 190, 190]), np.array([37, 125, 224])
    t = p / 100
    c = lo + (mid - lo) * (t / 0.5) if t < 0.5 else mid + (hi - mid) * ((t - 0.5) / 0.5)
    return "#%02x%02x%02x" % tuple(int(x) for x in c)


def page(title: str, active: str, players: list[str], body: str) -> str:
    links = [("index.html", "Club overview"), ("ranking.html", "Club ranking")] + [(slug(n), n) for n in players]
    nav = "<nav><a class='brand' href='index.html'>4thFloor</a>" + "".join(
        f"<a href='{h}' class='{'on' if h == active else ''}'>{html.escape(t)}</a>" for h, t in links) + "</nav>"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&display=swap" rel="stylesheet">
<style>{CSS}</style><script src="plotly.min.js"></script></head><body><div class="wrap">{nav}{body}
<footer>Data: EA Pro Clubs API via ClubsXI. EA records human players only, so team figures exclude AI teammates.
† = hidden EA counter whose meaning is likely but not fully confirmed (see FC-27-ClubsXI/docs/04-hidden-counters.md).
Percentiles compare against Pro Clubs players found in our opponents' match histories; the pool grows with every poll. Not affiliated with EA.</footer>
</div>{THEME_JS}{TIP_JS}</body></html>"""


# ============================================================================= build

class Model:
    """Everything the pages need, computed once."""

    def __init__(self, conn: sqlite3.Connection):
        rows = D.load_rows(conn)
        self.xg_a, self.xg_b, self.xg_n = D.fit_xg(rows)
        rows["xg"] = (rows.inbox_shots * self.xg_a + rows.outbox_shots * self.xg_b).fillna(
            rows.shots * (self.xg_a + self.xg_b) / 2)
        rows = R.compute(rows)
        self.fc_k = rows.attrs.get("fc_k")
        self.rows = rows
        self.matches = D.load_matches(conn)
        self.members = D.load_members(conn)
        self.overall = D.load_overall(conn)
        try:
            self.ladder = LD.solve(conn, LD.load_cfg())
        except Exception as e:  # never let the ladder break the site
            print(f"Season ladder skipped: {e}")
            self.ladder = None

        self.ours_rows = rows[rows.club_id == D.CLUB_ID].copy()
        order, opp = dict(zip(self.matches.match_id, self.matches.n)), dict(zip(self.matches.match_id, self.matches.opp_name))
        self.ours_rows["n"] = self.ours_rows.match_id.map(order)
        self.ours_rows["opp"] = self.ours_rows.match_id.map(opp).fillna("?")
        self.pool_rows = rows[(rows.club_id != D.CLUB_ID) & (rows.validity == "ok")]

        # Advanced metrics: league rates and models from every clean player-game.
        self.league = A.league(rows[rows.validity == "ok"])
        cm = pd.read_sql_query("SELECT mc.match_id, mc.club_id, mc.outcome, m.validity FROM match_clubs mc "
                               "JOIN matches m ON m.match_id = mc.match_id", conn)
        cm["pts"] = cm.outcome.map({"win": 3, "draw": 1, "loss": 0})
        self.ours = M.per_player(self.ours_rows).join(A.per_player(self.ours_rows, self.league, cm))
        self.pool = M.per_player(self.pool_rows).join(
            A.per_player(self.pool_rows, self.league, cm[cm.validity == "ok"]))
        self.ours["impact_score"] = np.nan
        self.pool["impact_score"] = np.nan
        pool_q = self.pool[self.pool.gp >= 3]
        # Pass 1: percentiles -> impact score; pass 2: percentiles including the impact score.
        pct, _ = M.percentiles(self.ours, self.pool)
        pool_pct, _ = M.percentiles(pool_q, self.pool)
        self.ours["impact_score"] = A.impact_score(pct, self.ours.line)
        self.pool.loc[pool_q.index, "impact_score"] = A.impact_score(pool_pct, pool_q.line)
        pool_q = self.pool[self.pool.gp >= 3]
        self.pct, self.peers_n = M.percentiles(self.ours, self.pool)
        # Every pool player vs the rest of the pool, for the style maps and the metric explorer.
        pool_pct, _ = M.percentiles(pool_q, self.pool)
        self.pool_pct = pool_pct
        dq = pool_q.groupby("line")[["decision_quality", "completion_above_exp"]].median()
        self.quadrant = {pid: A.quadrant(r.decision_quality, r.completion_above_exp,
                                         *(dq.loc[r.line] if r.line in dq.index else (np.nan, np.nan)))
                         for pid, r in self.ours.iterrows()}
        self.all_cats = M.category_scores(pd.concat([self.pct, pool_pct]))
        self.everyone = pd.concat([self.ours, pool_q])

        self.cats = M.category_scores(self.pct)
        self.ours["overall"] = M.overall_rating(self.cats, self.ours.line)
        self.ranks = M.club_ranks(self.ours)
        self.names = sorted(self.ours.name)
        self.colors = {n: C.SERIES[i % len(C.SERIES)] for i, n in enumerate(self.names)}
        self.pid = {r["name"]: pid for pid, r in self.ours.iterrows()}
        from .comps import pitch_height, calibrate_height
        self.heights = pitch_height(rows)
        lines = pd.concat([self.pool.line, self.ours.line])
        self.heights["height_raw"] = self.heights.height
        self.heights["height"] = calibrate_height(self.heights, lines[~lines.index.duplicated()])
        self.impact = IM.compute(conn, rows)
        self.clutch, self.clutch_games = CL.compute(self.ours_rows, self.ladder)

    def peers_of(self, pid) -> pd.DataFrame:
        line = self.ours.at[pid, "line"]
        ids = self.pool[(self.pool.line == line) & (self.pool.gp >= 3)].index
        return self.pool_rows[self.pool_rows.player_id.isin(ids)]


def overview(md: Model) -> str:
    m, o = md.matches, md.overall
    W, Dr, L = ((m.outcome == k).sum() for k in ("win", "draw", "loss"))
    gp = len(m)
    form = "".join(f"<span class='{c}'>{c}</span>" for c in
                   ["W" if x == "win" else "L" if x == "loss" else "D" for x in m.outcome.tail(5)])
    team_xg = md.ours_rows.groupby("match_id").xg.sum().mean() if len(md.ours_rows) else np.nan
    kpis = [(f"{W}-{Dr}-{L}", "Record (W-D-L)"), (o.get("skillRating", "–"), "Skill rating"),
            (f"{(W / gp * 100) if gp else 0:.0f}%", "Win rate"),
            (f"{m.gf.mean():.1f}–{m.ga.mean():.1f}" if gp else "–", "Goals for–against / game"),
            (f"{m.gd.sum():+d}" if gp else "–", "Goal difference"), (fmt(team_xg, 2), "Human xG per game"),
            (form or "–", "Form (last 5)")]
    kpi_html = "".join(f"<div class='kpi'><div class='v {'form' if 'span' in str(v) else ''}'>{v}</div>"
                       f"<div class='l'>{l}</div></div>" for v, l in kpis)

    real = m[~m.forfeit]
    ins = []
    if gp:
        ins.append(f"{W}-{Dr}-{L} overall; {gp - len(real)} of {gp} games ended by opponent forfeit/DNF. Excluding those: "
                   f"{(real.outcome == 'win').sum()}W {(real.outcome == 'loss').sum()}L, "
                   f"{real.gf.mean():.2f} scored / {real.ga.mean():.2f} conceded per game.")
        tough = real[real.opp_winrate >= 0.5]
        ins.append(f"Against opponents who win ≥50% of their other games: "
                   f"{(tough.outcome == 'win').sum()}-{(tough.outcome == 'loss').sum()} in {len(tough)} games.")
    best = md.ours.sort_values("overall", ascending=False)
    if len(best):
        top = best.iloc[0]
        ins.append(f"Top club rating: <a href='{slug(top['name'])}'>{html.escape(top['name'])}</a> "
                   f"({top.overall:.0f}/100). Full breakdown on the <a href='ranking.html'>Club ranking</a> page.")
    s = md.ours_rows.sum(numeric_only=True)
    g = md.ours_rows.match_id.nunique() or 1
    ins.append(f"Our humans lose the ball {s.ball_lost / g:.1f} times a game and recover it {s.ball_won / g:.1f} times; "
               f"{s.ball_lost_def / g:.1f} losses per game come in our own third.")

    pp = md.ours.sort_values(["goals_total", "assists_total"], ascending=False)
    lb = pd.DataFrame({
        "Player": [f"<span class='dot' style='background:{md.colors[n]}'></span><a href='{slug(n)}'>{html.escape(n)}</a>" for n in pp.name],
        "Line": pp.line, "GP": pp.gp, "G": pp.goals_total.astype(int), "A": pp.assists_total.astype(int),
        "xG": pp.xg_total.map(lambda v: fmt(v, 2)), "G − xG": (pp.goals_total - pp.xg_total).map(lambda v: f"{v:+.2f}"),
        "Key passes† /g": pp.key_passes.map(fmt), "Hockey A /g": pp.hockey_assists.map(lambda v: fmt(v, 2)),
        "Pass %": pp.pass_pct.map(lambda v: fmt(v, 0, True)), "Recov /g": pp.ball_won.map(fmt),
        "Lost /g": pp.ball_lost.map(fmt), "FC Rating": pp.fc_rating.map(lambda v: rt_chip(round(v, 2))),
        "EA": pp.rating.map(fmt), "Club rating": pp.overall.map(lambda v: fmt(v, 0)),
    })
    num = set(lb.columns) - {"Player", "Line"}

    log = pd.DataFrame({
        "#": m.n, "When": m.when.dt.strftime("%a %b %d · %I:%M %p"), "Type": m.match_type.str.replace("Match", "", regex=False),
        "Opponent": m.opp_name.fillna("?"), "Score": [f"{a}-{b}" for a, b in zip(m.gf, m.ga)],
        "Result": [("W" if o == "win" else "L" if o == "loss" else "D") + (" (DNF)" if f else "") for o, f in zip(m.outcome, m.forfeit)],
        "Humans": [f"{a}v{b}" for a, b in zip(m.our_humans, m.opp_humans.fillna(0).astype(int))],
        "Opp win% elsewhere": [f"{w * 100:.0f}% ({n})" if n else "–" for w, n in zip(m.opp_winrate, m.opp_sample)],
        "Division": [ladder_div(md, mid) for mid in m.match_id],
        "Stakes": [ladder_stake(md, mid) for mid in m.match_id],
    })
    generated = datetime.now(D.TZ).strftime("%b %d, %Y %I:%M %p %Z")
    body = f"""
<header><div><h1>{D.CLUB_NAME}</h1><div class="sub"><span class="pill">{D.LEAGUE}</span><span class="pill">EA FC 27 · Pro Clubs</span><span class="pill">Club ID {D.CLUB_ID}</span></div></div>
<div class="sub">Updated {generated} · {gp} matches tracked</div></header>
<div class="kpis">{kpi_html}</div>
<div class="grid">
<div class="card full"><h2>Key insights</h2><ul class="ins">{''.join(f'<li>{x}</li>' for x in ins)}</ul></div>
{ladder_card(md)}
<div class="card"><h2>Results by match</h2><div class="sub">Goal difference per game (* = opponent forfeit/DNF). Hover for opponent strength.</div>{C.to_div(C.results(m))}</div>
<div class="card"><h2>Match rating trend</h2><div class="sub">EA match rating per player, per game.</div>{C.to_div(C.rating_trend(md.ours_rows, m, md.colors))}</div>
<div class="card full"><h2>Squad stats</h2><div class="sub">Click a name for the full player profile. Per-game values over full appearances. xG model fitted on {md.xg_n} player-games (in-box shot = {md.xg_a:.2f} goals, outside = {md.xg_b:.2f}).</div>{table(lb, num, {"Player", "FC Rating"})}</div>
<div class="card"><h2>Finishing: goals vs xG</h2><div class="sub">Above the dotted line = scoring more than the chances suggest.</div>{C.to_div(C.finishing(md.ours, md.colors))}</div>
<div class="card"><h2>Where the ClubsXI score comes from</h2><div class="sub">Action-based score per game, split by action.</div>{C.to_div(C.score_breakdown(md.ours_rows))}</div>
<div class="card full"><h2>Passing profile</h2><div class="sub">From EA's hidden pass counters.</div>{C.to_div(C.passing(md.ours_rows, md.colors))}</div>
<div class="card"><h2>Possession won and lost by third</h2><div class="sub">Team totals for our human players, per game.</div>{C.to_div(C.possession_thirds(md.ours_rows))}</div>
<div class="card full"><h2>Match log</h2><div class="sub">Stakes come from the season ladder replay; a % means some of the possible orders of unrecorded games disagree.</div>{table(log, {"#"})}</div>
</div>"""
    return page("4thFloor Club Analytics", "index.html", md.names, body)


def ladder_div(md: Model, mid: str) -> str:
    r = md.ladder
    c = r.divs.get(mid) if r is not None and r.ok else None
    if not c:
        return "–"
    d, n = c.most_common(1)[0]
    share = n / sum(c.values())
    return LD.div_name(d).replace("Division ", "Div ") + (f" ({share:.0%})" if share < 0.995 else "")


def ladder_stake(md: Model, mid: str) -> str:
    r = md.ladder
    lab = r.label(mid) if r is not None and r.ok else None
    if lab is None:
        return "–"
    cat, txt, share = lab
    return txt + (f" ({share:.0%})" if share < 0.995 else "")


def ladder_card(md: Model) -> str:
    r = md.ladder
    if r is None:
        return ""
    head = "<div class='card full'><h2>Season ladder</h2>"
    if r.needs:
        return (head + f"<div class='sub'>Waiting on {len(r.needs)} answer(s) about division rules. Run "
                "<code>.venv\Scripts\python main.py</code> in a terminal and answer the questions; they are asked once "
                "and saved in ladder.json.</div></div>")
    if not r.ok:
        return head + f"<div class='sub'>{html.escape(r.message)}</div></div>"
    (now, n), = r.finals.most_common(1)
    conf = n / r.paths
    m = md.matches[md.matches.match_type == "leagueMatch"]
    rows = []
    for cat, label in LD.CATEGORIES.items():
        sel = [o for mid, o in zip(m.match_id, m.outcome) if (r.label(mid) or ("", "", 0))[0] == cat]
        if not sel:
            continue
        w, d, l = (sum(1 for o in sel if o == k) for k in ("win", "draw", "loss"))
        rows.append({"Situation": label, "Games": len(sel), "W-D-L": f"{w}-{d}-{l}",
                     "Points / game": f"{(3 * w + d) / len(sel):.2f}"})
    unsure = sum(1 for mid in m.match_id if (r.label(mid) or ("", "", 1))[2] < 0.995)
    sf = LD.load_cfg().get("start_from")
    first = m[m.match_id == sf["before_match"]] if sf else m.iloc[:0]
    notes = [f"Counting starts {first.when.iloc[0]:%b %d} (vs {html.escape(str(first.opp_name.iloc[0]))}) in {LD.div_name(r.start_div)}; "
             f"earlier games are not labelled." if len(first) else f"League play started in {LD.div_name(r.start_div)}."]
    if r.missing_games:
        notes.append(f"{r.missing_games} league games were played while the collector was off. Every possible order of "
                     f"their results was replayed; {r.paths} fit EA's promotion and relegation counters"
                     + (f", and {unsure} recorded games get a different label in some of them (shown with a %)." if unsure else "."))
    tbl = table(pd.DataFrame(rows), {"Games", "Points / game"}) if rows else ""
    return (head + f"<div class='sub'>Replayed from every league result with the division rules in ladder.json.</div>"
            f"<div class='kpis'><div class='kpi'><div class='v' style='font-size:20px'>{html.escape(now)}</div>"
            f"<div class='l'>Now{f' ({conf:.0%} of replays)' if conf < 0.995 else ''}</div></div></div>"
            f"{tbl}<ul class='ins'>{''.join(f'<li>{x}</li>' for x in notes)}</ul></div>")


def stars_block(md: Model, pid: str) -> str:
    imp = md.impact
    if imp is None or imp.empty or pid not in imp.index:
        return ""
    r = imp.loc[pid]
    names = {i: md.ours.at[i, "name"] for i in md.ours.index}
    tip = IM.explain(r, html.escape(md.ours.at[pid, "name"]), {k: html.escape(v) for k, v in names.items()}, len(imp))
    return (f"<div class='hero-stars hov' tabindex='0' data-tip='{html.escape(tip, quote=True)}'>"
            f"{IM.stars_html(r.stars)}<div class='l'>Impact</div>"
            f"<div class='n'>{r.n_with} with · {r.n_without} without</div></div>")


def clutch_card(md: Model, pid: str) -> str:
    c, gw = md.clutch, md.clutch_games
    name = md.ours.at[pid, "name"]
    head = ("<div class='card full'><h2>Clutch index · promotion &amp; relegation games</h2>"
            "<div class='sub'>How much better or worse they play when a division is on the line, compared with their own normal level. "
            "50 = exactly as usual; higher = lifts their game, lower = drops off. Built from their match ratings in promotion and "
            "relegation games (from the season ladder, counted from the Dec 9 promotion series on); deciders and relegation matches "
            "count 1.5×, and a few games can only move it so far. Hover the dial for their best clutch games.</div>")
    if not gw:
        return head + "<div class='sub'>No promotion or relegation games recorded yet.</div></div>"
    me = c.loc[pid] if pid in c.index else None
    if me is None or not me.n:
        main = f"<div class='sub'>{html.escape(name)} hasn't played a full promotion or relegation game yet.</div>"
    else:
        best = CL.best_games(md.ours_rows, pid, gw)
        items = []
        for _, g in best.iterrows():
            res = "W" if g.outcome == "win" else "L" if g.outcome == "loss" else "D"
            diff = g.fc_rating - me.season
            items.append(f"<div class='ln' style='grid-template-columns:1fr auto'>"
                         f"<span><b>vs {html.escape(str(g.opp))}</b> · {res} {g.goals_for}-{g.goals_against} · {g.when:%b %d}<br>"
                         f"<span class='c'>{html.escape(gw[g.match_id][1])}</span><br>"
                         f"<span class='c'>{int(g.goals)}G {int(g.assists)}A · {int(g.passes_made)}/{int(g.pass_attempts)} passes</span></span>"
                         f"<span class='v {'pos' if diff >= 0 else 'neg'}'>{diff:+.2f}<br><span class='c'>vs usual</span></span></div>")
        tip = (f"<div class='hd'><span class='cg-chip' style='background:{CL.color(me['index'])}'>{me['index']:.0f}</span>"
               f"<div><div class='t'>{html.escape(name)} · {me.tier}</div>"
               f"<div class='sub'>{me.n} clutch game{'s' if me.n != 1 else ''}</div></div></div>"
               f"<div class='sec'>Best {len(best)} clutch game{'s' if len(best) != 1 else ''}</div>{''.join(items)}"
               f"<div class='sub' style='margin-top:6px'>+/− = that game's match rating minus their season average.</div>")
        w, d_, l = me.record
        main = (f"<div class='cl-top'><div class='cl-main hov' tabindex='0' data-tip='{html.escape(tip, quote=True)}'>"
                f"{CL.gauge(me['index'])}<div class='cg-tier' style='color:{CL.color(me['index'])}'>{me.tier}</div></div>"
                f"<div class='cl-facts'>"
                f"<div><div class='sub'>Under pressure vs usual</div><div class='big'>{me.raw - me.season:+.2f}</div>"
                f"<div class='sub'>rating points per clutch game, before the small-sample pull</div></div>"
                f"<div><div class='sub'>Clutch games</div><div class='big'>{me.n}</div><div class='sub'>Record {w}-{d_}-{l}</div></div>"
                f"</div></div>")
    squad = c[c.n > 0].join(md.ours[["name"]]).sort_values("index", ascending=False)
    rows = ""
    for i, r in squad.iterrows():
        left, width = (50, r["index"] - 50) if r["index"] >= 50 else (r["index"], 50 - r["index"])
        rows += (f"<div class='cl-row'><span>{'<b>' if i == pid else ''}{html.escape(r['name'])}{'</b>' if i == pid else ''}</span>"
                 f"<div class='cl-bar'><i style='left:{left:.1f}%;width:{width:.1f}%;background:{CL.color(r['index'])}'></i><b></b></div>"
                 f"<span class='n'><b>{r['index']:.0f}</b></span><span>{r.tier}</span>"
                 f"<span class='n'>{int(r.n)} · {r.record[0]}-{r.record[1]}-{r.record[2]}</span></div>")
    return (head + main + "<h3>Squad clutch ranking</h3><div class='cl-row sub'><span>Player</span><span>0 ← 50 → 100</span>"
            "<span class='n'>Index</span><span>Tier</span><span class='n'>Games · W-D-L</span></div>" + rows + "</div>")


def squad_radar_card(md: Model) -> str:
    svg_html, series = RD.squad_radar(md)
    legend = "".join(f"<button type='button' data-i='{i}'><span class='dot' style='background:{s['color']}'></span>"
                     f"{html.escape(s['name'])} <span class='sub'>{md.ours.at[md.pid[s['name']], 'line']}</span></button>"
                     for i, s in enumerate(series))
    return f"""
<div class="card full"><h2>Squad radar · everyone overlaid</h2>
<div class="sub">The same 16 all-round stats for every player, each as a percentile vs <b>their own position</b> (so a midfielder is compared
with midfielders). Edge = best, dashed circle = position median. Hover a name to bring that player forward; hover a section for what it means and everyone's values.</div>
{svg_html}<div class="rd-legend">{legend}</div></div>
<script>(function(){{var svg=document.getElementById('rd-squad'); if(!svg) return;
  document.querySelectorAll('.rd-legend button').forEach(function(b){{
    function on(){{svg.classList.add('focus'); svg.querySelectorAll('.rd-p').forEach(function(g){{g.classList.toggle('on', g.dataset.i===b.dataset.i)}});}}
    function off(){{svg.classList.remove('focus');}}
    b.addEventListener('mouseenter',on); b.addEventListener('focus',on); b.addEventListener('mouseleave',off); b.addEventListener('blur',off);
  }});}})();</script>"""


def ranking(md: Model) -> str:
    o = md.ours.sort_values("overall", ascending=False)
    cats = md.cats.loc[o.index]
    rk = pd.DataFrame({"name": o["name"], "overall": o.overall}).join(cats)

    # Leaders: the club's best in each headline stat.
    lead_keys = ["goals", "assists", "xg", "key_passes", "hockey_assists", "through_balls", "pass_pct",
                 "players_beaten", "ball_won", "interceptions", "tackles_made", "rating", "impact_score",
                 "completion_above_exp", "net_poss_total_p90", "goal_value_p90"]
    leaders = ""
    for k in lead_keys:
        mt = M.BY_KEY[k]
        s = md.ours[k].dropna()
        if s.empty:
            continue
        s = s.sort_values(ascending=not mt.up)
        who = md.ours.at[s.index[0], "name"]
        runner = (f"next: {html.escape(md.ours.at[s.index[1], 'name'])} {mval(mt, s.iloc[1])}" if len(s) > 1 else "")
        unit = " /g" if mt.unit == "per game" and not mt.pct and k != "rating" else ""
        leaders += (f"<div class='leader'><div class='l'>{mt.label}{mt.note}</div><div class='v'>{mval(mt, s.iloc[0])}{unit}</div>"
                    f"<div class='who'><span class='dot' style='background:{md.colors[who]}'></span>"
                    f"<a href='{slug(who)}'>{html.escape(who)}</a></div><div class='sub'>{runner}</div></div>")

    # Full rank table: metrics as rows, players as columns.
    cols = list(o.index)
    trs = ""
    has_gk = (md.ours.line == "GK").any()
    for cat in M.SECTIONS:
        ms = [x for x in M.METRICS if x.cat == cat and (has_gk or not x.gk)]
        if not ms:
            continue
        trs += f"<tr><td colspan='{len(cols) + 1}' style='padding-top:14px'><b>{cat}</b>{' <span class=sub>(style markers, not ranked)</span>' if cat == 'Style' else ''}</td></tr>"
        for mt in ms:
            tds = ""
            for pid in cols:
                r = md.ranks.at[pid, mt.key]
                badge = "" if np.isnan(r) else f"<span class='rk {'top' if r == 1 else ''}'>#{int(r)}</span>"
                p = md.pct.at[pid, mt.key]
                tds += (f"<td class='n {'rk1' if r == 1 else ''}' title='{fmt(p, 0)}th percentile vs position peers'>"
                        f"{mval(mt, md.ours.at[pid, mt.key])}{badge}</td>")
            trs += f"<tr><td>{mt.label}{mt.note}{' <span class=sub>(lower is better)</span>' if mt.up is False else ''}</td>{tds}</tr>"
    heads = "".join(f"<th class='n'><a href='{slug(md.ours.at[p, 'name'])}'>{html.escape(md.ours.at[p, 'name'])}</a></th>" for p in cols)
    rank_table = f"<div class='tbl'><table><thead><tr><th>Stat (per game)</th>{heads}</tr></thead><tbody>{trs}</tbody></table></div>"

    weights = "; ".join(f"{line}: " + ", ".join(f"{c} {w}%" for c, w in ws.items() if w) for line, ws in M.WEIGHTS.items() if line != "GK")
    imp = "; ".join(f"{line}: " + ", ".join(f"{M.BY_KEY[k].label} {w}" for k, w in ws.items())
                    for line, ws in A.IMPACT_WEIGHTS.items() if line in set(md.ours.line))

    # Goal-value model: what each action is worth in match goal difference, by line.
    gv = md.league["gv"]
    gv_lines = [ln for ln in ("ATK", "MID", "DEF", "GK") if ln in gv]
    gv_rows = "".join(
        "<tr><td>" + html.escape(A.GV_LABEL[f]) + "</td>" + "".join(
            f"<td class='n' style='color:{'var(--win)' if gv[ln]['coef'][j] > 0.02 else 'var(--loss)' if gv[ln]['coef'][j] < -0.02 else 'var(--muted)'}'>"
            f"{gv[ln]['coef'][j]:+.3f}</td>" for ln in gv_lines) + "</tr>"
        for j, f in enumerate(A.GV_FEATS))
    gv_card = (f"<div class='card full'><h2>How the goal value model scores actions</h2><div class='sub'>Ridge regression of match goal "
               f"difference on each player's per-90 actions, fitted per position on "
               + ", ".join(f"{gv[ln]['n']} {ln}" for ln in gv_lines) +
               " player-games (45+ minutes, every club). Each number = change in goal difference per extra action per 90. "
               "Goal value /90 = a player's per-90 actions minus the position average, times these. Team results drive the target, "
               "so treat it as a rough signal, not a verdict.</div>"
               f"<div class='tbl'><table><thead><tr><th>Action</th>{''.join(f'<th class=n>{ln}</th>' for ln in gv_lines)}</tr></thead>"
               f"<tbody>{gv_rows}</tbody></table></div></div>")
    body = f"""
<header><div><h1>Club ranking</h1><div class="sub">Who's doing what for 4thFloor, ranked within the club and scored against peers at the same position.</div></div></header>
<div class="grid">
<div class="card"><h2>Overall club rating</h2><div class="sub">0–100. Each stat is a percentile against same-position Pro Clubs players; categories are weighted by position. Hover for the category split.</div>{C.to_div(C.overall_bars(rk, md.colors))}</div>
<div class="card"><h2>Category scores</h2><div class="sub">Average percentile in each category. 50 = typical for the position.</div>{C.to_div(C.category_heatmap(cats, list(o["name"])))}</div>
{EX.build(md)}
<div class="card full"><h2>Club leaders</h2><div class="sub">Best per-game value in the club for each headline stat.</div><div class="leaders">{leaders}</div></div>
<div class="card"><h2>Style map: creating vs finishing</h2><div class="sub">Gray = {len(md.all_cats) - len(md.ours)} other Pro Clubs players. Top-right = does both.</div>{C.to_div(C.style_map(md.everyone, md.all_cats, list(o.index), md.colors, "Creating", "Finishing"))}</div>
<div class="card"><h2>Style map: ball security vs defending</h2><div class="sub">Passing (keeping the ball) against Defending (winning it back).</div>{C.to_div(C.style_map(md.everyone, md.all_cats, list(o.index), md.colors, "Passing", "Defending"))}</div>
<div class="card full"><h2>Every stat, ranked within the club</h2><div class="sub">#1 = best in the club. Hover a cell for that player's percentile against position peers.</div>{rank_table}</div>
<div class="card full"><h2>How the scores are built</h2><div class="sub"><b>Club rating:</b> category weights by position — {html.escape(weights)}.
Only the original stats count toward it; the advanced metrics are shown and percentiled but don't change it.</div>
<div class="sub"><b>Impact score:</b> weighted average of position-relative percentiles — {html.escape(imp)}.</div>
<div class="sub"><b>Per 90</b> uses EA's seconds played, so a half-length forfeit game counts as half. <b>Shrunk</b> success rates are
(successes + 15 × league rate) / (attempts + 15), so a 2-from-2 doesn't read as 100%. With few games per player, treat everything as early signals; it settles after about 15–20 games.</div></div>
{gv_card}
{V.build(md, rt_chip, slug)}
{squad_radar_card(md)}
</div>"""
    return page("4thFloor Club Ranking", "ranking.html", md.names, body)


def player(md: Model, pid: str) -> str:
    p = md.ours.loc[pid]
    name, color, line = p["name"], md.colors[p["name"]], p.line
    mem = md.members.get(name, {})
    pct, cats = md.pct.loc[pid], md.cats.loc[pid]
    d = md.ours_rows[md.ours_rows.player_id == pid].sort_values("n")
    peers = md.peers_of(pid)
    peer_pp = md.pool[(md.pool.line == line) & (md.pool.gp >= 3)]
    n_peers = int(md.peers_n.get(pid, 0))
    club_rank = int(md.ours.overall.rank(ascending=False, method="min")[pid])

    fc_avg = float(d.fc_rating.mean()) if len(d) else np.nan
    fc_bg, fc_fg, fc_name = R.band(fc_avg)
    hero = f"""
<div class="hero"><div class="ovr" style="background:{fc_bg};color:{fc_fg};border-radius:6px"><div class="v cond">{fc_avg:.2f}</div><div class="l">FC Rating</div></div>
<div class="ovr" style="background:{color}"><div class="v">{fmt(p.overall, 0)}</div><div class="l">Club rating</div></div>
<div class="hero-name"><h1>{html.escape(name)}</h1><div class="sub">
<span class="pill">{line}</span><span class="pill">#{club_rank} of {len(md.ours)} in club</span>
{f"<span class='pill'>Pro: {html.escape(mem.get('proName', ''))}</span>" if mem.get('proName') else ''}
{f"<span class='pill'>Pro OVR {mem.get('proOverall')}</span>" if mem.get('proOverall') else ''}
{f"<span class='pill'>{mem.get('proHeight')} cm</span>" if mem.get('proHeight') else ''}
<span class="pill">{int(p.gp)} full games · vs {n_peers} {line} peers</span>
{f"<span class='pill' title='Pass decisions vs completion above expected, against {line} medians'>Passer type: {md.quadrant.get(pid)}</span>" if md.quadrant.get(pid) else ''}</div></div>
{stars_block(md, pid)}</div>"""

    tiles = [(int(p.goals_total), "Goals"), (int(p.assists_total), "Assists"), (fmt(p.xg_total, 2), "xG"),
             (f"{p.goals_total - p.xg_total:+.2f}", "Goals − xG"), (fmt(p.key_passes * p.gp, 0), "Key passes†"),
             (fmt(p.hockey_assists * p.gp, 0), "Hockey assists"), (fmt(p.rating, 2), "Avg EA rating"),
             (int(mem.get("manOfTheMatch", p.mom_total) or 0), "Man of the match"), (fmt(p.win, 0, True), "Win rate"),
             (fmt(p.impact_score, 0), "Impact score"), (int(p.gp), "Full games"), (f"{p.goal_value_p90:+.2f}" if not pd.isna(p.goal_value_p90) else "–", "Goal value /90")]
    kpi = "".join(f"<div class='kpi'><div class='v'>{v}</div><div class='l'>{l}</div></div>" for v, l in tiles)

    cat_html = "".join(
        f"<div class='cat'><div class='l'>{c} · {M.WEIGHTS[line if line in M.WEIGHTS else 'MID'][c]}%</div>"
        f"<div class='v' style='color:{pct_color(cats[c])}'>{fmt(cats[c], 0)}</div></div>" for c in M.CATEGORIES)

    # Scouting report bars.
    bars = ""
    for cat in M.SECTIONS:
        ms = [x for x in M.METRICS if x.cat == cat and (not x.gk or line == "GK")]
        if not ms:
            continue
        bars += f"<h3>{cat}{' · style markers (neither good nor bad)' if cat == 'Style' else ''}</h3>"
        for mt in ms:
            v, q = p[mt.key], pct[mt.key]
            peer_med = peer_pp[mt.key].median()
            w = 0 if np.isnan(q) else max(2, q)
            r = md.ranks.at[pid, mt.key]
            badge = "" if np.isnan(r) else f"<span class='rk {'top' if r == 1 else ''}'>#{int(r)}</span>"
            unit = f" {mt.unit}" if mt.unit == "per game" else ""
            tip = (f"{mt.label}: {mval(mt, v)}{unit} · peer median {mval(mt, peer_med)} · "
                   f"{fmt(q, 0)}th percentile{' (lower is better)' if mt.up is False else ''}")
            col = "#9c9c9c" if mt.up is None else pct_color(q)
            bars += (f"<div class='row' title='{html.escape(tip)}'><div>{mt.label}{mt.note}{badge}</div>"
                     f"<div class='val'>{mval(mt, v)}</div>"
                     f"<div class='track'><i style='width:{w}%;background:{col}'></i><b></b></div>"
                     f"<div class='pc'>{fmt(q, 0)}</div></div>")

    # Strengths / weaknesses / plays like (style markers are not strengths or weaknesses).
    q = pct[[m.key for m in M.METRICS if m.up is not None]].dropna().astype(float)
    labels = {m.key: m.label + m.note for m in M.METRICS}
    strengths = ", ".join(f"{labels[k]} ({v:.0f})" for k, v in q.sort_values(ascending=False).head(4).items())
    weak = ", ".join(f"{labels[k]} ({v:.0f})" for k, v in q.sort_values().head(4).items())
    alike = M.similar(pid, md.everyone, set(md.pool.index))
    alike_html = ", ".join(f"{html.escape(str(md.everyone.at[i, 'name']))} <span class='sub'>({html.escape(str(md.everyone.at[i, 'club']))}, "
                           f"{md.everyone.at[i, 'line']}, {s:.0f}% match)</span>" for i, s in alike) or "–"
    mates = [md.ours.at[i, "name"] for i in md.ours.index if i != pid]
    best_vs = []
    for mt in M.METRICS:
        if md.ranks.at[pid, mt.key] == 1 and len(mates):
            best_vs.append(mt.label + mt.note)

    # Pitch: where they win and lose the ball.
    def thirds(rows):
        g = rows.match_id.nunique() or 1
        s = rows.sum(numeric_only=True)
        return {f"{a}_{k}": s[f"ball_{b}_{k}"] / g for a, b in (("won", "won"), ("lost", "lost")) for k in ("def", "mid", "att")}
    pitch = C.pitch_svg(thirds(d), thirds(peers) if len(peers) else thirds(d))

    club_avg = md.ours_rows.groupby("n").rating.mean()
    oop = p.out_of_position
    log = pd.DataFrame({
        "#": d.n.astype(int), "Opponent": d.opp, "Result": [f"{'W' if o == 'win' else 'L' if o == 'loss' else 'D'} {a}-{b}" for o, a, b in zip(d.outcome, d.goals_for, d.goals_against)],
        "Pos": d.line, "FC": d.fc_rating.map(rt_chip), "EA": d.rating.map(fmt), "G": d.goals, "A": d.assists, "xG": d.xg.map(lambda v: fmt(v, 2)),
        "Shots": d.shots, "KP†": d.key_passes.map(lambda v: fmt(v, 0)), "Pass": [f"{a}/{b}" for a, b in zip(d.passes_made, d.pass_attempts)],
        "Thru": d.through_balls.map(lambda v: fmt(v, 0)), "Beaten": d.players_beaten.map(lambda v: fmt(v, 0)),
        "Recov": d.ball_won.map(lambda v: fmt(v, 0)), "Lost": d.ball_lost.map(lambda v: fmt(v, 0)),
        "Tackles": [f"{a}/{b}" for a, b in zip(d.tackles_made, d.tackle_attempts)], "OOP†": d.out_of_position.map(lambda v: fmt(v, 0)),
        "Score": d.cx_score.map(lambda v: fmt(v, 2)), "MOTM": d.mom.map(lambda v: "★" if v else ""),
    })

    best, worst = d.loc[d.fc_rating.idxmax()], d.loc[d.fc_rating.idxmin()]
    recent = d.sort_values("match_timestamp").tail(5).fc_rating.mean()
    trend = recent - fc_avg
    fc_card = f"""
<div class="card full"><h2>FC Rating · last {min(10, len(d))} matches</h2>
<div class="sub">Sofascore-style match rating. Everyone starts at 6.5; every action moves it up or down. Oldest → newest. Hover or tap a match to see what lifted and dragged the rating.</div>
{scale_strip()}
{timeline(d)}
<div class="grid" style="margin-top:14px;grid-template-columns:repeat(auto-fit,minmax(200px,1fr))">
<div><div class="sub">Season average</div><div style="display:flex;gap:8px;align-items:center">{rt_chip(round(fc_avg, 2), True)}<span class="sub">{fc_name}<br>{len(d)} games</span></div></div>
<div><div class="sub">Last 5 vs season</div><div style="font-size:22px;font-weight:650">{trend:+.2f}</div><div class="sub">{'trending up' if trend > 0.1 else 'trending down' if trend < -0.1 else 'steady'}</div></div>
<div><div class="sub">Best</div><div style="display:flex;gap:8px;align-items:center">{rt_chip(best.fc_rating)}<span class="sub">vs {html.escape(str(best.opp))}</span></div>
<div class="sub" style="margin-top:6px">Worst</div><div style="display:flex;gap:8px;align-items:center">{rt_chip(worst.fc_rating)}<span class="sub">vs {html.escape(str(worst.opp))}</span></div></div>
</div>
<div class="sub" style="margin-top:12px">Games by rating band</div>{band_strip(d.fc_rating)}
</div>"""
    body = f"""
<header>{hero}</header>
<div class="toprow"><div class="kpis">{kpi}</div>
<div class="card"><h2>Radar · {line} percentiles</h2><div class="sub">The 16 stats that matter most for a {line}, each as a percentile vs {n_peers} {line} peers
(edge = best). Ring numbers are the actual stat value at that percentile; dashed circle = position median. Hover a section for what it means.</div>
{RD.player_radar(md, pid)}</div></div>
<div class="grid">{fc_card}
{clutch_card(md, pid)}
<div class="card full"><h2>Category profile</h2><div class="sub">Average percentile vs {n_peers} {line} peers. The % is how much each category counts toward the club rating for a {line}.</div><div class="cats">{cat_html}</div></div>
{PS.card(md, pid)}
<div class="card full"><h2>Scouting report</h2><div class="sub">Value (per game unless marked /90 or a rate), then percentile bar vs {line} peers (the tick marks 50 = average). "Shrunk" rates are pulled toward the league average until there are enough attempts (K = 15). Gray bars are style markers. #n = rank within 4thFloor. Hover a row for the peer median.</div>
<ul class="ins" style="margin:8px 0 4px">
<li><b>Strengths:</b> {strengths}</li><li><b>Work-ons:</b> {weak}</li>
<li><b>Best in the club at:</b> {', '.join(best_vs) or '—'}</li>
<li><b>Plays most like:</b> {alike_html}</li></ul>
<div class="bars">{bars}</div></div>
<div class="card"><h2>Where they win and lose the ball</h2><div class="sub">EA gives no positional coordinates, so this is the closest view of where a player operates: possession won and lost per game in each third. Out-of-position warnings†: {fmt(oop)} per game (peer median {fmt(peer_pp.out_of_position.median())}).</div>{pitch}</div>
<div class="card"><h2>Form</h2><div class="sub">EA rating per game against the club average, and goal involvements.</div>{C.to_div(C.player_form(d, club_avg, color))}</div>
<div class="card full"><h2>Passing vs peers</h2><div class="sub">Completion rate by pass length and direction, against all {line} peers combined.</div>{C.to_div(C.player_passing(d, peers if len(peers) else d, color, name))}</div>
<div class="card full"><h2>Game log</h2>{table(log, set(log.columns) - {"Opponent", "Result", "Pos"}, {"FC"})}</div>
{comps_card(md, pid, name, line, color)}
</div>"""
    return page(f"{name} · 4thFloor", slug(name), md.names, body)


def build(out_dir: Path) -> Path:
    if not D.DB.exists():
        raise SystemExit(f"No database at {D.DB}. Run: python main.py --poll")
    md = Model(sqlite3.connect(D.DB))
    md.out_dir = out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    js = out_dir / "plotly.min.js"
    if not js.exists():
        js.write_text(plotly.offline.get_plotlyjs(), encoding="utf-8")
    (out_dir / "index.html").write_text(overview(md), encoding="utf-8")
    (out_dir / "ranking.html").write_text(ranking(md), encoding="utf-8")
    for name, pid in md.pid.items():
        (out_dir / slug(name)).write_text(player(md, pid), encoding="utf-8")
    old = out_dir / "4thFloor_analytics.html"
    if old.exists():
        old.unlink()
    return out_dir / "index.html"
