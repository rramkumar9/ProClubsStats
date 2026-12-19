"""Metric explorer for the Club ranking page: pick any metric, pick squad players, compare.

Squad first (bars, rank within 4thFloor), then the wider view: every Pro Clubs player in the
database with 3+ games, one row per position, so individual comparisons keep their context.
"""
from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd

from . import metrics as M


def _num(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return float(round(float(v), 4))


def build(md) -> str:
    mets = [m for m in M.METRICS]
    meta = [{"k": m.key, "l": m.label + m.note, "c": m.cat, "u": None if m.up is None else bool(m.up),
             "pl": m.places, "pc": m.pct, "un": m.unit, "core": m.score} for m in mets]
    keys = [m.key for m in mets]
    players = []
    squad = md.ours.sort_values("overall", ascending=False)
    for pid, r in squad.iterrows():
        players.append({"id": str(pid), "n": r["name"], "c": "4thFloor", "l": r.line, "g": int(r.gp), "s": 1,
                        "col": md.colors[r["name"]], "v": [_num(r.get(k)) for k in keys],
                        "p": [_num(md.pct.at[pid, k]) if k in md.pct.columns else None for k in keys]})
    pool = md.pool[md.pool.gp >= 3]
    for pid, r in pool.iterrows():
        players.append({"id": str(pid), "n": str(r["name"]), "c": str(r.club), "l": r.line, "g": int(r.gp), "s": 0,
                        "v": [_num(r.get(k)) for k in keys],
                        "p": [_num(md.pool_pct.at[pid, k]) if pid in md.pool_pct.index and k in md.pool_pct.columns
                              else None for k in keys]})
    data = json.dumps({"m": meta, "p": players}, separators=(",", ":"))

    opts = ""
    for sec in M.SECTIONS:
        ms = [m for m in mets if m.cat == sec]
        if ms:
            opts += f"<optgroup label='{sec}'>" + "".join(
                f"<option value='{m.key}'>{html.escape(m.label + m.note)}</option>" for m in ms) + "</optgroup>"
    chips = "".join(
        f"<button type='button' class='mx-chip' aria-pressed='true' data-id='{pid}' style='--c:{md.colors[r['name']]}'>"
        f"<span class='dot' style='background:{md.colors[r['name']]}'></span>{html.escape(r['name'])}"
        f" <span class='sub'>{r.line}</span></button>" for pid, r in squad.iterrows())
    return f"""
<div class="card full" id="explorer"><h2>Metric explorer</h2>
<div class="sub">Pick any metric on the site and the squad players to compare. The squad view ranks them within 4thFloor;
the wider view puts each of them among all {len(pool)} other Pro Clubs players we've tracked (3+ games), one row per position.</div>
<div class="mx-ctl">
  <label class="mx-sel"><span class="sub">Metric</span><select id="mx-m">{opts}</select></label>
  <div class="mx-chips" role="group" aria-label="Squad players">{chips}
    <button type="button" class="mx-chip mx-all" id="mx-allbtn">All</button></div>
</div>
<div class="sub" id="mx-desc" style="margin-top:6px"></div>
<h3>In the squad</h3>
<div id="mx-squad" class="mx-bars"></div>
<h3>Wider context · every tracked Pro Clubs player</h3>
<div class="sub">Gray dots = other players, by position (hover for name and club). Colored = selected squad players. Tick = position median.</div>
<div id="mx-all" style="height:330px"></div>
</div>
<script id="mx-data" type="application/json">{data}</script>
<script>
(function(){{
  var D=JSON.parse(document.getElementById('mx-data').textContent), M=D.m, P=D.p;
  var sel=document.getElementById('mx-m'), chips=[].slice.call(document.querySelectorAll('.mx-chip[data-id]'));
  var LINES=['ATK','MID','DEF','GK'];
  var saved=null; try{{saved=localStorage.getItem('mx-metric')}}catch(e){{}}
  sel.value=(saved && M.some(function(m){{return m.k===saved}}))?saved:'impact_score';
  function css(n){{return getComputedStyle(document.documentElement).getPropertyValue(n).trim()}}
  function fmt(v,m){{if(v===null||v===undefined)return '–'; return v.toFixed(m.pl)+(m.pc?'%':'')}}
  function ord(n){{n=Math.round(n); var s=['th','st','nd','rd'], v=n%100; return n+(s[(v-20)%10]||s[v]||s[0])}}
  function jit(id){{var h=0; for(var i=0;i<id.length;i++)h=(h*31+id.charCodeAt(i))|0; return ((h>>>0)%1000)/1000-0.5}}
  function pctAll(v,i,m,self){{var vals=P.filter(function(p){{return p.id!==self && p.v[i]!==null}}).map(function(p){{return p.v[i]}});
    if(v===null||!vals.length)return null; var lo=0,eq=0; vals.forEach(function(x){{if(x<v)lo++; else if(x===v)eq++;}});
    var q=(lo+0.5*eq)/vals.length*100; return m.u===false?100-q:q;}}
  function pcol(q,m){{if(q===null||m.u===null)return '#9c9c9c'; var t=q/100, lo=[236,70,71], mid=[190,190,190], hi=[37,125,224], c;
    c=t<.5?lo.map(function(a,j){{return a+(mid[j]-a)*t/.5}}):mid.map(function(a,j){{return a+(hi[j]-a)*(t-.5)/.5}});
    return 'rgb('+c.map(Math.round).join(',')+')';}}
  function on(){{return chips.filter(function(c){{return c.getAttribute('aria-pressed')==='true'}}).map(function(c){{return c.dataset.id}})}}
  function render(){{
    var k=sel.value, i=M.findIndex(function(m){{return m.k===k}}), m=M[i], ids=on();
    try{{localStorage.setItem('mx-metric',k)}}catch(e){{}}
    var dir=m.u===null?'Style marker: neither better nor worse, it describes how they play.':(m.u?'Higher is better.':'Lower is better.');
    document.getElementById('mx-desc').textContent=dir+(m.un?' Value is '+m.un+'.':'')+(m.core?' Counts toward the club rating.':'')+(m.l.indexOf('†')>=0?' † = EA counter meaning likely but not confirmed.':'');
    // ---- squad bars
    var sq=P.filter(function(p){{return p.s && ids.indexOf(p.id)>=0}});
    var vals=sq.map(function(p){{return p.v[i]}}).filter(function(v){{return v!==null}});
    var lo=Math.min(0,Math.min.apply(null,vals.concat([0]))), hi=Math.max(0,Math.max.apply(null,vals.concat([0]))); if(hi===lo)hi=lo+1;
    sq.sort(function(a,b){{var x=a.v[i],y=b.v[i]; if(x===null)return 1; if(y===null)return -1; return m.u===false?x-y:y-x}});
    var allSq=P.filter(function(p){{return p.s && p.v[i]!==null}});
    var html='';
    sq.forEach(function(p){{
      var v=p.v[i], rank=v===null||m.u===null?null:1+allSq.filter(function(o){{return m.u===false?o.v[i]<v:o.v[i]>v}}).length;
      var z=(0-lo)/(hi-lo)*100, x=v===null?z:(v-lo)/(hi-lo)*100, left=Math.min(z,x), w=Math.max(Math.abs(x-z),v===null?0:0.8);
      var qp=p.p[i], qa=pctAll(v,i,m,p.id);
      html+='<div class="mx-row"><div class="mx-nm"><span class="dot" style="background:'+p.col+'"></span>'+p.n.replace(/</g,'&lt;')+' <span class="sub">'+p.l+'</span></div>'+
        '<div class="mx-v">'+fmt(v,m)+(rank?' <span class="rk'+(rank===1?' top':'')+'">#'+rank+'</span>':'')+'</div>'+
        '<div class="mx-tr">'+(lo<0?'<b style="left:'+z+'%"></b>':'')+'<i style="left:'+left+'%;width:'+w+'%;background:'+p.col+'"></i></div>'+
        '<div class="mx-q"><span class="mx-pc" style="background:'+pcol(qp,m)+';color:'+(qp!==null&&m.u!==null&&qp>32&&qp<68?'#191919':'#fff')+'" title="Percentile vs '+p.l+' players">'+(qp===null?'–':ord(qp))+'</span>'+
        '<span class="sub"> vs '+p.l+' · '+(qa===null?'–':ord(qa))+' vs all</span></div></div>';
    }});
    document.getElementById('mx-squad').innerHTML=html||'<div class="sub">Select at least one player.</div>';
    // ---- wider context
    if(!window.Plotly) return;
    var ink=css('--text'), muted=css('--muted'), grid=css('--line'), card=css('--card');
    var present=LINES.filter(function(l){{return P.some(function(p){{return p.l===l && p.v[i]!==null}})}});
    var yi={{}}; present.forEach(function(l,j){{yi[l]=present.length-1-j}});
    var others=P.filter(function(p){{return p.v[i]!==null && yi[p.l]!==undefined && !(p.s && ids.indexOf(p.id)>=0)}});
    var traces=[{{type:'scatter',mode:'markers',name:'Other players',x:others.map(function(p){{return p.v[i]}}),
      y:others.map(function(p){{return yi[p.l]+jit(p.id)*0.6}}),
      customdata:others.map(function(p){{return [p.n,p.c,p.l,p.g,fmt(p.v[i],m),p.p[i]===null?'–':ord(p.p[i])]}}),
      hovertemplate:'<b>%{{customdata[0]}}</b> · %{{customdata[1]}}<br>%{{customdata[2]}} · %{{customdata[3]}} games<br>'+m.l+': %{{customdata[4]}}<br>%{{customdata[5]}} percentile vs position<extra></extra>',
      marker:{{size:8,color:'#9c9c9c',opacity:.55}}}}];
    sq.filter(function(p){{return p.v[i]!==null}}).forEach(function(p){{traces.push({{type:'scatter',mode:'markers+text',name:p.n,x:[p.v[i]],y:[yi[p.l]],
      text:[p.n],textposition:'top center',textfont:{{color:ink,size:12}},
      customdata:[[p.l,fmt(p.v[i],m),p.p[i]===null?'–':ord(p.p[i])]],
      hovertemplate:'<b>'+p.n+'</b> · 4thFloor<br>%{{customdata[0]}} · '+m.l+': %{{customdata[1]}}<br>%{{customdata[2]}} percentile vs position<extra></extra>',
      marker:{{size:15,color:p.col,line:{{color:card,width:2}}}}}})}});
    var shapes=present.map(function(l){{var v=P.filter(function(p){{return p.l===l && p.v[i]!==null}}).map(function(p){{return p.v[i]}}).sort(function(a,b){{return a-b}});
      var md=v.length%2?v[(v.length-1)/2]:(v[v.length/2-1]+v[v.length/2])/2;
      return {{type:'line',x0:md,x1:md,y0:yi[l]-0.38,y1:yi[l]+0.38,line:{{color:ink,width:2}}}}}});
    Plotly.react('mx-all',traces,{{margin:{{l:44,r:16,t:10,b:40}},showlegend:false,paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',
      font:{{color:ink,family:'Inter,system-ui,sans-serif',size:12}},hovermode:'closest',shapes:shapes,
      xaxis:{{gridcolor:grid,zerolinecolor:grid,title:{{text:m.l+(m.un?' ('+m.un+')':''),font:{{color:muted}}}}}},
      yaxis:{{tickvals:present.map(function(l){{return yi[l]}}),ticktext:present,range:[-0.6,present.length-0.4],gridcolor:'rgba(0,0,0,0)',zeroline:false,fixedrange:true}}}},
      {{displayModeBar:false,responsive:true}});
  }}
  sel.addEventListener('change',render);
  chips.forEach(function(c){{c.addEventListener('click',function(){{c.setAttribute('aria-pressed',c.getAttribute('aria-pressed')==='true'?'false':'true'); render();}})}});
  document.getElementById('mx-allbtn').addEventListener('click',function(){{var any=on().length<chips.length;
    chips.forEach(function(c){{c.setAttribute('aria-pressed',any?'true':'false')}}); render();}});
  window.addEventListener('load',render);
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change',render);
}})();
</script>"""
