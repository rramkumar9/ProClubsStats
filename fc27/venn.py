"""Lineup Venn: every combination of our players, with what happened when exactly that group played.

A region = the matches where exactly those players (and none of the others) made a full appearance.
EA does not say who assisted whom, so "A set up B" is worked out from each match's box score:
A's assists went to goals scored by someone other than A. If every other goal that game is B's, the
count is exact; otherwise it is a range (AI teammates and other humans could have scored them).
"""
from __future__ import annotations

import html
import json
import math
from itertools import combinations

import numpy as np
import pandas as pd

from . import rating as R

S = 600  # SVG units per layout unit

# Ellipses as (cx, cy, semi-major, semi-minor, angle in degrees), in layout units (y down).
LAYOUTS = {
    1: [(0.50, 0.50, 0.30, 0.30, 0)],
    2: [(0.38, 0.50, 0.26, 0.26, 0), (0.62, 0.50, 0.26, 0.26, 0)],
    3: [(0.39, 0.40, 0.24, 0.24, 0), (0.61, 0.40, 0.24, 0.24, 0), (0.50, 0.59, 0.24, 0.24, 0)],
    # The classic four-ellipse Venn: all 15 combinations get their own region.
    4: [(0.350, 0.600, 0.36, 0.225, 40), (0.450, 0.500, 0.36, 0.225, 40),
        (0.544, 0.500, 0.36, 0.225, -40), (0.644, 0.600, 0.36, 0.225, -40)],
}


def _geometry(n: int):
    """Ellipses in SVG units, the best label point for each region, and the viewBox."""
    ells = [(cx * S, cy * S, a * S, b * S, ang) for cx, cy, a, b, ang in LAYOUTS[n]]
    xs = np.linspace(0, S, 361)
    X, Y = np.meshgrid(xs, xs)
    inside, clear = [], []
    for cx, cy, a, b, ang in ells:
        t = math.radians(ang)
        u = (X - cx) * math.cos(t) + (Y - cy) * math.sin(t)
        v = -(X - cx) * math.sin(t) + (Y - cy) * math.cos(t)
        f = np.sqrt((u / a) ** 2 + (v / b) ** 2)
        inside.append(f < 1)
        clear.append(np.abs(f - 1) * b)
    mask = sum(m.astype(int) << i for i, m in enumerate(inside))
    clearance = np.minimum.reduce(clear)
    spots = {}
    for key in range(1, 2 ** n):
        sel = mask == key
        if sel.any():
            idx = np.argmax(np.where(sel, clearance, -1))
            spots[key] = (float(X.flat[idx]), float(Y.flat[idx]))
    # Where to write each player's name: past the outer tip of their ellipse.
    mid_x = np.mean([e[0] for e in ells])
    names = []
    for cx, cy, a, b, ang in ells:
        t = math.radians(ang)
        tips = [(cx + s * a * math.cos(t), cy + s * a * math.sin(t)) for s in (1, -1)]
        tx, ty = max(tips, key=lambda p: (abs(p[0] - mid_x), p[1]))
        names.append((tx, ty))
    ys = [y for _, y in names] + [cy + max(a, b) for cx, cy, a, b, _ in ells] + [cy - max(a, b) for cx, cy, a, b, _ in ells]
    top, bottom = min(ys) - 30, max(ys) + 30
    return ells, spots, names, (top, bottom)


def assist_link(rows: pd.DataFrame, a: str, b: str, matches: set | None = None) -> tuple[int, int, int]:
    """(lowest, highest, games) number of a's assists that went to b's goals."""
    lo = hi = n = 0
    for mid, g in rows.groupby("match_id"):
        if matches is not None and mid not in matches:
            continue
        pa, pb = g[g.player_name == a], g[g.player_name == b]
        if pa.empty or pb.empty:
            continue
        n += 1
        ast, ga_, gb = int(pa.assists.iloc[0]), int(pa.goals.iloc[0]), int(pb.goals.iloc[0])
        others = max(0, int(g.goals_for.iloc[0]) - ga_ - gb)   # goals by anyone else (AI, other humans, own goals)
        hi += min(ast, gb)
        lo += min(gb, max(0, ast - others))
    return lo, hi, n


def _link_txt(lo: int, hi: int) -> str:
    return f"{lo}" if lo == hi else f"{lo}–{hi}"


def _zones(d: pd.DataFrame) -> str:
    won = d[["ball_won_def", "ball_won_mid", "ball_won_att"]].sum().to_numpy(float)
    lost = d[["ball_lost_def", "ball_lost_mid", "ball_lost_att"]].sum().to_numpy(float)
    t = won + lost
    if t.sum() == 0:
        return "–"
    s = t / t.sum() * 100
    return f"{s[0]:.0f}/{s[1]:.0f}/{s[2]:.0f}"


def _pos(d: pd.DataFrame) -> str:
    vc = d.line.value_counts()
    return vc.index[0] if len(vc) == 1 else " / ".join(f"{k} {v}" for k, v in vc.items())


def build(md, chip, slug) -> str:
    rows = md.ours_rows
    names = list(md.ours.sort_values("gp", ascending=False).name)[:4]
    dropped = [n for n in md.names if n not in names]
    names = sorted(names, key=str.lower)
    n = len(names)
    if n == 0:
        return ""
    bit = {nm: 1 << i for i, nm in enumerate(names)}
    lineup = rows[rows.player_name.isin(names)].groupby("match_id").player_name.agg(
        lambda s: sum(bit[x] for x in set(s)))
    m = md.matches.set_index("match_id")
    ells, spots, name_xy, (top, bottom) = _geometry(n)
    # Fit the names: ~9.5 SVG units per character at 16px, written outward from each tip.
    lefts = [x - 9.5 * len(nm) - 24 for nm, (x, _) in zip(names, name_xy) if x < S / 2]
    rights = [x + 9.5 * len(nm) + 24 for nm, (x, _) in zip(names, name_xy) if x >= S / 2]
    left, right = min(lefts + [0]), max(rights + [S])
    vb = (left, top, right - left, bottom - top)

    regions, table_rows = {}, []
    for key in range(1, 2 ** n):
        members = [nm for nm in names if key & bit[nm]]
        mids = set(lineup[lineup == key].index)
        regions[key] = (members, mids)

    # ---------------------------------------------------------------- per-region tooltip + table
    templates, labels = "", ""
    for key, (members, mids) in regions.items():
        x, y = spots.get(key, (None, None))
        gm = m.loc[[i for i in mids if i in m.index]]
        gp = len(gm)
        dots = "".join(f"<span class='dot' style='background:{md.colors[nm]}'></span>" for nm in members)
        title = " + ".join(html.escape(nm) for nm in members) + (" only" if len(members) == 1 else "")
        if x is not None:
            big = str(gp) if gp else "–"
            small = f"{(gm.outcome == 'win').mean() * 100:.0f}% W" if gp else ""
            labels += (f"<g class='vn-lab{' empty' if not gp else ''}' data-k='{key}' tabindex='0' "
                       f"aria-label='{html.escape(title)}: {gp} games'>"
                       f"<text x='{x:.1f}' y='{y - (1 if gp else -5):.1f}' class='vn-n'>{big}</text>"
                       f"<text x='{x:.1f}' y='{y + 12:.1f}' class='vn-w'>{small}</text></g>")
        if not gp:
            templates += (f"<template id='vn-{key}'><div class='hd'><div>{dots}<div class='t'>{title}</div>"
                          f"<div class='sub'>Never played as exactly this group.</div></div></div></template>")
            continue
        W, Dr, L = ((gm.outcome == k).sum() for k in ("win", "draw", "loss"))
        dnf = int(gm.forfeit.sum())
        d = rows[rows.match_id.isin(mids)]
        plines = ""
        for nm in members:
            p = d[d.player_name == nm]
            plines += (f"<tr><td><span class='dot' style='background:{md.colors[nm]}'></span>{html.escape(nm)}</td>"
                       f"<td>{_pos(p)}</td><td class='n'>{int(p.goals.sum())}</td><td class='n'>{int(p.assists.sum())}</td>"
                       f"<td class='n'>{chip(round(p.fc_rating.mean(), 2))}</td><td class='n'>{p.rating.mean():.1f}</td>"
                       f"<td class='n'>{_zones(p)}</td></tr>")
        links = ""
        if len(members) >= 2:
            for a, b in (list(combinations(members, 2)) if len(members) == 2 else []):
                for s, t in ((a, b), (b, a)):
                    lo, hi, _ = assist_link(rows, s, t, mids)
                    links += (f"<div class='ln'><span>{html.escape(s)} → {html.escape(t)}</span><span class='c'>"
                              f"{'exact' if lo == hi else 'range'}</span><span class='v'>{_link_txt(lo, hi)}</span></div>")
            if links:
                links = f"<div class='sec'>Assists to each other's goals</div>{links}"
        templates += (
            f"<template id='vn-{key}'><div class='hd'><div>{dots}<div class='t'>{title}</div>"
            f"<div class='sub'>{gp} games · {W}-{Dr}-{L} · {W / gp * 100:.0f}% wins · scored {int(gm.gf.sum())} "
            f"({gm.gf.mean():.1f}/g) · conceded {int(gm.ga.sum())} ({gm.ga.mean():.1f}/g)"
            f"{f' · {dnf} forfeit win' + ('s' if dnf > 1 else '') if dnf else ''}</div></div></div>"
            f"<table class='vn-t'><thead><tr><th></th><th>Pos</th><th class='n'>G</th><th class='n'>A</th>"
            f"<th class='n'>FC</th><th class='n'>EA</th><th class='n'>D/M/A %</th></tr></thead><tbody>{plines}</tbody></table>"
            f"{links}</template>")

        goals = " · ".join(f"{html.escape(nm)} {int(d[d.player_name == nm].goals.sum())}" for nm in members)
        assists = " · ".join(f"{html.escape(nm)} {int(d[d.player_name == nm].assists.sum())}" for nm in members)
        rts = " ".join(chip(round(d[d.player_name == nm].fc_rating.mean(), 2)) for nm in members)
        table_rows.append((len(members), gp, f"<tr><td>{dots}{title}</td><td class='n'>{gp}</td><td class='n'>{W}-{Dr}-{L}"
                                                f"{f' <span class=sub>({dnf} DNF)</span>' if dnf else ''}</td>"
                                                f"<td class='n'>{W / gp * 100:.0f}%</td><td class='n'>{int(gm.gf.sum())}</td>"
                                                f"<td class='n'>{int(gm.ga.sum())}</td><td class='wrap'>{goals}</td><td class='wrap'>{assists}</td><td>{rts}</td></tr>"))

    # ---------------------------------------------------------------- SVG
    defs, shapes, hl = "", "", ""
    for i, (cx, cy, a, b, ang) in enumerate(ells):
        e = f"<ellipse cx='{cx:.1f}' cy='{cy:.1f}' rx='{a:.1f}' ry='{b:.1f}' transform='rotate({ang} {cx:.1f} {cy:.1f})'"
        defs += f"<clipPath id='vc{i}'>{e}/></clipPath>"
        defs += f"<g id='ve{i}'>{e}/></g>"
        col = md.colors[names[i]]
        shapes += f"{e} fill='{col}' fill-opacity='.10' stroke='{col}' stroke-width='2'/>"
    L0, T0, W0, H0 = vb
    for key in regions:
        inner = f"<rect x='{L0}' y='{T0}' width='{W0}' height='{H0}' class='vn-fill'/>"
        for i in range(n):
            if key >> i & 1:
                inner = f"<g clip-path='url(#vc{i})'>{inner}</g>"
        outs = "".join(f"<use href='#ve{i}' fill='#000'/>" for i in range(n) if not key >> i & 1)
        defs += (f"<mask id='vm{key}'><rect x='{L0}' y='{T0}' width='{W0}' height='{H0}' fill='#fff'/>{outs}</mask>")
        hl += f"<g class='vn-hl' id='vh{key}' mask='url(#vm{key})'>{inner}</g>"
    name_lbl = "".join(
        f"<text x='{x:.1f}' y='{y:.1f}' class='vn-name' text-anchor='{'end' if x < S / 2 else 'start'}'>"
        f"<tspan fill='{md.colors[nm]}'>●</tspan> {html.escape(nm)}</text>"
        for nm, (x, y) in zip(names, name_xy))
    geo = json.dumps([[round(cx, 1), round(cy, 1), round(a, 1), round(b, 1), ang] for cx, cy, a, b, ang in ells])
    svg = (f"<svg class='vn' viewBox='{L0:.0f} {T0:.0f} {W0:.0f} {H0:.0f}' role='img' "
           f"aria-label='Venn diagram of games played by each combination of players'>"
           f"<defs>{defs}</defs>{shapes}{hl}{labels}{name_lbl}</svg>")

    # ---------------------------------------------------------------- who sets up whom (all games)
    pair_tbl = ""
    if n >= 2:
        head = "".join(f"<th class='n'>{html.escape(t)}</th>" for t in names)
        body = ""
        for s in names:
            tds = ""
            for t in names:
                if s == t:
                    tds += "<td class='n sub'>·</td>"
                    continue
                lo, hi, g = assist_link(rows, s, t)
                tip = f"{s} → {t}: {_link_txt(lo, hi)} assists in {g} games together"
                tds += (f"<td class='n' title='{html.escape(tip)}'>{'<b>' if hi else ''}{_link_txt(lo, hi)}"
                        f"{'</b>' if hi else ''}</td>") if g else "<td class='n sub'>–</td>"
            body += f"<tr><td><span class='dot' style='background:{md.colors[s]}'></span>{html.escape(s)}</td>{tds}</tr>"
        pair_tbl = (f"<h3>Who sets up whom (all games)</h3><div class='tbl'><table><thead><tr><th>Assist by ↓ · goal by →</th>"
                    f"{head}</tr></thead><tbody>{body}</tbody></table></div>"
                    f"<div class='sub'>EA doesn't record who assisted whom, so these come from each game's box score. A single number is exact "
                    f"(every other goal that game was the scorer's); a range like 0–1 means an AI teammate could have scored it.</div>")

    rows_html = "".join(r for _, _, r in sorted(table_rows, key=lambda t: (-t[1], -t[0])))
    lineup_tbl = (f"<h3>Every lineup</h3><div class='tbl'><table><thead><tr><th>Lineup</th><th class='n'>GP</th><th class='n'>W-D-L</th>"
                  f"<th class='n'>Win %</th><th class='n'>GF</th><th class='n'>GA</th><th>Goals</th><th>Assists</th>"
                  f"<th>Avg FC rating</th></tr></thead><tbody>{rows_html}</tbody></table></div>")
    note = (f" Showing the {n} players with the most games; {', '.join(html.escape(x) for x in dropped)} not drawn." if dropped else "")
    js = """<script>
document.addEventListener('DOMContentLoaded',function(){
  var svg=document.querySelector('svg.vn'); if(!svg) return;
  var E=%s, tip=document.getElementById('tip'), cur=0;
  function show(k,cx,cy){
    if(k===cur) {place(cx,cy);return;} hide(); cur=k; if(!k) return;
    var t=document.getElementById('vn-'+k), h=document.getElementById('vh'+k), l=svg.querySelector('.vn-lab[data-k="'+k+'"]');
    if(h) h.classList.add('on'); if(l) l.classList.add('on');
    if(t){tip.innerHTML=t.innerHTML; tip.classList.add('on','wide'); place(cx,cy);}
  }
  function place(cx,cy){var w=tip.offsetWidth,h=tip.offsetHeight;
    var x=Math.min(Math.max(8,cx+16),window.innerWidth-w-8), y=cy+16; if(y+h>window.innerHeight-8) y=Math.max(8,cy-h-16);
    tip.style.left=x+'px'; tip.style.top=y+'px';}
  function hide(){ if(cur){var h=document.getElementById('vh'+cur),l=svg.querySelector('.vn-lab[data-k="'+cur+'"]');
    if(h)h.classList.remove('on'); if(l)l.classList.remove('on');} cur=0; tip.classList.remove('on','wide'); }
  function keyAt(px,py){var k=0; E.forEach(function(e,i){var t=e[4]*Math.PI/180, dx=px-e[0], dy=py-e[1];
    var u=dx*Math.cos(t)+dy*Math.sin(t), v=-dx*Math.sin(t)+dy*Math.cos(t); if((u/e[2])*(u/e[2])+(v/e[3])*(v/e[3])<1) k|=1<<i;}); return k;}
  svg.addEventListener('mousemove',function(ev){var p=svg.createSVGPoint(); p.x=ev.clientX; p.y=ev.clientY;
    p=p.matrixTransform(svg.getScreenCTM().inverse()); show(keyAt(p.x,p.y),ev.clientX,ev.clientY);});
  svg.addEventListener('mouseleave',hide);
  svg.querySelectorAll('.vn-lab').forEach(function(g){
    g.addEventListener('focus',function(){var r=g.getBoundingClientRect(); show(+g.dataset.k,r.right,r.bottom);});
    g.addEventListener('blur',hide);});
  window.addEventListener('scroll',hide,{passive:true});
});
</script>""" % geo
    return f"""
<div class="card full"><h2>Lineups: every combination</h2>
<div class="sub">Each region = games where <b>exactly</b> those players made a full appearance (the rest of the XI was AI). Big number = games, small = win rate.
Hover a region for wins, goals, goals conceded, each player's goals, assists, average rating and position (D/M/A % = share of their ball wins and losses in our
own third / middle / final third). Two-player regions also show how many of one player's assists went to the other's goals.{note}</div>
<div class="vn-wrap">{svg}</div>
{''.join(templates)}
{lineup_tbl}
{pair_tbl}
</div>{js}"""
