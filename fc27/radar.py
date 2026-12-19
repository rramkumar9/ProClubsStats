"""StatsBomb-style radars drawn as SVG.

Each spoke is a percentile vs same-position Pro Clubs players (0 centre, 100 edge). Rings are labelled
with the real stat value at that percentile, so every spoke keeps its own scale like the classic radar.
Hovering a wedge explains the stat in one line and shows the values.
"""
from __future__ import annotations

import html
import math

import numpy as np
import pandas as pd

from . import metrics as M

# 16 spokes per position (site metric keys), clockwise from the top, grouped by phase of play.
AXES = {
    "ATK": ["goals", "xg", "inbox_shots", "shot_acc_in", "conversion_rate", "offsides_p90",
            "assists", "key_passes", "hockey_assists", "through_balls",
            "players_beaten", "dribbles_p90", "turnover_rate",
            "net_poss_final_p90", "ball_won_att", "fc_rating"],
    "MID": ["goals", "assists", "key_passes", "xa_p90", "through_balls", "line_breaks",
            "completion_above_exp", "pass_pct", "progression_ratio", "decision_quality",
            "players_beaten", "danger_turnovers_p90",
            "ball_won", "interceptions", "def_actions_p90", "fc_rating"],
    "DEF": ["def_actions_p90", "interceptions", "tackles_made", "tackle_pct", "ball_won", "net_poss_own_p90",
            "net_poss_mid_p90", "oop_severity_p90", "ball_lost_def", "discipline_cost_p90", "error_goal_cost_p90",
            "pass_pct", "forward_pct", "completion_above_exp", "line_breaks", "fc_rating"],
    "GK": ["save_pct", "goals_conceded_p90", "clean_sheet_rate", "error_goal_cost_p90", "gk_sweeping_p90",
           "interceptions", "pass_pct", "passes_made", "long_completion", "forward_pct", "completion_above_exp",
           "progression_ratio", "ball_lost_def", "discipline_cost_p90", "rating", "fc_rating"],
}
# Shared spokes for the squad overlay (players at different positions, each vs their own position).
SQUAD_AXES = ["goals", "xg", "inbox_shots", "assists", "key_passes", "hockey_assists", "through_balls",
              "line_breaks", "completion_above_exp", "pass_pct", "players_beaten", "turnover_rate",
              "ball_won", "interceptions", "def_actions_p90", "fc_rating"]

SHORT = {"goals": "Goals", "xg": "xG", "conversion_rate": "Conversion", "players_beaten": "Players beaten",
         "turnover_rate": "Ball security", "net_poss_final_p90": "Net poss. final ⅓", "key_passes": "Key passes†",
         "assists": "Assists", "line_breaks": "Line breaks", "through_balls": "Through balls",
         "completion_above_exp": "Pass % vs exp.", "progression_ratio": "Forward passing",
         "def_actions_p90": "Def. actions", "danger_turnovers_p90": "Safe in own half", "interceptions": "Interceptions",
         "tackle_pct": "Tackle %", "net_poss_own_p90": "Net poss. own ⅓", "oop_severity_p90": "Positioning†",
         "discipline_cost_p90": "Discipline†", "forward_pct": "Forward pass %", "save_pct": "Save %",
         "goals_conceded_p90": "Goals conceded", "clean_sheet_rate": "Clean sheets", "error_goal_cost_p90": "No costly errors",
         "gk_sweeping_p90": "Sweeping", "long_completion": "Long pass %", "pass_pct": "Pass %", "ball_won": "Recoveries",
         "inbox_shots": "Shots in box", "shot_acc_in": "On target (box)†", "offsides_p90": "Stays onside",
         "hockey_assists": "Hockey assists", "dribbles_p90": "Dribbles", "ball_won_att": "High recoveries",
         "fc_rating": "FC Rating", "xa_p90": "xA†", "decision_quality": "Decisions†", "tackles_made": "Tackles won",
         "net_poss_mid_p90": "Net poss. mid ⅓", "ball_lost_def": "Own-third losses", "passes_made": "Passes",
         "rating": "EA rating"}

DESC = {
    "goals": "Goals scored per game.",
    "xg": "Expected goals: how many goals their shots should produce, from where they were taken.",
    "conversion_rate": "Share of shots that become goals, pulled toward the league average on small samples.",
    "players_beaten": "Opponents taken on and beaten per game.",
    "turnover_rate": "How rarely they give the ball away per pass, dribble or shot (outer = loses it less).",
    "net_poss_final_p90": "Balls won minus balls lost in the final third, per 90.",
    "key_passes": "Passes that set up a shot, per game (EA counter, meaning likely but unconfirmed).",
    "assists": "Assists per game.",
    "line_breaks": "Passes that break the opponent's defensive line (around, through or over) per game.",
    "through_balls": "Through balls played per game.",
    "completion_above_exp": "Pass completion compared with what their mix of short, medium and long passes predicts.",
    "progression_ratio": "Share of their passes played forward.",
    "def_actions_p90": "Tackles won, interceptions, blocks and clearances per 90.",
    "danger_turnovers_p90": "How rarely they lose the ball in dangerous areas (own-third losses count triple).",
    "interceptions": "Passes cut out per game.",
    "tackle_pct": "Share of tackles attempted that are won.",
    "net_poss_own_p90": "Balls won minus balls lost in our own third, per 90.",
    "oop_severity_p90": "How rarely EA flags them out of position, weighted by how bad it was (outer = better).",
    "discipline_cost_p90": "How rarely they foul or get booked, with cards and penalties weighted heavier.",
    "forward_pct": "Completion rate of forward passes.",
    "save_pct": "Share of shots on target that they save.",
    "goals_conceded_p90": "How few goals the team concedes with them in goal, per 90.",
    "clean_sheet_rate": "Share of full games with no goals conceded.",
    "error_goal_cost_p90": "How few goals they give away through penalties and red cards.",
    "gk_sweeping_p90": "Interceptions and clearances by the keeper, per 90.",
    "long_completion": "Completion rate of long passes.",
    "pass_pct": "Share of all passes completed.",
    "ball_won": "Times they win the ball back per game, anywhere on the pitch.",
    "inbox_shots": "Shots taken from inside the box per game.",
    "shot_acc_in": "Share of in-box shots that hit the target.",
    "offsides_p90": "How rarely they get caught offside (outer = fewer offsides).",
    "hockey_assists": "The pass before the assist, per game.",
    "dribbles_p90": "Dribbles attempted per 90.",
    "ball_won_att": "Balls won back in the final third per game: pressing high.",
    "fc_rating": "Average Sofascore-style match rating (3–10).",
    "xa_p90": "Expected assists: key passes × the league rate at which key passes become assists.",
    "decision_quality": "Share of passes where they picked a good or the best available option.",
    "tackles_made": "Tackles won per game.",
    "net_poss_mid_p90": "Balls won minus balls lost in midfield, per 90.",
    "ball_lost_def": "How rarely they lose the ball in our own third (outer = fewer).",
    "passes_made": "Passes completed per game.",
    "rating": "Average EA match rating.",
}
RINGS = [20, 40, 60, 80, 100]

RD_JS = """<script>(function(){if(window.__rd)return;window.__rd=1;
document.addEventListener('DOMContentLoaded',function(){var tip=document.getElementById('tip');
 document.querySelectorAll('.rd-w').forEach(function(w){
  function show(ev){var src=document.getElementById(w.dataset.tip); if(!src||!tip)return; tip.innerHTML=src.innerHTML; tip.classList.add('on');
    var x=ev.clientX,y=ev.clientY; if(x===undefined){var r=w.getBoundingClientRect();x=r.left+r.width/2;y=r.top+r.height/2;}
    var tw=tip.offsetWidth,th=tip.offsetHeight; tip.style.left=Math.min(Math.max(8,x+14),innerWidth-tw-8)+'px';
    tip.style.top=(y+14+th>innerHeight-8?Math.max(8,y-th-14):y+14)+'px';}
  w.addEventListener('mousemove',show); w.addEventListener('focus',show);
  w.addEventListener('mouseleave',function(){tip.classList.remove('on')}); w.addEventListener('blur',function(){tip.classList.remove('on')});
 });});})();</script>"""


def _tick(v: float) -> str:
    if v is None or np.isnan(v):
        return ""
    a = abs(v)
    return f"{v:.{0 if a >= 20 else 1 if a >= 2 else 2}f}"


def ring_values(key: str, peers: pd.DataFrame) -> list[str]:
    """Stat value at each ring's percentile among peers (flipped for lower-is-better)."""
    m = M.BY_KEY[key]
    s = peers[key].dropna() if key in peers else pd.Series(dtype=float)
    if s.empty:
        return [""] * len(RINGS)
    return [_tick(float(s.quantile((100 - r) / 100 if m.up is False else r / 100))) for r in RINGS]


def _fmt(v, m: M.Metric) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{v:.{m.places}f}{'%' if m.pct else ''}{' /g' if m.unit == 'per game' and not m.pct else ''}"


def _ord(q) -> str:
    if q is None or np.isnan(q):
        return "–"
    n = int(round(q))
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def svg(axes: list[str], series: list[dict], ticks: dict[str, list[str]] | None = None, size: int = 520,
        uid: str = "rd", medians: dict[str, str] | None = None, context: str = "") -> str:
    """series: {name, color, pct: {key: 0-100}, vals: {key: str}}. ticks: key -> ring labels."""
    n = len(axes)
    pad = 84 if n > 8 else 74
    R = size / 2 - pad
    cx = cy = size / 2
    step = 2 * math.pi / n
    ang = [-math.pi / 2 + step * i for i in range(n)]
    dense = n > 8

    def pt(i, r, a=None):
        a = ang[i] if a is None else a
        return cx + r * math.cos(a), cy + r * math.sin(a)

    out = [f"<circle cx='{cx}' cy='{cy}' r='{R + 12:.1f}' class='rd-rim'/>",
           f"<circle cx='{cx}' cy='{cy}' r='{R:.1f}' class='rd-bg'/>"]
    for j, r in enumerate(RINGS[::-1]):
        out.append(f"<circle cx='{cx}' cy='{cy}' r='{R * r / 100:.1f}' class='{'rd-b1' if j % 2 == 0 else 'rd-b2'}'/>")
    for i in range(n):
        x, y = pt(i, R)
        out.append(f"<line x1='{cx}' y1='{cy}' x2='{x:.1f}' y2='{y:.1f}' class='rd-spoke'/>")
    out.append(f"<circle cx='{cx}' cy='{cy}' r='{R * 0.5:.1f}' class='rd-med'/>")

    for k, s in enumerate(series):
        pts = []
        for i, key in enumerate(axes):
            q = s["pct"].get(key)
            q = 0 if q is None or np.isnan(q) else q
            pts.append(pt(i, R * max(q, 2) / 100))
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        out.append(f"<g class='rd-p' data-i='{k}'><polygon points='{poly}' fill='{s['color']}' stroke='{s['color']}' class='rd-poly'/>"
                   + "".join(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='{3 if dense else 4}' fill='{s['color']}' class='rd-v'/>" for x, y in pts)
                   + "</g>")

    for i, key in enumerate(axes):
        labels = ticks.get(key) if ticks else [str(r) for r in RINGS]
        for r, t in zip(RINGS, labels):
            if t and (not dense or r >= 60):
                x, y = pt(i, R * r / 100)
                out.append(f"<text x='{x:.1f}' y='{y + 3:.1f}' class='rd-t{' sm' if dense else ''}'>{html.escape(t)}</text>")
        x, y = pt(i, R + 24)
        c, sn = math.cos(ang[i]), math.sin(ang[i])
        anchor = "middle" if abs(c) < 0.25 else ("start" if c > 0 else "end")
        dy = -4 if sn < -0.6 else (12 if sn > 0.6 else 4)
        out.append(f"<text x='{x:.1f}' y='{y + dy:.1f}' class='rd-ax{' sm' if dense else ''}' text-anchor='{anchor}'>"
                   f"{html.escape(SHORT.get(key, key))}</text>")

    # Hover wedges (on top, transparent) + their tooltip contents.
    tips = []
    for i, key in enumerate(axes):
        m = M.BY_KEY[key]
        a0, a1 = ang[i] - step / 2, ang[i] + step / 2
        x0, y0 = pt(i, R + 60, a0)
        x1, y1 = pt(i, R + 60, a1)
        tid = f"{uid}-t{i}"
        out.append(f"<path class='rd-w' tabindex='0' data-tip='{tid}' aria-label='{html.escape(SHORT.get(key, key))}' "
                   f"d='M{cx},{cy} L{x0:.1f},{y0:.1f} A{R + 60:.1f},{R + 60:.1f} 0 0 1 {x1:.1f},{y1:.1f} Z'/>")
        rows = "".join(
            f"<div class='ln'><span><span class='dot' style='background:{s['color']}'></span>{html.escape(s['name'])}</span>"
            f"<span class='c'>{html.escape(s.get('vals', {}).get(key, ''))}</span><span class='v'>{_ord(s['pct'].get(key))}</span></div>"
            for s in series)
        med = f"<div class='sub'>{context} median: {html.escape(medians[key])}</div>" if medians and medians.get(key) else ""
        flip = "<div class='sub'>Lower is better, so the spoke is flipped: outer = better.</div>" if m.up is False else ""
        tips.append(f"<div id='{tid}'><div class='t' style='font-weight:650;font-size:13px'>{html.escape(m.label + m.note)}</div>"
                    f"<div style='margin:4px 0 6px'>{html.escape(DESC.get(key, ''))}</div>{flip}{rows}{med}</div>")
    return (f"<svg class='rd' id='{uid}' viewBox='0 0 {size} {size}' role='img' aria-label='Radar of {n} percentiles'>"
            f"{''.join(out)}</svg><div hidden>{''.join(tips)}</div>{RD_JS}")


def player_radar(md, pid: str) -> str:
    p = md.ours.loc[pid]
    line = p.line if p.line in AXES else "MID"
    axes = AXES[line]
    peers = md.pool[(md.pool.line == line) & (md.pool.gp >= 3)]
    ticks = {k: ring_values(k, peers) for k in axes}
    medians = {k: _fmt(peers[k].median(), M.BY_KEY[k]) for k in axes}
    s = [{"name": p["name"], "color": md.colors[p["name"]], "pct": {k: float(md.pct.at[pid, k]) for k in axes},
          "vals": {k: _fmt(p[k], M.BY_KEY[k]) for k in axes}}]
    return svg(axes, s, ticks, size=540, uid="rd-player", medians=medians, context=line)


def squad_radar(md):
    series = []
    for pid, r in md.ours.sort_values("overall", ascending=False).iterrows():
        series.append({"name": r["name"], "color": md.colors[r["name"]],
                       "pct": {k: float(md.pct.at[pid, k]) for k in SQUAD_AXES},
                       "vals": {k: _fmt(r[k], M.BY_KEY[k]) for k in SQUAD_AXES}})
    return svg(SQUAD_AXES, series, None, size=600, uid="rd-squad"), series
