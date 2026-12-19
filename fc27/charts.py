"""Plotly charts and inline SVG graphics."""
from __future__ import annotations

import collections
import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .metrics import CATEGORIES

# Fixed categorical order (first three validate all-pairs, light and dark).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
WIN, LOSS, DRAW, PEER = "#257de0", "#ec4647", "#9c9c9c", "#9c9c9c"
DIVERGING = [[0, "#ec4647"], [0.5, "#efefef"], [1, "#257de0"]]
GRID = "rgba(128,128,128,0.18)"


def layout(fig: go.Figure, height: int = 340, **kw) -> go.Figure:
    base = dict(
        height=height, margin=dict(l=48, r=16, t=24, b=40),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", size=12, color="#191919"),
        hoverlabel=dict(font_size=12), legend=dict(orientation="h", y=1.12, x=0),
        bargap=0.25, bargroupgap=0.08)
    base.update(kw)
    fig.update_layout(**base)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor="rgba(128,128,128,0.4)", linecolor="rgba(128,128,128,0.4)")
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="rgba(128,128,128,0.4)", linecolor="rgba(128,128,128,0.4)")
    return fig


def to_div(fig: go.Figure) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False,
                       config={"displayModeBar": False, "responsive": True})


# ----------------------------------------------------------------------------- club overview

def results(m: pd.DataFrame) -> go.Figure:
    colors = [WIN if o == "win" else LOSS if o == "loss" else DRAW for o in m.outcome]
    labels = [f"{'W' if o == 'win' else 'L' if o == 'loss' else 'D'} {gf}-{ga}{'*' if f else ''}"
              for o, gf, ga, f in zip(m.outcome, m.gf, m.ga, m.forfeit)]
    fig = go.Figure(go.Bar(
        x=[f"G{n}" for n in m.n], y=m.gd, marker_color=colors, text=labels, textposition="outside",
        marker_line_width=0,
        customdata=np.stack([m.opp_name.fillna("?"), m.when.dt.strftime("%b %d %H:%M"),
                             m.opp_winrate.mul(100).round(0).fillna(-1), m.opp_sample], axis=-1),
        hovertemplate="<b>vs %{customdata[0]}</b><br>%{customdata[1]}<br>%{text}<br>"
                      "Opponent win rate elsewhere: %{customdata[2]}%% of %{customdata[3]}<extra></extra>"))
    lim = max(3, int(m.gd.abs().max() if len(m) else 3) + 1)
    fig.update_yaxes(title="Goal difference", range=[-lim, lim], dtick=1)
    return layout(fig, 340)


def rating_trend(rows: pd.DataFrame, m: pd.DataFrame, colors: dict) -> go.Figure:
    order, opp = dict(zip(m.match_id, m.n)), dict(zip(m.match_id, m.opp_name))
    fig = go.Figure()
    for name, d in rows.groupby("player_name"):
        d = d.assign(n=d.match_id.map(order)).sort_values("n")
        fig.add_trace(go.Scatter(
            x=d.n, y=d.rating, name=name, mode="lines+markers",
            line=dict(color=colors[name], width=2), marker=dict(size=9, line=dict(width=2, color="white")),
            customdata=np.stack([d.match_id.map(opp).fillna("?"), d.goals, d.assists, d.cx_score], axis=-1),
            hovertemplate="<b>%{fullData.name}</b> · G%{x} vs %{customdata[0]}<br>Rating %{y:.1f} · "
                          "%{customdata[1]}G %{customdata[2]}A · score %{customdata[3]:.2f}<extra></extra>"))
    fig.update_xaxes(title="Match", dtick=1, tickprefix="G")
    fig.update_yaxes(title="EA match rating")
    return layout(fig, 340, hovermode="closest")


def finishing(pp: pd.DataFrame, colors: dict) -> go.Figure:
    fig = go.Figure()
    for _, p in pp.iterrows():
        fig.add_trace(go.Scatter(
            x=[p.xg_total], y=[p.goals_total], name=p["name"], mode="markers+text", text=[p["name"]],
            textposition="top center", marker=dict(size=14, color=colors[p["name"]], line=dict(width=2, color="white")),
            hovertemplate=f"<b>{html.escape(p['name'])}</b><br>xG %{{x:.2f}} · Goals %{{y}}<br>"
                          f"Finishing {p.goals_total - p.xg_total:+.2f}<extra></extra>"))
    hi = max(1.0, float(max(pp.xg_total.max(), pp.goals_total.max())) * 1.2)
    fig.add_trace(go.Scatter(x=[0, hi], y=[0, hi], mode="lines", line=dict(dash="dot", color=PEER, width=1),
                             hoverinfo="skip", showlegend=False))
    fig.update_xaxes(title="Expected goals (xG)", range=[0, hi])
    fig.update_yaxes(title="Actual goals", range=[0, hi])
    return layout(fig, 340, showlegend=False)


def score_breakdown(rows: pd.DataFrame) -> go.Figure:
    agg = collections.defaultdict(collections.Counter)
    games = rows.groupby("player_name").size()
    for name, items in zip(rows.player_name, rows.cx_items):
        agg[name].update(items)
    labels = sorted({k for c in agg.values() for k in c}, key=lambda k: -sum(abs(c[k]) for c in agg.values()))
    top = labels[:7]
    fig = go.Figure()
    for i, lab in enumerate(top + (["Other"] if len(labels) > 7 else [])):
        ys = [(sum(agg[n][k] for k in labels[7:]) if lab == "Other" else agg[n][lab]) / games[n] for n in games.index]
        fig.add_trace(go.Bar(x=list(games.index), y=ys, name=lab, marker_color=SERIES[i] if lab != "Other" else PEER,
                             marker_line=dict(width=1, color="white"),
                             hovertemplate=f"<b>%{{x}}</b><br>{lab}: %{{y:+.2f}} per game<extra></extra>"))
    fig.update_yaxes(title="Goal-equivalents per game")
    return layout(fig, 380, barmode="relative", legend=dict(orientation="h", y=-0.15, x=0))


def possession_thirds(rows: pd.DataFrame) -> go.Figure:
    games = rows.match_id.nunique() or 1
    s = rows.sum(numeric_only=True)
    thirds = ["Defensive third", "Middle third", "Attacking third"]
    won = [s.ball_won_def / games, s.ball_won_mid / games, s.ball_won_att / games]
    lost = [s.ball_lost_def / games, s.ball_lost_mid / games, s.ball_lost_att / games]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=thirds, x=won, name="Won", orientation="h", marker_color=WIN, marker_line_width=0,
                         hovertemplate="%{y}: %{x:.1f} won per game<extra></extra>"))
    fig.add_trace(go.Bar(y=thirds, x=[-v for v in lost], name="Lost", orientation="h", marker_color=LOSS,
                         marker_line_width=0, customdata=lost,
                         hovertemplate="%{y}: %{customdata:.1f} lost per game<extra></extra>"))
    fig.update_xaxes(title="Per game (our humans) · lost ← → won")
    return layout(fig, 260, barmode="relative", margin=dict(l=120, r=16, t=24, b=48))


def passing(rows: pd.DataFrame, colors: dict) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Completion by length", "Completion by direction"),
                        horizontal_spacing=0.1)
    for name, d in rows.groupby("player_name"):
        s = d.sum(numeric_only=True)
        for col, keys in ((1, [("Short", "short"), ("Medium", "medium"), ("Long", "long")]),
                          (2, [("Forward", "fwd"), ("Backward", "back"), ("Sideways", "side")])):
            tot = [s[f"{k}_ok"] + s[f"{k}_fail"] for _, k in keys]
            vals = [s[f"{k}_ok"] / t * 100 if t else np.nan for (_, k), t in zip(keys, tot)]
            fig.add_trace(go.Bar(
                x=[l for l, _ in keys], y=vals, name=name, legendgroup=name, showlegend=(col == 1),
                marker_color=colors[name], marker_line_width=0, customdata=tot,
                hovertemplate="<b>%{fullData.name}</b><br>%{x}: %{y:.0f}%% of %{customdata:.0f} attempts<extra></extra>"),
                row=1, col=col)
    fig.update_yaxes(range=[0, 100], ticksuffix="%")
    return layout(fig, 380, barmode="group", margin=dict(l=48, r=16, t=40, b=70), legend=dict(orientation="h", y=-0.12, x=0))


# ----------------------------------------------------------------------------- ranking page

def overall_bars(ranked: pd.DataFrame, colors: dict) -> go.Figure:
    d = ranked.sort_values("overall")
    hover = ["<br>".join(f"{c}: {r[c]:.0f}" for c in CATEGORIES if not pd.isna(r[c])) for _, r in d.iterrows()]
    fig = go.Figure(go.Bar(
        y=d["name"], x=d.overall, orientation="h", marker_color=[colors[n] for n in d["name"]], marker_line_width=0,
        text=[f"{v:.0f}" for v in d.overall], textposition="outside", customdata=hover,
        hovertemplate="<b>%{y}</b> · overall %{x:.0f}<br>%{customdata}<extra></extra>"))
    fig.update_xaxes(range=[0, 100], title="Club rating (0–100, 50 = average for their position)")
    return layout(fig, 90 + 56 * len(d), margin=dict(l=130, r=30, t=16, b=48), showlegend=False)


def category_heatmap(cats: pd.DataFrame, names: list[str]) -> go.Figure:
    z = cats[CATEGORIES].to_numpy(float)
    text = [["–" if np.isnan(v) else f"{v:.0f}" for v in row] for row in z]
    fig = go.Figure(go.Heatmap(
        z=z, x=CATEGORIES, y=names, text=text, texttemplate="%{text}", zmin=0, zmax=100, colorscale=DIVERGING,
        xgap=2, ygap=2, colorbar=dict(title="Pctl", thickness=10),
        hovertemplate="<b>%{y}</b><br>%{x}: %{z:.0f}<extra></extra>"))
    return layout(fig, 110 + 56 * len(names), margin=dict(l=130, r=16, t=16, b=40))


def style_map(everyone: pd.DataFrame, cats: pd.DataFrame, ours: list, colors: dict, x: str, y: str) -> go.Figure:
    """Our players against every pool player on two category scores."""
    d = everyone.join(cats)
    pool = d[~d.index.isin(ours)].dropna(subset=[x, y])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=pool[x], y=pool[y], mode="markers", name="Other Pro Clubs players",
        marker=dict(size=8, color="rgba(156,156,156,0.55)"),
        customdata=np.stack([pool["name"], pool["club"].fillna("?"), pool["line"]], axis=-1),
        hovertemplate=f"%{{customdata[0]}} (%{{customdata[1]}}, %{{customdata[2]}})<br>{x} %{{x:.0f}} · {y} %{{y:.0f}}<extra></extra>"))
    for pid in ours:
        r = d.loc[pid]
        fig.add_trace(go.Scatter(
            x=[r[x]], y=[r[y]], mode="markers+text", name=r["name"], text=[r["name"]], textposition="top center",
            marker=dict(size=15, color=colors[r["name"]], line=dict(width=2, color="white")),
            hovertemplate=f"<b>{html.escape(r['name'])}</b><br>{x} %{{x:.0f}} · {y} %{{y:.0f}}<extra></extra>"))
    for v, kw in ((50, "x"), (50, "y")):
        (fig.add_vline if kw == "x" else fig.add_hline)(v, line=dict(dash="dot", color=PEER, width=1))
    fig.update_xaxes(title=f"{x} (percentile)", range=[-5, 105])
    fig.update_yaxes(title=f"{y} (percentile)", range=[-5, 105])
    return layout(fig, 380, showlegend=False)


# ----------------------------------------------------------------------------- player page

def player_form(d: pd.DataFrame, club_avg: pd.Series, color: str) -> go.Figure:
    """Two small multiples: EA rating, and goal involvements. Shared match axis, separate scales."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=("EA match rating", "Goals + assists"))
    fig.add_trace(go.Scatter(x=d.n, y=club_avg.reindex(d.n).values, mode="lines", name="Club average",
                             line=dict(color=PEER, dash="dot", width=2), hovertemplate="Club avg %{y:.1f}<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=d.n, y=d.rating, mode="lines+markers", name="Rating",
                             line=dict(color=color, width=2), marker=dict(size=9, line=dict(width=2, color="white")),
                             customdata=d.opp, hovertemplate="G%{x} vs %{customdata}<br>Rating %{y:.1f}<extra></extra>"), 1, 1)
    fig.add_trace(go.Bar(x=d.n, y=d.goals, name="Goals", marker_color=color, marker_line=dict(width=1, color="white"),
                         hovertemplate="G%{x}: %{y} goals<extra></extra>"), 2, 1)
    fig.add_trace(go.Bar(x=d.n, y=d.assists, name="Assists", marker_color=color, opacity=0.45,
                         marker_line=dict(width=1, color="white"), marker_pattern_shape="/",
                         hovertemplate="G%{x}: %{y} assists<extra></extra>"), 2, 1)
    fig.update_xaxes(dtick=1, tickprefix="G")
    fig.update_yaxes(dtick=1, row=2, col=1)
    return layout(fig, 420, barmode="stack", legend=dict(orientation="h", y=-0.1, x=0), margin=dict(l=40, r=16, t=36, b=60))


def player_passing(p: pd.DataFrame, peers: pd.DataFrame, color: str, name: str) -> go.Figure:
    keys = [("Short", "short"), ("Medium", "medium"), ("Long", "long"), ("Forward", "fwd"), ("Backward", "back"), ("Sideways", "side")]

    def pct(d):
        s = d.sum(numeric_only=True)
        return [s[f"{k}_ok"] / (s[f"{k}_ok"] + s[f"{k}_fail"]) * 100 if (s[f"{k}_ok"] + s[f"{k}_fail"]) else np.nan for _, k in keys]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=[l for l, _ in keys], y=pct(p), name=name, marker_color=color, marker_line_width=0,
                         hovertemplate=f"{html.escape(name)} · %{{x}}: %{{y:.0f}}%<extra></extra>"))
    fig.add_trace(go.Bar(x=[l for l, _ in keys], y=pct(peers), name="Peers at this position", marker_color=PEER,
                         marker_line_width=0, hovertemplate="Peers · %{x}: %{y:.0f}%<extra></extra>"))
    fig.update_yaxes(range=[0, 100], ticksuffix="%")
    return layout(fig, 320, barmode="group")


def pitch_svg(me: dict, peer: dict) -> str:
    """Pitch split into thirds: where the player wins and loses the ball, per game, vs peers."""
    thirds = [("def", "Own third"), ("mid", "Middle third"), ("att", "Attacking third")]
    W, H = 600, 300
    cells = []
    for i, (k, label) in enumerate(thirds):
        x = i * W / 3
        won, lost = me[f"won_{k}"], me[f"lost_{k}"]
        pw, pl = peer[f"won_{k}"], peer[f"lost_{k}"]
        net = (won - lost) - (pw - pl)
        a = min(0.55, abs(net) / 4 * 0.55)
        fill = f"rgba(37,125,224,{a:.2f})" if net >= 0 else f"rgba(236,70,71,{a:.2f})"
        cells.append(f"""
        <g><title>{label}: wins {won:.1f}, loses {lost:.1f} per game (peers {pw:.1f} / {pl:.1f})</title>
        <rect x="{x + 2}" y="2" width="{W / 3 - 4}" height="{H - 4}" rx="6" fill="{fill}"/>
        <text x="{x + W / 6}" y="34" class="pt-h">{label}</text>
        <text x="{x + W / 6}" y="118" class="pt-big">+{won:.1f}</text>
        <text x="{x + W / 6}" y="140" class="pt-s">won · peers {pw:.1f}</text>
        <text x="{x + W / 6}" y="208" class="pt-big">−{lost:.1f}</text>
        <text x="{x + W / 6}" y="230" class="pt-s">lost · peers {pl:.1f}</text></g>""")
    lines = f"""
      <rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="8" class="pt-line" fill="none"/>
      <line x1="{W / 2}" y1="1" x2="{W / 2}" y2="{H - 1}" class="pt-line"/>
      <circle cx="{W / 2}" cy="{H / 2}" r="40" class="pt-line" fill="none"/>
      <rect x="1" y="{H / 2 - 80}" width="70" height="160" class="pt-line" fill="none"/>
      <rect x="{W - 71}" y="{H / 2 - 80}" width="70" height="160" class="pt-line" fill="none"/>
      <line x1="{W / 3}" y1="1" x2="{W / 3}" y2="{H - 1}" class="pt-third"/>
      <line x1="{2 * W / 3}" y1="1" x2="{2 * W / 3}" y2="{H - 1}" class="pt-third"/>"""
    return (f"<svg viewBox='0 0 {W} {H}' class='pitch' role='img' aria-label='Possession won and lost by third'>"
            f"{''.join(cells)}{lines}</svg>"
            "<div class='sub' style='margin-top:6px'>Attacking direction → · Blue = better than peers on net "
            "(won − lost) in that third, red = worse. Hover a third for exact numbers.</div>")
