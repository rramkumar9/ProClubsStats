"""Best position: a fit score (0–100) for every position, built to find overlooked positions.

Three stat groups apply to every position; how much each group matters depends on the position:

  Defending   interceptions, tackles won, tackle success, team goals conceded with them on (−), fouls (−)
  Midfield    creativity (through balls, hockey assists, pass decisions), duels (players beaten,
              beats per dribble), line-breaking passes, pass completion vs expected
  Attack      shot conversion, xG, goals, chances created (key passes), shots on target

Every stat is scored two ways and blended 50/50: vs peers on the player's own line (the baseline,
so a midfielder isn't buried at striker because forwards shoot more) and vs every outfield
player (their actual numbers). "Lower is better" stats use 100 − percentile. A few stats get extra
weight inside their group for a position (e.g. dribbling for wingers, conversion for strikers).

  stat fit = Σ group weight × group score               (group score = weighted mean of its stats)
  fit      = 78% stat fit + 10% body + 12% average position

  Body:              Pro height vs a typical height for the position (100 − 4 per cm away).
  Average position:  where they win and lose the ball, 0 = own box, 100 = opposition box,
                     vs where that position usually operates (100 − 1.5 per point away).

50 = an average player for that role. Hovering a position shows the group scores and the three
ingredients that help and hurt most, each with its effective weight and how many points it moves
the fit. EA records only the broad line and no pitch side, so left and right versions score the same.
"""
from __future__ import annotations

import html

import numpy as np
import pandas as pd

GROUPS = {
    "Defending": {"interceptions": 1, "tackles_made": 1, "tackle_pct": 1, "ga_on_pitch": -1, "fouls": -1},
    "Midfield": {"through_balls": 1, "hockey_assists": 1, "decision_quality": 1, "players_beaten": 1,
                 "beats_per_dribble": 1, "line_breaks": 1, "completion_above_exp": 1},
    "Attack": {"conversion_rate": 1, "xg": 1, "goals": 1, "key_passes": 1, "shot_acc": 1},
}
LABEL = {
    "interceptions": "Interceptions", "tackles_made": "Tackles won", "tackle_pct": "Tackle success",
    "ga_on_pitch": "Team goals conceded with them on", "fouls": "Fouls committed",
    "through_balls": "Through balls", "hockey_assists": "Hockey assists", "decision_quality": "Pass decisions",
    "players_beaten": "Players beaten", "beats_per_dribble": "Players beaten per dribble",
    "line_breaks": "Line-breaking passes", "completion_above_exp": "Pass completion vs expected",
    "conversion_rate": "Shot conversion", "xg": "xG", "goals": "Goals", "key_passes": "Chances created (key passes)",
    "shot_acc": "Shots on target rate",
    "save_pct": "Save %", "goals_conceded_p90": "Goals conceded", "clean_sheet_rate": "Clean sheets",
    "gk_sweeping_p90": "Sweeping", "pass_pct": "Pass completion",
}
GK_KEYS = {"save_pct": 4, "goals_conceded_p90": -2, "clean_sheet_rate": 2, "gk_sweeping_p90": 1, "pass_pct": 1}
MIN_GK_GAMES = 3
W_STATS, W_BODY, W_POS = 0.78, 0.10, 0.12

# name, (x, y) on a pitch attacking upward, group weights (Def, Mid, Att), extra emphasis, height cm, pitch height
POSITIONS = {
    "ST":  ("Striker", (50, 91), (5, 15, 80), {"conversion_rate": 1.5, "goals": 1.5, "xg": 1.3}, 185, 92),
    "CF":  ("Centre forward", (50, 80), (5, 35, 60), {"key_passes": 1.3, "line_breaks": 1.2}, 180, 82),
    "LW":  ("Left winger", (17, 80), (10, 40, 50), {"beats_per_dribble": 1.5, "players_beaten": 1.5, "key_passes": 1.2}, 174, 80),
    "CAM": ("Attacking midfielder", (50, 68), (10, 45, 45), {"key_passes": 1.5, "through_balls": 1.5, "decision_quality": 1.3}, 175, 70),
    "LM":  ("Left midfielder", (14, 60), (20, 45, 35), {"beats_per_dribble": 1.5, "players_beaten": 1.3}, 176, 60),
    "CM":  ("Central midfielder", (50, 54), (25, 55, 20), {"line_breaks": 1.5, "completion_above_exp": 1.5, "decision_quality": 1.3}, 180, 50),
    "CDM": ("Defensive midfielder", (50, 40), (50, 40, 10), {"interceptions": 1.5, "completion_above_exp": 1.5}, 183, 35),
    "LWB": ("Left wing-back", (12, 42), (40, 35, 25), {"beats_per_dribble": 1.5, "key_passes": 1.3}, 176, 45),
    "LB":  ("Left back", (16, 25), (55, 30, 15), {"tackle_pct": 1.3, "players_beaten": 1.2}, 177, 25),
    "CB":  ("Centre back", (50, 21), (70, 20, 10), {"interceptions": 1.5, "ga_on_pitch": 1.5, "tackle_pct": 1.3}, 188, 10),
    "GK":  ("Goalkeeper", (50, 6), None, {}, 190, 2),
}
MIRROR = {"RW": "LW", "RM": "LM", "RWB": "LWB", "RB": "LB"}
NAMES_R = {"RW": "Right winger", "RM": "Right midfielder", "RWB": "Right wing-back", "RB": "Right back"}
LINE_NAME = {"ATK": "attackers", "MID": "midfielders", "DEF": "defenders", "GK": "keepers"}


def _pctl(pool: pd.Series, v: float) -> float:
    pool = pool.dropna()
    if v is None or np.isnan(v) or not len(pool):
        return np.nan
    return float(((pool < v).sum() + 0.5 * (pool == v).sum()) / len(pool) * 100)


def _ord(q: float) -> str:
    n = int(round(q))
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def _pools(md):
    pool = pd.concat([md.pool[md.pool.gp >= 3], md.ours])
    pool = pool[~pool.index.duplicated(keep="last")].copy()
    ga = md.rows.groupby("player_id").goals_against.mean()
    pool["ga_on_pitch"] = ga.reindex(pool.index)
    return pool


def fits(md, pid: str) -> dict[str, dict]:
    """Every position (left and right included) -> fit, group scores and ingredients."""
    if not hasattr(md, "_pos_pool"):
        md._pos_pool = _pools(md)
    pool = md._pos_pool
    p = pool.loc[pid]
    line = p.line
    out_pool, gk_pool = pool[pool.line != "GK"], pool[pool.line == "GK"]
    peers = pool[(pool.line == line) & (pool.index != pid)]
    gk_games = int((md.ours_rows[md.ours_rows.player_id == pid].line == "GK").sum())
    h_pitch = float(md.heights.at[pid, "height"]) if pid in md.heights.index else np.nan
    try:
        h_cm = float(md.members.get(p["name"], {}).get("proHeight") or "nan")
    except ValueError:
        h_cm = np.nan

    def stat(key, down, ref):
        v = float(p.get(key, np.nan))
        q_all = _pctl(ref[key], v)
        if np.isnan(q_all):
            return None
        q_peer = _pctl(peers[key], v)
        q_peer = q_all if np.isnan(q_peer) else q_peer
        q = 0.5 * q_peer + 0.5 * q_all
        if down:
            return 100 - q, f"more than {q_peer:.0f}% of {LINE_NAME[line]}, {q_all:.0f}% of everyone (fewer is better)"
        return q, f"{_ord(q_peer)} pctl vs {LINE_NAME[line]}, {_ord(q_all)} vs everyone"

    res = {}
    for code, (name, xy, gw, emph, h_target, pitch_target) in POSITIONS.items():
        parts, groups = [], {}   # parts: (label, effective weight 0–1, score, shown)
        if gw is None:  # goalkeeper
            tot = sum(abs(w) for w in GK_KEYS.values())
            for key, w in GK_KEYS.items():
                if gk_games < MIN_GK_GAMES:
                    parts.append((LABEL[key], W_STATS * abs(w) / tot, 0.0, "never played in goal" if not gk_games else
                                  f"only {gk_games} game{'s' if gk_games != 1 else ''} in goal (needs {MIN_GK_GAMES})"))
                else:
                    r = stat(key, w < 0, gk_pool)
                    if r:
                        parts.append((LABEL[key], W_STATS * abs(w) / tot, r[0], r[1]))
        else:
            gsum = sum(gw)
            for (gname, stats), g_w in zip(GROUPS.items(), gw):
                items = []
                for key, sign in stats.items():
                    r = stat(key, sign < 0, out_pool)
                    if r:
                        items.append((key, emph.get(key, 1.0), r[0], r[1]))
                if not items:
                    continue
                esum = sum(e for _, e, _, _ in items)
                groups[gname] = (sum(e * sc for _, e, sc, _ in items) / esum, g_w / gsum * 100)
                for key, e, sc, shown in items:
                    parts.append((LABEL[key], W_STATS * g_w / gsum * e / esum, sc, shown))
        if not np.isnan(h_cm):
            parts.append(("Body (height)", W_BODY, float(np.clip(100 - 4 * abs(h_cm - h_target), 0, 100)),
                          f"{h_cm:.0f} cm, a {code} is typically ~{h_target} cm"))
        if not np.isnan(h_pitch):
            parts.append(("Average position", W_POS, float(np.clip(100 - 1.5 * abs(h_pitch - pitch_target), 0, 100)),
                          f"operates at {h_pitch:.0f}/100 up the pitch, a {code} ~{pitch_target}"))
        tot = sum(w for _, w, _, _ in parts)
        fit = sum(w * sc for _, w, sc, _ in parts) / tot
        contrib = sorted(((lab, w / tot * 100, (sc - 50) * w / tot, shown) for lab, w, sc, shown in parts),
                         key=lambda t: t[2], reverse=True)
        res[code] = dict(code=code, name=name, xy=xy, fit=fit, groups=groups,
                         pros=[c for c in contrib if c[2] > 0][:3],
                         cons=[c for c in reversed(contrib) if c[2] < 0][:3])
    for r, l in MIRROR.items():
        x, y = res[l]["xy"]
        res[r] = dict(res[l], code=r, name=NAMES_R[r], xy=(100 - x, y))
    return res


def _color(t: float) -> tuple[str, str]:
    """t in [0, 1]: 0 = least suited (deep red), 1 = best (deep green)."""
    def mix(a, b, f):
        a, b = [int(a[i:i + 2], 16) for i in (1, 3, 5)], [int(b[i:i + 2], 16) for i in (1, 3, 5)]
        return "#" + "".join(f"{round(x + (y - x) * f):02x}" for x, y in zip(a, b))
    if t >= 0.5:
        f = (t - 0.5) / 0.5
        bg = mix("#d9f2dc", "#0b6b2a", f)
        return bg, "#ffffff" if f > 0.45 else "#16361f"
    f = (0.5 - t) / 0.5
    bg = mix("#f9dcd9", "#b3261e", f)
    return bg, "#ffffff" if f > 0.45 else "#4a1512"


def card(md, pid: str) -> str:
    res = fits(md, pid)
    name = md.ours.at[pid, "name"]
    # Colour by rank (distinct fits, best first) so one extreme position can't wash out the rest.
    levels = sorted({round(r["fit"], 6) for r in res.values()}, reverse=True)
    shade = {c: 1 - levels.index(round(r["fit"], 6)) / max(len(levels) - 1, 1) for c, r in res.items()}
    ranked = sorted(res.values(), key=lambda r: (-r["fit"], r["code"]))
    rank = {r["code"]: i + 1 for i, r in enumerate(ranked)}
    W, H, pad = 360, 520, 18
    px = lambda x: pad + x / 100 * (W - 2 * pad)
    py = lambda y: H - pad - y / 100 * (H - 2 * pad)

    def tip(r):
        def rows(items, cls):
            return "".join(f"<div class='ln'><span>{html.escape(lab)}<br><span class='c'>{html.escape(shown)}</span></span>"
                           f"<span class='c'>{w:.0f}% weight</span><span class='v {cls}'>{c:+.1f}</span></div>"
                           for lab, w, c, shown in items) or "<div class='sub'>—</div>"
        return (f"<div class='hd'><span class='rt' style='background:{_color(shade[r['code']])[0]};"
                f"color:{_color(shade[r['code']])[1]}'>{r['fit']:.0f}</span><div><div class='t'>{r['name']} ({r['code']})</div>"
                f"<div class='sub'>#{rank[r['code']]} of {len(res)} for {html.escape(name)} · fit {r['fit']:.0f}/100</div></div></div>"
                
                + (("<div class='sec'>Stat groups (score · weight here)</div><div class='sub'>" + " · ".join(
                    f"{g} <b>{sc:.0f}</b> ({w:.0f}%)" for g, (sc, w) in r['groups'].items()) + "</div>") if r['groups'] else "")
                + f"<div class='sec'>Why it suits</div>{rows(r['pros'], 'pos')}"
                f"<div class='sec'>Why it doesn't</div>{rows(r['cons'], 'neg')}"
                f"<div class='sub' style='margin-top:6px'>Number = points this adds to or takes from the fit vs an average player.</div>")

    marks = []
    for r in res.values():
        bg, fg = _color(shade[r["code"]])
        x, y = px(r["xy"][0]), py(r["xy"][1])
        best = rank[r["code"]] == 1
        marks.append(
            f"<g class='hov pos-m' tabindex='0' data-tip='{html.escape(tip(r), quote=True)}' "
            f"aria-label='{r['name']}: fit {r['fit']:.0f}'>"
            f"<rect x='{x - 30:.1f}' y='{y - 19:.1f}' width='60' height='38' rx='8' fill='{bg}' "
            f"stroke='{'var(--text)' if best else 'none'}' stroke-width='{2.5 if best else 0}'/>"
            f"<text x='{x:.1f}' y='{y - 3:.1f}' class='pos-c' fill='{fg}'>{r['code']}</text>"
            f"<text x='{x:.1f}' y='{y + 12:.1f}' class='pos-f' fill='{fg}'>{r['fit']:.0f}</text></g>")
    g = lambda *a: " ".join(f"{v:.1f}" for v in a)
    pitch = (f"<svg class='posp' viewBox='0 0 {W} {H}' role='img' aria-label='Position fit on a pitch'>"
             f"<rect x='{pad}' y='{pad}' width='{W - 2 * pad}' height='{H - 2 * pad}' rx='6' class='pt-bg'/>"
             f"<line x1='{pad}' y1='{H / 2}' x2='{W - pad}' y2='{H / 2}' class='pt-line'/>"
             f"<circle cx='{W / 2}' cy='{H / 2}' r='44' class='pt-line' fill='none'/>"
             f"<rect x='{g(px(22))}' y='{pad}' width='{px(78) - px(22):.1f}' height='70' class='pt-line' fill='none'/>"
             f"<rect x='{g(px(22))}' y='{H - pad - 70}' width='{px(78) - px(22):.1f}' height='70' class='pt-line' fill='none'/>"
             f"<text x='{W / 2}' y='{pad - 5}' class='pt-s'>attacking ↑</text>"
             + "".join(marks) + "</svg>")
    top = "".join(f"<div class='pos-row'><span class='rk {'top' if i == 0 else ''}'>{i + 1}</span>"
                  f"<span>{r['name']} <span class='sub'>({r['code']})</span></span>"
                  f"<span class='pos-fit' style='background:{_color(shade[r['code']])[0]};"
                  f"color:{_color(shade[r['code']])[1]}'>{r['fit']:.0f}</span></div>"
                  for i, r in enumerate(ranked[:6]))
    best = ranked[0]
    return f"""
<div class="card full"><h2>Best position</h2>
<div class="sub">A search for overlooked positions. Fit 0–100 = 78% stats + 10% body (Pro height) + 12% average position.
Stats come in three groups that count everywhere, weighted by position: <b>defending</b> (interceptions, tackles, goals conceded with them on,
fouls), <b>midfield</b> (creativity, duels, line breaks, pass completion vs expected) and <b>attack</b> (conversion, xG, goals, chances created).
Each stat is scored half against {LINE_NAME.get(md.ours.at[pid, "line"], "peers")} (the baseline for the role they've had) and half against
every outfield Pro Clubs player (their actual numbers). 50 = an average player for that role. Deepest green = best fit, red = poor fit.
Hover a position for its group scores and the ingredients that help and hurt most. EA does not record pitch side, so left and right
versions score the same.</div>
<div class="pos-wrap"><div>{pitch}</div>
<div><h3>Best fits</h3>{top}
<ul class="ins" style="margin-top:12px"><li>Best fit: <b>{best['name']}</b> ({best['fit']:.0f}). Helped most by
{', '.join(html.escape(p[0].lower()) for p in best['pros'][:2]) or '—'}.</li></ul></div></div></div>"""
