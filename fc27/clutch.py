"""Clutch rating: FC Rating (Sofascore-style) in the games that decide a division.

Important games come from the season ladder (fc27/ladder.py), so only games from the ladder's
starting point on count:
  * promotion games                                  weight 1.0
  * promotion deciders (a win promotes, or a loss
    or draw ends the series)                         weight 1.5
  * relegation matches                               weight 1.5

  clutch = (Σ weight·FC + K·season FC) / (Σ weight + K),   K = 2

The player's season FC Rating (all games) is the starting point, and every clutch game pulls
the clutch rating toward how they actually played under pressure. After a handful of clutch
games the clutch games dominate. Clutch +/− = clutch rating − season FC Rating.

Shown as a Clutch Index from 0 to 100 rather than a match rating:

  index = 50 + 50 · tanh(clutch +/− / 0.6)

50 = plays exactly as usual when it matters. +0.3 above usual ≈ 73, +0.6 ≈ 88; the curve
flattens so nobody reaches 0 or 100. Tiers: 80+ Ice in the veins, 65 Big-game player,
55 Steps up, 45 Steady, 35 Feels the pressure, 20 Shrinks, below 20 Goes missing.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

K = 2.0
IMPORTANT = ("promotion", "relegation")
SCALE = 0.6
TIERS = [(80, "Ice in the veins"), (65, "Big-game player"), (55, "Steps up"), (45, "Steady"),
         (35, "Feels the pressure"), (20, "Shrinks"), (0, "Goes missing")]
COLD, MID, HOT = "#6b7f99", "#b9b9b9", "#f08c00"


def clutch_index(delta: float) -> float:
    return 50 + 50 * math.tanh(delta / SCALE)


def tier(ix: float) -> str:
    return next(name for lo, name in TIERS if ix >= lo)


def color(ix: float) -> str:
    """Cool slate below 50, warm amber above."""
    def mix(a, b, f):
        a, b = [int(a[i:i + 2], 16) for i in (1, 3, 5)], [int(b[i:i + 2], 16) for i in (1, 3, 5)]
        return "#" + "".join(f"{round(x + (y - x) * f):02x}" for x, y in zip(a, b))
    return mix(MID, HOT, (ix - 50) / 50) if ix >= 50 else mix(MID, COLD, (50 - ix) / 50)


def gauge(ix: float, w: int = 240) -> str:
    """Half-dial from 0 (left) to 100 (right), lit up to the index."""
    cx, r = w / 2, w * 0.40
    cy = r + 14
    h = cy + 22
    segs, n = [], 40
    for i in range(n):
        a0, a1 = math.pi * (1 - i / n), math.pi * (1 - (i + 1) / n)
        mid = (i + 0.5) / n * 100
        x0, y0 = cx + r * math.cos(a0), cy - r * math.sin(a0)
        x1, y1 = cx + r * math.cos(a1), cy - r * math.sin(a1)
        segs.append(f"<path d='M{x0:.1f} {y0:.1f} A{r:.1f} {r:.1f} 0 0 1 {x1:.1f} {y1:.1f}' "
                    f"stroke='{color(mid) if mid <= ix else 'var(--track)'}' stroke-width='18' fill='none'/>")
    a = math.pi * (1 - ix / 100)
    mx, my = cx + r * math.cos(a), cy - r * math.sin(a)
    return (f"<svg class='cg' viewBox='0 0 {w} {h:.0f}' role='img' aria-label='Clutch index {ix:.0f} of 100'>{''.join(segs)}"
            f"<circle cx='{mx:.1f}' cy='{my:.1f}' r='7' fill='var(--card)' stroke='var(--text)' stroke-width='3'/>"
            f"<text x='{cx - r:.1f}' y='{cy + 18:.1f}' class='cg-t'>0</text><text x='{cx + r:.1f}' y='{cy + 18:.1f}' class='cg-t'>100</text>"
            f"<text x='{cx}' y='{cy - 4:.1f}' class='cg-n'>{ix:.0f}</text>"
            f"<text x='{cx}' y='{cy + 16:.1f}' class='cg-t'>50 = as usual</text></svg>")


def game_weights(ladder) -> dict[str, tuple[float, str]]:
    """match_id -> (weight, stakes text) for every important game."""
    out = {}
    if ladder is None or not ladder.ok:
        return out
    for mid in ladder.labels:
        lab = ladder.label(mid)
        if not lab:
            continue
        cat, txt, share = lab
        if cat not in IMPORTANT:
            continue
        decider = cat == "relegation" or "win = promoted" in txt or "must win" in txt
        out[mid] = ((1.5 if decider else 1.0) * share, txt)
    return out


def compute(ours_rows: pd.DataFrame, ladder) -> tuple[pd.DataFrame, dict]:
    """Per player: clutch rating, raw clutch average, games, record. Also the important-game map."""
    gw = game_weights(ladder)
    rows = []
    for pid, d in ours_rows.groupby("player_id"):
        season = float(d.fc_rating.mean())
        c = d[d.match_id.isin(gw)]
        w = c.match_id.map(lambda m: gw[m][0]).astype(float)
        if len(c):
            clutch = float((w * c.fc_rating).sum() + K * season) / float(w.sum() + K)
            raw = float(np.average(c.fc_rating, weights=w))
        else:
            clutch = raw = np.nan
        rec = tuple(int((c.outcome == o).sum()) for o in ("win", "draw", "loss"))
        delta = clutch - season if len(c) else np.nan
        ix = clutch_index(delta) if len(c) else np.nan
        rows.append(dict(player_id=pid, season=season, clutch=clutch, raw=raw, n=len(c), record=rec,
                         delta=delta, index=ix, tier=tier(ix) if len(c) else ""))
    return pd.DataFrame(rows).set_index("player_id"), gw


def best_games(ours_rows: pd.DataFrame, pid: str, gw: dict, k: int = 3) -> pd.DataFrame:
    d = ours_rows[(ours_rows.player_id == pid) & ours_rows.match_id.isin(gw)]
    return d.sort_values("fc_rating", ascending=False).head(k)
