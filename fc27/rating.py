"""FC Rating: a Sofascore-style 3.0–10.0 match rating built from EA's Pro Clubs stats.

Same principles Sofascore publishes (corporate.sofascore.com/about/rating):
  * every player starts at 6.5
  * every stat category moves the rating up or down
  * the scale runs 3.0 to 10.0 and a 10 should be very rare
The weights below are ours; Sofascore does not publish theirs.

How one match is rated:
  1. Sum weight × count over every action (weights depend on the line: ATK/MID/DEF/GK).
  2. Squash the sum so it can never pass 10 or drop under 3:
         rating = 6.5 + 3.5 · tanh(K · sum / 3.5)        (positive side)
         rating = 6.5 − 3.5 · tanh(K · |sum| / 3.5)      (negative side)
  3. K is calibrated on every player-game in the database so ratings spread like
     Sofascore's (typical game ~6.6–7.2, 8+ is a standout, 9+ is rare).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

BASE, TOP, FLOOR = 6.5, 10.0, 3.0
TARGET_SD = 0.80   # spread of all ratings in the pool after calibration

# (column, label, weight by line {ATK, MID, DEF, GK}, uses hidden counters?)
# Weights are in "rating points before squashing".
ACTIONS = [
    # ---- positive
    ("goals",            "Goals",                        dict(ATK=1.90, MID=2.00, DEF=2.10, GK=2.20), False),
    ("assists",          "Assists",                      dict(ATK=1.25, MID=1.30, DEF=1.30, GK=1.30), False),
    ("key_passes",       "Key passes (chances created)", dict(ATK=0.15, MID=0.18, DEF=0.18, GK=0.15), True),
    ("hockey_assists",   "Hockey assists",               dict(ATK=0.15, MID=0.15, DEF=0.15, GK=0.15), True),
    ("in_box_on",        "Shots on target in box",       dict(ATK=0.10, MID=0.12, DEF=0.12, GK=0.10), True),
    ("out_box_on",       "Shots on target from range",   dict(ATK=0.06, MID=0.06, DEF=0.06, GK=0.06), True),
    ("through_balls",    "Through balls",                dict(ATK=0.03, MID=0.035, DEF=0.03, GK=0.02), True),
    ("line_breaks",      "Line-breaking passes",         dict(ATK=0.05, MID=0.05, DEF=0.06, GK=0.04), True),
    ("players_beaten",   "Players beaten",               dict(ATK=0.05, MID=0.05, DEF=0.04, GK=0.02), True),
    ("passes_made",      "Passes completed",             dict(ATK=0.010, MID=0.012, DEF=0.012, GK=0.010), False),
    ("fouls_won",        "Fouls won",                    dict(ATK=0.04, MID=0.04, DEF=0.03, GK=0.02), True),
    ("interceptions",    "Interceptions",                dict(ATK=0.10, MID=0.12, DEF=0.12, GK=0.10), True),
    ("tackles_made",     "Tackles won",                  dict(ATK=0.10, MID=0.11, DEF=0.12, GK=0.10), False),
    ("ball_won",         "Possession won",               dict(ATK=0.05, MID=0.06, DEF=0.06, GK=0.05), True),
    ("ball_won_att",     "High recoveries (final third)", dict(ATK=0.05, MID=0.05, DEF=0.04, GK=0.0), True),
    ("clearances",       "Clearances",                   dict(ATK=0.04, MID=0.05, DEF=0.07, GK=0.06), True),
    ("blocks",           "Blocks",                       dict(ATK=0.08, MID=0.10, DEF=0.12, GK=0.10), True),
    ("saves",            "Saves",                        dict(ATK=0.25, MID=0.25, DEF=0.25, GK=0.25), False),
    ("clean_sheet",      "Clean sheet",                  dict(ATK=0.0, MID=0.15, DEF=0.45, GK=0.60), False),
    # ---- negative
    ("in_box_off",       "Big chances missed (in-box off target)", dict(ATK=-0.10, MID=-0.09, DEF=-0.08, GK=-0.08), True),
    ("out_box_off",      "Shots off target from range",  dict(ATK=-0.03, MID=-0.03, DEF=-0.03, GK=-0.03), True),
    ("passes_failed",    "Passes failed",                dict(ATK=-0.025, MID=-0.03, DEF=-0.035, GK=-0.03), False),
    ("ball_lost",        "Possession lost",              dict(ATK=-0.035, MID=-0.04, DEF=-0.045, GK=-0.04), True),
    ("ball_lost_def",    "Losses in own third (error risk)", dict(ATK=-0.08, MID=-0.10, DEF=-0.15, GK=-0.20), True),
    ("tackles_failed",   "Lost challenges",              dict(ATK=-0.03, MID=-0.04, DEF=-0.06, GK=-0.05), False),
    ("fouls",            "Fouls committed",              dict(ATK=-0.06, MID=-0.06, DEF=-0.07, GK=-0.06), True),
    ("oop_severe",       "Badly out of position",        dict(ATK=-0.015, MID=-0.025, DEF=-0.04, GK=-0.025), True),
    ("offsides",         "Offsides",                     dict(ATK=-0.06, MID=-0.06, DEF=-0.06, GK=-0.06), True),
    ("goals_conceded",   "Goals conceded",               dict(ATK=0.0, MID=-0.05, DEF=-0.18, GK=-0.25), False),
    ("pens_conceded",    "Penalties conceded",           dict(ATK=-0.8, MID=-0.8, DEF=-0.8, GK=-0.8), True),
    ("yellow",           "Yellow cards",                 dict(ATK=-0.2, MID=-0.2, DEF=-0.2, GK=-0.2), True),
    ("red_cards",        "Red cards",                    dict(ATK=-1.5, MID=-1.5, DEF=-1.5, GK=-1.5), False),
]
LABEL = {k: lab for k, lab, _, _ in ACTIONS}

# Sofascore-style colour bands (our own colours): (lower bound, background, text colour, name)
BANDS = [
    (9.0, "#3b4ff0", "#ffffff", "Outstanding"),
    (8.0, "#00a9bd", "#ffffff", "Excellent"),
    (7.0, "#0bbf33", "#ffffff", "Good"),
    (6.5, "#d6ab00", "#ffffff", "Average"),
    (6.0, "#ec7b0c", "#ffffff", "Below par"),
    (0.0, "#dd1c10", "#ffffff", "Poor"),
]


def band(r: float) -> tuple[str, str, str]:
    for lo, bg, fg, name in BANDS:
        if r >= lo:
            return bg, fg, name
    return BANDS[-1][1:]


def _inputs(rows: pd.DataFrame) -> pd.DataFrame:
    """Per-row counts for every action. NaN counters (friendlies) count as 0 and are flagged."""
    f = lambda c: pd.to_numeric(rows.get(c), errors="coerce")  # noqa: E731
    x = pd.DataFrame(index=rows.index)
    x["goals"], x["assists"] = f("goals"), f("assists")
    x["passes_made"] = f("passes_made")
    x["passes_failed"] = (f("pass_attempts") - f("passes_made")).clip(lower=0)
    x["tackles_made"] = f("tackles_made")
    x["tackles_failed"] = (f("tackle_attempts") - f("tackles_made")).clip(lower=0)
    x["saves"], x["red_cards"] = f("saves"), f("red_cards")
    x["goals_conceded"] = f("goals_against")
    x["clean_sheet"] = (f("goals_against") == 0).astype(float)
    ev = rows["ev"] if "ev" in rows else None
    for k in ("key_passes", "hockey_assists", "through_balls", "line_breaks", "players_beaten", "fouls_won",
              "interceptions", "ball_won", "ball_won_att", "clearances", "blocks", "ball_lost", "ball_lost_def",
              "fouls", "oop_severe", "offsides", "pens_conceded"):
        x[k] = f(k)
    x["in_box_on"], x["in_box_off"] = f("c13"), f("c14")
    x["out_box_on"], x["out_box_off"] = f("c18"), f("c19")
    x["yellow"] = f("c95")
    x["_reduced"] = f("ball_won").isna()
    # Friendlies have no counters: fall back to shots as on-target in-box share.
    shots = f("shots").fillna(0)
    x.loc[x._reduced, "in_box_on"] = shots[x._reduced] * 0.5
    return x.fillna(0)


def _squash(delta: np.ndarray, k: float) -> np.ndarray:
    span_up, span_dn = TOP - BASE, BASE - FLOOR
    return np.where(delta >= 0, BASE + span_up * np.tanh(k * delta / span_up),
                    BASE - span_dn * np.tanh(k * -delta / span_dn))


def compute(rows: pd.DataFrame) -> pd.DataFrame:
    """Adds fc_rating (3.0–10.0, one decimal) and fc_parts (label -> rating points) to rows."""
    x = _inputs(rows)
    line = rows["line"].where(rows["line"].isin(["ATK", "MID", "DEF", "GK"]), "MID")
    contrib = pd.DataFrame(index=rows.index)
    for key, _, w, _ in ACTIONS:
        contrib[key] = x[key] * line.map(w)
    delta = contrib.sum(axis=1).to_numpy(float)

    # Calibrate K on every clean player-game so the spread matches TARGET_SD.
    clean = (rows.get("validity", "ok") == "ok").to_numpy()
    lo, hi = 0.05, 3.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if np.std(_squash(delta[clean], mid)) < TARGET_SD:
            lo = mid
        else:
            hi = mid
    k = (lo + hi) / 2

    rating = _squash(delta, k)
    out = rows.copy()
    out["fc_rating"] = np.round(rating, 1)
    # Contributions in final rating points (scaled so the parts add up to rating − 6.5).
    scale = np.divide(rating - BASE, delta, out=np.full_like(delta, k), where=np.abs(delta) > 1e-9)
    parts = contrib.mul(scale, axis=0)
    out["fc_parts"] = [
        {LABEL[c]: (float(v), float(x.at[i, c])) for c, v in row.items() if abs(v) >= 0.005}
        for i, row in parts.iterrows()]
    out["fc_reduced"] = x["_reduced"].to_numpy()
    out.attrs["fc_k"] = k
    return out


def describe() -> str:
    return (f"Start {BASE}, scale {FLOOR}–{TOP}. Each action adds or subtracts points (weights by position), "
            f"then the total is squashed so 10 is approached but almost never reached.")
