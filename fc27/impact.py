"""Impact stars (1–5): how the team does with a player on the pitch vs without them.

Three with/without comparisons, from every match in the database (all clubs, all types):

  1. Points per game (3/1/0) with the player vs without.            weight 40%
  2. Goal difference per game with vs without.                       weight 30%
  3. Teammates' FC Rating with vs without, paired by teammate        weight 30%
     (each teammate is compared with themselves, so a change of line-up
     does not count as impact).

"With" = a full appearance. "Without" = the club played and the player had no appearance at all
(short cameos count as neither). Games won or lost by forfeit/DNF are left out.

Fairness:
  * Small samples are shrunk toward "no effect": each difference is multiplied by
    n / (n + K), with n = with·without / (with + without) and K = 4. A player who never missed
    a game has no "without" games, so they get the neutral middle, not a reward or penalty.
  * Each difference is put on a common scale (1 point per game, 2 goals, 0.3 rating) and the
    weighted sum is ranked against every Pro Clubs player in the database with 3+ full games.
  * Stars = 1 + 4 × percentile, rounded to the nearest half star: 3 stars is the middle of
    the pool, 5 is the very top, 1 the very bottom.
  * Fewer than 5 games without the player is too little to award the extremes: stars are kept
    between 2 and 4 until there are more.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

K = 4.0
MIN_WITHOUT = 5      # fewer games without the player than this: stars capped to 2–4
SCALE = {"ppg": 1.0, "gd": 2.0, "mate": 0.3}
WEIGHT = {"ppg": 0.4, "gd": 0.3, "mate": 0.3}
MIN_GP = 3


def _shrink(n_with: int, n_without: int) -> tuple[float, float]:
    if not n_with or not n_without:
        return 0.0, 0.0
    n = n_with * n_without / (n_with + n_without)
    return n / (n + K), n


def compute(conn, rows: pd.DataFrame) -> pd.DataFrame:
    """One row per (player_id) with the with/without numbers, impact score, percentile and stars."""
    mc = pd.read_sql_query(
        "SELECT mc.match_id, mc.club_id, mc.outcome, mc.goals_for, mc.goals_against, m.validity, m.winner_by_dnf "
        "FROM match_clubs mc JOIN matches m ON m.match_id = mc.match_id", conn)
    mc = mc[(mc.validity != "dnf") & (mc.winner_by_dnf == 0)]
    mc["pts"] = mc.outcome.map({"win": 3, "draw": 1, "loss": 0})
    mc["gd"] = mc.goals_for - mc.goals_against
    apps = pd.read_sql_query("SELECT match_id, club_id, player_id, appearance_class FROM player_match_stats", conn)
    full = rows[["match_id", "club_id", "player_id", "fc_rating"]]

    out = []
    for club, games in mc.groupby("club_id"):
        g = games.set_index("match_id")
        if len(g) < MIN_GP + 1:
            continue
        a = apps[(apps.club_id == club) & apps.match_id.isin(g.index)]
        f = full[(full.club_id == club) & full.match_id.isin(g.index)]
        any_app = a.groupby("player_id").match_id.apply(set)
        full_m = f.groupby("player_id").match_id.apply(set)
        fc = f.set_index(["player_id", "match_id"]).fc_rating
        for pid, w_set in full_m.items():
            if len(w_set) < MIN_GP:
                continue
            wo_set = set(g.index) - any_app.get(pid, set())
            nw, nwo = len(w_set), len(wo_set)
            wl, wol = sorted(w_set), sorted(wo_set)
            ppg_w, gd_w = g.loc[wl, "pts"].mean(), g.loc[wl, "gd"].mean()
            ppg_wo = g.loc[wol, "pts"].mean() if nwo else np.nan
            gd_wo = g.loc[wol, "gd"].mean() if nwo else np.nan
            # Teammates, each compared with themselves.
            diffs, wts, mate_detail = [], [], []
            for mate, m_set in full_m.items():
                if mate == pid:
                    continue
                both, alone = m_set & w_set, m_set & wo_set
                if len(both) >= 2 and len(alone) >= 2:
                    dw = fc.loc[mate].loc[sorted(both)].mean()
                    dwo = fc.loc[mate].loc[sorted(alone)].mean()
                    wt = len(both) * len(alone) / (len(both) + len(alone))
                    diffs.append(dw - dwo)
                    wts.append(wt)
                    mate_detail.append((mate, dw, dwo, len(both), len(alone)))
            mate_d = float(np.average(diffs, weights=wts)) if diffs else np.nan
            mate_n = float(sum(wts)) if wts else 0.0
            shrink, n_eff = _shrink(nw, nwo)
            # Teammate comparisons reuse the same "without" games, so they get the same sample discount.
            mate_shrink = shrink if mate_n else 0.0
            parts = {
                "ppg": 0.0 if np.isnan(ppg_wo) else (ppg_w - ppg_wo) * shrink,
                "gd": 0.0 if np.isnan(gd_wo) else (gd_w - gd_wo) * shrink,
                "mate": 0.0 if np.isnan(mate_d) else mate_d * mate_shrink,
            }
            score = sum(WEIGHT[k] * float(np.clip(v / SCALE[k], -2, 2)) for k, v in parts.items())
            out.append(dict(player_id=pid, club_id=club, n_with=nw, n_without=nwo, ppg_with=ppg_w, ppg_without=ppg_wo,
                            gd_with=gd_w, gd_without=gd_wo, mate_delta=mate_d, mate_n=mate_n, mates=mate_detail,
                            shrink=shrink, mate_shrink=mate_shrink, ppg_adj=parts["ppg"], gd_adj=parts["gd"],
                            mate_adj=parts["mate"], score=score))
    df = pd.DataFrame(out)
    if df.empty:
        return df
    # A player can appear for several clubs: keep their biggest sample.
    df = df.sort_values("n_with", ascending=False).drop_duplicates("player_id").set_index("player_id")
    s = df.score
    df["pct"] = [((s < v).sum() + 0.5 * ((s == v).sum() - 1)) / max(len(s) - 1, 1) * 100 for v in s]
    df["stars_raw"] = (np.round((1 + 4 * df.pct / 100) * 2) / 2).clip(1, 5)
    few = df.n_without < MIN_WITHOUT
    df["capped"] = few & ((df.stars_raw > 4) | (df.stars_raw < 2))
    df["stars"] = df.stars_raw.where(~few, df.stars_raw.clip(2, 4))
    return df


def stars_html(stars: float) -> str:
    full, half = int(stars), (stars - int(stars)) >= 0.5
    empty = 5 - full - (1 if half else 0)
    return ("<span class='stars' aria-label='{:.1f} of 5 stars'>".format(stars)
            + "<b>★</b>" * full + ("<b class='half'>★</b>" if half else "") + "<i>★</i>" * empty + "</span>")


def explain(r: pd.Series, name: str, names: dict, pool_n: int) -> str:
    """HTML for the hover card."""
    def sgn(v, p=2):
        return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.{p}f}"

    lines = [f"<div class='hd'>{stars_html(r.stars)}<div><div class='t'>{r.stars:g} of 5 stars</div>"
             f"<div class='sub'>Impact beats {r.pct:.0f}% of {pool_n} Pro Clubs players</div></div></div>"]
    if r.n_without == 0:
        lines.append(f"<div class='sub'>{name} has not missed a game ({r.n_with} played), so there is nothing to compare "
                     f"against yet. Rated as average until they sit some out.</div>")
    else:
        lines.append("<div class='sec'>Team with vs without</div>"
                     f"<div class='ln'><span>Points per game</span><span class='c'>{r.ppg_with:.2f} vs {r.ppg_without:.2f}</span>"
                     f"<span class='v {'pos' if r.ppg_with >= r.ppg_without else 'neg'}'>{sgn(r.ppg_with - r.ppg_without)}</span></div>"
                     f"<div class='ln'><span>Goal difference / game</span><span class='c'>{r.gd_with:+.1f} vs {r.gd_without:+.1f}</span>"
                     f"<span class='v {'pos' if r.gd_with >= r.gd_without else 'neg'}'>{sgn(r.gd_with - r.gd_without, 1)}</span></div>"
                     f"<div class='sub'>{r.n_with} games with, {r.n_without} without.</div>")
    if r.mates:
        lines.append("<div class='sec'>Teammates' FC Rating with vs without</div>")
        for mate, a, b, nb, na in r.mates:
            lines.append(f"<div class='ln'><span>{names.get(mate, 'teammate')}</span><span class='c'>{a:.2f} vs {b:.2f}</span>"
                         f"<span class='v {'pos' if a >= b else 'neg'}'>{a - b:+.2f}</span></div>")
    elif r.n_without:
        lines.append("<div class='sub'>Not enough games where a teammate played both with and without them to compare ratings.</div>")
    if r.n_without:
        lines.append(f"<div class='sec'>Why {r.stars:g} stars</div><div class='sub'>Small samples are trusted less: "
                     f"{r.shrink * 100:.0f}% of the team differences count"
                     + (f", {r.mate_shrink * 100:.0f}% of the teammate difference" if r.mates else "")
                     + f". Weighted 40% points, 30% goal difference, 30% teammates → impact score {r.score:+.2f}, "
                     f"better than {r.pct:.0f}% of players. Stars = 1 + 4 × percentile (3 = middle of the pool)."
                     + (f" That would be {r.stars_raw:g} stars, but with only {r.n_without} game{'s' if r.n_without != 1 else ''} "
                        f"without them it is capped at {r.stars:g} until there are {MIN_WITHOUT}+." if r.capped else "")
                     + "</div>")
    return "".join(lines)
