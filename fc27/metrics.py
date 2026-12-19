"""Per-player metrics, percentiles vs peers, category scores and the club rating."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    cat: str
    up: bool | None = True   # higher is better; None = style marker (neither good nor bad)
    places: int = 2
    pct: bool = False        # shown as a percentage
    note: str = ""           # "†" = counter meaning not fully confirmed
    unit: str = "per game"   # "per game", "per 90" or "" (rates, scores)
    score: bool = True       # counts toward the category scores / club rating
    gk: bool = False         # keepers only


CATEGORIES = ["Finishing", "Creating", "Passing", "Carrying", "Defending", "Discipline", "Impact"]
SECTIONS = CATEGORIES[:-1] + ["Goalkeeping", "Impact", "Style"]   # display order


def _n(key, label, cat, up=True, places=1, pct=False, note="", unit="per 90", gk=False):
    """A metric from the advanced spec: shown and percentiled, but not part of the club rating."""
    return Metric(key, label, cat, up, places, pct, note, unit, False, gk)

METRICS = [
    Metric("goals", "Goals", "Finishing"),
    Metric("xg", "xG", "Finishing"),
    Metric("inbox_shots", "Shots in box", "Finishing"),
    Metric("shot_acc", "Shots likely on target", "Finishing", places=0, pct=True, note="†"),
    Metric("finishing", "Goals − xG", "Finishing"),
    Metric("assists", "Assists", "Creating"),
    Metric("key_passes", "Key passes", "Creating", note="†"),
    Metric("hockey_assists", "Hockey assists", "Creating"),
    Metric("through_balls", "Through balls", "Creating"),
    Metric("line_breaks", "Line breaks", "Creating"),
    Metric("pass_pct", "Pass completion", "Passing", places=0, pct=True),
    Metric("passes_made", "Passes completed", "Passing", places=1),
    Metric("first_time_share", "First-time pass share", "Passing", places=0, pct=True),
    Metric("forward_pct", "Forward pass completion", "Passing", places=0, pct=True),
    Metric("decision_quality", "Good/best pass options taken", "Passing", places=0, pct=True, note="†"),
    Metric("players_beaten", "Players beaten", "Carrying", places=1),
    Metric("skill_beats", "Skill-move beats", "Carrying"),
    Metric("fouls_won", "Fouls won", "Carrying"),
    Metric("ball_lost", "Possession lost", "Carrying", up=False, places=1),
    Metric("ball_won", "Recoveries", "Defending", places=1),
    Metric("ball_won_att", "Recoveries in attacking third", "Defending"),
    Metric("interceptions", "Interceptions", "Defending"),
    Metric("tackles_made", "Tackles won", "Defending"),
    Metric("tackle_pct", "Tackle success", "Defending", places=0, pct=True),
    Metric("out_of_position", "Out-of-position warnings", "Discipline", up=False, places=1, note="†"),
    Metric("ball_lost_def", "Possession lost in own third", "Discipline", up=False),
    Metric("fouls", "Fouls committed", "Discipline", up=False, note="†"),
    Metric("fc_rating", "FC Rating (Sofa-style)", "Impact"),
    Metric("rating", "EA match rating", "Impact"),
    Metric("cx_score", "ClubsXI action score", "Impact"),
    Metric("win", "Win rate", "Impact", places=0, pct=True),
    # ---------------- advanced (per 90 or rates; see advanced.py)
    _n("box_shot_share", "Shots taken inside the box", "Finishing", places=0, pct=True, unit=""),
    _n("shot_acc_in", "On-target rate inside the box (shrunk)", "Finishing", places=0, pct=True, note="†", unit=""),
    _n("shot_acc_out", "On-target rate from range (shrunk)", "Finishing", places=0, pct=True, note="†", unit=""),
    _n("conversion_rate", "Shot conversion (shrunk)", "Finishing", places=0, pct=True, unit=""),
    _n("goals_per_sot", "Goals per shot on target (shrunk)", "Finishing", places=0, pct=True, note="†", unit=""),
    _n("offsides_p90", "Offsides /90", "Finishing", up=False, places=2),
    _n("goal_involvements_p90", "Goal involvements /90", "Creating", places=2),
    _n("creative_chain_p90", "Goals + assists + hockey assists /90", "Creating", places=2),
    _n("xa_p90", "xA from key passes /90", "Creating", places=2, note="†"),
    _n("assists_over_xa_p90", "Assists − xA /90", "Creating", places=2, note="†"),
    _n("kp_assist_conversion", "Key passes turned into assists (shrunk)", "Creating", places=0, pct=True, note="†", unit=""),
    _n("tb_assist_rate", "Through balls turned into assists (shrunk)", "Creating", places=0, pct=True, unit=""),
    _n("completion_above_exp", "Completion vs expected, by pass length (pts)", "Passing", places=1, unit=""),
    _n("completion_above_exp_dir", "Completion vs expected, by direction (pts)", "Passing", places=1, unit=""),
    _n("progression_ratio", "Share of passes played forward", "Passing", places=0, pct=True, unit=""),
    _n("long_completion", "Long-pass completion (shrunk)", "Passing", places=0, pct=True, unit=""),
    _n("best_option_rate", "Best pass option chosen", "Passing", places=0, pct=True, note="†", unit=""),
    _n("dribbles_p90", "Dribbles /90", "Carrying"),
    _n("beats_per_dribble", "Players beaten per dribble", "Carrying", places=2, unit=""),
    _n("turnover_rate", "Turnover rate (losses per pass, dribble or shot)", "Carrying", up=False, places=1, pct=True, unit=""),
    _n("danger_turnovers_p90", "Danger-weighted losses /90 (own third ×3)", "Carrying", up=False),
    _n("def_actions_p90", "Defensive actions /90", "Defending"),
    _n("proactive_ratio", "Proactive vs emergency defending", "Defending", places=2, unit=""),
    _n("net_poss_own_p90", "Net possession, own third /90", "Defending", places=2),
    _n("net_poss_mid_p90", "Net possession, middle third /90", "Defending", places=2),
    _n("net_poss_final_p90", "Net possession, final third /90", "Defending", places=2),
    _n("net_poss_total_p90", "Net possession, all thirds /90", "Defending", places=2),
    _n("oop_severity_p90", "Out-of-position severity /90", "Defending", up=False, note="†"),
    _n("badly_oop_p90", "Badly out of position /90", "Defending", up=False, note="†"),
    _n("discipline_cost_p90", "Discipline cost /90", "Discipline", up=False, note="†"),
    _n("error_goal_cost_p90", "Goals given away (pens, reds) /90", "Discipline", up=False, places=3),
    _n("save_pct", "Save % (shrunk)", "Goalkeeping", places=0, pct=True, unit="", gk=True),
    _n("goals_conceded_p90", "Goals conceded /90", "Goalkeeping", up=False, places=2, gk=True),
    _n("clean_sheet_rate", "Clean-sheet rate", "Goalkeeping", places=0, pct=True, unit="", gk=True),
    _n("gk_sweeping_p90", "Sweeping (interceptions + clearances) /90", "Goalkeeping", places=2, gk=True),
    _n("impact_score", "Impact score (weighted percentiles)", "Impact", places=0, unit=""),
    _n("goal_value_p90", "Goal value /90 vs average (model)", "Impact", places=2),
    _n("ppm_with", "Points per game when playing", "Impact", places=2, unit=""),
    _n("ppm_delta", "Points per game: with − without", "Impact", places=2, unit=""),
    _n("on_pitch_gd", "Goal difference per 90 on the pitch", "Impact", places=2),
    _n("motm_rate", "Man-of-the-match rate", "Impact", places=0, pct=True, unit=""),
    _n("motm_rate_in_losses", "Man of the match in losses", "Impact", places=0, pct=True, unit=""),
    _n("rating_floor", "EA rating floor (bad games, 10th pct)", "Impact", places=1, unit=""),
    _n("rating_ceiling", "EA rating ceiling (best games, 90th pct)", "Impact", places=1, unit=""),
    _n("rating_sd", "EA rating swing (SD, lower = consistent)", "Impact", up=False, places=2, unit=""),
    _n("rating_residual", "EA rating above what the stats explain", "Impact", places=2, unit=""),
    _n("lb_through_share", "Line breaks: through", "Style", up=None, places=0, pct=True, unit=""),
    _n("lb_over_share", "Line breaks: over", "Style", up=None, places=0, pct=True, unit=""),
    _n("lb_around_share", "Line breaks: around", "Style", up=None, places=0, pct=True, unit=""),
    _n("long_ball_share", "Long-ball share", "Style", up=None, places=0, pct=True, unit=""),
    _n("no_option_rate", "Passes with no good option", "Style", up=None, places=0, pct=True, note="†", unit=""),
    _n("skill_move_dependence", "Beats that come from skill moves", "Style", up=None, places=0, pct=True, unit=""),
    _n("slide_reliance", "Tackles won by sliding", "Style", up=None, places=0, pct=True, unit=""),
    _n("pressing_height", "Recovery height (1 own third – 3 final)", "Style", up=None, places=2, unit=""),
]
BY_KEY = {m.key: m for m in METRICS}

# How much each category counts toward the overall rating, by line.
WEIGHTS = {
    "ATK": {"Finishing": 30, "Creating": 20, "Passing": 10, "Carrying": 10, "Defending": 5, "Discipline": 5, "Impact": 20},
    "MID": {"Finishing": 12, "Creating": 25, "Passing": 22, "Carrying": 10, "Defending": 12, "Discipline": 5, "Impact": 14},
    "DEF": {"Finishing": 3, "Creating": 8, "Passing": 22, "Carrying": 5, "Defending": 37, "Discipline": 10, "Impact": 15},
    "GK":  {"Finishing": 0, "Creating": 0, "Passing": 30, "Carrying": 0, "Defending": 30, "Discipline": 10, "Impact": 30},
}

MEAN_COLS = ["goals", "assists", "xg", "inbox_shots", "outbox_shots", "shots", "passes_made", "pass_attempts",
             "through_balls", "line_breaks", "dribbles", "players_beaten", "skill_beats", "interceptions",
             "tackles_made", "tackle_attempts", "ball_won", "ball_won_def", "ball_won_mid", "ball_won_att",
             "ball_lost", "ball_lost_def", "ball_lost_mid", "ball_lost_att", "hockey_assists", "key_passes",
             "fouls_won", "fouls", "out_of_position", "rating", "fc_rating", "cx_score", "win", "standing_tackles",
             "slide_tackles", "clearances", "blocks", "offsides", "mom", "dec_none", "dec_good", "dec_best"]


def _ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    return num / den.replace(0, np.nan) * 100


def per_player(rows: pd.DataFrame) -> pd.DataFrame:
    g = rows.groupby("player_id")
    out = pd.DataFrame({
        "name": g["player_name"].last(),
        "club": g["club_name"].last(),
        "club_id": g["club_id"].last(),
        "line": g["line"].agg(lambda s: s.mode().iat[0]),
        "gp": g.size(),
    })
    out = out.join(g[MEAN_COLS].mean())
    s = g[["goals", "xg", "shots", "shots_on", "inbox_shots", "outbox_shots", "passes_made", "pass_attempts",
           "tackles_made", "tackle_attempts", "first_time_passes", "fwd_ok", "fwd_fail",
           "dec_none", "dec_good", "dec_best", "assists", "mom"]].sum(min_count=1)
    out["finishing"] = (s.goals - s.xg) / out.gp
    out["shot_acc"] = _ratio(s.shots_on, s.inbox_shots + s.outbox_shots)
    out["pass_pct"] = _ratio(s.passes_made, s.pass_attempts)
    out["tackle_pct"] = _ratio(s.tackles_made, s.tackle_attempts)
    out["first_time_share"] = _ratio(s.first_time_passes, s.pass_attempts)
    out["forward_pct"] = _ratio(s.fwd_ok, s.fwd_ok + s.fwd_fail)
    out["decision_quality"] = _ratio(s.dec_good + s.dec_best, s.dec_none + s.dec_good + s.dec_best)
    out["win"] = out["win"] * 100
    for k in ("goals", "assists", "xg", "shots", "mom"):
        out[f"{k}_total"] = s[k]
    return out


def percentiles(players: pd.DataFrame, pool: pd.DataFrame, min_gp: int = 3) -> tuple[pd.DataFrame, pd.Series]:
    """Percentile of each player for each metric vs pool players at the same line (self excluded)."""
    pool = pool[pool.gp >= min_gp]
    res, peers_n = {}, {}
    for pid, p in players.iterrows():
        peers = pool[(pool.line == p.line) & (pool.index != pid)]
        if len(peers) < 5:
            peers = pool[pool.index != pid]
        row = {}
        for m in METRICS:
            vals = peers[m.key].dropna()
            v = p[m.key]
            if pd.isna(v) or vals.empty:
                row[m.key] = np.nan
                continue
            pct = ((vals < v).sum() + 0.5 * (vals == v).sum()) / len(vals) * 100
            row[m.key] = 100 - pct if m.up is False else pct
        res[pid] = row
        peers_n[pid] = len(peers)
    return pd.DataFrame(res).T, pd.Series(peers_n)


def category_scores(pct: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=pct.index)
    for cat in CATEGORIES:
        keys = [m.key for m in METRICS if m.cat == cat and m.score]
        out[cat] = pct[keys].mean(axis=1, skipna=True)
    return out


def overall_rating(cats: pd.DataFrame, lines: pd.Series) -> pd.Series:
    vals = {}
    for pid, row in cats.iterrows():
        w = WEIGHTS.get(lines.get(pid, "MID"), WEIGHTS["MID"])
        num = sum(row[c] * w[c] for c in CATEGORIES if not pd.isna(row[c]))
        den = sum(w[c] for c in CATEGORIES if not pd.isna(row[c]))
        vals[pid] = num / den if den else np.nan
    return pd.Series(vals)


def club_ranks(ours: pd.DataFrame) -> pd.DataFrame:
    """Rank within the club for each metric (1 = best)."""
    out = pd.DataFrame(index=ours.index)
    for m in METRICS:
        s = ours[m.key]
        # No rank when everyone is tied (e.g. all zero): "#1" would mean nothing.
        out[m.key] = (np.nan if m.up is None or s.dropna().nunique() <= 1
                      else s.rank(ascending=not m.up, method="min"))
    return out


SIM_KEYS = ["goals", "xg", "inbox_shots", "assists", "key_passes", "through_balls", "line_breaks", "pass_pct",
            "passes_made", "players_beaten", "ball_won", "interceptions", "tackles_made", "ball_lost"]


def similar(pid: str, everyone: pd.DataFrame, pool_ids: set, k: int = 3, min_gp: int = 3) -> list[tuple[str, float]]:
    """Nearest pool players on standardised per-game style (Euclidean)."""
    d = everyone[SIM_KEYS].astype(float)
    z = (d - d.mean()) / d.std(ddof=0).replace(0, np.nan)
    z = z.fillna(0)
    if pid not in z.index:
        return []
    cand = [i for i in z.index if i in pool_ids and i != pid and everyone.at[i, "gp"] >= min_gp]
    dist = ((z.loc[cand] - z.loc[pid]) ** 2).sum(axis=1) ** 0.5
    best = dist.nsmallest(k)
    scale = np.sqrt(len(SIM_KEYS)) * 2
    return [(i, max(0.0, 100 * (1 - v / scale))) for i, v in best.items()]
