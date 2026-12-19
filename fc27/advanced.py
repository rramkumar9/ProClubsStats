"""Advanced impact metrics (per 90, shrunk success rates, expected-completion, team impact, models).

Built from the "Player Impact Metrics" spec, keeping only metrics the site did not already have.
Conventions:
  * per 90 uses EA's seconds played: sum(x) / sum(seconds) * 5400, so a forfeit half-game counts as half.
  * Metrics that need hidden counters use only the games that have counters (friendlies don't).
  * Success rates marked [shrink] are pulled toward the league rate: (s + K·rate) / (attempts + K), K = 15.
  * Division by zero gives NaN (no value), never 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

K = 15
SEC90 = 5400.0

BASE = ["goals", "assists", "shots", "passes_made", "pass_attempts", "tackles_made", "tackle_attempts",
        "saves", "red_cards", "mom", "rating", "goals_against", "goals_for"]
CTR = ["c13", "c14", "c18", "c19", "interceptions", "dribbles", "fouls_won", "clearances", "blocks",
       "hockey_assists", "key_passes", "ball_won_def", "ball_won_mid", "ball_won_att", "ball_lost_def",
       "ball_lost_mid", "ball_lost_att", "lb_around", "lb_through", "lb_over", "through_balls",
       "through_ball_assists", "players_beaten", "skill_beats", "short_ok", "short_fail", "medium_ok",
       "medium_fail", "long_ok", "long_fail", "fwd_ok", "fwd_fail", "back_ok", "back_fail", "side_ok",
       "side_fail", "standing_tackles", "slide_tackles", "oop1", "oop2", "oop3", "oop4", "oop5", "fouls",
       "pens_conceded", "offsides", "c95", "dec_none", "dec_good", "dec_best", "inbox_shots", "outbox_shots",
       "line_breaks", "ball_won", "ball_lost"]

PEN_CONV, RED_COST = 0.75, 0.5   # goals per penalty conceded; goals per red card (minute of red unknown)

# Ridge "goal value" model features (per 90).
GV_FEATS = ["goals", "assists", "key_passes", "hockey_assists", "inbox_shots", "outbox_shots", "passes_made",
            "passes_failed", "through_balls", "line_breaks", "players_beaten", "tackles_made", "interceptions",
            "clearances", "blocks", "ball_won_def", "ball_won_mid", "ball_won_att", "ball_lost_def",
            "ball_lost_mid", "ball_lost_att", "fouls", "oop_sev"]
GV_LABEL = {"goals": "Goal", "assists": "Assist", "key_passes": "Key pass†", "hockey_assists": "Hockey assist",
            "inbox_shots": "Shot in box", "outbox_shots": "Shot from range", "passes_made": "Pass completed",
            "passes_failed": "Pass failed", "through_balls": "Through ball", "line_breaks": "Line break",
            "players_beaten": "Player beaten", "tackles_made": "Tackle won", "interceptions": "Interception",
            "clearances": "Clearance", "blocks": "Block", "ball_won_def": "Won ball, own third",
            "ball_won_mid": "Won ball, middle", "ball_won_att": "Won ball, final third",
            "ball_lost_def": "Lost ball, own third", "ball_lost_mid": "Lost ball, middle",
            "ball_lost_att": "Lost ball, final third", "fouls": "Foul committed†", "oop_sev": "Out-of-position severity†"}
# EA-rating regression features (per match, raw counts).
RT_FEATS = ["goals", "assists", "shots", "passes_made", "passes_failed", "tackles_made", "tackles_failed",
            "key_passes", "hockey_assists", "interceptions", "ball_won", "ball_lost", "players_beaten",
            "line_breaks", "clearances", "blocks", "saves", "goals_against", "win"]


def _frame(rows: pd.DataFrame) -> pd.DataFrame:
    num = lambda c: pd.to_numeric(rows[c], errors="coerce")  # noqa: E731
    x = pd.DataFrame({c: num(c) for c in BASE + CTR}, index=rows.index)
    x["pid"] = rows["player_id"].to_numpy()
    x["line"] = rows["line"].to_numpy()
    x["sec"] = num("seconds_played").clip(lower=1)
    x["has"] = x["c13"].notna()
    x["passes_failed"] = (x.pass_attempts - x.passes_made).clip(lower=0)
    x["tackles_failed"] = (x.tackle_attempts - x.tackles_made).clip(lower=0)
    x["gd"] = x.goals_for - x.goals_against
    x["pts"] = rows["outcome"].map({"win": 3, "draw": 1, "loss": 0}).astype(float).to_numpy()
    x["win"] = (x.pts == 3).astype(float)
    x["loss"] = (x.pts == 0).astype(float)
    x["oop_sev"] = x.oop1 + 2 * x.oop2 + 3 * x.oop3 + 4 * x.oop4 + 5 * x.oop5
    return x


def _div(a, b):
    b = pd.Series(b) if not isinstance(b, pd.Series) else b
    return a / b.where(b != 0)


def _rate(s: dict, num, den) -> float:
    d = sum(s[c] for c in den)
    return float(sum(s[c] for c in num) / d) if d else np.nan


def league(rows: pd.DataFrame) -> dict:
    """League-wide rates and fitted models, from clean player-games of every club."""
    x = _frame(rows)
    c = x[x.has].sum(numeric_only=True)
    a = x.sum(numeric_only=True)
    L = {
        "acc_in": _rate(c, ["c13"], ["c13", "c14"]), "acc_out": _rate(c, ["c18"], ["c18", "c19"]),
        "conv": _rate(a, ["goals"], ["shots"]), "g_sot": _rate(c, ["goals"], ["c13", "c18"]),
        "kp_ast": _rate(c, ["assists"], ["key_passes"]), "tb_ast": _rate(c, ["through_ball_assists"], ["through_balls"]),
        "long": _rate(c, ["long_ok"], ["long_ok", "long_fail"]),
    }
    for k in ("short", "medium", "long", "fwd", "back", "side"):
        L[f"comp_{k}"] = _rate(c, [f"{k}_ok"], [f"{k}_ok", f"{k}_fail"])
    gk = x[x.line == "GK"].sum(numeric_only=True)
    L["save"] = _rate(gk, ["saves"], ["saves", "goals_against"])

    # EA rating explained by the box score (per line), for rating_residual.
    L["rt_model"] = {}
    for ln, d in x[x.has].groupby("line"):
        X = d[RT_FEATS].fillna(0).to_numpy(float)
        if len(d) < 40:
            continue
        X1 = np.column_stack([np.ones(len(X)), X])
        coef, *_ = np.linalg.lstsq(X1, d.rating.to_numpy(float), rcond=None)
        L["rt_model"][ln] = coef

    # Ridge regression: match goal difference on per-90 actions (per line), for goal_value_p90.
    L["gv"] = {}
    for ln, d in x[x.has & (x.sec >= 2700)].groupby("line"):
        if len(d) < 30:
            continue
        X = d[GV_FEATS].fillna(0).to_numpy(float) * (SEC90 / d.sec.to_numpy(float))[:, None]
        mu, sd = X.mean(0), X.std(0)
        sd[sd == 0] = 1
        Z = (X - mu) / sd
        y = d.gd.to_numpy(float) - d.gd.mean()
        alpha = 0.1 * len(d)
        beta = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ y)
        L["gv"][ln] = {"coef": beta / sd, "mean": mu, "n": len(d)}
    return L


def _shrink(succ, att, rate):
    return ((succ + K * rate) / (att + K)).where(att > 0)


def per_player(rows: pd.DataFrame, L: dict, club_matches: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per player_id with every new metric. Rates are in % (0–100)."""
    x = _frame(rows)
    ga, gc = x.groupby("pid"), x[x.has].groupby("pid")
    A = ga.sum(numeric_only=True)
    Cc = gc.sum(numeric_only=True).reindex(A.index)
    sec_a, sec_c = A.sec, Cc.sec
    p90c = lambda v: _div(v * SEC90, sec_c)  # noqa: E731
    p90a = lambda v: _div(v * SEC90, sec_a)  # noqa: E731
    o = pd.DataFrame(index=A.index)

    # ---- Finishing
    shots_in, shots_out = Cc.c13 + Cc.c14, Cc.c18 + Cc.c19
    o["box_shot_share"] = _div(shots_in, shots_in + shots_out) * 100
    o["shot_acc_in"] = _shrink(Cc.c13, shots_in, L["acc_in"]) * 100
    o["shot_acc_out"] = _shrink(Cc.c18, shots_out, L["acc_out"]) * 100
    o["conversion_rate"] = _shrink(A.goals, A.shots, L["conv"]) * 100
    o["goals_per_sot"] = _shrink(Cc.goals, Cc.c13 + Cc.c18, L["g_sot"]) * 100
    o["offsides_p90"] = p90c(Cc.offsides)

    # ---- Creating
    o["goal_involvements_p90"] = p90a(A.goals + A.assists)
    o["creative_chain_p90"] = p90c(Cc.goals + Cc.assists + Cc.hockey_assists)
    xa = Cc.key_passes * L["kp_ast"]
    o["xa_p90"] = p90c(xa)
    o["assists_over_xa_p90"] = p90c(Cc.assists - xa)
    o["kp_assist_conversion"] = _shrink(Cc.assists, Cc.key_passes, L["kp_ast"]) * 100
    o["tb_assist_rate"] = _shrink(Cc.through_ball_assists, Cc.through_balls, L["tb_ast"]) * 100
    lb = Cc.lb_around + Cc.lb_through + Cc.lb_over
    o["lb_through_share"] = _div(Cc.lb_through, lb) * 100
    o["lb_over_share"] = _div(Cc.lb_over, lb) * 100
    o["lb_around_share"] = _div(Cc.lb_around, lb) * 100

    # ---- Passing: completion vs what the pass mix predicts
    def above(kinds):
        att = {k: Cc[f"{k}_ok"] + Cc[f"{k}_fail"] for k in kinds}
        tot = sum(att.values())
        exp = sum(att[k] * L[f"comp_{k}"] for k in kinds)
        act = sum(Cc[f"{k}_ok"] for k in kinds)
        return (_div(act, tot) - _div(exp, tot)) * 100
    o["completion_above_exp"] = above(["short", "medium", "long"])
    o["completion_above_exp_dir"] = above(["fwd", "back", "side"])
    dir_att = Cc.fwd_ok + Cc.fwd_fail + Cc.back_ok + Cc.back_fail + Cc.side_ok + Cc.side_fail
    o["progression_ratio"] = _div(Cc.fwd_ok + Cc.fwd_fail, dir_att) * 100
    len_att = Cc.short_ok + Cc.short_fail + Cc.medium_ok + Cc.medium_fail + Cc.long_ok + Cc.long_fail
    o["long_ball_share"] = _div(Cc.long_ok + Cc.long_fail, len_att) * 100
    o["long_completion"] = _shrink(Cc.long_ok, Cc.long_ok + Cc.long_fail, L["long"]) * 100
    dec = Cc.dec_none + Cc.dec_good + Cc.dec_best
    o["best_option_rate"] = _div(Cc.dec_best, dec) * 100
    o["no_option_rate"] = _div(Cc.dec_none, dec) * 100

    # ---- Carrying and security
    o["dribbles_p90"] = p90c(Cc.dribbles)
    o["beats_per_dribble"] = _div(Cc.players_beaten, Cc.dribbles)
    o["skill_move_dependence"] = _div(Cc.skill_beats, Cc.players_beaten) * 100
    lost = Cc.ball_lost_def + Cc.ball_lost_mid + Cc.ball_lost_att
    o["turnover_rate"] = _div(lost, Cc.pass_attempts + Cc.dribbles + Cc.shots) * 100
    o["danger_turnovers_p90"] = p90c(3 * Cc.ball_lost_def + 2 * Cc.ball_lost_mid + Cc.ball_lost_att)

    # ---- Defending
    o["slide_reliance"] = _div(Cc.slide_tackles, Cc.standing_tackles + Cc.slide_tackles) * 100
    o["def_actions_p90"] = p90c(Cc.tackles_made + Cc.interceptions + Cc.blocks + Cc.clearances)
    o["proactive_ratio"] = _div(Cc.interceptions + Cc.tackles_made, Cc.blocks + Cc.clearances)
    won = Cc.ball_won_def + Cc.ball_won_mid + Cc.ball_won_att
    o["pressing_height"] = _div(Cc.ball_won_def + 2 * Cc.ball_won_mid + 3 * Cc.ball_won_att, won)
    o["net_poss_own_p90"] = p90c(Cc.ball_won_def - Cc.ball_lost_def)
    o["net_poss_mid_p90"] = p90c(Cc.ball_won_mid - Cc.ball_lost_mid)
    o["net_poss_final_p90"] = p90c(Cc.ball_won_att - Cc.ball_lost_att)
    o["net_poss_total_p90"] = p90c(won - lost)
    o["oop_severity_p90"] = p90c(Cc.oop_sev)
    o["badly_oop_p90"] = p90c(Cc.oop4 + Cc.oop5)

    # ---- Discipline
    o["discipline_cost_p90"] = p90c(Cc.fouls + 3 * Cc.c95 + 10 * Cc.red_cards + 15 * Cc.pens_conceded)
    o["error_goal_cost_p90"] = p90c(Cc.pens_conceded * PEN_CONV + Cc.red_cards * RED_COST)

    # ---- Goalkeeping (keepers only)
    line = x.groupby("pid").line.agg(lambda s: s.mode().iat[0])
    is_gk = line.reindex(o.index) == "GK"
    o["save_pct"] = (_shrink(A.saves, A.saves + A.goals_against, L["save"]) * 100).where(is_gk)
    o["goals_conceded_p90"] = p90a(A.goals_against).where(is_gk)
    full = x[x.sec >= 5100]
    o["clean_sheet_rate"] = (full.groupby("pid").goals_against.agg(lambda s: (s == 0).mean() * 100)
                             .reindex(o.index).where(is_gk))
    o["gk_sweeping_p90"] = p90c(Cc.interceptions + Cc.clearances).where(is_gk)

    # ---- Team impact and consistency
    o["ppm_with"] = ga.pts.mean()
    o["on_pitch_gd"] = _div((x.gd * x.sec).groupby(x.pid).sum(), sec_a)
    o["motm_rate"] = ga.mom.mean() * 100
    losses = ga.loss.sum()
    o["motm_rate_in_losses"] = _div(x[x.loss == 1].groupby("pid").mom.sum().reindex(o.index).fillna(0), losses) * 100
    n = ga.size()
    o["rating_sd"] = ga.rating.std().where(n >= 3)
    o["rating_floor"] = ga.rating.quantile(0.1).where(n >= 3)
    o["rating_ceiling"] = ga.rating.quantile(0.9).where(n >= 3)

    # Rated above / below what the box score explains.
    res = pd.Series(np.nan, index=x.index)
    for ln, coef in L["rt_model"].items():
        m = x.has & (x.line == ln)
        X1 = np.column_stack([np.ones(m.sum()), x.loc[m, RT_FEATS].fillna(0).to_numpy(float)])
        res[m] = x.loc[m, "rating"].to_numpy(float) - X1 @ coef
    o["rating_residual"] = res.groupby(x.pid).mean()

    # Goal value per 90 vs an average player at the same line.
    gv = pd.Series(np.nan, index=o.index)
    for pid in o.index:
        mdl = L["gv"].get(line.get(pid))
        if mdl is None or not (sec_c.get(pid, 0) > 0):
            continue
        p90 = np.array([Cc.at[pid, f] for f in GV_FEATS], float) * SEC90 / sec_c[pid]
        gv[pid] = float(np.nansum((p90 - mdl["mean"]) * mdl["coef"]))
    o["goal_value_p90"] = gv

    # Points per game with vs without (needs the club's match list).
    o["ppm_without"] = np.nan
    o["games_without"] = 0
    if club_matches is not None:
        club = rows.groupby("player_id").club_id.last()
        played = rows.groupby("player_id").match_id.agg(set)
        by_club = {k: g for k, g in club_matches.groupby("club_id")}
        for pid in o.index:
            cm = by_club.get(club.get(pid))
            if cm is None:
                continue
            wo = cm[~cm.match_id.isin(played[pid])]
            o.at[pid, "games_without"] = len(wo)
            if len(wo):
                o.at[pid, "ppm_without"] = wo.pts.mean()
    o["ppm_delta"] = (o.ppm_with - o.ppm_without).where(o.games_without >= 5)
    return o


# Weighted percentiles that make up the impact score (keys are site metric keys).
IMPACT_WEIGHTS = {
    "ATK": {"finishing": 15, "xg": 15, "goals": 15, "goal_involvements_p90": 10, "box_shot_share": 5,
            "creative_chain_p90": 10, "players_beaten": 10, "net_poss_final_p90": 10, "offsides_p90": 5,
            "turnover_rate": 5},
    "MID": {"xa_p90": 15, "creative_chain_p90": 10, "line_breaks": 15, "completion_above_exp": 15,
            "decision_quality": 10, "progression_ratio": 5, "net_poss_mid_p90": 10, "def_actions_p90": 10,
            "danger_turnovers_p90": 10},
    "DEF": {"net_poss_own_p90": 20, "def_actions_p90": 15, "tackle_pct": 10, "oop_severity_p90": 15,
            "forward_pct": 10, "completion_above_exp": 10, "proactive_ratio": 5, "discipline_cost_p90": 10,
            "error_goal_cost_p90": 5},
    "GK": {"save_pct": 45, "goals_conceded_p90": 15, "clean_sheet_rate": 10, "completion_above_exp": 15,
           "gk_sweeping_p90": 5, "error_goal_cost_p90": 10},
}


def impact_score(pct: pd.DataFrame, lines: pd.Series) -> pd.Series:
    """Weighted average of position-relative percentiles (already flipped for lower-is-better)."""
    out = {}
    for pid, row in pct.iterrows():
        w = IMPACT_WEIGHTS.get(lines.get(pid), IMPACT_WEIGHTS["MID"])
        vals = [(row.get(k), wt) for k, wt in w.items() if k in row and not pd.isna(row.get(k))]
        den = sum(wt for _, wt in vals)
        out[pid] = sum(v * wt for v, wt in vals) / den if den else np.nan
    return pd.Series(out)


def quadrant(dq: float, cae: float, dq_med: float, cae_med: float) -> str:
    if any(pd.isna(v) for v in (dq, cae, dq_med, cae_med)):
        return ""
    hi_d, hi_c = dq >= dq_med, cae >= cae_med
    return ("Elite: sees it and hits it" if hi_d and hi_c else "Good eye, poor execution" if hi_d
            else "Safe / cautious" if hi_c else "Limited")
