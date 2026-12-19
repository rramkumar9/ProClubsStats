"""Load ClubsXI's SQLite database into pandas frames."""
from __future__ import annotations

import collections
import json
import os
import sqlite3
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLUBSXI = ROOT / "FC-27-ClubsXI"
DB = CLUBSXI / "data" / "clubsxi.sqlite3"

CLUB_NAME = "4thFloor"
LEAGUE = "West Coast 2"
LINE = {"goalkeeper": "GK", "defender": "DEF", "midfielder": "MID", "forward": "ATK"}


def _load_env() -> dict[str, str]:
    env = {}
    path = CLUBSXI / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = (x.strip() for x in line.split("=", 1))
                env[k] = v
    return env


ENV = _load_env()
CLUB_ID = (ENV.get("CLUBSXI_CLUB_IDS") or "2380574").split(",")[0].strip()
TZ = ZoneInfo(ENV.get("CLUBSXI_TIMEZONE") or "America/Los_Angeles")

# Reuse the ClubsXI player score (actions, not EA's match rating).
os.environ.setdefault("CLUBSXI_CLUB_IDS", CLUB_ID)
sys.path.insert(0, str(CLUBSXI / "src"))
from clubsxi import player_score  # noqa: E402


def ev(row: dict) -> collections.Counter | None:
    """Hidden event counters. None = unknown (all four fields empty)."""
    c = collections.Counter()
    seen = False
    for k in ("event_aggregate_0", "event_aggregate_1", "event_aggregate_2", "event_aggregate_3"):
        for part in str(row.get(k) or "").split(","):
            if ":" in part:
                a, b = part.split(":")
                c[int(a)] += int(b)
                seen = True
    return c if seen else None


# name -> codes summed. See FC-27-ClubsXI/docs/04-hidden-counters.md.
COUNTERS = {
    "inbox_shots": (13, 14), "outbox_shots": (18, 19), "shots_on": (13, 18),
    "through_balls": (152,), "line_breaks": (8, 184, 10), "dribbles": (174,),
    "players_beaten": (112,), "skill_beats": (38,), "interceptions": (6,),
    "ball_won": (108, 109, 110), "ball_won_def": (108,), "ball_won_mid": (109,), "ball_won_att": (110,),
    "ball_lost": (105, 106, 107), "ball_lost_def": (105,), "ball_lost_mid": (106,), "ball_lost_att": (107,),
    "hockey_assists": (115,), "key_passes": (114,), "through_ball_assists": (118,),
    "first_time_passes": (143,), "fouls_won": (4,), "fouls": (2, 3), "pens_conceded": (94,),
    "offsides": (104,), "clearances": (9,), "blocks": (5,),
    "standing_tackles": (229,), "slide_tackles": (230,),
    "out_of_position": (99, 100, 101, 102, 103), "oop_severe": (102, 103),
    "oop1": (99,), "oop2": (100,), "oop3": (101,), "oop4": (102,), "oop5": (103,),
    "lb_around": (8,), "lb_through": (184,), "lb_over": (10,),
    "dec_none": (175,), "dec_good": (176,), "dec_best": (177,),
    "c13": (13,), "c14": (14,), "c18": (18,), "c19": (19,), "c95": (95,),
    "short_ok": (24,), "short_fail": (25,), "medium_ok": (26,), "medium_fail": (27,),
    "long_ok": (28,), "long_fail": (29,), "fwd_ok": (30,), "fwd_fail": (31,),
    "back_ok": (32,), "back_fail": (33,), "side_ok": (34,), "side_fail": (35,),
}


def load_rows(conn: sqlite3.Connection) -> pd.DataFrame:
    """Every full appearance by every club in the database, with decoded counters."""
    q = """
    SELECT p.*, m.match_timestamp, m.match_type, m.validity, mc.outcome, mc.club_name,
           mc.goals_for, mc.goals_against
    FROM player_match_stats p
    JOIN matches m ON m.match_id = p.match_id
    JOIN match_clubs mc ON mc.match_id = p.match_id AND mc.club_id = p.club_id
    WHERE p.appearance_class = 'full'
    """
    df = pd.read_sql_query(q, conn)
    recs = []
    for r in df.to_dict("records"):
        e = ev(r)
        total, items, _ = player_score.score(json.loads(r["raw_json"]))
        rec = {k: (sum(e[c] for c in codes) if e is not None else np.nan) for k, codes in COUNTERS.items()}
        rec["cx_score"] = total
        rec["cx_items"] = {label: v for label, _, v in items}
        recs.append(rec)
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(recs)], axis=1)
    df["line"] = df["pos"].map(LINE).fillna("?")
    df["when"] = pd.to_datetime(df["match_timestamp"], unit="s", utc=True).dt.tz_convert(TZ)
    df["win"] = (df.outcome == "win").astype(float)
    return df


def load_matches(conn: sqlite3.Connection) -> pd.DataFrame:
    q = """
    SELECT m.match_id, m.match_timestamp, m.match_type, m.validity, m.winner_by_dnf,
           us.goals_for AS gf, us.goals_against AS ga, us.outcome, us.real_human_count AS our_humans,
           op.club_id AS opp_id, op.club_name AS opp_name, op.real_human_count AS opp_humans
    FROM matches m
    JOIN match_clubs us ON us.match_id = m.match_id AND us.club_id = ?
    LEFT JOIN match_clubs op ON op.match_id = m.match_id AND op.club_id <> ?
    ORDER BY m.match_timestamp
    """
    df = pd.read_sql_query(q, conn, params=(CLUB_ID, CLUB_ID))
    df["when"] = pd.to_datetime(df["match_timestamp"], unit="s", utc=True).dt.tz_convert(TZ)
    form = pd.read_sql_query("SELECT club_id, match_id, outcome FROM match_clubs", conn)
    rows = []
    for r in df.itertuples():
        o = form[(form.club_id == r.opp_id) & (form.match_id != r.match_id)]
        rows.append((len(o), (o.outcome == "win").mean() if len(o) else np.nan))
    df["opp_sample"] = [n for n, _ in rows]
    df["opp_winrate"] = [w for _, w in rows]
    df["gd"] = df["gf"] - df["ga"]
    df["forfeit"] = (df["winner_by_dnf"] != 0) | (df["validity"] == "dnf")
    df["n"] = range(1, len(df) + 1)
    return df


def load_members(conn: sqlite3.Connection) -> dict[str, dict]:
    """Latest roster snapshot: EA name -> member record (pro name, overall, season totals)."""
    row = conn.execute("SELECT raw_json FROM member_snapshots WHERE club_id=? ORDER BY fetched_at DESC LIMIT 1",
                       (CLUB_ID,)).fetchone()
    if not row:
        return {}
    return {m["name"]: m for m in json.loads(row[0]).get("members", [])}


def load_overall(conn: sqlite3.Connection) -> dict:
    row = conn.execute("SELECT raw_json FROM club_snapshots WHERE club_id=? ORDER BY fetched_at DESC LIMIT 1",
                       (CLUB_ID,)).fetchone()
    if not row:
        return {}
    d = json.loads(row[0])
    return (d[0] if d else {}) if isinstance(d, list) else d


def fit_xg(rows: pd.DataFrame) -> tuple[float, float, int]:
    """Goals per shot in the box and from outside, fitted on every clean full player row."""
    d = rows.dropna(subset=["inbox_shots", "outbox_shots"])
    d = d[d.validity == "ok"]
    if len(d) < 30:
        return 0.42, 0.17, 0  # ClubsXI defaults
    coef, *_ = np.linalg.lstsq(d[["inbox_shots", "outbox_shots"]].to_numpy(float),
                               d["goals"].to_numpy(float), rcond=None)
    a, b = (float(np.clip(c, 0.01, 0.9)) for c in coef)
    return a, b, len(d)
