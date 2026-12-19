"""List every EA field and hidden counter code that is still not decoded, with real values.

  .venv\\Scripts\\python tools\\unknown_fields.py

Writes samples/unknown_counters_ours.csv (one row per 4thFloor player-game, one column per unknown code).
"""
from __future__ import annotations

import collections
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fc27 import data as D  # noqa: E402

# Codes ClubsXI has confirmed, named as likely, or tied by exact relations (docs/04-hidden-counters.md).
KNOWN = {
    214: "goals", 11: "assists", 217: "shots (likely on target)", 218: "shots (other)", 30: "fwd pass ok",
    31: "fwd pass fail", 32: "back pass ok", 33: "back pass fail", 34: "side pass ok", 35: "side pass fail",
    164: "tackles won", 229: "standing tackles won", 230: "slide tackles won", 267: "good-direction saves",
    174: "dribbles", 112: "players beaten", 38: "skill-move beats", 6: "interceptions", 9: "clearances",
    5: "blocks", 115: "second assists", 118: "through-ball assists", 152: "through balls", 143: "first-time passes",
    108: "won def third", 109: "won mid third", 110: "won att third", 105: "lost def third", 106: "lost mid third",
    107: "lost att third", 8: "line broken around", 184: "line broken through", 10: "line broken over",
    145: "corners", 4: "fouls won", 13: "in-box shot on", 14: "in-box shot off", 18: "outside shot on",
    19: "outside shot off", 157: "set-piece passes", 99: "OOP sev1", 100: "OOP sev2", 101: "OOP sev3",
    102: "OOP sev4", 103: "OOP sev5", 219: "OOP total", 104: "offside", 94: "penalty conceded",
    3: "foul in def area", 2: "foul elsewhere", 16: "finesse shots", 202: "near-side shots", 95: "yellow",
    24: "short ok", 25: "short fail", 26: "medium ok", 27: "medium fail", 28: "long ok", 29: "long fail",
    55: "GK fb goal1", 56: "GK fb goal2", 57: "GK fb goal3", 58: "GK fb goal4", 59: "GK goals after 4th",
    175: "pass fb: no good option", 176: "pass fb: good option", 177: "pass fb: best option",
    182: "pass decision fb", 183: "pass decision fb", 207: "pass decision fb", 212: "pass decision fb",
}
PARTIAL = {36: "crosses?", 37: "crosses?", 114: "key passes?", 111: "not possession", 153: "offside passes?",
           204: "offside passes?", 49: "keeper?", 50: "keeper?", 51: "keeper?", 52: "keeper?", 53: "keeper?",
           54: "keeper?", 268: "keeper?"}
NAMED_UNCLEAR = ["SCORE", "namespace", "vproattr", "vprohackreason", "userResult", "archetypeid",
                 "gameTime", "secondsPlayed", "realtimegame", "realtimeidle"]
COMPARE = ["goals", "assists", "shots", "passesmade", "passattempts", "tacklesmade", "tackleattempts", "rating"]


def main() -> None:
    conn = sqlite3.connect(D.DB)
    q = """SELECT p.player_name, p.club_id, p.match_id, p.raw_json, m.match_timestamp, m.match_type, mc.club_name
           FROM player_match_stats p JOIN matches m ON m.match_id=p.match_id
           JOIN match_clubs mc ON mc.match_id=p.match_id AND mc.club_id=p.club_id
           WHERE p.appearance_class='full'"""
    recs = []
    for name, club, mid, raw, ts, mtype, cname in conn.execute(q):
        r = json.loads(raw)
        e = D.ev({f"event_aggregate_{i}": r.get(f"match_event_aggregate_{i}") for i in range(4)})
        if e is None:
            continue
        row = {"player": name, "club": cname, "ours": club == D.CLUB_ID, "match_id": mid, "ts": ts}
        row.update({k: float(r.get(k) or 0) for k in COMPARE})
        row.update({f"c{k}": v for k, v in e.items()})
        recs.append(row)
    df = pd.DataFrame(recs)
    codes = sorted(int(c[1:]) for c in df.columns if c.startswith("c") and c[1:].isdigit())
    df[[f"c{c}" for c in codes]] = df[[f"c{c}" for c in codes]].fillna(0)
    unknown = [c for c in codes if c not in KNOWN]

    print(f"{len(df)} player-games with counters · {len(codes)} codes seen · "
          f"{len(KNOWN)} decoded · {len([c for c in unknown if c in PARTIAL])} partial · "
          f"{len([c for c in unknown if c not in PARTIAL])} unknown\n")

    rows = []
    for c in unknown:
        s = df[f"c{c}"]
        corr = {k: s.corr(df[k]) for k in COMPARE if df[k].std() > 0 and s.std() > 0}
        best = max(corr.items(), key=lambda kv: abs(kv[1])) if corr else ("–", np.nan)
        rows.append({"code": c, "hint": PARTIAL.get(c, ""), "% games >0": round((s > 0).mean() * 100),
                     "mean all": round(s.mean(), 2), "mean 4thFloor": round(df.loc[df.ours, f"c{c}"].mean(), 2),
                     "max": int(s.max()), "strongest link": f"{best[0]} r={best[1]:+.2f}" if corr else "–"})
    tab = pd.DataFrame(rows).sort_values("% games >0", ascending=False)
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(tab.to_string(index=False))

    ours = df[df.ours].sort_values("ts")
    cols = [f"c{c}" for c in tab.code if ours[f"c{c}"].sum() > 0]
    out = ours[["player", "match_id"] + COMPARE + cols]
    path = D.ROOT / "samples" / "unknown_counters_ours.csv"
    path.parent.mkdir(exist_ok=True)
    out.to_csv(path, index=False)
    print(f"\n4thFloor records written to {path}")

    print("\nNamed fields with unclear meaning (value: count across all rows):")
    named = collections.defaultdict(collections.Counter)
    for (raw,) in conn.execute("SELECT raw_json FROM player_match_stats WHERE appearance_class='full'"):
        r = json.loads(raw)
        for k in NAMED_UNCLEAR:
            named[k][str(r.get(k))] += 1
    for k in NAMED_UNCLEAR:
        vals = named[k]
        top = ", ".join(f"{v}:{n}" for v, n in vals.most_common(6))
        print(f"  {k:15s} {len(vals):4d} distinct · {top}")

    print("\nClub-level fields with unclear meaning:")
    club = collections.defaultdict(collections.Counter)
    for (raw,) in conn.execute("SELECT raw_json FROM match_clubs"):
        r = json.loads(raw)
        for k in ("result", "matchType", "TEAM", "season_id", "gameNumber", "date", "score"):
            club[k][str(r.get(k))] += 1
    for k, vals in club.items():
        print(f"  {k:12s} {len(vals):4d} distinct · " + ", ".join(f"{v}:{n}" for v, n in vals.most_common(5)))


if __name__ == "__main__":
    main()
