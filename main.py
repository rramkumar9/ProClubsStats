"""4thFloor advanced analytics for EA SPORTS FC 27 Pro Clubs (West Coast 2).

Data comes from the ClubsXI collector in ./FC-27-ClubsXI. This script reads its
database and writes a small static site to ./reports:

  index.html          club overview
  ranking.html        ranking within the club + style maps vs other players
  player-<name>.html  one profile page per player

Usage (from this folder):
    .venv\\Scripts\\python main.py              # build from saved data
    .venv\\Scripts\\python main.py --poll       # fetch new matches from EA first
    .venv\\Scripts\\python main.py --open       # build, then open in a browser
    .venv\\Scripts\\python main.py --no-ask     # never stop for season-ladder questions

The match database is kept in git as text under data/db (see tools/dbsync.py). A fresh clone
rebuilds the database from it on the first run, and --poll exports it again afterwards.

The season ladder (fc27/ladder.py) asks, once each, for division rules it has not seen yet
(points target, chances, promotion series) and saves the answers in ladder.json.
"""
from __future__ import annotations

import argparse
import sqlite3
import subprocess
import sys
import webbrowser
from pathlib import Path

from fc27 import data, ladder, site
from tools import dbsync

OUT = Path(__file__).resolve().parent / "reports"


def main() -> int:
    ap = argparse.ArgumentParser(description="4thFloor FC 27 Pro Clubs analytics")
    ap.add_argument("--poll", action="store_true", help="fetch new matches from EA first")
    ap.add_argument("--open", action="store_true", help="open the dashboard in a browser")
    ap.add_argument("--out", type=Path, default=OUT, help="output folder")
    ap.add_argument("--no-ask", action="store_true", help="skip season-ladder questions")
    args = ap.parse_args()
    if not data.DB.exists() and (dbsync.OUT / "schema.sql").exists():
        print("No local database yet: rebuilding it from data/db (the copy in git)...")
        dbsync.import_()
    if args.poll:
        print("Polling EA via ClubsXI (also backfills opponent histories; a few minutes)...")
        subprocess.run([sys.executable, str(data.CLUBSXI / "run.py"), "poll"], cwd=data.CLUBSXI, check=True)
        dbsync.export()
    if data.DB.exists():
        res = ladder.resolve(sqlite3.connect(data.DB), ask=not args.no_ask and sys.stdin.isatty())
        print(ladder.summary(res))
    index = site.build(args.out)
    print(f"Dashboard written: {index}")
    if args.open:
        webbrowser.open(index.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
