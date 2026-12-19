# FC27 · 4thFloor analytics

Advanced stats for the **4thFloor** Pro Clubs team (EA SPORTS FC 27, club 2380574, West Coast 2).

The [ClubsXI](https://github.com/MeelanFC/FC-27-ClubsXI) collector (a git submodule here) polls EA's
public Pro Clubs API into SQLite. `main.py` reads that database and builds a static site in `reports/`.

## Setup

```powershell
git clone --recurse-submodules <this repo>
cd FC27
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

The first `main.py` run rebuilds the match database from `data/db/` (the copy in git), so a clone
starts with every game collected so far. `git pull` picks up new games. To refresh an existing
database after a pull: `.venv\Scripts\python tools\dbsync.py import --force`.

## Use

```powershell
.venv\Scripts\python main.py --poll     # fetch new matches from EA, then build
.venv\Scripts\python main.py            # build from saved data
.venv\Scripts\python main.py --open     # build and open in a browser
.venv\Scripts\python main.py --no-ask   # never stop for season-ladder questions (scheduled runs)
.venv\Scripts\python tools\update.py   # hourly job: poll, and push new games to GitHub
```

## Site

GitHub Actions (`.github/workflows/pages.yml`) rebuilds the site on every push to `main` and
publishes it to GitHub Pages. Only one machine should poll and push data (the collector PC);
everyone else just pulls.

## Layout

| Path | What |
|---|---|
| `main.py` | entry point |
| `fc27/site.py` | builds the HTML pages |
| `fc27/data.py` | loads the ClubsXI database into pandas |
| `fc27/rating.py`, `metrics.py`, `advanced.py` | FC rating and derived stats |
| `fc27/ladder.py` + `ladder.json` | season ladder: promotion/relegation stakes per game |
| `fc27/clutch.py` | Clutch Index (form in promotion/relegation games) |
| `fc27/impact.py` | impact stars (team results with vs without a player) |
| `fc27/positions.py` | best-position pitch |
| `FC-27-ClubsXI/` | collector (submodule) |
| `data/db/` | the match database as text, one row per line (`tools/dbsync.py`) |
| `tools/update.py` | hourly poll + push |
| `samples/`, `tools/unknown_fields.py` | raw API samples and field exploration |

## Not in git

- `reports/` is generated output (rebuilt locally and by GitHub Actions).
- The binary database (`FC-27-ClubsXI/data/clubsxi.sqlite3`): git holds the text copy in `data/db/` instead.
  ClubsXI's `raw_responses` archive (every raw API reply) stays local only.
- `ladder.json` **is** in git: division rules and the anchor the season ladder replays from.
