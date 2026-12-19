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

## Use

```powershell
.venv\Scripts\python main.py --poll     # fetch new matches from EA, then build
.venv\Scripts\python main.py            # build from saved data
.venv\Scripts\python main.py --open     # build and open in a browser
.venv\Scripts\python main.py --no-ask   # never stop for season-ladder questions (scheduled runs)
```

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
| `samples/`, `tools/` | raw API samples and field-exploration scripts |

## Not in git

- `reports/` is generated output. Rebuild it with `main.py`.
- The match database (`FC-27-ClubsXI/data/clubsxi.sqlite3`) isn't included: it's about 50 MB and can't be
  rebuilt, because EA only serves the last 10 matches. Back it up separately.
- `ladder.json` **is** in git. It holds the division rules and the anchor the season ladder replays from.
