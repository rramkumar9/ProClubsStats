"""Real-world player comps.

How a comp is scored (lower distance = closer):

  1. Per-game stats → percentiles. Our player's per-game numbers are turned into
     percentiles against Pro Clubs players at the same line (ATK/MID/DEF). Each real
     player has percentiles against real players at their position (scouting-report
     style). Raw per-game numbers can't be compared directly — Pro Clubs matches are
     far higher scoring — but "how good for the position" can.
  2. 13 stats, weighted by our player's line (goals/xG/dribbling matter most for
     attackers, passing/ball-winning for midfielders, defending for defenders).
  3. Pitch height: where the player wins and loses the ball (own / middle / final
     third) as a percentile, vs how high the real player typically operates.
  4. Position fit: real players are tagged ST / W / AM / CM / DM / FB / CB; the
     penalty uses the share of games our player spent at each line.

  distance = 0.55 · weighted RMS percentile gap + 0.20 · pitch-height gap + 0.25 · position penalty
  match %  = 100 − 1.6 · distance

Real-player percentiles are ESTIMATES from public scouting data and reputation,
not a live data feed. Photos come from Wikipedia (freely licensed images) and are
cached in reports/img/.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

# Stat key in our percentile table -> label
STATS = [
    ("goals", "Goals"), ("xg", "xG"), ("inbox_shots", "Shots"), ("assists", "Assists"),
    ("key_passes", "Key passes"), ("through_balls", "Through / progressive passes"), ("pass_pct", "Pass %"),
    ("passes_made", "Pass volume"), ("players_beaten", "Dribbles"), ("tackles_made", "Tackles won"),
    ("interceptions", "Interceptions"), ("ball_won", "Recoveries"), ("ball_lost", "Ball security"),
]
KEYS = [k for k, _ in STATS]
LABEL = dict(STATS)

WEIGHTS = {
    "ATK": [1.4, 1.3, 1.1, 1.1, 1.0, 0.8, 0.5, 0.5, 1.0, 0.4, 0.4, 0.5, 0.6],
    "MID": [0.7, 0.6, 0.6, 0.9, 1.1, 1.1, 1.1, 1.1, 0.8, 0.9, 0.9, 1.0, 1.0],
    "DEF": [0.3, 0.3, 0.3, 0.5, 0.6, 0.8, 1.2, 1.1, 0.6, 1.3, 1.3, 1.2, 1.2],
}
WEIGHTS["GK"] = WEIGHTS["DEF"]

# Position penalty (percentile points) for our line -> real role
ROLE_PENALTY = {
    "ATK": dict(ST=0, W=0, AM=8, CM=35, DM=60, FB=60, CB=85),
    "MID": dict(CM=0, AM=8, DM=10, W=30, ST=40, FB=35, CB=55),
    "DEF": dict(CB=0, FB=0, DM=20, CM=35, W=50, AM=50, ST=65),
}
ROLE_NAME = dict(ST="Striker", W="Winger", AM="Attacking mid", CM="Central mid", DM="Defensive mid",
                 FB="Full-back", CB="Centre-back")

# name, Wikipedia title, role, pitch height (0 deep … 100 high), percentiles in STATS order
LIBRARY = [
    ("Erling Haaland", "Erling Haaland", "ST", 97, (99, 99, 95, 55, 40, 25, 40, 10, 30, 15, 10, 15, 60)),
    ("Harry Kane", "Harry Kane", "ST", 80, (95, 95, 92, 85, 85, 80, 60, 70, 35, 30, 25, 40, 45)),
    ("Robert Lewandowski", "Robert Lewandowski", "ST", 92, (92, 93, 90, 60, 60, 50, 60, 45, 30, 25, 20, 25, 55)),
    ("Lautaro Martínez", "Lautaro Martínez", "ST", 88, (85, 88, 90, 50, 50, 40, 45, 35, 45, 55, 40, 55, 45)),
    ("Alexander Isak", "Alexander Isak", "ST", 88, (88, 85, 80, 55, 50, 40, 60, 40, 80, 25, 20, 30, 40)),
    ("Julián Álvarez", "Julián Álvarez", "ST", 82, (80, 80, 85, 60, 65, 55, 55, 50, 45, 80, 55, 75, 50)),
    ("Mohamed Salah", "Mohamed Salah", "W", 85, (95, 95, 95, 85, 85, 70, 50, 45, 65, 30, 30, 40, 35)),
    ("Kylian Mbappé", "Kylian Mbappé", "W", 90, (97, 97, 97, 70, 70, 55, 55, 40, 85, 10, 10, 15, 30)),
    ("Vinícius Júnior", "Vinícius Júnior", "W", 85, (80, 82, 85, 75, 80, 50, 40, 40, 98, 25, 15, 30, 15)),
    ("Bukayo Saka", "Bukayo Saka", "W", 82, (75, 75, 80, 90, 92, 75, 55, 55, 80, 50, 45, 60, 40)),
    ("Lamine Yamal", "Lamine Yamal", "W", 80, (65, 60, 75, 90, 95, 85, 60, 70, 95, 30, 25, 40, 30)),
    ("Khvicha Kvaratskhelia", "Khvicha Kvaratskhelia", "W", 82, (70, 70, 85, 70, 80, 60, 45, 45, 95, 35, 30, 40, 20)),
    ("Son Heung-min", "Son Heung-min", "W", 86, (85, 80, 80, 65, 70, 50, 60, 40, 50, 30, 25, 30, 55)),
    ("Ousmane Dembélé", "Ousmane Dembélé", "W", 84, (80, 80, 85, 80, 85, 65, 45, 50, 90, 40, 30, 50, 20)),
    ("Lionel Messi", "Lionel Messi", "AM", 75, (90, 85, 95, 95, 99, 95, 75, 85, 92, 15, 15, 25, 40)),
    ("Cole Palmer", "Cole Palmer", "AM", 75, (85, 80, 90, 80, 85, 70, 60, 60, 70, 30, 25, 35, 40)),
    ("Thomas Müller", "Thomas Müller", "AM", 85, (70, 75, 65, 85, 85, 70, 60, 55, 20, 45, 40, 50, 60)),
    ("Antoine Griezmann", "Antoine Griezmann", "AM", 65, (70, 70, 75, 85, 85, 80, 70, 70, 45, 70, 60, 70, 55)),
    ("Martin Ødegaard", "Martin Ødegaard", "AM", 60, (50, 50, 65, 80, 95, 90, 80, 85, 60, 55, 50, 60, 55)),
    ("Florian Wirtz", "Florian Wirtz", "AM", 68, (75, 70, 80, 85, 92, 85, 75, 75, 88, 40, 35, 45, 40)),
    ("Jamal Musiala", "Jamal Musiala", "AM", 72, (75, 70, 80, 70, 75, 60, 70, 60, 98, 30, 25, 35, 30)),
    ("Bruno Fernandes", "Bruno Fernandes", "AM", 62, (70, 70, 85, 90, 99, 90, 45, 80, 40, 50, 40, 55, 20)),
    ("Kevin De Bruyne", "Kevin De Bruyne", "CM", 60, (65, 60, 80, 95, 99, 98, 55, 75, 50, 30, 25, 35, 30)),
    ("Jude Bellingham", "Jude Bellingham", "CM", 62, (85, 80, 80, 60, 65, 50, 70, 55, 80, 60, 50, 65, 40)),
    ("Federico Valverde", "Federico Valverde", "CM", 52, (60, 55, 80, 50, 55, 55, 75, 70, 60, 65, 60, 70, 60)),
    ("Pedri", "Pedri", "CM", 52, (30, 30, 40, 70, 80, 85, 90, 85, 85, 55, 50, 60, 75)),
    ("Luka Modrić", "Luka Modrić", "CM", 48, (40, 40, 55, 75, 85, 85, 85, 85, 70, 55, 50, 60, 65)),
    ("Toni Kroos", "Toni Kroos", "CM", 40, (35, 35, 60, 75, 85, 90, 99, 99, 30, 40, 45, 50, 80)),
    ("Vitinha", "Vitinha (footballer, born 2000)", "CM", 45, (40, 35, 55, 60, 70, 80, 95, 98, 70, 55, 50, 65, 80)),
    ("Rodri", "Rodri (footballer, born 1996)", "DM", 35, (50, 45, 60, 55, 60, 75, 95, 99, 40, 75, 70, 90, 80)),
    ("Declan Rice", "Declan Rice", "DM", 38, (50, 45, 55, 55, 55, 55, 85, 80, 55, 85, 80, 92, 75)),
    ("N'Golo Kanté", "N'Golo Kanté", "DM", 40, (30, 30, 35, 40, 45, 40, 85, 70, 70, 97, 95, 99, 70)),
    ("Frenkie de Jong", "Frenkie de Jong", "DM", 38, (25, 25, 30, 40, 50, 60, 95, 95, 90, 55, 55, 65, 85)),
    ("Joshua Kimmich", "Joshua Kimmich", "DM", 40, (35, 35, 45, 80, 90, 95, 85, 95, 30, 70, 65, 70, 60)),
    ("Trent Alexander-Arnold", "Trent Alexander-Arnold", "FB", 45, (35, 35, 50, 95, 99, 97, 70, 90, 30, 50, 55, 55, 35)),
    ("Achraf Hakimi", "Achraf Hakimi", "FB", 60, (65, 60, 70, 80, 80, 65, 75, 70, 85, 60, 55, 60, 50)),
    ("Alphonso Davies", "Alphonso Davies", "FB", 50, (30, 30, 40, 60, 60, 45, 80, 65, 90, 65, 55, 65, 50)),
    ("João Cancelo", "João Cancelo", "FB", 52, (40, 40, 55, 75, 85, 80, 80, 90, 80, 55, 50, 60, 40)),
    ("Theo Hernández", "Theo Hernández", "FB", 58, (65, 60, 70, 70, 70, 55, 70, 60, 90, 50, 45, 55, 40)),
    ("Virgil van Dijk", "Virgil van Dijk", "CB", 10, (70, 70, 60, 40, 35, 60, 92, 95, 20, 40, 60, 80, 90)),
    ("William Saliba", "William Saliba", "CB", 8, (30, 30, 30, 30, 30, 55, 95, 92, 50, 55, 60, 75, 95)),
    ("Rúben Dias", "Rúben Dias", "CB", 8, (35, 35, 30, 25, 25, 45, 93, 93, 20, 50, 55, 70, 92)),
    ("Antonio Rüdiger", "Antonio Rüdiger", "CB", 12, (40, 40, 35, 30, 30, 50, 88, 85, 35, 75, 65, 70, 80)),
    ("Joško Gvardiol", "Joško Gvardiol", "CB", 25, (60, 55, 55, 50, 45, 65, 88, 85, 70, 60, 55, 65, 75)),
]


def pitch_height(rows: pd.DataFrame, min_gp: int = 3) -> pd.DataFrame:
    """Per player: share of ball won+lost in each third, and a 0–100 'height' percentile.

    height raw = attacking-third share − own-third share; the percentile ranks it among
    every player in the database with ≥ min_gp games (all positions).
    """
    d = rows.dropna(subset=["ball_won_def"])
    g = d.groupby("player_id")
    tot = pd.DataFrame({
        "def": g.ball_won_def.sum() + g.ball_lost_def.sum(),
        "mid": g.ball_won_mid.sum() + g.ball_lost_mid.sum(),
        "att": g.ball_won_att.sum() + g.ball_lost_att.sum(),
        "gp": g.size(),
    })
    s = tot[["def", "mid", "att"]].sum(axis=1).replace(0, np.nan)
    for k in ("def", "mid", "att"):
        tot[f"{k}_share"] = tot[k] / s
    tot["raw"] = tot.att_share - tot.def_share
    ref = tot[tot.gp >= min_gp].raw.dropna()
    tot["height"] = tot.raw.map(lambda v: np.nan if pd.isna(v) else
                                ((ref < v).sum() + 0.5 * (ref == v).sum()) / max(1, len(ref)) * 100)
    return tot


# Typical real-football pitch height for each line (median of the roles in LIBRARY).
REAL_LINE_HEIGHT = {"DEF": 20.0, "MID": 48.0, "ATK": 85.0}


def calibrate_height(heights: pd.DataFrame, lines: pd.Series) -> pd.Series:
    """Map Pro Clubs height percentiles onto the real-football height scale.

    Anchors: the Pro Clubs median for each line is mapped to the real median for that
    line, with straight lines in between, so "a typical Pro Clubs midfielder" reads like
    "a typical real midfielder".
    """
    med = heights.join(lines.rename("line_")).groupby("line_").height.median()
    xs, ys = [0.0], [5.0]
    for ln in ("DEF", "MID", "ATK"):
        if ln in med and not pd.isna(med[ln]) and med[ln] > xs[-1]:
            xs.append(float(med[ln]))
            ys.append(REAL_LINE_HEIGHT[ln])
    xs.append(100.0)
    ys.append(97.0)
    return heights.height.map(lambda h: np.nan if pd.isna(h) else float(np.interp(h, xs, ys)))


def comps(pct: pd.Series, line_mix: dict, height: float, k: int = 5) -> list[dict]:
    """Top k real players. pct: our percentiles by stat key; line_mix: {'ATK': 0.8, 'MID': 0.2}."""
    me = np.array([pct.get(key, np.nan) for key in KEYS], float)
    main = max(line_mix, key=line_mix.get)
    w = np.zeros(len(KEYS))
    for ln, share in line_mix.items():
        w += share * np.array(WEIGHTS.get(ln, WEIGHTS["MID"]))
    mask = ~np.isnan(me)
    out = []
    for name, title, role, h, prof in LIBRARY:
        p = np.array(prof, float)
        gap = np.abs(me - p)
        stat_d = np.sqrt(np.sum(w[mask] * gap[mask] ** 2) / np.sum(w[mask]))
        h_d = abs(height - h) if not np.isnan(height) else 25
        role_d = sum(share * ROLE_PENALTY.get(ln, ROLE_PENALTY["MID"])[role] for ln, share in line_mix.items())
        dist = 0.55 * stat_d + 0.20 * h_d + 0.25 * role_d
        contrib = {KEYS[i]: w[i] * gap[i] for i in range(len(KEYS)) if mask[i]}
        closest = sorted(contrib, key=contrib.get)[:3]
        biggest = max(contrib, key=contrib.get) if contrib else None
        top_w = [KEYS[i] for i in np.argsort(-w) if mask[i]][:6]
        out.append(dict(name=name, title=title, role=role, height=h, profile=dict(zip(KEYS, prof)),
                        sim=max(0.0, 100 - 1.6 * dist), stat_d=stat_d, h_d=h_d, role_d=role_d,
                        closest=closest, biggest=biggest, show=top_w))
    return sorted(out, key=lambda d: -d["sim"])[:k]


def height_word(h: float) -> str:
    if np.isnan(h):
        return "unknown"
    return "very high" if h >= 80 else "high" if h >= 60 else "middle" if h >= 40 else "deep" if h >= 20 else "very deep"


# ----------------------------------------------------------------------------- photos

UA = {"User-Agent": "FC27ClubAnalytics/1.0 (local dashboard; contact: none)"}


def slug(name: str) -> str:
    import unicodedata
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")


def _summary(requests, title: str, name: str) -> dict:
    """Page summary by exact title; if that has no image, search for '<name> footballer'."""
    url = "https://en.wikipedia.org/api/rest_v1/page/summary/"
    r = requests.get(url + quote(title.replace(" ", "_")), headers=UA, timeout=10)
    d = r.json() if r.ok else {}
    if (d.get("thumbnail") or {}).get("source"):
        return d
    s = requests.get("https://en.wikipedia.org/w/api.php", headers=UA, timeout=10, params={
        "action": "query", "list": "search", "srsearch": f"{name} footballer", "srlimit": 1, "format": "json"})
    hits = (s.json().get("query") or {}).get("search") if s.ok else None
    if not hits:
        return d
    r = requests.get(url + quote(hits[0]["title"].replace(" ", "_")), headers=UA, timeout=10)
    return r.json() if r.ok else d


def fetch_photo(name: str, title: str, img_dir: Path, meta_path: Path) -> dict | None:
    """Download (once) the Wikipedia lead image for a player. Returns {'file','page'} or None."""
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if name in meta:
        m = meta[name]
        return m if m and (img_dir / m["file"]).exists() else None
    try:
        import requests
        d = _summary(requests, title, name)
        src = (d.get("thumbnail") or {}).get("source")
        page = ((d.get("content_urls") or {}).get("desktop") or {}).get("page")
        if not src:
            meta[name] = None
        else:
            big = re.sub(r"/(\d+)px-", "/400px-", src)
            img = requests.get(big, headers=UA, timeout=15)
            if not img.ok:
                img = requests.get(src, headers=UA, timeout=15)
            if not img.ok:
                return None
            fname = slug(name) + (".png" if src.lower().endswith(".png") else ".jpg")
            img_dir.mkdir(parents=True, exist_ok=True)
            (img_dir / fname).write_bytes(img.content)
            meta[name] = {"file": fname, "page": page}
    except Exception:
        return None
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta.get(name)
