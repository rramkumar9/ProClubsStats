"""Season ladder: division, points, chances and what was at stake in every league game.

EA's API does not say which games were promotion or relegation games, so we replay the
season from the first league game with the club's rules:

  * Regular game: win 3 pts, draw 1, loss 0 and costs one chance.
  * Reaching the division's points target -> promotion series: win W of up to N games.
    A draw counts as a fail. The series ends as soon as it is won (promoted) or can no
    longer be won (failed). Failed: points go back to what they were before the game that
    qualified, and the chances refill.
  * Out of chances -> relegation match: win or draw = stay (chances refill), loss = down.
  * After moving division: points start at `points_after_move` (0), chances refill.

Games the collector missed (EA keeps only the last 10 per type) are filled in from the
win/draw/loss totals in EA's club snapshots. Every possible order of the missing results is
tried; only orders that agree with EA's promotion/relegation counters at every snapshot
survive. A game's label is then the share of surviving orders that give it.

Per-division numbers nobody has told us yet are asked once (main.py) and kept in ladder.json.
"""
from __future__ import annotations

import itertools
import json
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime

from . import data as D

CFG_PATH = D.ROOT / "ladder.json"
EA_CAP = 10            # matches per type EA returns
PATH_LIMIT = 200_000   # safety valve on the number of replayed seasons

DEFAULT_CFG = {
    "_help": "Answers for the season ladder (fc27/ladder.py). Edit or delete an entry to be asked again.",
    "points_after_move": 0,
    "start_division": None,
    "start_division_note": "",
    "trust_counters": True,
    "division_at": {},
    "ea_hint": None,  # EA's API numbers divisions differently (said 12 while the club was in Division 5)
    "start_from": None,
    "divisions": {
        "5": {"series": [1, 3]},
        "4": {"series": [2, 3]},
        "3": {"series": [3, 4]},
        "2": {"series_options": [[3, 4], [4, 5]]},
        "1": {"series_options": [[4, 4], [5, 5]]},
    },
    "anchors": {},
}


def div_name(d: int) -> str:
    return "Elite Division" if d == 0 else f"Division {d}"


def load_cfg() -> dict:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8")) if CFG_PATH.exists() else {}
    for k, v in DEFAULT_CFG.items():
        cfg.setdefault(k, json.loads(json.dumps(v)))
    return cfg


def save_cfg(cfg: dict) -> None:
    CFG_PATH.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def _when(ts) -> str:
    return datetime.fromtimestamp(ts, D.TZ).strftime("%a %b %d %I:%M %p") if ts else "?"


# ============================================================================= data

@dataclass(frozen=True)
class Game:
    mid: str | None      # None = a game EA counted but we never saw
    ts: int | None
    res: str             # W / D / L
    opp: str | None = None


@dataclass
class Window:
    """League games between two club snapshots (or after the last one)."""
    t0: int | None
    t1: int | None
    known: list
    missing: list            # results of unseen games ('?' = unknown)
    front: bool              # unseen games are all older than the known ones (EA cap hit)
    snap: dict | None
    orders: list = field(default_factory=list)


def _snapshots(conn) -> list[tuple[int, dict]]:
    out = []
    for t, j in conn.execute("SELECT fetched_at, raw_json FROM club_snapshots WHERE club_id=? ORDER BY fetched_at",
                             (D.CLUB_ID,)):
        d = json.loads(j)
        d = (d[0] if d else {}) if isinstance(d, list) else d
        if d:
            out.append((t, d))
    return out


def _games(conn) -> list[tuple[int, str, Game]]:
    q = """SELECT m.match_id, m.match_timestamp, m.match_type, us.outcome, op.club_name
           FROM matches m JOIN match_clubs us ON us.match_id=m.match_id AND us.club_id=?
           LEFT JOIN match_clubs op ON op.match_id=m.match_id AND op.club_id<>?
           ORDER BY m.match_timestamp"""
    res = {"win": "W", "draw": "D", "loss": "L"}
    return [(ts, mt, Game(mid, ts, res.get(o, "?"), opp))
            for mid, ts, mt, o, opp in conn.execute(q, (D.CLUB_ID, D.CLUB_ID))]


def _i(d: dict, k: str) -> int:
    try:
        return int(d.get(k) or 0)
    except (TypeError, ValueError):
        return 0


def _multiset_perms(items: list) -> list[tuple]:
    if "?" in items:
        return list(itertools.product("WDL", repeat=len(items)))
    return sorted(set(itertools.permutations(items)))


def _set_orders(w: Window) -> None:
    """Every possible order of a window's games (unseen games placed wherever they could have been)."""
    league, missing, k = w.known, w.missing, len(w.missing)
    w.orders = []
    if k == 0:
        w.orders = [list(league)]
        return
    fills = _multiset_perms(missing)
    if w.front:
        w.orders = [[Game(None, None, r) for r in f] + league for f in fills]
        return
    n = len(league) + k
    for pos in itertools.combinations(range(n), k):
        for f in fills:
            it_known, it_fill, seq = iter(league), iter(f), []
            for i in range(n):
                seq.append(Game(None, None, next(it_fill)) if i in pos else next(it_known))
            w.orders.append(seq)


def _slice_from(windows: list[Window], snaps, sf: dict, cfg: dict):
    """Keep only games from cfg['start_from']['before_match'] on, and the state the club was in before it."""
    mid = sf["before_match"]
    ts = next((g.ts for w in windows for g in w.known if g.mid == mid), None)
    if ts is None:
        raise ValueError(f"start_from match {mid} is not in the database")
    out = []
    for w in windows:
        if w.t1 is not None and w.t1 < ts:
            continue
        if w.t0 is None or w.t0 < ts:  # the window holding the start game: unseen games are older, drop them
            w = Window(w.t0, w.t1, [g for g in w.known if g.ts >= ts], [], False, w.snap)
            _set_orders(w)
        out.append(w)
    before = [s for t, s in snaps if t < ts]
    sf["_base_promotions"] = _i(before[-1], "promotions") if before else 0
    sf["_base_relegations"] = _i(before[-1], "relegations") if before else 0
    st = sf["state"]
    init = (st["division"], st.get("points", 0), st.get("chances"), st.get("phase", "reg"),
            st.get("series_won", 0), st.get("series_lost", 0), st.get("points_before", st.get("points", 0)), 0, 0, None)
    return out, [(t, s) for t, s in snaps if t >= ts], init


def build_windows(conn) -> tuple[list[Window], list[tuple[int, dict]]]:
    snaps = _snapshots(conn)
    games = _games(conn)
    zero = {}
    windows, prev_t, prev = [], None, zero
    for t, s in snaps + [(None, None)]:
        inwin = [(ts, mt, g) for ts, mt, g in games if (prev_t is None or ts > prev_t) and (t is None or ts <= t)]
        league = [g for _, mt, g in inwin if mt == "leagueMatch"]
        missing, front = [], False
        if s is not None:
            counted = [g.res for _, mt, g in inwin if mt in ("leagueMatch", "playoffMatch")]
            n_miss = max(0, _i(s, "leagueAppearances") - _i(prev, "leagueAppearances") - len(league))
            po_miss = _i(s, "gamesPlayedPlayoff") - _i(prev, "gamesPlayedPlayoff") - \
                sum(1 for _, mt, _ in inwin if mt == "playoffMatch")
            rem = Counter({"W": _i(s, "wins") - _i(prev, "wins"), "D": _i(s, "ties") - _i(prev, "ties"),
                           "L": _i(s, "losses") - _i(prev, "losses")})
            rem.subtract(Counter(counted))
            if n_miss and po_miss == 0 and min(rem.values()) >= 0 and sum(rem.values()) == n_miss:
                missing = sorted(rem.elements())
            else:
                missing = ["?"] * n_miss
            front = len(league) >= EA_CAP
        w = Window(prev_t, t, league, missing, front, s)
        _set_orders(w)
        windows.append(w)
        if s is not None:
            prev_t, prev = t, s
    return windows, snaps


# ============================================================================= replay

class Need(Exception):
    def __init__(self, div: int, kind: str, came_from: int | None = None):
        self.div, self.kind, self.came_from = div, kind, came_from


class Prune(Exception):
    pass


# state = (div, pts, chances|None, phase, series_w, series_l, pts_before_series, promotions, relegations, prev_div)

def step(st: tuple, res: str, cfg: dict) -> tuple[tuple, dict]:
    div, pts, ch, ph, sw, sl, pb, pr, rl, prev_div = st
    r = cfg["divisions"].get(str(div), {})
    pam = cfg["points_after_move"]
    if ph == "reg":
        if "qualify" not in r or "chances" not in r:
            raise Need(div, "base", prev_div)
        q, full = r["qualify"], r["chances"]
        ch = full if ch is None else ch
        lab = {"kind": "regular", "div": div, "pts": pts, "ch": ch, "q": q, "full": full,
               "last": bool(full) and ch == 1, "qual": q is not None and pts + 3 >= q}
        before = pts
        if res == "W":
            pts += 3
        elif res == "D":
            pts += 1
        elif full:
            ch -= 1
        if q is not None and res != "L" and pts >= q:
            ph, sw, sl, pb = "promo", 0, 0, before
        elif full and ch <= 0:
            ph = "releg"
    elif ph == "promo":
        if "series" not in r:
            raise Need(div, "series", prev_div)
        w, n = r["series"]
        lab = {"kind": "promotion", "div": div, "game": sw + sl + 1, "w": w, "n": n, "sw": sw, "sl": sl,
               "clinch": sw + 1 >= w, "elim": sl + 1 > n - w}
        if res == "W":
            sw += 1
        else:
            sl += 1
        if sw >= w:
            prev_div, div, pts, ch, ph, pr = div, div - 1, pam, None, "reg", pr + 1
        elif sl > n - w:
            pts, ch, ph = pb, None, "reg"
    else:
        lab = {"kind": "relegation", "div": div, "pts": pts}
        if res == "L":
            prev_div, div, pts, ch, ph, rl = div, div + 1, pam, None, "reg", rl + 1
        else:
            ch, ph = None, "reg"
    lab["res"] = res
    return (div, pts, ch, ph, sw, sl, pb, pr, rl, prev_div), lab


def state_key(st: tuple, cfg: dict) -> dict:
    div, pts, ch, ph, sw, sl, *_ = st
    if ch is None:
        ch = cfg["divisions"].get(str(div), {}).get("chances")
    k = {"division": div, "phase": ph}
    if ph == "reg":
        k.update(points=pts, chances=ch)
    elif ph == "promo":
        k.update(series_won=sw, series_lost=sl)
    return k


def _matches(st: tuple, anchor: dict, cfg: dict) -> bool:
    k = state_key(st, cfg)
    return all(k.get(f) == v for f, v in anchor.items() if not f.startswith("_"))


def describe_state(st: tuple, cfg: dict) -> str:
    div, pts, ch, ph, sw, sl, *_ = st
    r = cfg["divisions"].get(str(div), {})
    if ph == "promo":
        w, n = r.get("series", ("?", "?"))
        return f"{div_name(div)} · in promotion games: {sw} won, {sl} not won (need {w} of {n})"
    if ph == "releg":
        return f"{div_name(div)} · relegation match next"
    ch = r.get("chances") if ch is None else ch
    q = r.get("qualify")
    return f"{div_name(div)} · {pts}{f'/{q}' if q is not None else ''} pts · {ch} chances left"


def label_text(lab: dict) -> tuple[str, str]:
    """(category, text) for a game label."""
    if lab["kind"] == "promotion":
        tag = {(True, True): " · win = promoted, anything else = out", (True, False): " · win = promoted",
               (False, True): " · must win"}.get((lab["clinch"], lab["elim"]), "")
        return "promotion", (f"Promotion game {lab['game']} ({lab['sw']}W so far, need {lab['w']} of {lab['n']}){tag}")
    if lab["kind"] == "relegation":
        return "relegation", "Relegation match (win or draw to stay up)"
    q = lab["q"]
    base = f"{lab['pts']}{f'/{q}' if q is not None else ''} pts · {lab['ch']} chance{'s' if lab['ch'] != 1 else ''} left"
    if lab["last"] and lab["qual"]:
        return "last_chance", base + " · last chance, win qualifies"
    if lab["last"]:
        return "last_chance", base + " · last chance"
    if lab["qual"]:
        return "qualifier", base + " · win reaches promotion games"
    return "regular", base


CATEGORIES = {"promotion": "Promotion games", "relegation": "Relegation matches",
              "last_chance": "Last chance (a loss means a relegation match)",
              "qualifier": "Win reaches promotion games", "regular": "Regular games"}


@dataclass
class Result:
    ok: bool = False
    paths: int = 0
    truncated: bool = False
    labels: dict = field(default_factory=dict)       # match_id -> Counter((category, text))
    divs: dict = field(default_factory=dict)         # match_id -> Counter(division)
    finals: Counter = field(default_factory=Counter)  # describe_state -> count
    final_keys: dict = field(default_factory=dict)    # describe_state -> state_key
    needs: list = field(default_factory=list)        # [(div, kind, came_from, window)]
    missing_games: int = 0
    start_div: int | None = None
    last_match: str | None = None
    message: str = ""

    def label(self, mid: str) -> tuple[str, str, float] | None:
        c = self.labels.get(mid)
        if not c:
            return None
        (cat, txt), n = c.most_common(1)[0]
        return cat, txt, n / sum(c.values())

    def category_share(self, mid: str) -> dict:
        c = self.labels.get(mid) or Counter()
        tot = sum(c.values()) or 1
        out = Counter()
        for (cat, _), n in c.items():
            out[cat] += n / tot
        return dict(out)


def solve(conn, cfg: dict) -> Result:
    res = Result()
    windows, snaps = build_windows(conn)
    sf = cfg.get("start_from")
    if sf:
        windows, snaps, init = _slice_from(windows, snaps, sf, cfg)
    res.missing_games = sum(len(w.missing) for w in windows)
    league_known = [g for w in windows for g in w.known]
    res.last_match = league_known[-1].mid if league_known else None
    if sf:
        start = init[0]
    else:
        start = cfg.get("start_division")
        if start is None:
            res.needs.append((None, "current", None, None))
            res.message = "Need the current division to start the replay."
            return res
        init = (start, cfg["points_after_move"], None, "reg", 0, 0, 0, 0, 0, None)
    res.start_div = start
    anchors = cfg.get("anchors", {})
    div_at = {int(k): v for k, v in cfg.get("division_at", {}).items()}
    trust = cfg.get("trust_counters", True)

    finals, labels, divs, needs = Counter(), {}, {}, {}
    final_keys = {}

    base_pr, base_rl = (sf.get("_base_promotions", 0), sf.get("_base_relegations", 0)) if sf else (0, 0)

    def snap_ok(s, w):
        if trust:
            return (s[7] == _i(w.snap, "promotions") - base_pr) and (s[8] == _i(w.snap, "relegations") - base_rl)
        if w.t1 in div_at:
            return s[0] == div_at[w.t1]
        return True

    def dfs(i, st, path):
        if res.paths >= PATH_LIMIT:
            res.truncated = True
            return
        if i == len(windows):
            res.paths += 1
            finals[describe_state(st, cfg)] += 1
            final_keys[describe_state(st, cfg)] = state_key(st, cfg)
            for mid, lab, d in path:
                labels.setdefault(mid, Counter())[label_text(lab)] += 1
                divs.setdefault(mid, Counter())[d] += 1
            return
        w = windows[i]
        for order in w.orders:
            s, added = st, []
            try:
                for g in order:
                    s2, lab = step(s, g.res, cfg)
                    if g.mid is not None:
                        added.append((g.mid, lab, s[0]))
                        a = anchors.get(g.mid)
                        if a is not None and not _matches(s2, a, cfg):
                            raise Prune
                    s = s2
            except Need as e:
                key = (e.div, e.kind)
                if key not in needs:
                    needs[key] = (e.div, e.kind, e.came_from, w)
                continue
            except Prune:
                continue
            if w.snap is not None and not snap_ok(s, w):
                continue
            dfs(i + 1, s, path + added)

    dfs(0, init, [])
    res.finals, res.labels, res.divs, res.final_keys = finals, labels, divs, final_keys

    # Order questions: divisions the counters say we actually visited come first.
    if trust:
        seen = {start} | {start - (_i(s, "promotions") - base_pr) + (_i(s, "relegations") - base_rl) for _, s in snaps}
    else:
        seen = {start} | set(div_at.values())
    plausible = [n for n in needs.values() if n[0] in seen]
    others = [n for n in needs.values() if n[0] not in seen]
    order = lambda n: windows.index(n[3])
    res.needs = sorted(plausible, key=order) + ([] if res.paths else sorted(others, key=order))
    res.ok = res.paths > 0 and not res.needs
    if res.paths == 0 and not res.needs:
        res.message = ("No replay of the season fits EA's promotion/relegation counters with the answers in "
                       "ladder.json. One of the division numbers is probably off; edit ladder.json or delete an entry "
                       "to be asked again.")
    return res


# ============================================================================= questions

def _ask(prompt: str, default: str | None = None) -> str:
    try:
        a = input(f"{prompt}{f' [{default}]' if default is not None else ''}: ").strip()
    except EOFError:
        raise KeyboardInterrupt
    return a or (default or "")


def _ask_int(prompt: str, default: int | None = None, allow_blank: bool = False) -> int | None:
    while True:
        a = _ask(prompt, None if default is None else str(default))
        if not a and allow_blank:
            return None
        try:
            return int(a)
        except ValueError:
            print("  Please enter a whole number." + (" Leave blank for none." if allow_blank else ""))


def _ask_series(prompt: str) -> list[int]:
    while True:
        a = _ask(prompt).replace(" of ", "/").replace(" ", "")
        try:
            w, n = (int(x) for x in a.split("/"))
            if 1 <= w <= n:
                return [w, n]
        except ValueError:
            pass
        print("  Please answer like 2/3 (wins needed / games at most).")


def _yes(prompt: str) -> bool:
    return _ask(prompt + " (y/n)", "y").lower().startswith("y")


def _counter_hint(conn, cfg) -> int | None:
    h = cfg.get("ea_hint") or {}
    snaps = _snapshots(conn)
    if not h.get("division") or not snaps:
        return None
    at = next((s for _, s in snaps if _i(s, "gamesPlayed") >= h["games_played"]), None)
    if at is None:
        return None
    last = snaps[-1][1]
    moved = (_i(last, "promotions") - _i(at, "promotions")) - (_i(last, "relegations") - _i(at, "relegations"))
    return h["division"] - moved


def _ask_need(conn, cfg: dict, need, res: Result) -> None:
    div, kind, came_from, w = need
    snaps = _snapshots(conn)
    last = snaps[-1][1] if snaps else {}
    if kind == "current":
        hint = _counter_hint(conn, cfg)
        pr, rl = _i(last, "promotions"), _i(last, "relegations")
        print("\nSeason ladder: which division is 4thFloor in right now?")
        if hint is not None:
            print(f"  (EA's leaderboard said Division {cfg['ea_hint']['division']} after {cfg['ea_hint']['games_played']} games; "
                  f"counting promotions since then that means Division {hint} now.)")
        cur = _ask_int("  Current division (0 = Elite)", hint)
        cfg["start_division"] = cur + pr - rl
        cfg["start_division_note"] = (f"Told: Division {cur} on {datetime.now(D.TZ):%Y-%m-%d} with EA counters at "
                                      f"{pr} promotions / {rl} relegations, so league play started in Division {cur + pr - rl}.")
        print(f"  So you started league play in Division {cfg['start_division']} ({pr} promotions, {rl} relegations since).")
        return

    d = cfg["divisions"].setdefault(str(div), {})
    span = f"games played {_when(w.t0)} – {_when(w.t1)}" if w and w.t0 else "your first league games"
    unseen = f", {len(w.missing)} of which the collector missed" if w and w.missing else ""
    if kind == "base":
        print(f"\n-- {div_name(div)} --")
        if came_from is None:
            print(f"  You're playing in {div_name(div)} and the ladder doesn't know its numbers yet.")
        else:
            way = "up" if came_from is not None and div < came_from else "down"
            print(f"  It looks like you went {way} to {div_name(div)} during the {span}{unseen}.")
            if not _yes(f"  Did you go {way} to {div_name(div)} then?"):
                actual = _ask_int(f"  Which division were you in at {_when(w.t1)} (0 = Elite)?")
                cfg["trust_counters"] = False
                cfg["division_at"][str(w.t1)] = actual
                print("  Noted. EA's promotion counters will be ignored; the replay follows your answers instead.")
                return
        d["qualify"] = _ask_int(f"  How many points does {div_name(div)} need before promotion games start? "
                                f"(blank = no promotion, e.g. Elite)", None, allow_blank=True)
        d["chances"] = _ask_int(f"  How many chances (losses before a relegation match) in {div_name(div)}? "
                                f"(0 = can't be relegated)", 3)
    else:
        print(f"\n-- {div_name(div)} promotion games --")
        print(f"  The replay reaches the {div_name(div)} points target during the {span}{unseen}.")
        opts = d.get("series_options")
        if opts:
            for i, (a, b) in enumerate(opts, 1):
                print(f"   {i}) win {a} of {b}")
            while True:
                pick = _ask_int("  Which one applies to you?", 1)
                if pick and 1 <= pick <= len(opts):
                    d["series"] = list(opts[pick - 1])
                    break
        else:
            d["series"] = _ask_series(f"  How many wins are needed, out of how many games at most? (e.g. 2/3)")


def resolve(conn, ask: bool = True) -> Result:
    """Replay the season, asking for any missing division numbers. Returns the final replay."""
    cfg = load_cfg()
    try:
        for _ in range(40):
            res = solve(conn, cfg)
            if not res.needs or not ask:
                break
            _ask_need(conn, cfg, res.needs[0], res)
            save_cfg(cfg)
        else:
            res = solve(conn, cfg)
        if ask and res.ok and len(res.finals) > 1 and res.last_match not in cfg["anchors"]:
            print("\nSeason ladder: a few states fit the games we're missing. Which one matches the game right now?")
            opts = res.finals.most_common(8)
            for i, (txt, n) in enumerate(opts, 1):
                print(f"   {i}) {txt}   ({n / res.paths:.0%} of replays)")
            print("   0) none of these / skip")
            pick = _ask_int("  Pick", 1)
            if pick and 1 <= pick <= len(opts):
                cfg["anchors"][res.last_match] = res.final_keys[opts[pick - 1][0]]
                save_cfg(cfg)
                res = solve(conn, cfg)
    except KeyboardInterrupt:
        print("\n  (ladder questions skipped; answers so far are saved)")
        save_cfg(cfg)
        res = solve(conn, cfg)
    if not CFG_PATH.exists():
        save_cfg(cfg)
    return res


def summary(res: Result) -> str:
    if res.needs:
        return f"Season ladder: {len(res.needs)} question(s) pending; run main.py in a terminal to answer."
    if not res.ok:
        return "Season ladder: " + res.message
    (txt, n), = res.finals.most_common(1)
    conf = n / res.paths
    return (f"Season ladder: now {txt}" + (f" ({conf:.0%} of {res.paths} replays)" if conf < 1 else "")
            + (f"; {res.missing_games} league games were never recorded" if res.missing_games else ""))


if __name__ == "__main__":
    r = resolve(sqlite3.connect(D.DB), ask=True)
    print(summary(r))
