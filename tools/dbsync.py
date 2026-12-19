"""Keep the ClubsXI database in git as text.

    python tools/dbsync.py export   # database -> data/db/*.sql (run after a poll)
    python tools/dbsync.py import   # data/db/*.sql -> database (after clone or pull)

The database is a 50 MB binary that changes on every poll, so committing it directly would add a
full copy to the history each time. The export writes one INSERT line per row, in a stable order and
split into shards of SHARD rows. New games only append lines to the last shard, so each commit
stores just the new rows.

raw_responses (ClubsXI's archive of every API reply, about 0.5 MB per poll) is not exported: the
parsed tables hold everything the site and the collector need. It stays in your local database.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fc27.data import DB  # noqa: E402

OUT = ROOT / "data" / "db"
SHARD = 1000
SKIP = {"raw_responses", "sqlite_sequence"}


def _tables(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    return conn.execute(
        "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
        "ORDER BY name").fetchall()


def export(db: Path = DB, out: Path = OUT) -> int:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    out.mkdir(parents=True, exist_ok=True)
    schema = [sql + ";" for (sql,) in conn.execute(
        "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' "
        "ORDER BY CASE type WHEN 'table' THEN 0 WHEN 'index' THEN 1 ELSE 2 END, name")]
    seq = conn.execute("SELECT name, seq FROM sqlite_sequence ORDER BY name").fetchall()
    seqsql = ["DELETE FROM sqlite_sequence;"] + [
        f"INSERT INTO sqlite_sequence(name, seq) VALUES('{n}', {s});" for n, s in seq]
    (out / "sequence.sql").write_text("\n".join(seqsql) + "\n", encoding="utf-8", newline="\n")
    written = {out / "schema.sql", out / "sequence.sql"}
    (out / "schema.sql").write_text("\n".join(schema) + "\n", encoding="utf-8", newline="\n")
    rows = 0
    for name, _ in _tables(conn):
        if name in SKIP:
            continue
        cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{name}")')]
        collist = ", ".join(f'"{c}"' for c in cols)
        vals = " || ',' || ".join(f'quote("{c}")' for c in cols)
        shards: dict[int, list[str]] = {}
        for rowid, line in conn.execute(
                f"SELECT rowid, 'INSERT INTO \"{name}\"(rowid, {collist}) "
                f"VALUES(' || rowid || ',' || {vals} || ');' FROM \"{name}\" ORDER BY rowid"):
            shards.setdefault(rowid // SHARD, []).append(line)
            rows += 1
        for k, lines in shards.items():
            path = out / f"{name}.{k:04d}.sql"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
            written.add(path)
    for stale in set(out.glob("*.sql")) - written:
        stale.unlink()
    print(f"exported {rows} rows to {out.relative_to(ROOT)} ({len(written)} files)")
    return rows


def import_(db: Path = DB, src: Path = OUT, force: bool = False) -> None:
    if db.exists() and not force:
        sys.exit(f"{db} already exists. Use --force to replace it with the copy in {src}.")
    db.parent.mkdir(parents=True, exist_ok=True)
    tmp = db.with_suffix(".importing")
    tmp.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp)
    conn.executescript((src / "schema.sql").read_text(encoding="utf-8"))
    for path in sorted(src.glob("*.*.sql")):
        conn.executescript("BEGIN;\n" + path.read_text(encoding="utf-8") + "\nCOMMIT;")
    conn.executescript((src / "sequence.sql").read_text(encoding="utf-8"))
    conn.close()
    for extra in (db, db.with_name(db.name + "-wal"), db.with_name(db.name + "-shm")):
        extra.unlink(missing_ok=True)
    tmp.replace(db)
    print(f"imported {src.relative_to(ROOT)} into {db}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["export", "import"])
    ap.add_argument("--db", type=Path, default=DB)
    ap.add_argument("--force", action="store_true", help="import: replace an existing database")
    a = ap.parse_args()
    export(a.db) if a.action == "export" else import_(a.db, force=a.force)


if __name__ == "__main__":
    main()
