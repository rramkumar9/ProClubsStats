"""Hourly job: poll EA, rebuild the site locally, and push new games to GitHub.

    .venv\\Scripts\\python tools\\update.py

Pushing data/db triggers the GitHub Actions workflow that rebuilds the public site. A commit is made
only when the poll brought in new matches; quieter polls stay local and ride along with the next one.
Never prompts (ladder questions are skipped), so it is safe for Task Scheduler.
"""
from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, check=check, text=True, capture_output=True)


def main() -> int:
    print(f"--- {datetime.now():%Y-%m-%d %H:%M} ---", flush=True)
    subprocess.run([sys.executable, "main.py", "--poll", "--no-ask"], cwd=ROOT, check=True)
    changed = git("status", "--porcelain", "--", "data/db").stdout.splitlines()
    if not any("/matches." in line for line in changed):
        print("No new matches; nothing to push.")
        return 0
    git("add", "--", "data/db", "ladder.json")
    git("commit", "-m", f"Data: games through {datetime.now():%Y-%m-%d %H:%M}")
    push = git("push", check=False)
    print(push.stdout + push.stderr)
    return push.returncode


if __name__ == "__main__":
    raise SystemExit(main())
