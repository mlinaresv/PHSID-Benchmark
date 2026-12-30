#!/usr/bin/env python
"""Build the static leaderboard site from leaderboard/submissions. Runs no submitted code.

Usage:
    python scripts/build_leaderboard.py --output _site
    python -m http.server --directory _site
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from benchmark_platform.leaderboard import INFO_FILE, LeaderboardError, display_name, load_submission

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "benchmark_platform" / "static"


def build(submissions: Path, output: Path) -> list[dict]:
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"{output} is not empty.")
    entries = []
    for info_file in sorted(submissions.glob(f"*/*/*/{INFO_FILE}")):
        folder = info_file.parent
        try:
            info = load_submission(folder)
        except LeaderboardError as exc:
            # For example, a result of an older benchmark version.
            print(f"Left out {folder}: {exc}")
            continue
        path = "submissions/" + "/".join(folder.parts[-3:])
        shutil.copytree(folder, output / path)
        entries.append({"id": display_name(info["method"]), "path": path, "diverged": False,
                        "submitted_at": info.get("submitted_at"),
                        **{k: info[k] for k in ("author", "description", "link", "system", "track", "metrics")}})

    site = ROOT / "leaderboard" / "site"
    shutil.copytree(STATIC / "js", output / "js")
    shutil.copy(site / "leaderboard.js", output / "js")
    shutil.copy(site / "index.html", output)
    shutil.copy(STATIC / "style.css", output)
    (output / "leaderboard.json").write_text(json.dumps(entries, indent=1, allow_nan=False), encoding="utf-8")
    print(f"{len(entries)} entries written to {output}")
    return entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submissions", type=Path, default=ROOT / "leaderboard" / "submissions")
    parser.add_argument("--output", type=Path, default=ROOT / "_site")
    args = parser.parse_args()
    build(args.submissions, args.output)
