#!/usr/bin/env python
"""Check the leaderboard submissions of a pull request. Used by .github/workflows/submission.yml.

It runs the submitted train.py files, so only use it in a sandbox or on code that you trust.

Usage, from the repository:
    python scripts/check_pull_request.py <base commit> <pull request commit>
"""

from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from benchmark_platform.leaderboard import INFO_FILE, METRICS, LeaderboardError, load_submission

SUBMISSION_PATH = re.compile(r"(leaderboard/submissions/[a-z0-9_]+/[a-z]+/[a-z0-9-]+)/[A-Za-z_]+\.[a-z]+")


def git(*args) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def changed_folders(paths: list[str]) -> list[str]:
    """The submissions that contain the changed files. No other file may change."""
    others = [p for p in paths if not SUBMISSION_PATH.fullmatch(p)]
    if others:
        sys.exit("A submission can only change files in its own folder. Also changed:\n  "
                 + "\n  ".join(map(repr, others)))
    return sorted({SUBMISSION_PATH.fullmatch(p).group(1) for p in paths})


def replaced_entry(folder: str, base: str) -> dict | None:
    """The published entry that the submission would replace."""
    try:
        return json.loads(git("show", f"{base}:{folder}/{INFO_FILE}"))
    except subprocess.CalledProcessError:
        return None


def same_author(a: str, b: str) -> bool:
    """Compare two authors, ignoring capital letters and extra spaces."""
    return " ".join(a.split()).casefold() == " ".join(b.split()).casefold()


def show(folder: str, info: dict, old: dict | None) -> None:
    """Print the metrics next to those of the entry that would be replaced."""
    print(f"\n{folder}\n  author: {info['author']!r}" + (f", replaces the entry of {old['author']!r}" if old else ""))
    for key in METRICS:
        print(f"  {key:<24} {info['metrics'][key]}" + (f"   (was {old['metrics'].get(key)})" if old else ""))


def main(base: str, head: str) -> None:
    names = git("diff", "--name-only", "--no-renames", "-z", f"{base}...{head}").decode().split("\0")
    folders = changed_folders([n for n in names if n])
    failed = False
    with tempfile.TemporaryDirectory() as root:
        for folder in folders:
            if not git("ls-tree", head, f"{folder}/"):
                print(f"\n{folder}: removed")
                continue
            archive = tarfile.open(fileobj=io.BytesIO(git("archive", head, folder)))
            for member in archive.getmembers():
                if not (member.isfile() or member.isdir()):
                    sys.exit(f"{member.name} must be a normal file.")
            archive.extractall(root)
            try:
                info = load_submission(Path(root) / folder)
            except LeaderboardError as exc:
                print(f"\n{folder}: {exc}")
                failed = True
                continue
            old = replaced_entry(folder, base)
            show(folder, info, old)
            if old and not same_author(old["author"], info["author"]):
                # Still evaluate the model, in case a maintainer accepts the change.
                print(f"  NOT ACCEPTED: {old['method']!r} is already an entry of {old['author']!r}. Export the run "
                      "again with another method name. If this is your entry, use the same author name.")
                failed = True
            for command in (["data", "--system", info["system"], "--split", "test"],
                            ["verify", str(Path(root) / folder)]):
                sys.stdout.flush()
                if subprocess.run([sys.executable, "-m", "benchmark_platform.cli", *command]).returncode:
                    failed = True
                    break
    if failed:
        sys.exit("\nSome submissions were not accepted, see above.")
    print("\nEvery submission was reproduced. Read train.py before merging.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
