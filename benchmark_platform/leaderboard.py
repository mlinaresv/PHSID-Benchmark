"""Leaderboard submissions: export a run, check its files, and reproduce its metrics.

A submission is the folder leaderboard/submissions/<system>/<track>/<method>/ with
    submission.json         who, what, and the metrics
    train.py, hparams.yaml  how the model was trained
    model.pth               the trained model, to evaluate it again
    training_history.json   loss and learning rate (optional)
"""

from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from benchmark_platform.paths import (
    BENCHMARK_VERSION, RESULTS_DIR, RESULTS_FILE, SUBMISSIONS_DIR, SYSTEMS, data_path,
    reference_data_id,
)

ROOT_FOLDER = "leaderboard/submissions"
INFO_FILE = "submission.json"
REQUIRED_FILES = (INFO_FILE, "train.py", "hparams.yaml", "model.pth")
OPTIONAL_FILES = ("training_history.json",)
MAX_BYTES = {"model.pth": 10_000_000, "training_history.json": 10_000_000}
MAX_BYTES_OTHER = 1_000_000

TRACKS = ("io", "ios")
METRICS = ("sim_rmse", "passivity_violation", "power_balance_residual", "state_rmse",
           "hamiltonian_error")
# Allowed characters and longest text of what the submitter writes.
METHOD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._+()\-]{0,59}")
# The first line of a script names its method: """GP-PHS submission: ...
SCRIPT_METHOD_RE = re.compile(rf'\s*(?:#.*\n\s*)*[rR]?(?:"""|\'\'\')\s*({METHOD_RE.pattern}?) submission\b')
MAX_TEXT = {"author": 100, "description": 500, "link": 300}

# Two computers do not give exactly the same numbers.
RELATIVE_TOLERANCE = 1e-2
ABSOLUTE_TOLERANCE = 1e-6


class LeaderboardError(Exception):
    """A submission that cannot be accepted. The message is for the submitter."""


def method_folder(method: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", method.lower()).strip("-")


def display_name(method: str) -> str:
    """The name of a method as the tables show it: iso-phnn -> ISO-PHNN."""
    return method.upper()


def script_method(script: Path) -> str | None:
    """The method that a training script names in its first line, or None."""
    try:
        with open(script, encoding="utf-8") as f:
            match = SCRIPT_METHOD_RE.match(f.read(2000))
    except (OSError, UnicodeDecodeError):
        return None
    return display_name(match[1]) if match else None


def submission_time(entry: dict, script: Path | None) -> str | None:
    """When a run was submitted (ISO 8601, UTC). Runs saved before the app recorded it use
    the time at which their script was uploaded."""
    if entry.get("submitted_at"):
        return entry["submitted_at"]
    if script is None or not script.is_file():
        return None
    return datetime.fromtimestamp(script.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")


def _is_utc_time(text) -> bool:
    try:
        return bool(datetime.strptime(text, "%Y-%m-%dT%H:%M:%S+00:00"))
    except (TypeError, ValueError):
        return False


def submission_folder(info: dict) -> str:
    """Path of a submission from the root of the repository."""
    return f"{ROOT_FOLDER}/{info['system']}/{info['track']}/{method_folder(info['method'])}"


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_info(info) -> None:
    """Raise LeaderboardError unless `info` is a valid submission.json."""
    if not isinstance(info, dict):
        raise LeaderboardError(f"{INFO_FILE} must contain an object.")
    expected = {"method", "author", "description", "link", "system", "track", "metrics",
                "benchmark_version", "test_data_id", "train_data_id"}
    # submitted_at is optional: submissions exported before it existed do not have it.
    fields = set(info) - {"submitted_at"}
    if fields != expected:
        raise LeaderboardError(f"{INFO_FILE} has missing or unknown fields: "
                               f"{', '.join(sorted(fields ^ expected))}")
    if "submitted_at" in info and not _is_utc_time(info["submitted_at"]):
        raise LeaderboardError("submitted_at must be a UTC time such as 2026-01-31T09:30:00+00:00.")

    if not isinstance(info["method"], str) or not METHOD_RE.fullmatch(info["method"]):
        raise LeaderboardError("The method name needs 1 to 60 letters, digits, spaces or . _ + - ( ), "
                               "starting with a letter or digit.")
    for key, longest in MAX_TEXT.items():
        if not isinstance(info[key], str) or len(info[key]) > longest or not info[key].isprintable():
            raise LeaderboardError(f"The {key} must be one line of at most {longest} characters.")
    if not info["author"].strip():
        raise LeaderboardError("The author is required.")
    if info["link"] and not re.fullmatch(r"https?://[^\s\"'<>]+", info["link"]):
        raise LeaderboardError("The link must start with http:// or https://.")

    systems = [s.folder for s in SYSTEMS.values()]
    if info["system"] not in systems:
        raise LeaderboardError(f"The system must be one of: {', '.join(systems)}")
    if info["track"] not in TRACKS:
        raise LeaderboardError(f"The track must be one of: {', '.join(TRACKS)}")

    metrics = info["metrics"]
    if not isinstance(metrics, dict) or set(metrics) != set(METRICS):
        raise LeaderboardError(f"The metrics must be: {', '.join(METRICS)}")
    if not all(v is None or _is_number(v) for v in metrics.values()):
        raise LeaderboardError("Every metric must be a finite number or null.")
    if all(v is None for v in metrics.values()):
        raise LeaderboardError("The submission has no metrics.")

    if info["benchmark_version"] != BENCHMARK_VERSION:
        raise LeaderboardError(
            f"The run used benchmark version {info['benchmark_version']}, and the current one is "
            f"{BENCHMARK_VERSION}. Update phs-benchmark and run it again.")
    for split in ("train", "test"):
        if info[f"{split}_data_id"] != reference_data_id(info["system"], split):
            raise LeaderboardError(
                f"The run did not use the reference {split} set. Run `phs-benchmark data --force`, "
                "then submit the method in the app again.")


def _check_size(name: str, size: int) -> None:
    limit = MAX_BYTES.get(name, MAX_BYTES_OTHER)
    if size > limit:
        raise LeaderboardError(f"{name} has {size / 1e6:.1f} MB; the limit is {limit / 1e6:.0f} MB.")


# ------------------------------------------------------------------ export

def find_run(run: str, results_dir: Path | None = None) -> dict:
    """The saved results of a run, from its id in the table (run_3) or its submission id."""
    path = Path(results_dir or RESULTS_DIR) / RESULTS_FILE
    results = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    for run_id, entry in results.items():
        if run in (run_id, entry.get("submission_id")):
            return entry
    raise LeaderboardError(f"There is no run '{run}' in the results.")


def export_run(run: str, method: str, author: str, description: str = "", link: str = "",
               submissions_dir: Path | None = None, results_dir: Path | None = None) -> dict[str, bytes]:
    """The files of the submission of a run, by their path in the repository. Only the
    listed fields are taken from the results, so local paths are never included."""
    entry = find_run(run, results_dir)
    if entry.get("diverged"):
        raise LeaderboardError("The model diverged, so the run cannot be submitted.")
    if not entry.get("submission_id"):
        raise LeaderboardError("The files of this run were not saved.")

    metadata = entry.get("metadata", {})
    info = {
        "method": method.strip(), "author": author.strip(),
        "description": " ".join(description.split()), "link": link.strip(),
        "system": entry["system"], "track": entry["track"],
        "metrics": {key: entry["metrics"].get(key) for key in METRICS},
        "benchmark_version": metadata.get("benchmark_version"),
        "test_data_id": metadata.get("test_data_id"),
        "train_data_id": metadata.get("train_data_id"),
    }
    source = Path(submissions_dir or SUBMISSIONS_DIR) / entry["submission_id"]
    scripts = sorted(source.glob("*.py"))  # it may have been uploaded with another name
    submitted_at = submission_time(entry, scripts[0] if scripts else None)
    if submitted_at:
        info["submitted_at"] = submitted_at
    check_info(info)

    paths = {"train.py": scripts[0] if scripts else source / "train.py",
             **{name: source / name for name in ("hparams.yaml", "model.pth", *OPTIONAL_FILES)}}
    folder = submission_folder(info)
    files = {f"{folder}/{INFO_FILE}": (json.dumps(info, indent=2) + "\n").encode()}
    for name, path in paths.items():
        if path.is_file():
            _check_size(name, path.stat().st_size)
            files[f"{folder}/{name}"] = path.read_bytes()
        elif name in REQUIRED_FILES:
            raise LeaderboardError(f"The {name} of this run was not found. Run it again.")
    return files


# ------------------------------------------------------------------ check

def load_submission(folder: Path) -> dict:
    """Read and check a submission without running any of its code."""
    folder = Path(folder)
    if not folder.is_dir():
        raise LeaderboardError(f"Not a folder: {folder}")
    for path in folder.iterdir():
        if path.name not in REQUIRED_FILES + OPTIONAL_FILES:
            raise LeaderboardError(f"Unexpected file: {path.name}")
        if path.is_symlink() or not path.is_file():
            raise LeaderboardError(f"{path.name} must be a normal file.")
        _check_size(path.name, path.stat().st_size)
    for name in REQUIRED_FILES:
        if not (folder / name).is_file():
            raise LeaderboardError(f"Missing file: {name}")
    try:
        info = json.loads((folder / INFO_FILE).read_text(encoding="utf-8"))
    except ValueError as exc:
        raise LeaderboardError(f"{INFO_FILE} is not valid JSON: {exc}")
    check_info(info)

    expected = Path(submission_folder(info)).parts[-3:]
    if folder.resolve().parts[-3:] != expected:
        raise LeaderboardError(f"The folder must be {submission_folder(info)}")
    return info


def compare_metrics(claimed: dict, measured: dict) -> list[str]:
    """The metrics that were not reproduced, as messages."""
    problems = []
    for key in METRICS:
        a, b = claimed.get(key), measured.get(key)
        if a is None and b is None:
            continue
        if a is None or b is None or not math.isclose(
                a, b, rel_tol=RELATIVE_TOLERANCE, abs_tol=ABSOLUTE_TOLERANCE):
            problems.append(f"{key}: submitted {a}, measured {b}")
    return problems


def verify(folder: Path, test_data: Path | None = None) -> dict:
    """Evaluate the model of a submission and compare its metrics. This runs its train.py
    (not the training), so only use it on code that you trust, or in a sandbox."""
    from phgen.io.dataset_reader import DatasetReader

    folder = Path(folder)
    info = load_submission(folder)
    test_data = Path(test_data or data_path(info["system"], "test"))
    if not test_data.is_file():
        raise LeaderboardError(f"The test set is missing. Run: phs-benchmark data --system {info['system']}")
    with DatasetReader(test_data) as reader:
        if reader.data_id != info["test_data_id"]:
            raise LeaderboardError(f"{test_data} is not the reference test set. "
                                   "Run: phs-benchmark data --force")

    from benchmark_platform.test.evaluator import evaluate_model
    from benchmark_platform.train.runner import load_model

    try:
        # In a copy, because importing train.py leaves a __pycache__ folder next to it.
        with tempfile.TemporaryDirectory() as temp:
            for name in ("train.py", "model.pth"):
                shutil.copy(folder / name, temp)
            model = load_model(Path(temp) / "train.py", Path(temp) / "model.pth")
            result = evaluate_model(model, test_data, track=info["track"])
    except Exception as exc:
        raise LeaderboardError(f"The model could not be evaluated: {type(exc).__name__}: {exc}") from exc
    problems = compare_metrics(info["metrics"], result["metrics"])
    if result["diverged"]:
        problems.append("the model diverged")
    if problems:
        raise LeaderboardError("The metrics were not reproduced:\n  " + "\n  ".join(problems))
    return info
