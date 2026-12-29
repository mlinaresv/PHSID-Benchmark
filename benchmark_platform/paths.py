"""Where everything is stored, and which systems the benchmark has.

User files live in PHS_HOME (default: ~/.phs-benchmark), never inside the package:
    data/<system>/{train,test}/data.h5    datasets (PHS_DATA_DIR overrides this folder)
    submissions/<id>/                     uploaded scripts, trained models, histories
    results/evaluation_results.json       metrics of every run
    private_results/predictions.npz       predictions and reference test data
Nothing is created on import.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple

import yaml

import phgen

PHS_HOME = Path(os.environ.get("PHS_HOME") or Path.home() / ".phs-benchmark").expanduser().resolve()
DATA_DIR = Path(os.environ.get("PHS_DATA_DIR") or PHS_HOME / "data").expanduser().resolve()
SUBMISSIONS_DIR = PHS_HOME / "submissions"
RESULTS_DIR = PHS_HOME / "results"
# Contains the reference test trajectories, so this folder must never be served.
PREDICTIONS_DIR = PHS_HOME / "private_results"

RESULTS_FILE = "evaluation_results.json"
CONFIG_DIR = Path(phgen.__file__).resolve().parent / "configs"
EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"

# Raise it whenever a change to the metrics or the data changes the scores. Results of
# different versions cannot be compared.
BENCHMARK_VERSION = "1"

LEADERBOARD_URL = "https://mlinaresv.github.io/PHSID-Benchmark/"
REPOSITORY_URL = "https://github.com/mlinaresv/PHSID-Benchmark"


class System(NamedTuple):
    folder: str  # folder of its datasets, and its id in the results
    config: str  # file in phgen/configs its datasets are generated from


SYSTEMS = {
    "Mass spring": System("mass_spring", "mass_spring_damper.yaml"),
    "Pendulum": System("pendulum", "pendulum.yaml"),
    "RLC circuit": System("rlc_circuit", "rlc_circuit.yaml"),
}


def data_path(folder: str, split: str, data_dir: Path | None = None) -> Path:
    return (data_dir or DATA_DIR) / folder / split / "data.h5"


def load_config(folder: str) -> dict:
    """The config that generates the datasets of a system."""
    for system in SYSTEMS.values():
        if system.folder == folder:
            with open(CONFIG_DIR / system.config, encoding="utf-8") as f:
                return yaml.safe_load(f)
    raise KeyError(f"Unknown system: {folder}")


def dataset_job(folder: str, split: str, output_path: Path | None = None) -> dict:
    """The generate_dataset() config of one split of a system."""
    from phgen.generate import split_jobs

    job = split_jobs(load_config(folder))[split]
    job["output_path"] = str(output_path or data_path(folder, split))
    return job


def reference_data_id(folder: str, split: str) -> str:
    """The data_id that a dataset must have to count for the leaderboard."""
    from phgen.generate import dataset_id

    return dataset_id(dataset_job(folder, split))
