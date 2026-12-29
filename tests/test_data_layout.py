"""The generation script must write the files that the app looks for."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from benchmark_platform.app import AVAILABLE_SYSTEMS
from benchmark_platform.paths import DATA_DIR

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = {
    "Mass spring": "mass_spring_damper",
    "Pendulum": "pendulum",
    "RLC circuit": "rlc_circuit",
}


def _generate(cwd, *args):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "generate_dataset.py"), *args],
        cwd=cwd, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True,
    )


@pytest.mark.parametrize("system", list(AVAILABLE_SYSTEMS))
def test_script_creates_the_files_the_app_expects(system, tmp_path):
    config = ROOT / "phgen" / "configs" / f"{CONFIGS[system]}.yaml"
    result = _generate(tmp_path, "--config", str(config), "--n-instances", "2")
    assert result.returncode == 0, result.stderr

    train = tmp_path / "data" / Path(AVAILABLE_SYSTEMS[system]).relative_to(DATA_DIR)
    test = Path(str(train).replace("/train/", "/test/"))
    assert train.is_file() and test.is_file()
    assert train.read_bytes() != test.read_bytes()


def test_output_path_without_split_is_refused(tmp_path):
    """Otherwise the test set would overwrite the training set."""
    config = ROOT / "phgen" / "configs" / "pendulum.yaml"
    result = _generate(tmp_path, "--config", str(config), "--n-instances", "2",
                       "--output-path", str(tmp_path / "one.h5"))
    assert result.returncode != 0
    assert "{split}" in result.stderr
