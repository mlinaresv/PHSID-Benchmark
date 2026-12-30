"""Installed files, storage folders and protection of the local server."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from benchmark_platform import app as app_module
from benchmark_platform import cli, paths
from phgen.generate import dataset_id, generate_dataset
from phgen.io.dataset_reader import DatasetReader

ROOT = Path(__file__).resolve().parent.parent


def test_wheel_has_the_web_files_and_no_local_results(tmp_path):
    # An old setuptools ignores pyproject.toml; pip then downloads a new one for the build.
    setuptools = pytest.importorskip("setuptools")
    isolation = [] if int(setuptools.__version__.split(".")[0]) < 61 else ["--no-build-isolation"]
    source = tmp_path / "source"
    source.mkdir()
    ignore = shutil.ignore_patterns("__pycache__")
    for folder in ("phgen", "benchmark_platform"):
        shutil.copytree(ROOT / folder, source / folder, ignore=ignore)
    for file in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy(ROOT / file, source)
    package = source / "benchmark_platform"
    for local in ("static/evaluation_results.json", "private_results/predictions.npz",
                  "uploaded_scripts/x/train.py", "uploaded_scripts/x/model.pth",
                  "examples/iso-phnn/model.pth"):
        (package / local).parent.mkdir(parents=True, exist_ok=True)
        (package / local).write_text("local")
    done = subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-deps", *isolation, "-w", str(tmp_path), str(source)],
        capture_output=True, text=True)
    assert done.returncode == 0, done.stderr

    [wheel] = tmp_path.glob("*.whl")
    names = {n for n in zipfile.ZipFile(wheel).namelist() if ".dist-info/" not in n}
    for pattern, base in (("benchmark_platform/static/js/*.js", ROOT), ("phgen/configs/*.yaml", ROOT),
                          ("benchmark_platform/examples/*/*.yaml", ROOT)):
        expected = {p.relative_to(base).as_posix() for p in base.glob(pattern)}
        assert expected and expected <= names
    assert {"benchmark_platform/templates/index.html", "benchmark_platform/static/style.css",
            "benchmark_platform/examples/train.py", "benchmark_platform/test/evaluator.py"} <= names
    assert {Path(n).suffix for n in names} == {".py", ".js", ".css", ".html", ".yaml"}
    assert not any("uploaded_scripts" in n for n in names)


def test_storage_folders_follow_the_environment_and_import_creates_nothing(tmp_path):
    def locations(**env):
        code = ("import benchmark_platform.app as a, benchmark_platform.paths as p;"
                "print(p.DATA_DIR, a.UPLOAD_FOLDER, a.RESULTS_DIR, a.PREDICTIONS_DIR, sep='\\n')")
        base = {k: v for k, v in os.environ.items() if not k.startswith("PHS_")}
        out = subprocess.run([sys.executable, "-c", code], env={**base, "PYTHONPATH": str(ROOT), **env},
                             capture_output=True, text=True, check=True).stdout
        return [Path(line) for line in out.split("\n")[:-1]]

    home = tmp_path / "home"
    assert all(p.is_relative_to(home) for p in locations(PHS_HOME=str(home)))
    assert locations(PHS_HOME=str(home), PHS_DATA_DIR=str(tmp_path / "d"))[0] == tmp_path / "d"
    assert not home.exists()


@pytest.fixture
def client():
    return app_module.app.test_client()


@pytest.mark.parametrize("url", ["/run", "/upload-script", "/upload-hparams", "/export-submission"])
def test_other_sites_cannot_use_the_server(client, url):
    for origin in ("https://evil.example", "null", "http://localhost:1"):
        response = client.post(url, headers={"Origin": origin})
        assert response.status_code == 403, origin
        assert not any(h.lower().startswith("access-control") for h in response.headers.keys())
    assert client.post(url, json={}, headers={"Origin": "http://localhost"}).status_code == 400
    assert client.post(url, json={}, headers={"Host": "evil.example"}).status_code == 403


def test_pages_only_answer_to_local_names(client):
    assert client.get("/").status_code == 200
    assert client.get("/", headers={"Host": "127.0.0.1:6006"}).status_code == 200
    for host in ("evil.example:6006", "localhost.evil.example"):
        assert client.get("/results", headers={"Host": host}).status_code == 403
    assert client.get("/browse").status_code == 404


def test_results_lists_only_runs_with_a_training_history(client, tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(app_module, "UPLOAD_FOLDER", tmp_path / "submissions")
    assert client.get("/results").status_code == 404

    # Runs from elsewhere: no id, an invalid id, no folder, and a folder without a history.
    runs = {"run_1": {}, "run_2": {"submission_id": "../other"},
            "run_3": {"submission_id": "a" * 32}, "run_4": {"submission_id": "b" * 32}}
    for folder in ("other", "b" * 32):
        (tmp_path / "submissions" / folder).mkdir(parents=True)
    (tmp_path / "submissions" / "other" / app_module.HISTORY_FILE).write_text("{}")
    results_file = tmp_path / paths.RESULTS_FILE
    results_file.write_text(json.dumps(runs))
    assert client.get("/results").status_code == 404

    own = {"run_9": {"submission_id": "c" * 32}, "run_10": {"submission_id": "d" * 32}}
    for run in own.values():
        folder = tmp_path / "submissions" / run["submission_id"]
        folder.mkdir()
        (folder / app_module.HISTORY_FILE).write_text("{}")
    results_file.write_text(json.dumps({**runs, **own}))
    assert list(json.loads(client.get("/results").data).items()) == list(own.items())


def test_results_name_the_method_of_the_script(client, tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(app_module, "UPLOAD_FOLDER", tmp_path / "submissions")
    examples = paths.EXAMPLES_DIR
    scripts = {name.upper(): (examples / name / "train.py").read_text(encoding="utf-8")
               for name in ("iso-phnn", "phnn-sindy-kan", "gp-phs")}
    scripts["MY METHOD"] = "# Licence\n'''my method submission.'''"
    unnamed = ["import torch", '"""A model."""', '"""<b> submission"""', ""]
    runs = {}
    for i, script in enumerate([*scripts.values(), *unnamed]):
        folder = tmp_path / "submissions" / f"{i:032x}"
        folder.mkdir(parents=True)
        (folder / app_module.HISTORY_FILE).write_text("{}")
        (folder / "train.py").write_text(script, encoding="utf-8")
        runs[f"run_{i}"] = {"submission_id": folder.name}
    (tmp_path / paths.RESULTS_FILE).write_text(json.dumps(runs))
    methods = [run.get("method") for run in json.loads(client.get("/results").data).values()]
    assert methods == [*scripts, *[None] * len(unnamed)]


def test_data_id_depends_on_the_data_and_not_on_the_path(tmp_path):
    job = paths.dataset_job("mass_spring", "test")
    assert dataset_id(job) == paths.reference_data_id("mass_spring", "test")
    assert dataset_id(job) == dataset_id({**job, "output_path": "elsewhere"})
    for change in ({"seed": 1}, {"n_instances": 2}, {"dt": 0.02}):
        assert dataset_id({**job, **change}) != dataset_id(job)
    assert dataset_id({**job, "seed": None}) is None
    assert paths.reference_data_id("mass_spring", "train") != dataset_id(job)

    small = {**job, "n_instances": 2, "output_path": str(tmp_path / "a.h5")}
    generate_dataset(small)
    with DatasetReader(small["output_path"]) as reader:
        assert reader.data_id == dataset_id(small)


def test_data_command_keeps_existing_files(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path)
    target = paths.data_path("pendulum", "test")
    target.parent.mkdir(parents=True)
    generate_dataset({**paths.dataset_job("pendulum", "test"), "n_instances": 2})
    before = target.read_bytes()
    cli.main(["data", "--system", "pendulum", "--split", "test"])
    assert target.read_bytes() == before
    assert "not the current reference" in capsys.readouterr().out


def test_examples_command_does_not_overwrite(tmp_path):
    cli.main(["examples", str(tmp_path / "e")])
    assert (tmp_path / "e" / "iso-phnn" / "train.py").is_file()
    with pytest.raises(SystemExit, match="not empty"):
        cli.main(["examples", str(tmp_path / "e")])
