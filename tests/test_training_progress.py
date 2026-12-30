"""Submissions sent through the app must report their loss and progress."""

from __future__ import annotations

import io
import json
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from benchmark_platform import app as app_module
from tests.test_evaluator import msd_data

EXAMPLES = Path(__file__).resolve().parent.parent / "benchmark_platform" / "examples"

NAN_THEN_FAIL = b"""
def train(train_data, hparams, report):
    report(0.5, 1, 10)
    report(float("nan"), 2, 10)
    raise RuntimeError("boom")
"""


# Wraps the example so that it reports in another way.
WRAPPED_REPORT = """
_train = train
def train(train_data, hparams, track, report):
    return _train(train_data, hparams, track, lambda loss, step, total, lr: {call})
"""


@pytest.fixture
def submit(tmp_path, monkeypatch):
    """Submit a script on a small dataset, wait for the job and return (client, job id, status)."""
    train_path = tmp_path / "data" / "mass_spring" / "train" / "data.h5"
    test_path = tmp_path / "data" / "mass_spring" / "test" / "data.h5"
    test_path.parent.mkdir(parents=True)
    msd_data(train_path, t_end=2.0)
    shutil.copy(train_path, test_path)
    (tmp_path / "uploads").mkdir()
    monkeypatch.setattr(app_module, "UPLOAD_FOLDER", tmp_path / "uploads")
    monkeypatch.setattr(app_module, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(app_module, "PREDICTIONS_DIR", tmp_path / "private")
    client = app_module.app.test_client()

    def upload(url, content, name):
        response = client.post(url, data={"file": (io.BytesIO(content), name)})
        assert response.status_code == 200, response.get_json()
        return response.get_json()["path"]

    def run(script, hparams, track):
        job_id = client.post("/run", json={
            "train_script": upload("/upload-script", script, "train.py"),
            "hparams_path": upload("/upload-hparams", yaml.safe_dump(hparams).encode(), "hparams.yaml"),
            "train_data_path": str(train_path),
            "track": track,
        }).get_json()["job_id"]
        deadline = time.time() + 60
        while time.time() < deadline:
            job = client.get(f"/status/{job_id}").get_json()
            if job["status"] != "running":
                return client, job_id, job
            time.sleep(0.1)
        pytest.fail("the job did not finish")

    return run


@pytest.mark.parametrize("track", ["io", "ios"])
def test_example_reports_every_optimizer_step(submit, track, tmp_path):
    hparams = yaml.safe_load((EXAMPLES / "hparams.yaml").read_text())
    hparams.update(steps=5, batch_size=4)
    client, job_id, job = submit((EXAMPLES / "train.py").read_bytes(), hparams, track)

    assert job["status"] == "success", "\n".join(job["log"])
    assert job["phase"] == "evaluating"
    assert job["total_steps"] == 5
    assert [step for step, _ in job["steps"]] == [1, 2, 3, 4, 5]
    assert all(loss > 0 for _, loss in job["steps"])
    [saved] = json.loads((tmp_path / "results" / "evaluation_results.json").read_text()).values()
    age = datetime.now(timezone.utc) - datetime.fromisoformat(saved["submitted_at"])
    assert timedelta(0) <= age < timedelta(minutes=2)
    # The predictions contain the test data, and the results folder is public.
    assert (tmp_path / "private" / "predictions.npz").is_file()
    assert not (tmp_path / "results" / "predictions.npz").exists()

    rest = client.get(f"/status/{job_id}?since=3").get_json()
    assert rest["steps"] == job["steps"][3:]


def example_hparams(**changes):
    return {**yaml.safe_load((EXAMPLES / "hparams.yaml").read_text()), "batch_size": 4, **changes}


def saved_history(client, tmp_path):
    results = json.loads((tmp_path / "results" / "evaluation_results.json").read_text())
    return client.get(f"/training-history?id={results['run_1']['submission_id']}")


def test_training_history_is_saved_with_the_learning_rate(submit, tmp_path):
    hparams = example_hparams(steps=4)
    client, job_id, job = submit((EXAMPLES / "train.py").read_bytes(), hparams, "ios")
    assert job["status"] == "success", "\n".join(job["log"])
    app_module.JOBS.pop(job_id)  # as after a server restart

    response = saved_history(client, tmp_path)
    assert response.status_code == 200
    history = response.get_json()
    assert history["total_steps"] == 4
    assert [[step, loss] for step, loss, _ in history["steps"]] == job["steps"]
    rates = [lr for _, _, lr in history["steps"]]
    assert rates[0] == hparams["learning_rate"]  # the rate used in the first step
    assert rates == sorted(rates, reverse=True) and rates[-1] > 0


@pytest.mark.parametrize("call, expected", [
    ("report(loss, step, total)", [[1, None], [2, None]]),
    ("report(loss, step, total, float('nan'))", [[1, None], [2, None]]),
    ("None", []),
])
def test_missing_learning_rate_or_report_is_accepted(submit, tmp_path, call, expected):
    script = (EXAMPLES / "train.py").read_text() + WRAPPED_REPORT.format(call=call)
    client, _, job = submit(script.encode(), example_hparams(steps=2), "ios")
    assert job["status"] == "success", "\n".join(job["log"])
    history = saved_history(client, tmp_path).get_json()
    assert [[step, lr] for step, _, lr in history["steps"]] == expected


def test_training_history_rejects_bad_and_unknown_ids():
    client = app_module.app.test_client()
    assert client.get("/training-history?id=../secrets").status_code == 400
    assert client.get(f"/training-history?id={'0' * 32}").status_code == 404


def test_failed_run_keeps_its_progress_and_nan_is_sent_as_null(submit):
    _, _, job = submit(NAN_THEN_FAIL, {}, "ios")
    assert job["status"] == "error"
    assert "boom" in job["error"]
    assert job["phase"] == "training"
    assert job["steps"] == [[1, 0.5], [2, None]]
