"""The PHNN-SINDy-KAN submission must work with the runner, the evaluator and the app."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("kan")

from benchmark_platform.test.evaluator import evaluate_model
from benchmark_platform.train.runner import (
    TrainingError, load_model, load_train_module, run_training, save_model,
)
from tests.test_evaluator import msd_data
from tests.test_training_progress import submit  # noqa: F401  (fixture)

FOLDER = Path(__file__).resolve().parent.parent / "benchmark_platform" / "examples" / "phnn-sindy-kan"
SCRIPT = FOLDER / "train.py"
SHIPPED = yaml.safe_load((FOLDER / "hparams.yaml").read_text())
SMALL = {**SHIPPED, "epochs": 12, "batch_size": 128, "grid_update_at": [4], "val_every": 5}


@pytest.fixture(scope="module")
def data_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "mass_spring" / "train" / "data.h5"
    path.parent.mkdir(parents=True)
    msd_data(path, t_end=2.0)
    return path


def fit(data_path, tmp_path, track="ios", on_step=None, **changes):
    hparams = tmp_path / "hparams.yaml"
    hparams.write_text(yaml.safe_dump({**SMALL, **changes}))
    return run_training(SCRIPT, data_path, hparams, track, on_step)


@pytest.fixture(scope="module", params=["known B", "learned B"])
def model(request, data_path, tmp_path_factory):
    B = SHIPPED["B_known"] if request.param == "known B" else None
    return fit(data_path, tmp_path_factory.mktemp("run"), B_known=B)


def points(dtype=torch.float32):
    generator = torch.Generator().manual_seed(0)
    return [torch.randn(20, d, generator=generator, dtype=dtype) for d in (2, 1)]


def test_reloaded_model_is_identical(model, tmp_path):
    save_model(model, tmp_path / "model.pth")
    reloaded = load_model(SCRIPT, tmp_path / "model.pth")
    assert all(p.dtype == torch.float64 for p in reloaded.parameters())
    x, u = points()
    for name in ("forward", "output"):
        a, b = getattr(model, name)(x, u), getattr(reloaded, name)(x, u)
        assert a.dtype == torch.float32
        assert torch.equal(a, b)
    assert torch.equal(model.hamiltonian(x), reloaded.hamiltonian(x))


def test_evaluator_gets_every_ios_metric(model, data_path):
    metrics = evaluate_model(model, data_path, track="ios", num_steps=50)["metrics"]
    assert all(v is not None and np.isfinite(v) for v in metrics.values()), metrics


def test_port_hamiltonian_structure_in_physical_units(model):
    x, u = points(torch.float64)
    x.requires_grad_(True)
    grad = torch.autograd.grad(model.hamiltonian(x).sum(), x)[0]
    J, R, G = model.J(x), model.R(x), model.G(x)
    expected = torch.einsum("bij,bj->bi", J - R, grad) + torch.einsum("bij,bj->bi", G, u)
    torch.testing.assert_close(model.vector_field(x, u), expected)
    torch.testing.assert_close(model.output(x, u), torch.einsum("bij,bi->bj", G, grad))
    torch.testing.assert_close(J, -J.transpose(1, 2))
    assert torch.linalg.eigvalsh(R).min() > -1e-12
    if model.model.B is None:
        torch.testing.assert_close(G[0], torch.tensor(SHIPPED["B_known"], dtype=torch.float64))


def test_every_step_is_reported(data_path, tmp_path):
    reports = []
    fit(data_path, tmp_path, on_step=lambda *args: reports.append(args))
    assert [(step, total) for _, step, total, _ in reports] == [(i, 12) for i in range(1, 13)]
    assert all(loss is not None for loss, *_ in reports)
    assert reports[0][3] == SMALL["learning_rate"] and reports[-1][3] < reports[0][3]


def test_training_does_not_change_global_torch_state(data_path, tmp_path):
    torch.manual_seed(1)
    expected = torch.rand(3)
    torch.manual_seed(1)
    fit(data_path, tmp_path)
    assert torch.get_default_dtype() == torch.float32
    assert torch.equal(torch.rand(3), expected)


@pytest.mark.parametrize("changes, message", [
    ({"track": "io"}, "input-state-output"),
    ({"epoch": 5}, "epoch"),
    ({"learning_rate": "2e-3"}, "learning_rate"),
    ({"B_known": [[1.0]]}, "2 rows and 1 columns"),
])
def test_wrong_settings_are_explained(data_path, tmp_path, changes, message):
    with pytest.raises(TrainingError, match=message):
        fit(data_path, tmp_path, **changes)


def test_validation_runs_are_held_out():
    module = load_train_module(SCRIPT)
    train_runs, val_runs = module.split_runs(20, 0.15, seed=0)
    assert len(val_runs) == 3
    assert sorted([*train_runs, *val_runs]) == list(range(20))


def test_submission_runs_in_the_app(submit):
    _, _, status = submit(SCRIPT.read_bytes(), SMALL, "ios")
    assert status["status"] == "success", status["error"]
    assert len(status["steps"]) == SMALL["epochs"]
