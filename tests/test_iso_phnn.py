"""The ISO-pHNN submission must work with the runner, the evaluator and the app."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from benchmark_platform.test.dataset import H5TrajectoryDataset
from benchmark_platform.test.evaluator import evaluate_model
from benchmark_platform.train.runner import (
    TrainingError, load_model, load_train_module, run_training, save_model,
)
from tests.test_evaluator import msd_data
from tests.test_training_progress import submit  # noqa: F401  (fixture)

FOLDER = Path(__file__).resolve().parent.parent / "benchmark_platform" / "examples" / "iso-phnn"
SCRIPT = FOLDER / "train.py"
SHIPPED = yaml.safe_load((FOLDER / "hparams.yaml").read_text())
SMALL = {**SHIPPED, "epochs": 3, "batch_size": 128, "hidden_dim": 8}
UNSCALED = {"normalize_x": False}
STEPS_PER_EPOCH = 5  # 3 runs of 201 samples, without 6 at the edges, in batches of 128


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


def points(dtype=torch.float32):
    generator = torch.Generator().manual_seed(0)
    return [torch.randn(20, d, generator=generator, dtype=dtype) for d in (2, 1)]


def check_reload(model, tmp_path):
    save_model(model, tmp_path / "model.pth")
    reloaded = load_model(SCRIPT, tmp_path / "model.pth")
    x, u = points()
    for name in ("forward", "output"):
        a, b = getattr(model, name)(x, u), getattr(reloaded, name)(x, u)
        assert a.dtype == torch.float32 and torch.isfinite(a).all()
        assert torch.equal(a, b)
    assert torch.equal(model.hamiltonian(x), reloaded.hamiltonian(x))


def check_structure(model):
    x, u = points(torch.float64)
    x.requires_grad_(True)
    grad = torch.autograd.grad(model.hamiltonian(x).sum(), x)[0]
    J, R, G = model.J(x), model.R(x), model.G(x)
    expected = torch.einsum("bij,bj->bi", J - R, grad) + torch.einsum("bij,bj->bi", G, u)
    close = {"rtol": 1e-4, "atol": 1e-5}  # the networks are float32
    torch.testing.assert_close(model.vector_field(x, u), expected, **close)
    torch.testing.assert_close(model.output(x, u), torch.einsum("bij,bi->bj", G, grad), **close)
    torch.testing.assert_close(J, -J.transpose(1, 2), **close)
    torch.testing.assert_close(R, R.transpose(1, 2), **close)
    assert torch.linalg.eigvalsh(R).min() > -1e-5


@pytest.mark.parametrize("scaled", [(), ("x",), ("x", "u", "y", "xdot")])
def test_model_reloads_and_gets_every_ios_metric(data_path, tmp_path, scaled):
    flags = {f"normalize_{k}": k in scaled for k in ("x", "u", "y", "xdot")}
    model = fit(data_path, tmp_path, **flags)
    check_reload(model, tmp_path)
    metrics = evaluate_model(model, data_path, track="ios", num_steps=50)["metrics"]
    assert all(v is not None and np.isfinite(v) for v in metrics.values()), metrics


@pytest.mark.parametrize("types", [
    {},
    {"J": "linear", "R": "linear", "grad_H": "linear", "G": "linear"},
    {"J": "sigmoid", "R": "sigmoid", "grad_H": "gradient_positive"},
    {"J": "default_kan", "R": "default_kan", "grad_H": "gradient_kan", "G": "kan"},
    {"R": "quadratic", "grad_H": "gradient_kan_positive"},
])
def test_every_variant_is_port_hamiltonian_without_scaling(data_path, tmp_path, types):
    model = fit(data_path, tmp_path, **UNSCALED, **types)
    check_structure(model)
    check_reload(model, tmp_path)


def test_scaled_predictions_are_in_physical_units(data_path, tmp_path):
    model = fit(data_path, tmp_path, epochs=150, hidden_dim=16, normalize_u=True,
                normalize_y=True, normalize_xdot=True)
    # States and inputs of the training data: three trajectories do not cover much more.
    run = H5TrajectoryDataset(data_path, input_key="u")[0]
    x, u = run["trajectory"], run["inputs"]
    true = torch.stack([x[:, 1], -5 * x[:, 0] - 0.25 * x[:, 1] + u[:, 0]], dim=-1)
    error = (model.vector_field(x, u) - true).square().mean().sqrt()
    assert error < 0.2 * true.square().mean().sqrt()


def test_derivatives_and_step_are_accurate(data_path, tmp_path):
    module = load_train_module(SCRIPT)
    t = torch.arange(0, 2, 0.01, dtype=torch.float64)
    X = torch.stack([torch.sin(3 * t), torch.cos(t)], dim=-1)[None]
    exact = torch.stack([3 * torch.cos(3 * t), -torch.sin(t)], dim=-1)[None, 3:-3]
    dt = module.uniform_step(t[None].float())
    assert dt == pytest.approx(0.01, rel=1e-6)
    torch.testing.assert_close(module.sixth_order_difference(X, 0.01), exact, rtol=0, atol=1e-9)
    with pytest.raises(ValueError, match="uniform"):
        module.uniform_step(t[None] ** 2)

    model = fit(data_path, tmp_path, epochs=1)
    model.vector_field = lambda x, u: -2.0 * x + u
    x = torch.ones(1, 2, dtype=torch.float64)
    step = model(x, torch.ones(1, 1, dtype=torch.float64))
    torch.testing.assert_close(step, 0.5 + 0.5 * torch.exp(-2 * model.dt * x), rtol=0, atol=1e-12)


def test_each_epoch_is_reported(data_path, tmp_path):
    reports = []
    fit(data_path, tmp_path, on_step=lambda *args: reports.append(args))
    total = 3 * STEPS_PER_EPOCH
    assert [(step, n) for _, step, n, _ in reports] == [(5, total), (10, total), (15, total)]
    assert all(loss is not None for loss, *_ in reports)
    assert reports[0][3] > reports[-1][3] > 0


def test_training_is_repeatable_and_keeps_global_torch_state(data_path, tmp_path):
    torch.manual_seed(1)
    expected = torch.rand(3)
    torch.manual_seed(1)
    a = fit(data_path, tmp_path)
    assert torch.equal(torch.rand(3), expected)
    b = fit(data_path, tmp_path)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


@pytest.mark.parametrize("changes, message", [
    ({"track": "io"}, "input-state-output"),
    ({"epoch": 5}, "epoch"),
    ({"learning_rate": "1e-3"}, "learning_rate"),
    ({"J": "spring"}, "Unknown J"),
    ({"batch_size": 1}, "batch_size"),
])
def test_wrong_settings_are_explained(data_path, tmp_path, changes, message):
    with pytest.raises(TrainingError, match=message):
        fit(data_path, tmp_path, **changes)


def test_submission_runs_in_the_app(submit):
    _, _, status = submit(SCRIPT.read_bytes(), SMALL, "ios")
    assert status["status"] == "success", status["error"]
    assert [step for step, _ in status["steps"]] == [5, 10, 15]
    assert status["total_steps"] == 15
